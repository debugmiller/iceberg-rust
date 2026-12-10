// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! How `ArrowReader` reads a data file: the columns it projects, the schema it reads them
//! as, and the per-file constants and metadata columns it adds.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef};
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::arrow::{PARQUET_FIELD_ID_META_KEY, ProjectionMask, RowNumber};
use parquet::schema::types::SchemaDescriptor;

use super::{
    ArrowReader, add_fallback_field_ids_to_arrow_schema, apply_name_mapping_to_arrow_schema,
    coerce_list_layouts, find_leaf_by_field_id,
};
use crate::arrow::build_partition_constant;
use crate::arrow::int96::coerce_int96_timestamps;
use crate::arrow::record_batch_transformer::RecordBatchTransformerBuilder;
use crate::error::{Result, invalid_data};
use crate::metadata_columns::{
    RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER, RESERVED_COL_NAME_POS,
    RESERVED_COL_NAME_ROW_ID, RESERVED_FIELD_ID_FILE,
    RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER, RESERVED_FIELD_ID_PARTITION,
    RESERVED_FIELD_ID_POS, RESERVED_FIELD_ID_ROW_ID, RESERVED_FIELD_ID_SPEC_ID, is_metadata_field,
};
use crate::scan::FileScanTask;
use crate::spec::{Datum, PartitionSpec, Struct};
use crate::{Error, ErrorKind};

// Metadata columns synthesized without reading any data column, so a projection of only
// these (including the empty projection, e.g. `COUNT(*)`) can be pruned to zero data
// columns. Narrower than `is_metadata_field`, which also matches `_deleted` -- excluded here
// because it has no synthesis handler.
const PRUNABLE_METADATA_FIELDS: &[i32] = &[
    RESERVED_FIELD_ID_FILE,
    RESERVED_FIELD_ID_SPEC_ID,
    RESERVED_FIELD_ID_PARTITION,
    RESERVED_FIELD_ID_POS,
    RESERVED_FIELD_ID_ROW_ID,
    RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
];

/// How `ArrowReader` reads a data file of a [`FileScanTask`].
pub(super) struct FileReadSetup {
    missing_field_ids: bool,
    pub(super) use_position_fallback: bool,
    /// Whether the read adds the `RowNumber` virtual column.
    install_row_number: bool,
    /// The file's Arrow schema with field ids resolved and the read types applied, or `None`
    /// when that is the footer's schema unchanged.
    resolved_file_schema: Option<ArrowSchemaRef>,
    pub(super) projection_mask: ProjectionMask,
    pub(super) transformer_builder: RecordBatchTransformerBuilder,
}

impl FileReadSetup {
    pub(super) fn try_new(
        task: &FileScanTask,
        file_schema: &ArrowSchemaRef,
        parquet_schema: &SchemaDescriptor,
    ) -> Result<Self> {
        let missing_field_ids = missing_field_ids(file_schema);

        // Position-based fallback applies only when the file has no embedded field IDs
        // AND no name mapping is available. With a name mapping, field IDs are assigned
        // to the Arrow schema below, and projection/predicate planning must use them
        // (see #2403).
        let use_position_fallback = missing_field_ids && task.name_mapping().is_none();

        let field_ids = task.project_field_ids();
        // Vacuously true for an empty projection (e.g. `COUNT(*)`), so no `is_empty()` guard.
        let no_data_columns_projected = field_ids
            .iter()
            .all(|id| PRUNABLE_METADATA_FIELDS.contains(id));

        let install_row_number = needs_row_number(task) || no_data_columns_projected;

        let resolved_file_schema =
            resolve_file_schema(file_schema, task, missing_field_ids, parquet_schema)?;
        let resolved_schema = resolved_file_schema.as_ref().unwrap_or(file_schema);
        // The schema the Parquet reader reports, with the RowNumber column appended.
        let reader_schema = if install_row_number {
            let mut fields = resolved_schema.fields().to_vec();
            fields.push(row_number_field());
            Arc::new(ArrowSchema::new_with_metadata(
                fields,
                resolved_schema.metadata().clone(),
            ))
        } else {
            Arc::clone(resolved_schema)
        };

        let stored = stored_lineage(
            task,
            use_position_fallback,
            |field_id| find_leaf_by_field_id(parquet_schema, field_id),
            &reader_schema,
        );

        // Filter out metadata fields for Parquet projection (they don't exist in files)
        let project_field_ids_without_metadata: Vec<i32> = task
            .project_field_ids()
            .iter()
            .filter(|&&id| !is_metadata_field(id))
            .copied()
            .collect();

        // Create projection mask based on field IDs
        // - If file has embedded IDs: field-ID-based projection
        // - If name mapping applied: field-ID-based projection using the IDs the name
        //   mapping assigned to the Arrow schema
        // - Otherwise: position-based fallback projection
        let mut projection_mask = ArrowReader::get_arrow_projection_mask(
            &project_field_ids_without_metadata,
            task.schema(),
            parquet_schema,
            &reader_schema,
            use_position_fallback, // Whether to use position-based (true) or field-ID-based (false) projection
        )?;

        // A projection with no data columns leaves `project_field_ids_without_metadata`
        // empty, which `get_arrow_projection_mask` maps to "read all columns". Downgrade that
        // to "read no data columns": `install_row_number` put the RowNumber virtual column on
        // every such projection as a row-count source independent of the data columns, so the
        // count survives with zero data columns read.
        //
        // This runs BEFORE the union so any physical metadata leaf is added onto a `none`
        // base, pruning the read to just that leaf (`union` with an `all` base stays `all`).
        if project_field_ids_without_metadata.is_empty() && install_row_number {
            projection_mask = ProjectionMask::none(parquet_schema.num_columns());
        }

        // Union in the physical leaves of any metadata columns we will coalesce. Their
        // reserved field ids are not in the task schema, so they can't be requested through
        // `get_arrow_projection_mask` (which resolves ids against the task schema); add
        // their Parquet leaves directly.
        for leaf in [stored.last_updated_seq, stored.row_id]
            .into_iter()
            .flatten()
        {
            let phys_mask = ProjectionMask::leaves(parquet_schema, vec![leaf]);
            projection_mask.union(&phys_mask);
        }

        let transformer_builder = transformer_builder(task, &stored)?;

        Ok(Self {
            missing_field_ids,
            use_position_fallback,
            install_row_number,
            resolved_file_schema,
            projection_mask,
            transformer_builder,
        })
    }

    /// Applies the read schema and the `RowNumber` virtual column to `arrow_metadata`,
    /// rebuilding it at most once.
    pub(super) fn configure_reader_metadata(
        &self,
        arrow_metadata: ArrowReaderMetadata,
    ) -> Result<ArrowReaderMetadata> {
        let install_row_number = self.install_row_number;
        let missing_field_ids = self.missing_field_ids;
        // The fast path returns early without materializing an owned schema.
        let arrow_schema = match &self.resolved_file_schema {
            Some(schema) => Arc::clone(schema),
            None if install_row_number => Arc::clone(arrow_metadata.schema()),
            None => return Ok(arrow_metadata),
        };

        let mut options = ArrowReaderOptions::new().with_schema(Arc::clone(&arrow_schema));
        if install_row_number {
            options = options.with_virtual_columns(vec![row_number_field()])?;
        }

        ArrowReaderMetadata::try_new(Arc::clone(arrow_metadata.metadata()), options).map_err(|e| {
            Error::new(
                ErrorKind::Unexpected,
                format!(
                    "Failed to create ArrowReaderMetadata with the configured reader options \
                     (missing_field_ids: {missing_field_ids}, \
                      install_row_number: {install_row_number}, schema: {arrow_schema})"
                ),
            )
            .with_source(e)
        })
    }
}

/// Whether the file has no embedded field ids.
///
/// Corresponds to Java's ParquetSchemaUtil.hasIds()
/// Reference: parquet/src/main/java/org/apache/iceberg/parquet/ParquetSchemaUtil.java:118
fn missing_field_ids(file_schema: &ArrowSchema) -> bool {
    file_schema
        .fields()
        .iter()
        .next()
        .is_some_and(|f| f.metadata().get(PARQUET_FIELD_ID_META_KEY).is_none())
}

/// Whether `task`'s columns need the `RowNumber` virtual column.
///
/// The RowNumber virtual column materializes `_pos`. It is also the per-row
/// positional fallback for `_row_id` (`first_row_id + pos`), so add it whenever
/// `_row_id` is synthesized. A null `first_row_id` nulls the whole `_row_id`
/// column, so nothing is synthesized and the column is not needed.
fn needs_row_number(task: &FileScanTask) -> bool {
    let project_pos = task.project_field_ids().contains(&RESERVED_FIELD_ID_POS);
    let project_row_id = task.project_field_ids().contains(&RESERVED_FIELD_ID_ROW_ID);
    project_pos || (project_row_id && task.first_row_id().is_some())
}

/// The row lineage columns stored in a data file that are read.
struct StoredLineage {
    /// The stored `_last_updated_sequence_number` column, when it is coalesced.
    last_updated_seq: Option<usize>,
    /// The stored `_row_id` column, when it is coalesced.
    row_id: Option<usize>,
    last_updated_seq_present_by_name_only: bool,
    row_id_present_by_name_only: bool,
}

/// Finds the stored row lineage columns of `task`'s data file. `find_stored` returns the
/// index of the column carrying an embedded field id, and `schema` names the file's columns.
fn stored_lineage(
    task: &FileScanTask,
    use_position_fallback: bool,
    find_stored: impl Fn(i32) -> Option<usize>,
    schema: &ArrowSchema,
) -> StoredLineage {
    let project_row_id = task.project_field_ids().contains(&RESERVED_FIELD_ID_ROW_ID);

    // Whether the file physically carries the `_last_updated_sequence_number` column
    // (some engines, e.g. Iceberg Java on rewrite, write it per-row), resolved by its
    // embedded field id.
    let project_last_updated_seq = task
        .project_field_ids()
        .contains(&RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER);

    // Index of the physically-stored column, resolved by its embedded reserved field id.
    let phys_last_updated_seq_leaf = if project_last_updated_seq {
        find_stored(RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER)
    } else {
        None
    };

    // Present by name but not by the embedded id (only meaningful when no by-id column
    // was found). An unthreadable shape we reject rather than coalesce incorrectly.
    let last_updated_seq_present_by_name_only = project_last_updated_seq
        && phys_last_updated_seq_leaf.is_none()
        && schema
            .fields()
            .iter()
            .any(|f| f.name() == RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER);

    // Read the physical column only when first_row_id is set (with a data sequence
    // number to fall back to). A null first_row_id drops the leaf and nulls the whole
    // column below, discarding any per-row values the file carries -- matching Java
    // (`ValueReaders.lastUpdated` nulls when the base row id is null).
    let coalesce_last_updated_seq_leaf = phys_last_updated_seq_leaf
        .filter(|_| task.first_row_id().is_some() && task.data_sequence_number().is_some());

    let phys_row_id_leaf = if project_row_id {
        find_stored(RESERVED_FIELD_ID_ROW_ID)
    } else {
        None
    };

    // A column named `_row_id` that carries no embedded field id, in a file that DOES
    // use embedded ids -- an unthreadable physically-stored `_row_id`, rejected below.
    // Gated on `!use_position_fallback`: under positional fallback every column lacks an
    // embedded id and synthetic ids are assigned by position, so a user column that
    // happens to be named `_row_id` is real data, not a reserved metadata column.
    let row_id_present_by_name_only = project_row_id
        && !use_position_fallback
        && phys_row_id_leaf.is_none()
        && schema
            .fields()
            .iter()
            .any(|f| f.name() == RESERVED_COL_NAME_ROW_ID);

    // Read the physical column only when first_row_id is set. A null first_row_id
    // nulls the whole column below (matching Java `ValueReaders.rowIds`).
    let coalesce_row_id_leaf = phys_row_id_leaf.filter(|_| task.first_row_id().is_some());

    StoredLineage {
        last_updated_seq: coalesce_last_updated_seq_leaf,
        row_id: coalesce_row_id_leaf,
        last_updated_seq_present_by_name_only,
        row_id_present_by_name_only,
    }
}

/// Configures the per-file constants and metadata columns of `task`.
fn transformer_builder(
    task: &FileScanTask,
    stored: &StoredLineage,
) -> Result<RecordBatchTransformerBuilder> {
    let project_pos = task.project_field_ids().contains(&RESERVED_FIELD_ID_POS);
    let project_row_id = task.project_field_ids().contains(&RESERVED_FIELD_ID_ROW_ID);
    let project_last_updated_seq = task
        .project_field_ids()
        .contains(&RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER);

    // RecordBatchTransformer performs any transformations required on the RecordBatches
    // that come back from the file, such as type promotion, default column insertion,
    // column re-ordering, partition constants, and virtual field addition (like _file)
    let mut record_batch_transformer_builder =
        RecordBatchTransformerBuilder::new(task.schema_ref(), task.project_field_ids());

    // Add the _file metadata column if it's in the projected fields
    if task.project_field_ids().contains(&RESERVED_FIELD_ID_FILE) {
        let file_datum = Datum::string(task.data_file_path().to_string());
        record_batch_transformer_builder =
            record_batch_transformer_builder.with_constant(RESERVED_FIELD_ID_FILE, file_datum);
    }

    if task
        .project_field_ids()
        .contains(&RESERVED_FIELD_ID_SPEC_ID)
    {
        let partition_spec = task
            .partition_spec()
            .ok_or_else(|| Error::new(ErrorKind::Unexpected, "Partition spec is missing"))?;

        let spec_id_datum = Datum::int(partition_spec.spec_id());
        record_batch_transformer_builder = record_batch_transformer_builder
            .with_constant(RESERVED_FIELD_ID_SPEC_ID, spec_id_datum);
    }

    if project_last_updated_seq {
        // Materialize the column, gated on the data file's `first_row_id`. Java gates
        // it this way (`ValueReaders.lastUpdated` returns nulls when the base row id is
        // null); the spec itself only says the column is assigned the manifest entry's
        // sequence number on read.
        record_batch_transformer_builder = match (task.first_row_id(), task.data_sequence_number())
        {
            (Some(_), Some(seq)) => {
                let datum = Datum::long(seq);
                if stored.last_updated_seq.is_some() {
                    // The file physically carries the column: read the per-row value,
                    // falling back to the data sequence number only where null.
                    record_batch_transformer_builder.with_coalesced_last_updated_seq_column(
                        RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
                        datum,
                    )
                } else if stored.last_updated_seq_present_by_name_only {
                    // Present by name but without the embedded field id (name mapping /
                    // positional fallback). The transformer keys the source column by
                    // field id, so we can't thread it; no real writer produces this, so
                    // reject loudly rather than silently overwrite with the constant.
                    // Arm-local by design: only this arm reads the physical column, so
                    // only here can a name-only column defeat us. The `(None, _)` arm
                    // nulls the column without reading it, so it needs no such guard.
                    return Err(Error::new(
                        ErrorKind::FeatureUnsupported,
                        "Reading a physically-stored _last_updated_sequence_number column \
                         without an embedded field id is not supported",
                    ));
                } else {
                    // Column absent: derive it from the data sequence number.
                    record_batch_transformer_builder
                        .with_constant(RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER, datum)
                }
            }
            // Null first_row_id (v1/v2, or a pre-upgrade v3 snapshot): the column is null.
            (None, _) => record_batch_transformer_builder
                .with_null_metadata_column(RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER)?,
            // first_row_id present but no data sequence number: after manifest
            // inheritance a committed entry always has one, so this is a malformed
            // manifest rather than a legitimate null.
            (Some(_), None) => {
                return Err(invalid_data!(
                    "Data file {} has a first_row_id but no data sequence number",
                    task.data_file_path()
                ));
            }
        };
    }

    if project_row_id {
        // A name-only physical `_row_id` can't be threaded (synthesis keys the leaf by
        // its reserved field id). Reject only when `first_row_id` is set; otherwise the
        // leaf is never read and `_row_id` is nulled out downstream (matching Java
        // `ValueReaders.rowIds`), so a pre-v3 file with a user column named `_row_id`
        // reads back as null rather than erroring.
        if task.first_row_id().is_some() && stored.row_id_present_by_name_only {
            return Err(Error::new(
                ErrorKind::FeatureUnsupported,
                "Reading a physically-stored _row_id column without an embedded field id \
                 is not supported",
            ));
        }

        record_batch_transformer_builder =
            record_batch_transformer_builder.with_row_id(task.first_row_id());
    }

    if let (Some(partition_spec), Some(partition_data)) = (task.partition_spec(), task.partition())
    {
        record_batch_transformer_builder = record_batch_transformer_builder
            .with_partition(Arc::clone(partition_spec), partition_data.clone())?;
    }

    if project_pos {
        record_batch_transformer_builder =
            record_batch_transformer_builder.with_virtual_field(RESERVED_FIELD_ID_POS);
    }

    // Add the _partition metadata struct column if it's in the projected fields.
    // Computed lazily here at read time from the unified partition type + task's spec + data.
    if task
        .project_field_ids()
        .contains(&RESERVED_FIELD_ID_PARTITION)
        && let Some(unified_type) = task.unified_partition_type()
    {
        let (spec, partition_data) = match (task.partition_spec(), task.partition()) {
            (Some(spec), Some(data)) => (Arc::clone(spec), data.clone()),
            // A missing spec/data is only acceptable when there are no partition
            // fields to fill (unpartitioned table). If the unified type has fields
            // but we lack a spec or data, the task is inconsistent and we cannot
            // build the _partition column.
            _ if unified_type.fields().is_empty() => {
                (Arc::new(PartitionSpec::unpartition_spec()), Struct::empty())
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Unexpected,
                    "cannot build _partition column: unified partition type has fields \
                     but the scan task is missing its partition spec or data",
                ));
            }
        };
        let constant = build_partition_constant(unified_type, &spec, &partition_data)?;
        record_batch_transformer_builder =
            record_batch_transformer_builder.with_partition_constant(constant);
    }

    Ok(record_batch_transformer_builder)
}

/// Resolves the file's field ids and read types, or returns `None` when the footer's schema
/// is read unchanged.
///
/// Schema resolution follows the Iceberg Column Projection rule:
/// "Columns in Iceberg data files are selected by field id."
/// <https://iceberg.apache.org/spec/#column-projection>
///
/// This mirrors Java's ReadConf strategy: use embedded IDs with pruneColumns();
/// otherwise, use applyNameMapping() followed by pruneColumns() when configured, or
/// addFallbackIds() followed by pruneColumnsFallback() for position-based fallback.
fn resolve_file_schema(
    file_schema: &ArrowSchemaRef,
    task: &FileScanTask,
    missing_field_ids: bool,
    parquet_schema: &SchemaDescriptor,
) -> Result<Option<ArrowSchemaRef>> {
    // Rewrite fixed-size lists and list views to lists first, so everything below,
    // including the emitted batches, sees `List` or `LargeList`.
    let coerced_lists = coerce_list_layouts(file_schema);
    let list_schema = coerced_lists.as_ref().unwrap_or(file_schema);
    Ok(
        if let Some(schema) = assign_field_ids(list_schema, task, missing_field_ids)? {
            // Coerce INT96 timestamp columns before building the stream reader to avoid
            // i64 overflow in arrow-rs. Apply this after assigning any missing field IDs
            // so the final schema contains both changes.
            Some(coerce_int96_timestamps(&schema, task.schema(), parquet_schema)?.unwrap_or(schema))
        } else if let Some(coerced) =
            coerce_int96_timestamps(list_schema, task.schema(), parquet_schema)?
        {
            Some(coerced)
        } else {
            coerced_lists
        },
    )
}

/// Assigns field ids to a file without them, from the table's name mapping or by position,
/// or returns `None` when the file has its own.
fn assign_field_ids(
    file_schema: &ArrowSchemaRef,
    task: &FileScanTask,
    missing_field_ids: bool,
) -> Result<Option<ArrowSchemaRef>> {
    if !missing_field_ids {
        return Ok(None);
    }
    Ok(Some(match task.name_mapping() {
        Some(name_mapping) => {
            apply_name_mapping_to_arrow_schema(Arc::clone(file_schema), name_mapping)?
        }
        None => add_fallback_field_ids_to_arrow_schema(file_schema),
    }))
}

/// The `RowNumber` virtual column that materializes `_pos`.
fn row_number_field() -> FieldRef {
    Arc::new(
        Field::new(RESERVED_COL_NAME_POS, DataType::Int64, false)
            .with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                RESERVED_FIELD_ID_POS.to_string(),
            )]))
            .with_extension_type(RowNumber),
    )
}
