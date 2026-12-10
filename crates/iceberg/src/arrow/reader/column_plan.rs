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

//! The per-file column plan: for every output column of a data file, the file column,
//! schema default, per-file constant or metadata column it is read from.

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
use crate::arrow::record_batch_transformer::{
    BatchTransform, ColumnConstant, ColumnSource, RecordBatchTransformer,
    RecordBatchTransformerBuilder,
};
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

/// How each output column of a [`FileScanTask`] is read from its Parquet data file.
///
/// The plan is computed from the file's schema, before any data is read. Read the
/// columns of [`Self::read_schema`] from the file, then build each output column of
/// [`Self::output_schema`] as its [`ColumnSource`] in [`Self::columns`] says: from a read
/// column (by field id, name mapping or position, possibly promoted), a schema default, a
/// per-file constant (identity partition values, `_file`, `_spec_id`, `_partition`), or a
/// metadata column (`_pos`, `_row_id`, `_last_updated_sequence_number`).
///
/// This is what [`ArrowReader`] does for each file, without its Parquet reader.
#[derive(Debug)]
pub struct FileColumnPlan {
    read_schema: ArrowSchemaRef,
    transform: BatchTransform,
    constants: HashMap<i32, ColumnConstant>,
}

impl FileScanTask {
    /// Plans this task's output columns for a reader that reads its data file with its own
    /// column selection, such as DataFusion's `ParquetSource`. `file_schema` is the data
    /// file's Arrow schema as that reader reports it, before any field ids are assigned.
    ///
    /// The plan's [`read_schema`](FileColumnPlan::read_schema) is `file_schema` with field ids
    /// resolved, followed by the [`RowNumber`] column when `_pos` or `_row_id` needs it, and
    /// the indexes in its [`columns`](FileColumnPlan::columns) point into it. The reader reads
    /// whichever of those columns the plan's sources use. The file's physical types are taken
    /// as the reader reports them: the reader must read INT96 timestamps without overflow, for
    /// example in the table's timestamp unit.
    ///
    /// # Errors
    ///
    /// Returns an error if a projected column cannot be read from the file: for example a
    /// required field is absent and has no `initial-default`, a stored type cannot be promoted
    /// to the table's type, or a stored metadata column has no field id.
    pub fn column_plan(&self, file_schema: &ArrowSchemaRef) -> Result<FileColumnPlan> {
        FileColumnPlan::try_new(self, file_schema)
    }
}

impl FileColumnPlan {
    pub(crate) fn try_new(task: &FileScanTask, file_schema: &ArrowSchemaRef) -> Result<Self> {
        let missing_field_ids = missing_field_ids(file_schema);
        let use_position_fallback = missing_field_ids && task.name_mapping().is_none();
        let resolved = assign_field_ids(file_schema, task, missing_field_ids)?
            .unwrap_or_else(|| Arc::clone(file_schema));
        let stored = stored_lineage(
            task,
            use_position_fallback,
            |field_id| {
                file_schema
                    .fields()
                    .iter()
                    .position(|f| embedded_field_id(f) == Some(field_id))
            },
            &resolved,
        );

        let mut fields = resolved.fields().to_vec();
        if needs_row_number(task) {
            fields.push(row_number_field());
        }
        plan_read_schema(
            transformer_builder(task, &stored)?,
            Arc::new(ArrowSchema::new(fields)),
        )
    }

    /// The columns to read from the data file, in the order the batches have them.
    ///
    /// Field ids are resolved as Java's `ReadConf` does: the file's own ids, or, when it
    /// has none, ids from the table's name mapping (`ParquetSchemaUtil.applyNameMapping`)
    /// or by position (`ParquetSchemaUtil.addFallbackIds` and `pruneColumnsFallback`). When
    /// `_pos` or `_row_id` needs it, the last column is the [`RowNumber`] virtual column.
    pub fn read_schema(&self) -> &ArrowSchemaRef {
        &self.read_schema
    }

    /// Where each column of [`Self::output_schema`] comes from, in order.
    pub fn columns(&self) -> &[ColumnSource] {
        self.transform.columns()
    }

    /// The per-file constants, by field id, that [`ColumnSource::ConstantLookup`] and
    /// [`ColumnSource::Coalesce`] refer to.
    ///
    /// Identity partition values are included as [`constants_map`](crate::arrow::constants_map) gives them, like
    /// Java's `PartitionUtil.constantsMap`.
    pub fn constants(&self) -> &HashMap<i32, ColumnConstant> {
        &self.constants
    }

    /// The schema of the output batches.
    pub fn output_schema(&self) -> &ArrowSchemaRef {
        self.transform.target_schema()
    }

    pub(crate) fn into_transformer(self) -> RecordBatchTransformer {
        RecordBatchTransformer::new_planned(self.read_schema, self.transform, self.constants)
    }
}

/// How `ArrowReader` reads a data file for a [`FileColumnPlan`], with the plan's inputs.
pub(super) struct FileReadSetup {
    missing_field_ids: bool,
    pub(super) use_position_fallback: bool,
    /// Whether the read adds the `RowNumber` virtual column.
    install_row_number: bool,
    /// The file's Arrow schema with field ids resolved and the read types applied, or `None`
    /// when that is the footer's schema unchanged.
    resolved_file_schema: Option<ArrowSchemaRef>,
    pub(super) projection_mask: ProjectionMask,
    read_schema: ArrowSchemaRef,
    transformer_builder: RecordBatchTransformerBuilder,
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

        // The Parquet reader emits the projected leaves, then the virtual columns.
        let mut read_fields: Vec<FieldRef> = resolved_schema
            .fields()
            .filter_leaves(|idx, _| projection_mask.leaf_included(idx))
            .to_vec();
        if install_row_number {
            read_fields.push(row_number_field());
        }
        let read_schema = Arc::new(ArrowSchema::new(read_fields));

        let transformer_builder = transformer_builder(task, &stored)?;

        Ok(Self {
            missing_field_ids,
            use_position_fallback,
            install_row_number,
            resolved_file_schema,
            projection_mask,
            read_schema,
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

    /// Plans the output columns from the read schema.
    pub(super) fn into_plan(self) -> Result<FileColumnPlan> {
        plan_read_schema(self.transformer_builder, self.read_schema)
    }
}

/// Plans the output columns for batches with schema `read_schema`, whose field ids are
/// resolved.
fn plan_read_schema(
    transformer_builder: RecordBatchTransformerBuilder,
    read_schema: ArrowSchemaRef,
) -> Result<FileColumnPlan> {
    let transform = transformer_builder.plan(&read_schema)?;
    Ok(FileColumnPlan {
        read_schema,
        transform,
        constants: transformer_builder.into_constants(),
    })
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

/// The field id in `field`'s metadata, ignoring a missing or unparsable one.
fn embedded_field_id(field: &Field) -> Option<i32> {
    field
        .metadata()
        .get(PARQUET_FIELD_ID_META_KEY)
        .and_then(|id| id.parse().ok())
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs::File;
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Int32Array, Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use parquet::arrow::arrow_reader::{
        ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
    };
    use parquet::arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY};
    use tempfile::TempDir;

    use super::{FileColumnPlan, FileReadSetup, needs_row_number};
    use crate::Runtime;
    use crate::arrow::record_batch_transformer::PromoteStep;
    use crate::arrow::{
        ArrowReaderBuilder, ColumnSource, PromotePlan, datum_to_arrow_type_with_ree,
    };
    use crate::io::FileIO;
    use crate::metadata_columns::{
        RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER, RESERVED_COL_NAME_ROW_ID,
        RESERVED_FIELD_ID_FILE, RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
        RESERVED_FIELD_ID_PARTITION, RESERVED_FIELD_ID_POS, RESERVED_FIELD_ID_ROW_ID,
        RESERVED_FIELD_ID_SPEC_ID,
    };
    use crate::scan::{FileScanTask, FileScanTaskStream};
    use crate::spec::{
        DataFileFormat, Datum, Literal, MappedField, NameMapping, NestedField, PartitionSpec,
        PrimitiveLiteral, PrimitiveType, Schema, StructType, Type,
    };

    fn file_field(name: &str, data_type: DataType, nullable: bool, id: Option<i32>) -> Field {
        let field = Field::new(name, data_type, nullable);
        match id {
            Some(id) => field.with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                id.to_string(),
            )])),
            None => field,
        }
    }

    /// Writes `id` (field id 1) and `x` (field id 2), both Int32, plus `extra`, with or
    /// without the field ids.
    fn write_file(dir: &TempDir, with_ids: bool, extra: Vec<(Field, ArrayRef)>) -> String {
        let id = |id| with_ids.then_some(id);
        let mut fields = vec![
            file_field("id", DataType::Int32, false, id(1)),
            file_field("x", DataType::Int32, true, id(2)),
        ];
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Int32Array::from(vec![10, 20, 30])),
        ];
        for (field, column) in extra {
            fields.push(field);
            columns.push(column);
        }
        let schema = Arc::new(ArrowSchema::new(fields));
        let path = dir
            .path()
            .join(format!("{}.parquet", uuid::Uuid::new_v4()))
            .to_str()
            .unwrap()
            .to_string();
        let mut writer =
            ArrowWriter::try_new(File::create(&path).unwrap(), schema.clone(), None).unwrap();
        writer
            .write(&RecordBatch::try_new(schema, columns).unwrap())
            .unwrap();
        writer.close().unwrap();
        path
    }

    /// The table schema `id` (required int) and `x` (optional int), plus `extra`.
    fn table_schema(x_type: PrimitiveType, extra: Vec<NestedField>) -> Schema {
        let mut fields = vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::optional(2, "x", Type::Primitive(x_type)).into(),
        ];
        fields.extend(extra.into_iter().map(Arc::new));
        Schema::builder().with_fields(fields).build().unwrap()
    }

    #[derive(Clone, Copy)]
    struct Lineage {
        first_row_id: Option<i64>,
        data_sequence_number: Option<i64>,
    }

    const NO_LINEAGE: Lineage = Lineage {
        first_row_id: None,
        data_sequence_number: None,
    };

    fn task(
        path: &str,
        schema: Schema,
        project_field_ids: Vec<i32>,
        name_mapping: Option<NameMapping>,
        lineage: Lineage,
    ) -> FileScanTask {
        FileScanTask::builder()
            .with_file_size_in_bytes(std::fs::metadata(path).unwrap().len())
            .with_start(0)
            .with_length(0)
            .with_data_file_path(path.to_string())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(Arc::new(schema))
            .with_project_field_ids(project_field_ids)
            .with_first_row_id(lineage.first_row_id)
            .with_data_sequence_number(lineage.data_sequence_number)
            .with_partition(Some(crate::spec::Struct::empty()))
            .with_partition_spec(Some(Arc::new(PartitionSpec::unpartition_spec())))
            .with_unified_partition_type(Some(Arc::new(StructType::new(vec![]))))
            .with_name_mapping(name_mapping.map(Arc::new))
            .with_case_sensitive(true)
            .build()
            .unwrap()
    }

    /// Asserts that the plan computed from the footer has `expected` columns.
    async fn assert_plan(task: FileScanTask, expected: Vec<ColumnSource>) {
        let plan = plan_checked_against_read(task).await;
        assert_eq!(plan.columns(), expected.as_slice());
    }

    /// Plans `task` from its file's footer, and asserts that the plan has the columns of
    /// planning from the first batch the Parquet reader returns, and that its output schema
    /// is the schema of the batches `ArrowReader` returns.
    async fn plan_checked_against_read(task: FileScanTask) -> FileColumnPlan {
        let file = File::open(task.data_file_path()).unwrap();
        let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default()).unwrap();
        let setup =
            FileReadSetup::try_new(&task, metadata.schema(), metadata.parquet_schema()).unwrap();
        let first_batch = ParquetRecordBatchReaderBuilder::new_with_metadata(
            file,
            setup.configure_reader_metadata(metadata).unwrap(),
        )
        .with_projection(setup.projection_mask.clone())
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
        let planned_from_batch = setup
            .transformer_builder
            .plan(first_batch.schema_ref())
            .unwrap();
        let plan = setup.into_plan().unwrap();

        assert_eq!(plan.columns(), planned_from_batch.columns());

        let batches = read_with_arrow_reader(task).await;
        assert_eq!(&batches[0].schema(), plan.output_schema());
        plan
    }

    async fn read_with_arrow_reader(task: FileScanTask) -> Vec<RecordBatch> {
        let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
        ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
            .build()
            .read(tasks)
            .unwrap()
            .stream()
            .try_collect()
            .await
            .unwrap()
    }

    /// Asserts that the plan for a reader of the whole file has `expected` columns.
    async fn assert_file_schema_plan(task: FileScanTask, expected: Vec<ColumnSource>) {
        check_file_schema_plan(task, Some(expected)).await;
    }

    /// Asserts that the plan for a reader of the whole file has `expected` columns, when
    /// given, and that applying it to every column of the file gives the batches
    /// `ArrowReader` returns.
    async fn check_file_schema_plan(task: FileScanTask, expected: Option<Vec<ColumnSource>>) {
        let file = File::open(task.data_file_path()).unwrap();
        let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default()).unwrap();
        let plan = task.column_plan(metadata.schema()).unwrap();
        if let Some(expected) = expected {
            assert_eq!(plan.columns(), expected.as_slice());
        }

        let mut file_fields = plan.read_schema().fields().to_vec();
        let mut options = ArrowReaderOptions::new();
        if needs_row_number(&task) {
            let row_number = file_fields.pop().unwrap();
            options = options.with_virtual_columns(vec![row_number]).unwrap();
        }
        let options = options.with_schema(Arc::new(ArrowSchema::new(file_fields)));
        let metadata =
            ArrowReaderMetadata::try_new(Arc::clone(metadata.metadata()), options).unwrap();
        let mut transformer = plan.into_transformer();
        let planned: Vec<RecordBatch> =
            ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata)
                .build()
                .unwrap()
                .map(|batch| transformer.process_record_batch(batch.unwrap()).unwrap())
                .collect();

        assert_eq!(planned, read_with_arrow_reader(task).await);
    }

    #[tokio::test]
    async fn plan_fills_added_column_with_null() {
        let dir = TempDir::new().unwrap();
        let path = write_file(&dir, true, vec![]);
        let schema = table_schema(PrimitiveType::Int, vec![NestedField::optional(
            3,
            "y",
            Type::Primitive(PrimitiveType::String),
        )]);

        let task = task(&path, schema, vec![1, 3], None, NO_LINEAGE);
        assert_plan(task.clone(), vec![
            ColumnSource::PassThrough { source_index: 0 },
            ColumnSource::Add {
                target_type: DataType::Utf8,
                value: None,
            },
        ])
        .await;
        assert_file_schema_plan(task, vec![
            ColumnSource::PassThrough { source_index: 0 },
            ColumnSource::Add {
                target_type: DataType::Utf8,
                value: None,
            },
        ])
        .await;
    }

    #[tokio::test]
    async fn plan_fills_added_column_with_initial_default() {
        let dir = TempDir::new().unwrap();
        let path = write_file(&dir, true, vec![]);
        let schema = table_schema(PrimitiveType::Int, vec![
            NestedField::optional(3, "z", Type::Primitive(PrimitiveType::Int))
                .with_initial_default(Literal::int(7)),
        ]);

        let task = task(&path, schema, vec![1, 3], None, NO_LINEAGE);
        assert_plan(task.clone(), vec![
            ColumnSource::PassThrough { source_index: 0 },
            ColumnSource::Add {
                target_type: DataType::Int32,
                value: Some(PrimitiveLiteral::Int(7)),
            },
        ])
        .await;
        assert_file_schema_plan(task, vec![
            ColumnSource::PassThrough { source_index: 0 },
            ColumnSource::Add {
                target_type: DataType::Int32,
                value: Some(PrimitiveLiteral::Int(7)),
            },
        ])
        .await;
    }

    #[tokio::test]
    async fn plan_promotes_int_to_long() {
        let dir = TempDir::new().unwrap();
        let path = write_file(&dir, true, vec![]);
        let schema = table_schema(PrimitiveType::Long, vec![]);

        let task = task(&path, schema, vec![2, 1], None, NO_LINEAGE);
        assert_plan(task.clone(), vec![
            ColumnSource::Promote {
                plan: PromotePlan(PromoteStep::Cast(DataType::Int64)),
                source_index: 1,
            },
            ColumnSource::PassThrough { source_index: 0 },
        ])
        .await;
        assert_file_schema_plan(task, vec![
            ColumnSource::Promote {
                plan: PromotePlan(PromoteStep::Cast(DataType::Int64)),
                source_index: 1,
            },
            ColumnSource::PassThrough { source_index: 0 },
        ])
        .await;
    }

    #[tokio::test]
    async fn plan_resolves_field_ids_by_name_mapping() {
        let dir = TempDir::new().unwrap();
        let path = write_file(&dir, false, vec![]);
        let name_mapping = NameMapping::new(vec![
            MappedField::new(Some(1), vec!["id".to_string()], vec![]),
            MappedField::new(Some(2), vec!["x".to_string()], vec![]),
        ]);
        let schema = table_schema(PrimitiveType::Int, vec![]);

        let task = task(&path, schema, vec![2, 1], Some(name_mapping), NO_LINEAGE);
        assert_plan(task.clone(), vec![
            ColumnSource::PassThrough { source_index: 1 },
            ColumnSource::PassThrough { source_index: 0 },
        ])
        .await;
        assert_file_schema_plan(task, vec![
            ColumnSource::PassThrough { source_index: 1 },
            ColumnSource::PassThrough { source_index: 0 },
        ])
        .await;
    }

    #[tokio::test]
    async fn plan_resolves_field_ids_by_position() {
        let dir = TempDir::new().unwrap();
        let path = write_file(&dir, false, vec![]);
        let schema = table_schema(PrimitiveType::Int, vec![]);

        let task = task(&path, schema, vec![2], None, NO_LINEAGE);
        assert_plan(task.clone(), vec![ColumnSource::PassThrough {
            source_index: 0,
        }])
        .await;
        assert_file_schema_plan(task, vec![ColumnSource::PassThrough { source_index: 1 }]).await;
    }

    #[tokio::test]
    async fn plan_reads_metadata_columns() {
        let dir = TempDir::new().unwrap();
        let path = write_file(&dir, true, vec![]);
        let schema = table_schema(PrimitiveType::Int, vec![]);
        let project = vec![
            1,
            RESERVED_FIELD_ID_FILE,
            RESERVED_FIELD_ID_SPEC_ID,
            RESERVED_FIELD_ID_PARTITION,
            RESERVED_FIELD_ID_POS,
            RESERVED_FIELD_ID_ROW_ID,
            RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
        ];
        let lineage = Lineage {
            first_row_id: Some(100),
            data_sequence_number: Some(5),
        };

        let task = task(&path, schema, project, None, lineage);
        assert_plan(task.clone(), vec![
            ColumnSource::PassThrough { source_index: 0 },
            ColumnSource::ConstantLookup {
                field_id: RESERVED_FIELD_ID_FILE,
                target_type: datum_to_arrow_type_with_ree(&Datum::string(&path)),
            },
            ColumnSource::ConstantLookup {
                field_id: RESERVED_FIELD_ID_SPEC_ID,
                target_type: datum_to_arrow_type_with_ree(&Datum::int(0)),
            },
            ColumnSource::ConstantLookup {
                field_id: RESERVED_FIELD_ID_PARTITION,
                target_type: DataType::Struct(Fields::empty()),
            },
            ColumnSource::PassThrough { source_index: 1 },
            ColumnSource::RowId {
                row_number_index: Some(1),
                stored_index: None,
                first_row_id: Some(100),
            },
            ColumnSource::ConstantLookup {
                field_id: RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
                target_type: datum_to_arrow_type_with_ree(&Datum::long(5)),
            },
        ])
        .await;
        assert_file_schema_plan(task, vec![
            ColumnSource::PassThrough { source_index: 0 },
            ColumnSource::ConstantLookup {
                field_id: RESERVED_FIELD_ID_FILE,
                target_type: datum_to_arrow_type_with_ree(&Datum::string(&path)),
            },
            ColumnSource::ConstantLookup {
                field_id: RESERVED_FIELD_ID_SPEC_ID,
                target_type: datum_to_arrow_type_with_ree(&Datum::int(0)),
            },
            ColumnSource::ConstantLookup {
                field_id: RESERVED_FIELD_ID_PARTITION,
                target_type: DataType::Struct(Fields::empty()),
            },
            ColumnSource::PassThrough { source_index: 2 },
            ColumnSource::RowId {
                row_number_index: Some(2),
                stored_index: None,
                first_row_id: Some(100),
            },
            ColumnSource::ConstantLookup {
                field_id: RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
                target_type: datum_to_arrow_type_with_ree(&Datum::long(5)),
            },
        ])
        .await;
    }

    #[tokio::test]
    async fn plan_coalesces_stored_row_lineage() {
        let dir = TempDir::new().unwrap();
        let stored = |name, id| {
            (
                file_field(name, DataType::Int64, true, Some(id)),
                Arc::new(Int64Array::from(vec![Some(7), None, Some(9)])) as ArrayRef,
            )
        };
        let path = write_file(&dir, true, vec![
            stored(RESERVED_COL_NAME_ROW_ID, RESERVED_FIELD_ID_ROW_ID),
            stored(
                RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER,
                RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
            ),
        ]);
        let schema = table_schema(PrimitiveType::Int, vec![]);
        let project = vec![
            1,
            RESERVED_FIELD_ID_ROW_ID,
            RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
        ];
        let lineage = Lineage {
            first_row_id: Some(100),
            data_sequence_number: Some(5),
        };

        let task = task(&path, schema, project, None, lineage);
        assert_plan(task.clone(), vec![
            ColumnSource::PassThrough { source_index: 0 },
            ColumnSource::RowId {
                row_number_index: Some(3),
                stored_index: Some(1),
                first_row_id: Some(100),
            },
            ColumnSource::Coalesce {
                field_id: RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
                source_index: 2,
                target_type: datum_to_arrow_type_with_ree(&Datum::long(5)),
            },
        ])
        .await;
        assert_file_schema_plan(task, vec![
            ColumnSource::PassThrough { source_index: 0 },
            ColumnSource::RowId {
                row_number_index: Some(4),
                stored_index: Some(2),
                first_row_id: Some(100),
            },
            ColumnSource::Coalesce {
                field_id: RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
                source_index: 3,
                target_type: datum_to_arrow_type_with_ree(&Datum::long(5)),
            },
        ])
        .await;
    }

    #[tokio::test]
    async fn plan_nulls_row_lineage_without_first_row_id() {
        let dir = TempDir::new().unwrap();
        let path = write_file(&dir, true, vec![]);
        let schema = table_schema(PrimitiveType::Int, vec![]);
        let project = vec![
            1,
            RESERVED_FIELD_ID_ROW_ID,
            RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
        ];

        let task = task(&path, schema, project, None, NO_LINEAGE);
        assert_plan(task.clone(), vec![
            ColumnSource::PassThrough { source_index: 0 },
            ColumnSource::RowId {
                row_number_index: None,
                stored_index: None,
                first_row_id: None,
            },
            ColumnSource::ConstantLookup {
                field_id: RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
                target_type: datum_to_arrow_type_with_ree(&Datum::long(0)),
            },
        ])
        .await;
        assert_file_schema_plan(task, vec![
            ColumnSource::PassThrough { source_index: 0 },
            ColumnSource::RowId {
                row_number_index: None,
                stored_index: None,
                first_row_id: None,
            },
            ColumnSource::ConstantLookup {
                field_id: RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
                target_type: datum_to_arrow_type_with_ree(&Datum::long(0)),
            },
        ])
        .await;
    }

    #[tokio::test]
    async fn plan_fills_added_column_when_no_projected_column_is_in_the_file() {
        let dir = TempDir::new().unwrap();
        let path = write_file(&dir, true, vec![]);
        let schema = table_schema(PrimitiveType::Int, vec![NestedField::optional(
            3,
            "y",
            Type::Primitive(PrimitiveType::String),
        )]);

        let task = task(&path, schema, vec![3], None, NO_LINEAGE);
        assert_plan(task, vec![ColumnSource::Add {
            target_type: DataType::Utf8,
            value: None,
        }])
        .await;
    }

    #[tokio::test]
    async fn plan_matches_read_of_nested_columns() {
        use arrow_array::builder::{Int32Builder, ListBuilder, MapBuilder, StringBuilder};
        use arrow_array::{Array, StructArray};

        use crate::spec::{ListType, MapType};

        let dir = TempDir::new().unwrap();
        let mut list = ListBuilder::new(Int32Builder::new()).with_field(Arc::new(file_field(
            "element",
            DataType::Int32,
            true,
            Some(5),
        )));
        for values in [vec![1], vec![2, 3], vec![]] {
            list.values().append_slice(&values);
            list.append(true);
        }
        let list = list.finish();
        let mut map = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new())
            .with_keys_field(Arc::new(file_field("key", DataType::Utf8, false, Some(7))))
            .with_values_field(Arc::new(file_field(
                "value",
                DataType::Int32,
                true,
                Some(8),
            )));
        for (key, value) in [("a", 1), ("b", 2), ("c", 3)] {
            map.keys().append_value(key);
            map.values().append_value(value);
            map.append(true).unwrap();
        }
        let map = map.finish();
        let nested = StructArray::from(vec![(
            Arc::new(file_field("a", DataType::Int32, true, Some(10))),
            Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
        )]);
        let path = write_file(&dir, true, vec![
            (
                file_field("l", list.data_type().clone(), true, Some(4)),
                Arc::new(list),
            ),
            (
                file_field("m", map.data_type().clone(), true, Some(6)),
                Arc::new(map),
            ),
            (
                file_field("s", nested.data_type().clone(), true, Some(9)),
                Arc::new(nested),
            ),
        ]);
        let int = || Type::Primitive(PrimitiveType::Int);
        let schema = table_schema(PrimitiveType::Int, vec![
            NestedField::optional(
                4,
                "l",
                Type::List(ListType::new(
                    NestedField::list_element(5, int(), false).into(),
                )),
            ),
            NestedField::optional(
                6,
                "m",
                Type::Map(MapType::new(
                    NestedField::map_key_element(7, Type::Primitive(PrimitiveType::String)).into(),
                    NestedField::map_value_element(8, int(), false).into(),
                )),
            ),
            NestedField::optional(
                9,
                "s",
                Type::Struct(StructType::new(vec![
                    NestedField::optional(10, "a", int()).into(),
                    NestedField::optional(11, "b", int()).into(),
                ])),
            ),
        ]);

        plan_checked_against_read(task(&path, schema, vec![1, 4, 6, 9], None, NO_LINEAGE)).await;
    }

    #[tokio::test]
    async fn plan_matches_read_of_int96_timestamps() {
        let dir = TempDir::new().unwrap();
        let (path, _) = super::super::pipeline::tests::write_int96_parquet_file(
            dir.path().to_str().unwrap(),
            "int96.parquet",
            true,
        );
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::optional(1, "ts", Type::Primitive(PrimitiveType::Timestamp)).into(),
                NestedField::required(2, "id", Type::Primitive(PrimitiveType::Int)).into(),
            ])
            .build()
            .unwrap();

        plan_checked_against_read(task(&path, schema, vec![1, 2], None, NO_LINEAGE)).await;
    }

    #[tokio::test]
    async fn file_schema_plan_reads_fixed_size_list() {
        use arrow_array::Array;
        use arrow_array::builder::{FixedSizeListBuilder, Int32Builder};

        use crate::spec::ListType;

        let dir = TempDir::new().unwrap();
        let mut list = FixedSizeListBuilder::new(Int32Builder::new(), 2).with_field(Arc::new(
            file_field("element", DataType::Int32, true, Some(4)),
        ));
        for values in [[1, 2], [3, 4], [5, 6]] {
            list.values().append_slice(&values);
            list.append(true);
        }
        let list = list.finish();
        let path = write_file(&dir, true, vec![(
            file_field("v", list.data_type().clone(), true, Some(3)),
            Arc::new(list),
        )]);
        let schema = table_schema(PrimitiveType::Int, vec![NestedField::optional(
            3,
            "v",
            Type::List(ListType::new(
                NestedField::list_element(4, Type::Primitive(PrimitiveType::Int), false).into(),
            )),
        )]);

        check_file_schema_plan(task(&path, schema, vec![1, 3], None, NO_LINEAGE), None).await;
    }

    #[tokio::test]
    async fn file_schema_plan_rejects_stored_row_id_without_field_id() {
        let dir = TempDir::new().unwrap();
        let path = write_file(&dir, true, vec![(
            file_field(RESERVED_COL_NAME_ROW_ID, DataType::Int64, true, None),
            Arc::new(Int64Array::from(vec![1, 2, 3])),
        )]);
        let task = task(
            &path,
            table_schema(PrimitiveType::Int, vec![]),
            vec![1, RESERVED_FIELD_ID_ROW_ID],
            None,
            Lineage {
                first_row_id: Some(0),
                data_sequence_number: Some(1),
            },
        );
        let file = File::open(&path).unwrap();
        let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default()).unwrap();

        let err = task.column_plan(metadata.schema()).unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::FeatureUnsupported);
    }
}
