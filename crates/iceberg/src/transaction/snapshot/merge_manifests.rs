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

//! Merging the small data manifests an append carries forward.

use std::collections::HashMap;

use super::{AttemptContext, new_manifest_writer};
use crate::error::{Result, invalid_data};
use crate::spec::{ManifestContentType, ManifestFile, ManifestStatus};

/// The size a merged manifest may reach, and the one a manifest must be under half of to be merged
/// (Java's `commit.manifest.target-size-bytes`, 8 MiB).
pub(crate) const MANIFEST_MERGE_TARGET_SIZE_BYTES: u64 = 8 * 1024 * 1024;

/// Merges the small data manifests a snapshot carries forward, so a table committed to many times by
/// fast appends (one manifest per commit) does not grow a manifest list that every reader must open.
///
/// Only manifests that belong to the default partition spec, are not encrypted, and are under half of
/// `target_size_bytes` are candidates, ones with deleted entries included (S3 Tables' compaction writes a
/// one-entry manifest for each file it removes, and they are most of a compacted table's manifests); a
/// manifest this snapshot adds is never one, as its entries take their sequence number when the commit is
/// made. Once `min_count` candidates have built up they are packed, oldest first, into manifests of at most
/// the target size, and each pack of two or more is rewritten as one manifest whose entries are `Existing`,
/// with the snapshot id, sequence numbers and first row id they had. As Java's `ManifestMergeManager` does,
/// entries deleted by an earlier snapshot are left out (they only matter to a reader of that snapshot, and
/// the files they name are in no live entry), so a pack of manifests that only record deletions leaves no
/// manifest at all. A pack's manifest takes the place of its first member in the list.
///
/// Runs on every attempt, against that attempt's table: a retry merges the manifests of the refreshed
/// table, under new paths.
pub(crate) async fn merge_small_manifests(
    ctx: &mut AttemptContext<'_>,
    manifests: Vec<ManifestFile>,
    min_count: usize,
    target_size_bytes: u64,
) -> Result<Vec<ManifestFile>> {
    let metadata = ctx.table.metadata();
    let spec_id = metadata.default_partition_spec_id();
    let snapshot_id = ctx.snapshot_id;
    let candidate = |m: &ManifestFile| {
        m.content == ManifestContentType::Data
            && m.partition_spec_id == spec_id
            && m.added_snapshot_id != snapshot_id
            && m.key_metadata.is_none()
            && m.manifest_length >= 0
            && (m.manifest_length as u64) < target_size_bytes / 2
    };
    let candidates = manifests.iter().filter(|m| candidate(m)).count();
    if candidates < min_count.max(2) {
        tracing::info!(
            "manifest merge: {candidates} of {} manifests could be merged, fewer than {}",
            manifests.len(),
            min_count.max(2)
        );
        return Ok(manifests);
    }

    // Pack the candidates, oldest first, into bins of at most the target size.
    let mut bins: Vec<Vec<usize>> = Vec::new();
    let mut bin_bytes = 0u64;
    for (i, m) in manifests.iter().enumerate() {
        if !candidate(m) {
            continue;
        }
        let len = m.manifest_length as u64;
        match bins.last_mut() {
            Some(bin) if bin_bytes + len <= target_size_bytes => {
                bin.push(i);
                bin_bytes += len;
            }
            _ => {
                bins.push(vec![i]);
                bin_bytes = len;
            }
        }
    }

    let schema = metadata.current_schema().clone();
    let partition_spec = metadata
        .partition_spec_by_id(spec_id)
        .ok_or_else(|| invalid_data!("Unknown partition spec id {spec_id}"))?
        .clone();
    let reader = ctx.table.manifest_reader();
    // For each manifest that is merged away, its index; for the first of a pack, the merged manifest.
    let mut merged_into: HashMap<usize, Option<ManifestFile>> = HashMap::new();
    for bin in bins.into_iter().filter(|bin| bin.len() > 1) {
        let path = ctx.next_manifest_path()?;
        let mut writer = new_manifest_writer(
            ctx.table,
            path,
            snapshot_id,
            ManifestContentType::Data,
            schema.clone(),
            partition_spec.clone(),
        )?;
        let mut mergeable = true;
        let mut kept = 0usize;
        for &i in &bin {
            let manifest = reader.read(&manifests[i]).await?;
            for entry in manifest.entries() {
                let entry = entry.as_ref().clone();
                match entry.status {
                    // Deleted before this snapshot: only a reader of that snapshot has a use for it.
                    ManifestStatus::Deleted if entry.snapshot_id != Some(snapshot_id) => {
                        continue;
                    }
                    ManifestStatus::Deleted => {
                        writer.add_delete_entry(entry)?;
                    }
                    _ => {
                        // An entry without its sequence numbers can't be written as an existing one.
                        if entry.sequence_number().is_none() || entry.file_sequence_number.is_none()
                        {
                            mergeable = false;
                            break;
                        }
                        writer.add_existing_entry(entry)?;
                    }
                }
                kept += 1;
            }
            if !mergeable {
                break;
            }
        }
        if !mergeable {
            tracing::warn!(
                "manifest merge: left {} manifests alone, an entry has no sequence number",
                bin.len()
            );
            continue;
        }
        // Nothing left but deletions of earlier snapshots: the pack goes without a manifest to take its place.
        let merged = if kept == 0 {
            None
        } else {
            Some(writer.write_manifest_file().await?)
        };
        for (n, &i) in bin.iter().enumerate() {
            merged_into.insert(i, if n == 0 { merged.clone() } else { None });
        }
    }

    let before = manifests.len();
    let manifests: Vec<ManifestFile> = manifests
        .into_iter()
        .enumerate()
        .filter_map(|(i, m)| match merged_into.remove(&i) {
            None => Some(m),
            Some(replacement) => replacement,
        })
        .collect();
    tracing::info!(
        "manifest merge: {candidates} candidates, {before} manifests became {}",
        manifests.len()
    );
    Ok(manifests)
}
