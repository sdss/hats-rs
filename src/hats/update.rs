/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-06
 *  @Filename: update.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Routines to add new rows to an existing HATS object catalogue.

use std::{collections::HashSet, path::PathBuf};

use anyhow::{Result, bail};
use polars::prelude::*;

use crate::hats::dataset::PartitionInfo;
use crate::hats::path_providers::{file_path_provider_fn, path_provider_uuid_norder_pixel};

/// Assigns positions on the sky to the pixels of an existing HATS partition.
///
/// The pixels of a HATS partition (the leaves) do not overlap but they do not need to
/// cover the whole sky: regions without data have no pixel. A position is assigned to the
/// leaf that contains it or, if no leaf contains it, to the lowest order pixel (not lower
/// than `min_order`) that does not overlap any leaf. Positions in the same gap are assigned
/// to the same pixel, and the new pixels never overlap each other.
pub struct PixelAssigner {
    /// The set of leaf pixels in the partition.
    leaves: HashSet<(u8, u64)>,
    /// The set of pixels that are a strict ancestor of at least one leaf.
    ancestors: HashSet<(u8, u64)>,
    /// The orders present in the partition, in ascending order.
    orders: Vec<u8>,
    /// The minimum order for new pixels.
    min_order: u8,
    /// The reference order of the input pixel indices.
    ref_order: u8,
}

impl PixelAssigner {
    /// Creates a new assigner from a list of `(Norder, Npix)` leaf pixels.
    ///
    /// Fails if the leaves overlap, if any of them is deeper than `ref_order`, or if
    /// `min_order` is larger than `ref_order`.
    pub fn new(
        leaves: impl IntoIterator<Item = (u8, u64)>,
        min_order: u8,
        ref_order: u8,
    ) -> Result<Self> {
        if min_order > ref_order {
            bail!("min_order ({min_order}) cannot be larger than ref_order ({ref_order}).");
        }

        let leaves: HashSet<(u8, u64)> = leaves.into_iter().collect();

        let mut orders: Vec<u8> = leaves.iter().map(|(order, _)| *order).collect();
        orders.sort();
        orders.dedup();

        if let Some(max_order) = orders.last() {
            if *max_order > ref_order {
                bail!("The partition has pixels at order {max_order} > ref_order {ref_order}.");
            }
        }

        // New pixels are never created at an order lower than any existing leaf,
        // so the minimum order is at most the minimum order of the partition.
        let min_order = orders
            .first()
            .map_or(min_order, |first| min_order.min(*first));

        let mut ancestors: HashSet<(u8, u64)> = HashSet::new();
        for (order, npix) in leaves.iter() {
            for parent_order in (0..*order).rev() {
                let parent = npix >> (2 * (order - parent_order));
                if !ancestors.insert((parent_order, parent)) {
                    // This ancestor (and all of its own ancestors) is already in the set.
                    break;
                }
            }
        }

        if let Some((order, npix)) = ancestors.iter().find(|pixel| leaves.contains(pixel)) {
            bail!("Invalid partition: pixel ({order}, {npix}) overlaps other pixels.");
        }

        Ok(Self {
            leaves,
            ancestors,
            orders,
            min_order,
            ref_order,
        })
    }

    /// Returns the `(Norder, Npix)` pixel for a pixel index at the reference order.
    pub fn assign(&self, ref_pixel: u64) -> (u8, u64) {
        // Check if the position is inside an existing leaf.
        for order in self.orders.iter() {
            let npix = ref_pixel >> (2 * (self.ref_order - order));
            if self.leaves.contains(&(*order, npix)) {
                return (*order, npix);
            }
        }

        // The position is in a gap. Find the lowest order pixel that is not an ancestor of
        // any leaf. Since no leaf contains the position, that pixel does not overlap any leaf.
        for order in self.min_order..=self.ref_order {
            let npix = ref_pixel >> (2 * (self.ref_order - order));
            if !self.ancestors.contains(&(order, npix)) {
                return (order, npix);
            }
        }

        // At ref_order the pixel cannot be an ancestor of any leaf, so this is unreachable.
        unreachable!("Failed to assign pixel {ref_pixel}.");
    }
}

/// Assigns the rows in a staging directory to the pixels of a HATS dataset.
///
/// The parquet files in `staging_path` must include the `_healpix_<ref_order>` column. Each
/// row is assigned to a pixel of the partition of `dataset_path` (see [`PixelAssigner`]) and
/// written to `output_path` following the HATS directory structure, with file names
/// `<uuid>-upd-<nn>.parquet`. The `Norder` and `Npix` columns are not written.
///
/// # Arguments
/// * `staging_path` - Path to the directory (or file) with the new rows.
/// * `dataset_path` - Path to the HATS object dataset (or the object catalogue directory).
/// * `output_path` - Path where the partitioned rows will be written.
/// * `ref_order` - The reference order of the `_healpix_<ref_order>` column.
/// * `min_order` - The minimum order for new pixels.
/// * `columns` - If provided, the columns to write, in that order.
///
pub fn assign_pixels(
    staging_path: PathBuf,
    dataset_path: PathBuf,
    output_path: PathBuf,
    ref_order: u8,
    min_order: u8,
    columns: Option<Vec<String>>,
) -> Result<()> {
    if !staging_path.exists() {
        bail!("Staging path does not exist: {:?}", staging_path);
    }

    let partition_info = PartitionInfo::from_dataset(&dataset_path, false)?;
    let assigner = Arc::new(PixelAssigner::new(
        partition_info.into_iter(),
        min_order,
        ref_order,
    )?);

    let ref_order_col = format!("_healpix_{}", ref_order);

    let lf = LazyFrame::scan_parquet(
        PlRefPath::new(staging_path.to_string_lossy().as_ref()),
        ScanArgsParquet::default(),
    )?;

    let lf = if let Some(columns) = columns {
        lf.select(columns.iter().map(|name| col(name)).collect::<Vec<_>>())
    } else {
        lf
    };

    // Adds the Norder and Npix columns using the assigner.
    let assigner_order = assigner.clone();
    let assigner_npix = assigner.clone();

    let lf = lf.with_columns([
        col(&ref_order_col)
            .cast(DataType::UInt64)
            .map(
                move |column| {
                    let values: Vec<Option<u8>> = column
                        .u64()?
                        .iter()
                        .map(|pixel| pixel.map(|pixel| assigner_order.assign(pixel).0))
                        .collect();
                    Ok(Series::new("Norder".into(), values).into_column())
                },
                |_, field| Ok(Field::new(field.name().clone(), DataType::UInt8)),
            )
            .alias("Norder"),
        col(&ref_order_col)
            .cast(DataType::UInt64)
            .map(
                move |column| {
                    let values: Vec<Option<u64>> = column
                        .u64()?
                        .iter()
                        .map(|pixel| pixel.map(|pixel| assigner_npix.assign(pixel).1))
                        .collect();
                    Ok(Series::new("Npix".into(), values).into_column())
                },
                |_, field| Ok(Field::new(field.name().clone(), DataType::UInt64)),
            )
            .alias("Npix"),
    ]);

    std::fs::create_dir_all(&output_path)?;

    lf.sink(
        SinkDestination::Partitioned {
            base_path: PlRefPath::new(output_path.to_string_lossy().as_ref()),
            file_path_provider: file_path_provider_fn!(path_provider_uuid_norder_pixel),
            partition_strategy: PartitionStrategy::Keyed {
                keys: vec![col("Norder"), col("Npix")],
                include_keys: false,
                keys_pre_grouped: false,
            },
            max_rows_per_file: 1_000_000,
            approximate_bytes_per_file: u64::MAX,
        },
        FileWriteFormat::Parquet(Arc::new(ParquetWriteOptions {
            compression: ParquetCompression::default(),
            statistics: StatisticsOptions::default(),
            row_group_size: None,
            data_page_size: None,
            key_value_metadata: None,
            arrow_schema: None,
            compat_level: None,
        })),
        UnifiedSinkArgs::default(),
    )?
    .collect_with_engine(Engine::Streaming)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_assign_to_existing_leaf() {
        // Pixel 5 at order 2 and its child 24 (pixel 6 split) at order 3.
        let assigner = PixelAssigner::new(vec![(2, 5), (3, 24), (3, 25)], 2, 29).unwrap();

        let in_5 = 5u64 << (2 * 27);
        assert_eq!(assigner.assign(in_5), (2, 5));

        let in_25 = (25u64 << (2 * 26)) + 7;
        assert_eq!(assigner.assign(in_25), (3, 25));
    }

    #[test]
    fn test_assign_to_gap() {
        let assigner = PixelAssigner::new(vec![(2, 5), (3, 24), (3, 25)], 2, 29).unwrap();

        // Pixel 26 at order 3 is a child of 6, which was split, so it is a gap at order 3.
        let in_26 = 26u64 << (2 * 26);
        assert_eq!(assigner.assign(in_26), (3, 26));

        // Pixel 7 at order 2 has no data and none of its descendants are leaves.
        let in_7 = (7u64 << (2 * 27)) + 12345;
        assert_eq!(assigner.assign(in_7), (2, 7));
    }

    #[test]
    fn test_assign_respects_min_order() {
        let assigner = PixelAssigner::new(vec![(4, 0)], 4, 29).unwrap();

        // Far from the existing pixel, new pixels are created at min_order.
        let far = 100u64 << (2 * 25);
        assert_eq!(assigner.assign(far), (4, 100));
    }

    #[test]
    fn test_overlapping_partition_fails() {
        assert!(PixelAssigner::new(vec![(2, 6), (3, 24)], 2, 29).is_err());
    }

    #[test]
    fn test_empty_partition() {
        let assigner = PixelAssigner::new(Vec::<(u8, u64)>::new(), 3, 29).unwrap();
        let pixel = 9u64 << (2 * 26);
        assert_eq!(assigner.assign(pixel), (3, 9));
    }
}
