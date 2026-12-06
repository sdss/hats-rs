/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-05-15
 *  @Filename: tools.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

use std::{path::Path, thread::available_parallelism};

use anyhow::Result;
use polars::prelude::*;

/// Creates a Rayon thread pool.
///
/// If `num_threads` is `None`, uses the available system parallelism.
pub fn create_pool(num_threads: Option<usize>) -> Result<rayon::ThreadPool> {
    let default_parallelism_approx = available_parallelism().unwrap().get();

    match rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads.unwrap_or(default_parallelism_approx))
        .build()
    {
        Err(e) => Err(e.into()),
        Ok(pool) => Ok(pool),
    }
}

pub fn to_pl_path<T: AsRef<Path>>(path: T) -> Result<PlRefPath> {
    Ok(PlRefPath::from(path.as_ref().to_str().unwrap()))
}

/// Returns the number of rows in a `LazyFrame`.
pub fn lf_row_count(lf: &LazyFrame) -> Result<u32> {
    let n_rows = lf
        .clone()
        .select([len().cast(DataType::UInt32).alias("n_rows")])
        .collect_with_engine(Engine::Streaming)?
        .unwrap_single()
        .column("n_rows")?
        .u32()?
        .get(0)
        .unwrap();

    Ok(n_rows as u32)
}
