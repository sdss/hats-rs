# Change Log

This document records the main changes to the `hats-rs` code.

## 0.2.1 - 2026-12-21

### ⚙️ Engineering

* The release wheels are now built for the stable ABI (`abi3`, Python 3.12 and later), so each platform needs a single build instead of one per Python version. This also adds wheels for Python 3.12 and 3.13.
* The macOS x86_64 wheel is now cross-compiled on the Apple Silicon runner.
* The `optimised` build profile now uses `opt-level = 3` instead of `"s"`, optimising for speed rather than binary size.

## 0.2.0 - 2026-12-21

### 🚀 New

* #4: Added `HATS.update()` and the `hats-rs update` command to add new rows from Parquet files to an existing collection. The new rows are assigned to the existing pixels of the object catalogue (rows in regions without data go to new pixels that do not overlap the existing ones), pixels that grow over the maximum size are split, and only the affected index entries and margin cache pixels are recreated. Rows with a primary key already in the collection raise an error unless `on_duplicate="skip"` is used. Interrupted updates can be resumed by running the update again with the same files.
* #4: The conversion now stores `max_rows_per_pixel`, `max_kilobytes_per_pixel`, and `max_order` in `_convert.yaml`, so that updates use the same limits.

### 🔧 Fixed

* #4: Converting a catalogue with `create_primary_key: true` in the schema and rechunking enabled (the default) failed because the rechunk phase, which sorts by the primary key, ran before the primary key was created. The primary key is now added before rechunking.

### ⚙️ Engineering

* #3: Removed the unused `chrono` and `numpy` Rust dependencies and the unused `row_hash`, `strings`, `trigonometry`, `semi_anti_join`, and `is_in` Polars features, left over from the cross-matching code that moved to `xmatch-rs`.
* Added a PostgreSQL service to the test workflow so that the database tests run in CI.
* Added `pyyaml` as a direct dependency. It is imported by `hats_rs` but was only installed as a dependency of another package.

## 0.1.0 - 2026-12-05

### 🚀 New

* Initial release. The HATS conversion and handling tools (`convert`, `create-index`, `create-margin`, and the catalogue schema tools) were split from `xmatch-rs` 0.1.0. The Python package is now `hats_rs` and the command line interface is `hats-rs`, with the HATS commands at the top level (e.g., `hats-rs convert` instead of `xmatch-rs hats convert`).
* Loading a HATS collection into the database moved here from `xmatch-rs database load-hats`: use `hats-rs load-hats` or `HATS.write_to_database()`, with the new `db` extra (`pip install hats-rs[db]`). The table is created from the columns of the Parquet files in the collection, renamed to the `database_name` of the schema columns, so that it includes the `healpix_29` and `hats_*` columns (use `--no-hats-columns` to skip them).
* Added the `hats-rs download-table` and `hats-rs copy-table` commands (and `hats_rs.database.tools`), restored from the Python database tools of `xmatch-rs` 0.1.0. They also require the `db` extra. With `--use-copy`, the COPY output is now split into chunks in Python, keeping quoted fields with line breaks in a single chunk, so the GNU `split` (`gsplit`) command is no longer needed.
