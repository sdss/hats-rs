# hats-rs

Tools to convert astronomical catalogues (Parquet, FITS, CSV, and other formats supported by `astropy`) to [HATS](https://www.ivoa.net/documents/Notes/HATS/20250822/NOTE-hats-ivoa-1.0-20250822.html) collections and to handle them. Performance-critical routines (repartitioning, rechunking, index and margin creation, HEALPix utilities) are implemented in Rust and exposed to Python using [PyO3](https://pyo3.rs).

`hats-rs` was split from [xmatch-rs](https://github.com/sdss/xmatch-rs), which now contains only the cross-matching engine and the tools to load cross-match products into the database. The HATS collections created with `hats-rs` are the input for `xmatch-rs`.

## Installation

```console
pip install hats-rs
```

Wheels are only provided for Python 3.14 and 3.15. Building from source with `pip` for other versions will fail without a Rust toolchain in the path.

To build from source you need a Rust toolchain and [uv](https://docs.astral.sh/uv/):

```console
uv sync
uv run maturin develop --uv --release
```

## Usage

```console
hats-rs convert DATA_PATH COLLECTION_PATH --schema schema.yaml
hats-rs update COLLECTION_PATH NEW_DATA_PATH --on-duplicate error
hats-rs create-index COLLECTION_PATH INDEX_COLUMN
hats-rs create-margin COLLECTION_PATH BUFFER_ARCSEC
hats-rs schema generate DATA_PATH -o schema.yaml
hats-rs schema validate schema.yaml

# Load the object catalogue into PostgreSQL (requires pip install hats-rs[db]).
hats-rs load-hats postgresql://user@host/dbname COLLECTION_PATH -w 8

# Download a table to Parquet files, and copy a table between databases.
hats-rs download-table postgresql://user@host/dbname TABLE_NAME OUTPUT_PATH --schema catalogdb
hats-rs copy-table postgresql://user@host1/dbname postgresql://user@host2/dbname TABLE_NAME
```

From Python:

```python
from hats_rs import HATS

hats = HATS.convert_to_hats("data.parquet", "my_collection", schema="schema.yaml")
lf = hats.get_as_lazyframe()

# Add new rows from Parquet files to the collection.
hats.update("new_data/*.parquet")
```
