# Change Log

This document records the main changes to the `hats-rs` code.

## Next version

### 🚀 New

* Initial release. The HATS conversion and handling tools (`convert`, `create-index`, `create-margin`, and the catalogue schema tools) were split from `xmatch-rs` 0.1.0. The Python package is now `hats_rs` and the command line interface is `hats-rs`, with the HATS commands at the top level (e.g., `hats-rs convert` instead of `xmatch-rs hats convert`).
* `HATS.write_to_database()` was removed. Use `xmatch-rs database load-hats` to load a HATS collection into the database.
