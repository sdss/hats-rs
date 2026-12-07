#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-06
# @Filename: update.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tools to add new rows to an existing HATS object catalogue."""

from __future__ import annotations

import glob
import os
import pathlib
import re
import shutil

from typing import TYPE_CHECKING, Literal, Mapping, Sequence

import polars
from filelock import FileLock, Timeout

from sdsstools import Timer

import hats_rs._hats_rs_lib.hats as _rs_hats
from hats_rs.convert import convert_to_parquet
from hats_rs.hats.margin import create_margin_cache
from hats_rs.hats.metadata import create_partition_info
from hats_rs.hats.models import (
    ConvertToHATSModel,
    HATSPropertiesModel,
    UpdateHATSModel,
    UpdateRecordModel,
)
from hats_rs.hats.object import add_sequential_primary_key
from hats_rs.hats.tools import (
    get_dataset_df,
    get_dataset_nrows,
    get_directory_size,
    get_pixel_path,
)
from hats_rs.tools import get_current_time, get_hats_rs_logger, lazy_frame_row_count


if TYPE_CHECKING:
    from sdsstools.logger import SDSSLogger

    from hats_rs.hats.hats import HATS
    from hats_rs.schema import Schema
    from hats_rs.types import APPLY_CALLBACK_T


__all__ = ["update_hats_collection"]


PIXEL_T = tuple[int, int]


def update_hats_collection(
    hats: HATS,
    data_path: str | pathlib.Path | Sequence[str | pathlib.Path],
    on_duplicate: Literal["error", "skip"] = "error",
    max_rows_per_pixel: int | None = None,
    max_kilobytes_per_pixel: int | None = None,
    max_order: int | None = None,
    rechunk: bool = True,
    update_indices: bool = True,
    update_margins: bool = True,
    update_density_map: bool = True,
    n_workers: int | None = None,
    apply_callback: APPLY_CALLBACK_T | list[APPLY_CALLBACK_T] | None = None,
    show_progress: bool = True,
    log: SDSSLogger | None = None,
    quiet: bool = False,
) -> UpdateRecordModel:
    """Adds new rows from Parquet files to an existing HATS collection.

    The update runs in phases that are recorded in ``object/_update.yaml``. If an
    update is interrupted, calling this function again with the same input files
    resumes it from the first phase that was not completed. The new rows are staged
    in ``object/_update/`` and only moved into the object catalogue once they have
    been validated. Only one update can run at a time on a collection.

    See :obj:`.HATS.update` for a description of the parameters.

    Returns
    -------
    UpdateRecordModel
        A record of the update, also appended to the ``updates`` list in
        ``object/_convert.yaml``.

    """

    log = log or get_hats_rs_logger(log_level=40 if quiet else 20)

    if on_duplicate not in ["error", "skip"]:
        raise ValueError("on_duplicate must be one of 'error' or 'skip'.")

    hats.validate()

    object_path = hats.path / "object"
    dataset_path = object_path / "dataset"
    schema = hats.schema

    convert_model: ConvertToHATSModel | None = None
    if (object_path / "_convert.yaml").exists():
        convert_model = ConvertToHATSModel.read(object_path)
        convert_model.object_path = object_path
        if not convert_model.complete:
            raise RuntimeError(
                "The conversion of the object catalogue is not complete. "
                "Complete the conversion before updating the collection."
            )

    data_files = _list_parquet_files(data_path)

    ref_order = _get_reference_order(dataset_path, convert_model)
    min_order = _get_min_order(dataset_path, convert_model)

    max_rows_per_pixel, max_kilobytes_per_pixel, max_order = _get_partition_limits(
        convert_model,
        max_rows_per_pixel=max_rows_per_pixel,
        max_kilobytes_per_pixel=max_kilobytes_per_pixel,
        max_order=max_order,
    )

    if max_rows_per_pixel is None and max_kilobytes_per_pixel is None:
        log.warning(
            "No maximum number of rows or kilobytes per pixel defined for the "
            "collection. Pixels will not be split."
        )

    lock = FileLock(object_path / "_update.lock", timeout=0)
    try:
        lock.acquire()
    except Timeout:
        raise RuntimeError(
            f"Another update is running on {hats.path!s}. If that is not the case, "
            f"delete the lock file {object_path / '_update.lock'!s}."
        )

    try:
        model = UpdateHATSModel.read(object_path)

        if model is not None:
            if model.data_files != [str(ff) for ff in data_files]:
                raise RuntimeError(
                    "An incomplete update with different input files exists. Run the "
                    "update with the same input files to resume it. If its 'merge' "
                    "phase has not been completed, you can also cancel it by deleting "
                    f"{model.model_path!s} and {object_path / '_update'!s}."
                )
            if model.on_duplicate != on_duplicate:
                raise RuntimeError(
                    "An incomplete update with a different on_duplicate value exists. "
                    f"Use on_duplicate={model.on_duplicate!r} to resume it."
                )

            log.info(
                "Resuming incomplete update. Completed phases: "
                f"{', '.join(model.completed_phases) or 'none'}."
            )
        else:
            model = UpdateHATSModel(
                object_path=object_path,
                data_files=[str(ff) for ff in data_files],
                on_duplicate=on_duplicate,
                n_rows_before=get_dataset_nrows(dataset_path),
            )
            model.write()

        with Timer() as timer:
            record = _run_update(
                hats,
                model,
                schema=schema,
                convert_model=convert_model,
                ref_order=ref_order,
                min_order=min_order,
                max_rows_per_pixel=max_rows_per_pixel,
                max_kilobytes_per_pixel=max_kilobytes_per_pixel,
                max_order=max_order,
                rechunk=rechunk,
                update_indices=update_indices,
                update_margins=update_margins,
                update_density_map=update_density_map,
                n_workers=n_workers,
                apply_callback=apply_callback,
                show_progress=show_progress,
                log=log,
            )

        log.info(
            f"Update completed in {timer.elapsed:,.1f} seconds. "
            f"Added {record.n_rows_added:,} rows."
        )

    finally:
        lock.release()
        (object_path / "_update.lock").unlink(missing_ok=True)

    return record


def _run_update(
    hats: HATS,
    model: UpdateHATSModel,
    schema: Schema,
    convert_model: ConvertToHATSModel | None,
    ref_order: int,
    min_order: int,
    max_rows_per_pixel: int | None,
    max_kilobytes_per_pixel: int | None,
    max_order: int | None,
    rechunk: bool,
    update_indices: bool,
    update_margins: bool,
    update_density_map: bool,
    n_workers: int | None,
    apply_callback: APPLY_CALLBACK_T | list[APPLY_CALLBACK_T] | None,
    show_progress: bool,
    log: SDSSLogger,
) -> UpdateRecordModel:
    """Runs the phases of the update."""

    object_path = model.object_path
    dataset_path = object_path / "dataset"

    update_path = object_path / "_update"
    staging_path = update_path / "staging"
    assigned_path = update_path / "dataset"

    primary_key = schema.get_primary_key()
    source_columns = schema.get_columns(only_source_columns=True)
    create_primary_key = (
        primary_key is not None
        and primary_key not in source_columns
        and bool(schema.model.create_primary_key)
    )

    try:
        _stage_and_validate(
            hats,
            model,
            schema=schema,
            ref_order=ref_order,
            primary_key=primary_key,
            create_primary_key=create_primary_key,
            apply_callback=apply_callback,
            show_progress=show_progress,
            log=log,
        )
    except Exception:
        # Nothing has been added to the collection yet, so the update can be
        # cancelled. Remove its state so that it can be started again.
        log.error("Update failed before modifying the collection. Cancelling it.")
        _cancel_update(model)
        raise

    if model.n_rows_added == 0:
        log.warning("No rows to add.")
        return _finish_update(model, convert_model)

    existing_schema = _get_dataset_schema(dataset_path)

    # Assign the new rows to the pixels of the object catalogue.
    if not model.is_complete("assign"):
        log.info("Assigning new rows to HATS pixels.")

        if assigned_path.exists():
            shutil.rmtree(assigned_path)

        _rs_hats.assign_pixels(
            staging_path=staging_path,
            dataset_path=dataset_path,
            output_path=assigned_path,
            ref_order=ref_order,
            min_order=min_order,
            columns=list(existing_schema),
        )

        assigned = get_dataset_df(assigned_path, include_size=False)
        n_assigned = int(assigned["n_rows"].sum())
        if n_assigned != model.n_rows_added:
            raise RuntimeError(
                f"Expected {model.n_rows_added:,} rows to be assigned to pixels "
                f"but found {n_assigned:,}."
            )

        model.assigned_pixels = _to_pixels(assigned)

        existing = set(_to_pixels(get_dataset_df(dataset_path, include_size=False)))
        n_new = len(set(model.assigned_pixels) - existing)
        log.info(
            f"Assigned {n_assigned:,} rows to {len(model.assigned_pixels):,} pixels "
            f"({n_new:,} new pixels)."
        )

        model.complete_phase("assign")

    # Move the new files into the object catalogue.
    if not model.is_complete("merge"):
        log.info("Merging new rows into the object catalogue.")

        for src in sorted(assigned_path.glob("Norder=*/Dir=*/Npix=*/*.parquet")):
            dest = dataset_path / src.relative_to(assigned_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dest)

        n_rows_after = get_dataset_nrows(dataset_path)
        n_rows_expected = model.n_rows_before + model.n_rows_added
        if n_rows_after != n_rows_expected:
            raise RuntimeError(
                f"Expected {n_rows_expected:,} rows in the object catalogue after "
                f"merging but found {n_rows_after:,}."
            )

        model.complete_phase("merge")

    # Split the pixels that are now too large.
    if not model.is_complete("repartition"):
        _split_oversized_pixels(
            dataset_path,
            model,
            ref_order=ref_order,
            max_rows_per_pixel=max_rows_per_pixel,
            max_kilobytes_per_pixel=max_kilobytes_per_pixel,
            max_order=max_order,
            n_workers=n_workers,
            log=log,
        )

        model.complete_phase("repartition")

    # The pixels whose data changed and the pixels that no longer exist.
    leaves = set(_to_pixels(get_dataset_df(dataset_path, include_size=False)))
    touched = sorted(
        (set(model.assigned_pixels) | set(model.created_pixels)) & leaves,
    )
    removed = sorted(set(model.split_pixels))

    # Rechunk the pixels that changed.
    if not model.is_complete("rechunk"):
        if rechunk:
            _rechunk_pixels(
                dataset_path,
                touched,
                convert_model=convert_model,
                primary_key=primary_key,
                log=log,
            )

        model.complete_phase("rechunk")

    # Update the partition info and properties.
    if not model.is_complete("metadata"):
        log.info("Updating object catalogue metadata.")

        create_partition_info(object_path, overwrite=True, write_csv=True)
        _update_properties(object_path / "properties", dataset_path)

        collection_properties = hats.properties
        collection_properties.hats_release_date = get_current_time()
        collection_properties.write(hats.path / "collection.properties")

        model.complete_phase("metadata")

    # Patch the index entries for the affected pixels.
    if not model.is_complete("indices"):
        if update_indices:
            _patch_indices(hats, touched=touched, removed=removed, log=log)

        model.complete_phase("indices")

    # Recreate the margin caches for the affected pixels.
    if not model.is_complete("margins"):
        if update_margins:
            _update_margins(
                hats,
                touched=touched,
                removed=removed,
                n_workers=n_workers,
                show_progress=show_progress,
                log=log,
            )

        model.complete_phase("margins")

    # Recreate the density maps.
    if not model.is_complete("density_map"):
        if update_density_map:
            for map_file in sorted(object_path.glob("density_map_order_*.pdf")):
                if match := re.match(r"density_map_order_(\d+)\.pdf", map_file.name):
                    map_order = int(match.group(1))
                    log.info(f"Updating density map for order {map_order}.")
                    hats.create_density_map(map_order, coord="galactic", norm="symlog")

        model.complete_phase("density_map")

    return _finish_update(model, convert_model)


def _stage_and_validate(
    hats: HATS,
    model: UpdateHATSModel,
    schema: Schema,
    ref_order: int,
    primary_key: str | None,
    create_primary_key: bool,
    apply_callback: APPLY_CALLBACK_T | list[APPLY_CALLBACK_T] | None,
    show_progress: bool,
    log: SDSSLogger,
) -> None:
    """Stages the new rows and validates them. Does not modify the collection."""

    object_path = model.object_path
    dataset_path = object_path / "dataset"
    staging_path = object_path / "_update" / "staging"

    # Stage the new rows: apply the schema and add the _healpix_<ref_order> column,
    # and the primary key if the collection creates it.
    if not model.is_complete("stage"):
        log.info(f"Staging {len(model.data_files)} input files.")
        _stage_files(
            [pathlib.Path(ff) for ff in model.data_files],
            staging_path,
            schema=schema,
            ref_order=ref_order,
            apply_callback=apply_callback,
            show_progress=show_progress,
            log=log,
        )

        if create_primary_key:
            assert primary_key is not None
            max_pk = (
                polars.scan_parquet(dataset_path)
                .select(polars.col(primary_key).max())
                .collect()
                .item()
            )
            start = int(max_pk) + 1 if max_pk is not None else 1
            log.info(f"Adding primary key {primary_key!r} starting at {start:,}.")
            add_sequential_primary_key(staging_path, primary_key, start=start)

        model.n_rows_input = lazy_frame_row_count(polars.scan_parquet(staging_path))
        model.n_rows_added = model.n_rows_input
        log.info(f"Staged {model.n_rows_input:,} rows.")

        model.complete_phase("stage")

    # Validate the schema and check for duplicate primary keys.
    if not model.is_complete("validate"):
        _restore_staging(staging_path)

        log.info("Validating staged rows.")
        _check_schema(
            _get_dataset_schema(staging_path),
            _get_dataset_schema(dataset_path),
        )

        if primary_key is not None and not create_primary_key:
            model.n_rows_added = _check_duplicates(
                hats,
                staging_path,
                primary_key,
                on_duplicate=model.on_duplicate,
                log=log,
            )

        model.complete_phase("validate")


def _cancel_update(model: UpdateHATSModel) -> None:
    """Removes the staging files and model of an update that has not been merged."""

    if model.is_complete("merge"):
        raise RuntimeError("Cannot cancel an update after the merge phase.")

    update_path = model.object_path / "_update"
    if update_path.exists():
        shutil.rmtree(update_path)

    model.model_path.unlink(missing_ok=True)


def _finish_update(
    model: UpdateHATSModel,
    convert_model: ConvertToHATSModel | None,
) -> UpdateRecordModel:
    """Records the update and removes the staging files and update model."""

    object_path = model.object_path

    record = UpdateRecordModel(
        date=get_current_time(format="isot", timezone="UTC"),
        data_files=model.data_files,
        n_rows_input=model.n_rows_input,
        n_rows_added=model.n_rows_added,
    )

    if convert_model is not None:
        convert_model.updates.append(record)
        convert_model.write()
        (object_path / "_convert.yaml.lock").unlink(missing_ok=True)

    update_path = object_path / "_update"
    if update_path.exists():
        shutil.rmtree(update_path)

    model.model_path.unlink(missing_ok=True)

    return record


def _list_parquet_files(
    data_path: str | pathlib.Path | Sequence[str | pathlib.Path],
) -> list[pathlib.Path]:
    """Expands the input paths into a sorted list of Parquet files.

    Paths can be files, directories (searched recursively for ``*.parquet`` files)
    or glob patterns.

    """

    if isinstance(data_path, (str, pathlib.Path)):
        data_path = [data_path]

    files: list[pathlib.Path] = []
    for path in data_path:
        path = pathlib.Path(path)
        if path.is_dir():
            files.extend(path.glob("**/*.parquet"))
        elif path.exists():
            files.append(path)
        else:
            files.extend(
                pathlib.Path(pp) for pp in glob.glob(str(path), recursive=True)
            )

    if len(files) == 0:
        raise FileNotFoundError(f"No input files found in {data_path!s}.")

    files = sorted(set(ff.absolute() for ff in files))

    not_parquet = [ff for ff in files if ff.suffix.lower() != ".parquet"]
    if len(not_parquet) > 0:
        raise ValueError(
            "Only Parquet files can be used to update a collection. "
            f"Found {not_parquet[0]!s}."
        )

    return files


def _get_reference_order(
    dataset_path: pathlib.Path,
    convert_model: ConvertToHATSModel | None,
) -> int:
    """Returns the reference order of the object catalogue."""

    if convert_model is not None:
        return convert_model.reference_order

    for column in _get_dataset_schema(dataset_path):
        if match := re.match(r"^_healpix_(\d+)$", column):
            return int(match.group(1))

    raise ValueError("Cannot determine the reference order of the object catalogue.")


def _get_min_order(
    dataset_path: pathlib.Path,
    convert_model: ConvertToHATSModel | None,
) -> int:
    """Returns the initial order used to partition the object catalogue."""

    if convert_model is not None:
        for phase in convert_model.phases:
            if (
                phase.type == "healpix_partitioning"
                and phase.healpix_order_0 is None
                and phase.healpix_order_1 is not None
            ):
                return phase.healpix_order_1

    pixels = get_dataset_df(dataset_path, include_size=False)
    return int(pixels.select(polars.col.Norder.min()).item())


def _get_partition_limits(
    convert_model: ConvertToHATSModel | None,
    max_rows_per_pixel: int | None = None,
    max_kilobytes_per_pixel: int | None = None,
    max_order: int | None = None,
) -> tuple[int | None, int | None, int | None]:
    """Returns the pixel limits, using the conversion values for those not provided."""

    if convert_model is None:
        return max_rows_per_pixel, max_kilobytes_per_pixel, max_order

    if max_rows_per_pixel is None:
        max_rows_per_pixel = convert_model.max_rows_per_pixel

    if max_kilobytes_per_pixel is None:
        max_kilobytes_per_pixel = convert_model.max_kilobytes_per_pixel

    if max_order is None:
        max_order = convert_model.max_order

    # Collections converted before the limits were stored in the conversion model
    # only have them in the re-partitioning phases.
    for phase in convert_model.phases:
        if phase.type != "healpix_partitioning" or phase.healpix_order_0 is None:
            continue
        if max_rows_per_pixel is None and phase.max_rows_per_pixel is not None:
            max_rows_per_pixel = phase.max_rows_per_pixel
        if max_kilobytes_per_pixel is None and phase.max_kilobytes_per_pixel:
            max_kilobytes_per_pixel = phase.max_kilobytes_per_pixel

    return max_rows_per_pixel, max_kilobytes_per_pixel, max_order


def _stage_files(
    data_files: list[pathlib.Path],
    staging_path: pathlib.Path,
    schema: Schema,
    ref_order: int,
    apply_callback: APPLY_CALLBACK_T | list[APPLY_CALLBACK_T] | None,
    show_progress: bool,
    log: SDSSLogger,
) -> None:
    """Converts the input files to staged Parquet files with the collection schema."""

    if staging_path.exists():
        shutil.rmtree(staging_path)
    staging_path.mkdir(parents=True)

    ra_column, dec_column = schema.get_ra_dec_columns()

    ra_column_unit = schema.model.ra_column_unit.value
    dec_column_unit = schema.model.dec_column_unit.value
    if dec_column_unit == "hours":
        raise ValueError("Dec column cannot have units of hours.")

    lfs = [
        polars.scan_parquet(
            ff,
            cast_options=polars.ScanCastOptions(integer_cast="allow-float"),
        )
        for ff in data_files
    ]

    convert_to_parquet(
        lfs,
        output_paths=staging_path,
        schema=schema,
        mode="direct",
        add_healpix_columns=True,
        healpix_orders=[ref_order],
        healpix_column_name="_healpix_{order}",
        ra_column=ra_column,
        dec_column=dec_column,
        ra_column_unit=ra_column_unit,
        dec_column_unit=dec_column_unit,
        apply_callback=apply_callback,
        parallelise=False,
        n_workers=1,
        show_progress=show_progress,
        log=log,
    )


def _get_dataset_schema(path: pathlib.Path) -> dict[str, polars.DataType]:
    """Returns the schema of the first Parquet file under a path."""

    first_file = next(iter(sorted(path.glob("**/*.parquet"))), None)
    if first_file is None:
        raise FileNotFoundError(f"No Parquet files found in {path!s}.")

    return dict(polars.read_parquet_schema(first_file))


def _check_schema(
    staged: Mapping[str, polars.DataType],
    existing: Mapping[str, polars.DataType],
) -> None:
    """Checks that the staged rows have the same columns and types as the catalogue."""

    missing = [col for col in existing if col not in staged]
    extra = [col for col in staged if col not in existing]
    mismatched = [
        f"{col} ({staged[col]} instead of {existing[col]})"
        for col in existing
        if col in staged and staged[col] != existing[col]
    ]

    errors: list[str] = []
    if missing:
        errors.append(f"missing columns: {', '.join(missing)}")
    if extra:
        errors.append(f"unexpected columns: {', '.join(extra)}")
    if mismatched:
        errors.append(f"columns with different types: {', '.join(mismatched)}")

    if errors:
        raise ValueError(
            "The new rows do not match the schema of the object catalogue: "
            + "; ".join(errors)
            + "."
        )


def _restore_staging(staging_path: pathlib.Path) -> None:
    """Restores the staging directory if a previous deduplication was interrupted."""

    old_path = staging_path.with_name(f"{staging_path.name}_old")
    if not staging_path.exists() and old_path.exists():
        old_path.rename(staging_path)

    for path in [old_path, staging_path.with_name(f"{staging_path.name}_dedup")]:
        if path.exists():
            shutil.rmtree(path)


def _get_existing_primary_keys(hats: HATS, primary_key: str) -> polars.LazyFrame:
    """Returns a lazy frame with the primary keys in the object catalogue.

    Uses the primary key index, if there is one, since it is much smaller than the
    object catalogue.

    """

    all_indexes = hats.properties.all_indexes
    if all_indexes is not None:
        values = all_indexes.split()
        for column, index_name in zip(values[0::2], values[1::2]):
            index_path = hats.path / index_name / "dataset" / "index"
            if column == primary_key and index_path.exists():
                return polars.scan_parquet(index_path, hive_partitioning=False).select(
                    primary_key
                )

    return polars.scan_parquet(hats.path / "object" / "dataset").select(primary_key)


def _check_duplicates(
    hats: HATS,
    staging_path: pathlib.Path,
    primary_key: str,
    on_duplicate: Literal["error", "skip"],
    log: SDSSLogger,
) -> int:
    """Checks the staged rows for duplicate primary keys.

    Duplicates are primary keys that are already in the collection or that appear
    more than once in the new rows. With ``on_duplicate='error'`` an error is raised
    if there are any. With ``on_duplicate='skip'``, the staged rows whose primary key
    is already in the collection are removed and, for primary keys repeated in the
    new rows, only the first row is kept.

    Returns
    -------
    int
        The number of staged rows after removing duplicates.

    """

    staged_lf = polars.scan_parquet(staging_path)
    pk_dtype = staged_lf.collect_schema()[primary_key]

    existing_lf = _get_existing_primary_keys(hats, primary_key).select(
        polars.col(primary_key).cast(pk_dtype)
    )

    in_collection = (
        staged_lf.select(primary_key)
        .join(existing_lf, on=primary_key, how="semi")
        .unique()
        .collect(engine="streaming")
    )
    assert isinstance(in_collection, polars.DataFrame)

    repeated = (
        staged_lf.group_by(primary_key)
        .len()
        .filter(polars.col.len > 1)
        .collect(engine="streaming")
    )
    assert isinstance(repeated, polars.DataFrame)

    n_rows = lazy_frame_row_count(staged_lf)

    if in_collection.height == 0 and repeated.height == 0:
        return n_rows

    if on_duplicate == "error":
        errors: list[str] = []
        if in_collection.height > 0:
            examples = ", ".join(map(str, in_collection[primary_key].head(5)))
            errors.append(
                f"{in_collection.height:,} primary keys already in the collection "
                f"(e.g., {examples})"
            )
        if repeated.height > 0:
            examples = ", ".join(map(str, repeated[primary_key].head(5)))
            errors.append(
                f"{repeated.height:,} primary keys repeated in the new rows "
                f"(e.g., {examples})"
            )

        raise ValueError(
            f"Found duplicate values of the primary key {primary_key!r}: "
            + "; ".join(errors)
            + ". Use on_duplicate='skip' to skip them."
        )

    # Skip duplicates. Write the rows to keep to a new directory and replace the
    # staging directory with it.
    lf = staged_lf
    if in_collection.height > 0:
        lf = lf.join(in_collection.lazy(), on=primary_key, how="anti")
    if repeated.height > 0:
        lf = lf.unique(subset=[primary_key], keep="first", maintain_order=True)

    dedup_path = staging_path.with_name(f"{staging_path.name}_dedup")
    dedup_path.mkdir(parents=True)

    lf.sink_parquet(
        polars.PartitionBy(
            base_path=dedup_path,
            file_path_provider=lambda args: str(
                dedup_path / f"part_{args.index_in_partition:06d}.parquet"
            ),
            max_rows_per_file=1_000_000,
        ),
        engine="streaming",
    )

    old_path = staging_path.with_name(f"{staging_path.name}_old")
    staging_path.rename(old_path)
    dedup_path.rename(staging_path)
    shutil.rmtree(old_path)

    n_rows_kept = lazy_frame_row_count(polars.scan_parquet(staging_path))
    log.warning(
        f"Skipped {n_rows - n_rows_kept:,} rows with duplicate values of the primary "
        f"key {primary_key!r}."
    )

    return n_rows_kept


def _to_pixels(df: polars.DataFrame) -> list[PIXEL_T]:
    """Returns a sorted list of ``(Norder, Npix)`` pixels from a data frame."""

    return sorted(
        (int(norder), int(npix))
        for norder, npix in df.select("Norder", "Npix").unique().iter_rows()
    )


def _split_oversized_pixels(
    dataset_path: pathlib.Path,
    model: UpdateHATSModel,
    ref_order: int,
    max_rows_per_pixel: int | None,
    max_kilobytes_per_pixel: int | None,
    max_order: int | None,
    n_workers: int | None,
    log: SDSSLogger,
) -> None:
    """Splits the pixels that exceed the maximum size into pixels of higher order.

    The split pixels and the pixels created are recorded in the update model. Pixels
    are split one order at a time, from the lowest order, until no pixel exceeds the
    limits or ``max_order`` is reached.

    """

    if max_rows_per_pixel is None and max_kilobytes_per_pixel is None:
        return

    while True:
        pixels_df = get_dataset_df(
            dataset_path,
            include_size=max_kilobytes_per_pixel is not None,
        )

        oversized = polars.lit(False)
        if max_rows_per_pixel is not None:
            oversized = oversized | (polars.col.n_rows > max_rows_per_pixel)
        if max_kilobytes_per_pixel is not None:
            oversized = oversized | (polars.col.size_kb > max_kilobytes_per_pixel)

        max_split_order = ref_order if max_order is None else min(max_order, ref_order)
        to_split = pixels_df.filter(oversized, polars.col.Norder < max_split_order)

        if to_split.height == 0:
            break

        order = int(to_split.select(polars.col.Norder.min()).item())
        to_split = to_split.filter(polars.col.Norder == order)
        pixels = sorted(int(npix) for npix in to_split["Npix"])
        n_rows_split = int(to_split["n_rows"].sum())

        log.info(f"Splitting {len(pixels):,} pixels from order {order} to {order + 1}.")

        # Remove children left by an interrupted split. Since pixels do not overlap,
        # the children of a pixel can only exist if a previous split was interrupted.
        for npix in pixels:
            for child in range(4 * npix, 4 * npix + 4):
                child_path = get_pixel_path(dataset_path, order + 1, child)
                if child_path.exists():
                    shutil.rmtree(child_path)

        _rs_hats.repartition(
            path=str(dataset_path),
            order_0=order,
            order_1=order + 1,
            pixels=pixels,
            max_rows_per_pixel=None,
            max_kilobytes_per_pixel=None,
            n_workers=n_workers,
            progress_file=None,
            keep_initial_order_directories=True,
        )

        children_df = get_dataset_df(dataset_path, include_size=False).filter(
            polars.col.Norder == order + 1,
            (polars.col.Npix // 4).is_in(pixels),
        )
        n_rows_children = int(children_df["n_rows"].sum())
        if n_rows_children != n_rows_split:
            raise RuntimeError(
                f"Splitting pixels from order {order} to {order + 1} failed. Expected "
                f"{n_rows_split:,} rows in the new pixels but found "
                f"{n_rows_children:,}. The original pixels have not been deleted."
            )

        # Record the split before deleting the original pixels so that a resumed
        # update knows about them.
        model.split_pixels = sorted(
            set(model.split_pixels) | {(order, npix) for npix in pixels}
        )
        model.created_pixels = sorted(
            set(model.created_pixels) | set(_to_pixels(children_df))
        )
        model.write()

        for npix in pixels:
            shutil.rmtree(get_pixel_path(dataset_path, order, npix))


def _rechunk_pixels(
    dataset_path: pathlib.Path,
    pixels: list[PIXEL_T],
    convert_model: ConvertToHATSModel | None,
    primary_key: str | None,
    log: SDSSLogger,
) -> None:
    """Rechunks the files in a list of pixels."""

    max_rows_per_file: int | None = None
    max_kilobytes_per_file: int | None = None
    sort_by: list[str] | None = [primary_key] if primary_key else None

    # Use the same rechunking options as the conversion, if available.
    if convert_model is not None:
        for phase in convert_model.phases:
            if phase.type == "rechunk":
                max_rows_per_file = phase.max_rows_per_file
                max_kilobytes_per_file = phase.max_kilobytes_per_file
                sort_by = phase.sort_by

    log.info(f"Rechunking {len(pixels):,} pixels.")

    for norder, npix in pixels:
        pixel_path = get_pixel_path(dataset_path, norder, npix)

        # Restore the pixel directory if a previous rechunk was interrupted.
        orig_path = pixel_path.with_name(f"{pixel_path.name}_orig")
        if orig_path.exists():
            if pixel_path.exists():
                shutil.rmtree(pixel_path)
            orig_path.rename(pixel_path)

        _rs_hats.rechunk(
            path=str(pixel_path),
            is_dataset=False,
            max_rows_per_file=max_rows_per_file,
            approximate_bytes_per_file=max_kilobytes_per_file * 1024
            if max_kilobytes_per_file is not None
            else None,
            sort_by=sort_by,
        )


def _update_properties(properties_path: pathlib.Path, dataset_path: pathlib.Path):
    """Updates the size fields and release date of a properties file."""

    if not properties_path.exists():
        return

    properties = HATSPropertiesModel.read(properties_path)

    pixels_df = get_dataset_df(dataset_path, include_size=True)
    properties.hats_nrows = int(pixels_df["n_rows"].sum())
    properties.hats_order = int(pixels_df.select(polars.col.Norder.max()).item())
    properties.hats_max_rows = int(pixels_df.select(polars.col.n_rows.max()).item())
    properties.hats_estsize = int(pixels_df["size_kb"].sum())
    properties.hats_release_date = get_current_time(format="isot", timezone="UTC")

    properties.write(properties_path)


def _patch_indices(
    hats: HATS,
    touched: list[PIXEL_T],
    removed: list[PIXEL_T],
    log: SDSSLogger,
) -> None:
    """Patches the index entries for the pixels that changed or were removed."""

    all_indexes = hats.properties.all_indexes
    if all_indexes is None:
        return

    values = all_indexes.split()
    for index_column, index_name in zip(values[0::2], values[1::2]):
        index_product_path = hats.path / index_name
        index_path = index_product_path / "dataset" / "index"
        if not index_path.exists():
            log.warning(f"Index {index_name!r} not found. Skipping.")
            continue

        properties_path = index_product_path / "properties"
        properties = HATSPropertiesModel.read(properties_path)
        extra_column = properties.hats_index_extra_column
        extra_columns = extra_column.split() if extra_column is not None else []

        log.info(f"Patching index {index_name!r} for {len(touched):,} pixels.")

        # The entries for the pixels that changed are removed and recreated.
        _rs_hats.patch_index(
            collection_path=hats.path,
            index_name=index_name,
            index_column=index_column,
            extra_columns=extra_columns,
            remove_pixels=sorted(set(touched) | set(removed)),
            add_pixels=touched,
            max_rows_per_file=None,
            max_kilobytes_per_file=None,
        )

        properties.hats_nrows = lazy_frame_row_count(
            polars.scan_parquet(index_path, hive_partitioning=False)
        )
        properties.hats_estsize = get_directory_size(index_path)
        properties.hats_release_date = get_current_time(format="isot", timezone="UTC")
        properties.write(properties_path)


def _update_margins(
    hats: HATS,
    touched: list[PIXEL_T],
    removed: list[PIXEL_T],
    n_workers: int | None,
    show_progress: bool,
    log: SDSSLogger,
) -> None:
    """Recreates the margin caches for the pixels affected by the update.

    The margin of a pixel is built from its neighbours, so the margins of the pixels
    that changed and of their neighbours are recreated. The margins of the pixels that
    were split are deleted.

    """

    all_margins = hats.properties.all_margins
    if all_margins is None:
        return

    dataset_path = hats.path / "object" / "dataset"

    affected: set[PIXEL_T] = set(touched)
    for norder, npix in touched:
        neighbours = _rs_hats.get_neighbours(dataset_path, norder, npix, True)
        affected.update((int(oo), int(pp)) for oo, pp in neighbours)

    for margin_name in all_margins.split():
        margin_path = hats.path / margin_name
        if not margin_path.exists():
            log.warning(f"Margin cache {margin_name!r} not found. Skipping.")
            continue

        properties = HATSPropertiesModel.read(margin_path / "properties")
        buffer = properties.hats_margin_threshold
        if buffer is None:
            log.warning(
                f"Margin cache {margin_name!r} does not define "
                "hats_margin_threshold. Skipping."
            )
            continue

        for norder, npix in removed:
            margin_pixel_path = get_pixel_path(margin_path, norder, npix)
            if margin_pixel_path.exists():
                shutil.rmtree(margin_pixel_path)

        create_margin_cache(
            collection_path=hats.path,
            margin_name=margin_name,
            buffer=buffer,
            n_workers=n_workers,
            show_progress=show_progress,
            log=log,
            pixels=sorted(affected),
        )

        create_partition_info(margin_path, overwrite=True, write_csv=True)
        _update_properties(margin_path / "properties", margin_path / "dataset")
