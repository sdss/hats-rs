#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Filename: test_hats_update.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests for adding new rows to an existing HATS collection."""

from __future__ import annotations

import pathlib

from typing import Any

import numpy
import polars
import pytest
import yaml
from click.testing import CliRunner
from polars.testing import assert_frame_equal

import hats_rs.hats.update as update_module
from hats_rs.cli import hats_rs_cli
from hats_rs.hats.hats import HATS
from hats_rs.hats.models import HATSPropertiesModel

from .conftest import make_schema, random_patch


MAX_ROWS = 150
BUFFER = 30.0  # arcsec


def _catalogue(
    n: int,
    ra0: float,
    dec0: float,
    pk_start: int = 1,
    size: float = 3.0,
    seed: int = 42,
) -> polars.DataFrame:
    """Returns a synthetic catalogue in a square patch of the sky."""

    ra, dec = random_patch(n, ra0, dec0, size=size, seed=seed)
    pk = numpy.arange(pk_start, pk_start + n)

    return polars.DataFrame(
        {
            "a_id": pk,
            "ra": ra,
            "dec": dec,
            "mag": numpy.linspace(10, 20, n),
        }
    )


def _convert(
    tmp_path: pathlib.Path,
    name: str,
    df: polars.DataFrame,
    schema: dict[str, Any] | None = None,
    margin: bool = True,
    rechunk: bool = True,
) -> HATS:
    """Converts a data frame to a HATS collection with an index and a margin cache."""

    src = tmp_path / "src" / name
    src.mkdir(parents=True)
    df.write_parquet(src / "data.parquet")

    hats = HATS.convert_to_hats(
        src / "data.parquet",
        tmp_path / "hats" / name,
        schema=schema or make_schema("cat", df, "a_id"),
        format="parquet",
        initial_order=2,
        max_rows_per_pixel=MAX_ROWS,
        rechunk=rechunk,
        create_density_map=False,
        show_progress=False,
        quiet=True,
        n_workers=1,
    )

    if margin:
        hats.create_margin_cache(
            "margin",
            buffer=BUFFER,
            n_workers=1,
            show_progress=False,
            quiet=True,
        )

    return hats


def _write_new_rows(tmp_path: pathlib.Path, df: polars.DataFrame) -> pathlib.Path:
    """Writes the new rows to two Parquet files and returns the directory."""

    new_path = tmp_path / "new"
    new_path.mkdir(exist_ok=True)

    half = df.height // 2
    df.head(half).write_parquet(new_path / "new_1.parquet")
    df.tail(df.height - half).write_parquet(new_path / "new_2.parquet")

    return new_path


def _pixels(hats: HATS, product: str = "object") -> set[tuple[int, int]]:
    """Returns the set of pixels of a product."""

    df = (
        polars.scan_parquet(hats.path / product / "dataset")
        .select("Norder", "Npix")
        .unique()
        .collect()
    )

    return {(int(oo), int(pp)) for oo, pp in df.iter_rows()}


def _assert_valid_partition(hats: HATS, max_rows: int | None = MAX_ROWS):
    """Checks that the pixels do not overlap and contain their rows."""

    pixels = _pixels(hats)

    # No pixel is an ancestor of another pixel.
    for norder, npix in pixels:
        for parent_order in range(norder):
            parent = npix >> (2 * (norder - parent_order))
            assert (parent_order, parent) not in pixels

    data = hats.get_as_lazyframe().collect()

    # Each row is inside its pixel.
    healpix_29 = data["_healpix_29"].to_numpy().astype(numpy.uint64)
    shift = (2 * (29 - data["Norder"].to_numpy())).astype(numpy.uint64)
    npix = data["Npix"].to_numpy().astype(numpy.uint64)
    assert numpy.array_equal(healpix_29 >> shift, npix)

    if max_rows is not None:
        counts = data.group_by("Norder", "Npix").len()
        assert counts["len"].max() <= max_rows  # ty: ignore[unsupported-operator]

    # The partition info file matches the pixels.
    partition_info = hats.read_partition_info()
    assert {(int(oo), int(pp)) for oo, pp in partition_info.iter_rows()} == pixels


def _assert_index_valid(hats: HATS, index_name: str = "index_a_id"):
    """Checks that the index has one entry per row pointing to its pixel."""

    index = polars.read_parquet(
        hats.path / index_name / "dataset" / "index",
        hive_partitioning=False,
    )
    data = hats.get_as_lazyframe().select("a_id", "Norder", "Npix").collect()

    assert index.height == data.height

    joined = index.select(
        "a_id",
        polars.col.Norder.cast(polars.Int64).alias("index_norder"),
        polars.col.Npix.cast(polars.Int64).alias("index_npix"),
    ).join(data, on="a_id", how="inner")

    assert joined.height == data.height
    assert (joined["index_norder"] == joined["Norder"].cast(polars.Int64)).all()
    assert (joined["index_npix"] == joined["Npix"].cast(polars.Int64)).all()

    properties = HATSPropertiesModel.read(hats.path / index_name / "properties")
    assert properties.hats_nrows == data.height


def _margin_rows(hats: HATS, margin: str) -> polars.DataFrame:
    """Returns the (Norder, Npix, a_id) rows of a margin cache, sorted."""

    return (
        polars.scan_parquet(hats.path / margin / "dataset")
        .select(
            polars.col.Norder.cast(polars.Int64),
            polars.col.Npix.cast(polars.Int64),
            "a_id",
        )
        .sort("Norder", "Npix", "a_id")
        .collect()
    )


def _object_data(hats: HATS) -> polars.DataFrame:
    """Returns the object catalogue data sorted by primary key, without hive columns."""

    return hats.get_as_lazyframe().drop("Norder", "Dir", "Npix").sort("a_id").collect()


def test_update(tmp_path: pathlib.Path):
    """Updating a collection gives the same rows as converting all of them."""

    cat_a = _catalogue(1000, 10.0, 10.0)

    # New rows: some in the same region (so that pixels are split), some in a region
    # without data (so that new pixels are created).
    cat_b = polars.concat(
        [
            _catalogue(600, 10.5, 10.5, pk_start=2001, seed=1),
            _catalogue(200, 200.0, -30.0, pk_start=5001, seed=2),
        ]
    )

    hats = _convert(tmp_path, "cat", cat_a)
    pixels_before = _pixels(hats)

    record = hats.update(
        _write_new_rows(tmp_path, cat_b),
        n_workers=1,
        show_progress=False,
        quiet=True,
    )

    assert record.n_rows_input == cat_b.height
    assert record.n_rows_added == cat_b.height
    assert len(record.data_files) == 2

    # Pixels were split and new pixels were created.
    pixels_after = _pixels(hats)
    assert len(pixels_before - pixels_after) > 0
    assert any(npix >= 4**norder * 6 for norder, npix in pixels_after)

    _assert_valid_partition(hats)
    _assert_index_valid(hats)

    # Compare with a collection converted from all the rows at once.
    full = _convert(tmp_path, "full", polars.concat([cat_a, cat_b]))
    assert_frame_equal(_object_data(hats), _object_data(full))

    # The margin cache updated for the affected pixels is the same as a margin cache
    # created from scratch.
    hats.create_margin_cache(
        "margin_rebuilt",
        buffer=BUFFER,
        n_workers=1,
        show_progress=False,
        quiet=True,
    )
    margin_rows = _margin_rows(hats, "margin")
    assert margin_rows.height > 0
    assert_frame_equal(margin_rows, _margin_rows(hats, "margin_rebuilt"))

    # Metadata.
    n_rows = cat_a.height + cat_b.height
    assert hats.get_product("object").properties.hats_nrows == n_rows
    assert hats.get_product("object").properties.hats_release_date is not None
    hats.validate(check_rows=True)

    # The update state is removed and the update is recorded.
    assert not (hats.path / "object" / "_update").exists()
    assert not (hats.path / "object" / "_update.yaml").exists()
    assert not (hats.path / "object" / "_update.lock").exists()

    convert_yaml = yaml.safe_load((hats.path / "object" / "_convert.yaml").read_text())
    assert len(convert_yaml["updates"]) == 1
    assert convert_yaml["updates"][0]["n_rows_added"] == cat_b.height


def test_update_duplicates_error(tmp_path: pathlib.Path):
    """Duplicate primary keys raise an error and do not modify the collection."""

    cat_a = _catalogue(300, 10.0, 10.0)
    hats = _convert(tmp_path, "cat", cat_a, margin=False)

    cat_b = _catalogue(50, 10.0, 10.0, pk_start=280, seed=3)

    with pytest.raises(ValueError, match="21 primary keys already in the collection"):
        hats.update(
            _write_new_rows(tmp_path, cat_b),
            show_progress=False,
            quiet=True,
        )

    assert not (hats.path / "object" / "_update").exists()
    assert not (hats.path / "object" / "_update.yaml").exists()
    assert_frame_equal(_object_data(hats).select(cat_a.columns), cat_a)


def test_update_duplicates_repeated_in_new_rows(tmp_path: pathlib.Path):
    """Primary keys repeated in the new rows are an error by default."""

    hats = _convert(tmp_path, "cat", _catalogue(300, 10.0, 10.0), margin=False)

    cat_b = _catalogue(50, 10.0, 10.0, pk_start=1001, seed=3)
    cat_b = polars.concat([cat_b, cat_b.head(5)])

    with pytest.raises(ValueError, match="5 primary keys repeated in the new rows"):
        hats.update(
            _write_new_rows(tmp_path, cat_b),
            show_progress=False,
            quiet=True,
        )


def test_update_duplicates_skip(tmp_path: pathlib.Path):
    """With on_duplicate='skip', rows with existing primary keys are skipped."""

    cat_a = _catalogue(300, 10.0, 10.0)
    hats = _convert(tmp_path, "cat", cat_a, margin=False)

    # 20 rows with primary keys already in the collection, and a repeated row.
    cat_b = _catalogue(50, 10.5, 10.5, pk_start=281, seed=3)
    repeated = cat_b.tail(1).with_columns(mag=polars.lit(99.0))
    cat_b = polars.concat([cat_b, repeated])

    record = hats.update(
        _write_new_rows(tmp_path, cat_b),
        on_duplicate="skip",
        show_progress=False,
        quiet=True,
    )

    assert record.n_rows_input == 51
    assert record.n_rows_added == 30

    data = _object_data(hats)
    assert data.height == 330
    assert data["a_id"].is_unique().all()

    # The existing rows are not modified and the first repeated row is kept.
    original = data.filter(polars.col.a_id <= 300).select(cat_a.columns)
    assert_frame_equal(original, cat_a)
    assert data.filter(polars.col.a_id == 330)["mag"].item() != 99.0

    _assert_valid_partition(hats)
    _assert_index_valid(hats)


def test_update_created_primary_key(tmp_path: pathlib.Path):
    """A primary key created by the conversion continues after the last value."""

    cat_a = _catalogue(300, 10.0, 10.0).drop("a_id")
    schema = make_schema("cat", cat_a, "a_id")
    schema["create_primary_key"] = True

    hats = _convert(tmp_path, "cat", cat_a, schema=schema, margin=False)

    cat_b = _catalogue(100, 10.5, 10.5, seed=3).drop("a_id")
    hats.update(_write_new_rows(tmp_path, cat_b), show_progress=False, quiet=True)

    data = _object_data(hats)
    assert data["a_id"].to_list() == list(range(1, 401))

    new_rows = data.filter(polars.col.a_id > 300).sort("mag")
    assert numpy.allclose(new_rows["ra"].to_numpy(), cat_b.sort("mag")["ra"])

    _assert_valid_partition(hats)
    _assert_index_valid(hats)


def test_update_resume(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """An interrupted update is resumed when called again with the same files."""

    cat_a = _catalogue(1000, 10.0, 10.0)
    cat_b = _catalogue(600, 10.5, 10.5, pk_start=2001, seed=1)

    hats = _convert(tmp_path, "cat", cat_a, margin=False)
    new_path = _write_new_rows(tmp_path, cat_b)

    def _fail(*args, **kwargs):
        raise RuntimeError("Simulated failure.")

    with monkeypatch.context() as mp:
        mp.setattr(update_module, "_rechunk_pixels", _fail)
        with pytest.raises(RuntimeError, match="Simulated failure"):
            hats.update(new_path, show_progress=False, quiet=True)

    # The rows have been merged but the update is not complete.
    model = yaml.safe_load((hats.path / "object" / "_update.yaml").read_text())
    assert "repartition" in model["completed_phases"]
    assert "rechunk" not in model["completed_phases"]
    assert not (hats.path / "object" / "_update.lock").exists()

    # A different set of files cannot be used while the update is incomplete.
    with pytest.raises(RuntimeError, match="different input files"):
        hats.update(new_path / "new_1.parquet", show_progress=False, quiet=True)

    record = hats.update(new_path, show_progress=False, quiet=True)
    assert record.n_rows_added == cat_b.height

    full = _convert(tmp_path, "full", polars.concat([cat_a, cat_b]), margin=False)
    assert_frame_equal(_object_data(hats), _object_data(full))

    _assert_valid_partition(hats)
    _assert_index_valid(hats)


def test_update_only_parquet(tmp_path: pathlib.Path):
    """Only Parquet files can be used to update a collection."""

    hats = _convert(tmp_path, "cat", _catalogue(100, 10.0, 10.0), margin=False)

    csv_file = tmp_path / "new.csv"
    _catalogue(10, 10.0, 10.0, pk_start=1001).write_csv(csv_file)

    with pytest.raises(ValueError, match="Only Parquet files"):
        hats.update(csv_file, show_progress=False, quiet=True)


def test_update_invalid_on_duplicate(tmp_path: pathlib.Path):
    """on_duplicate only accepts 'error' and 'skip'."""

    hats = _convert(tmp_path, "cat", _catalogue(100, 10.0, 10.0), margin=False)

    with pytest.raises(ValueError, match="on_duplicate"):
        hats.update(
            tmp_path / "src",
            on_duplicate="allow",  # ty: ignore[invalid-argument-type]
            show_progress=False,
            quiet=True,
        )


def test_check_schema():
    """The schema check reports missing, unexpected, and mismatched columns."""

    existing = {"a": polars.Int64(), "b": polars.Float64(), "c": polars.String()}

    update_module._check_schema(dict(existing), existing)

    with pytest.raises(ValueError) as err:
        update_module._check_schema(
            {"a": polars.Int32(), "b": polars.Float64(), "d": polars.String()},
            existing,
        )

    message = str(err.value)
    assert "missing columns: c" in message
    assert "unexpected columns: d" in message
    assert "a (Int32 instead of Int64)" in message


def test_cli_update(tmp_path: pathlib.Path):
    """The update command adds the new rows to the collection."""

    hats = _convert(tmp_path, "cat", _catalogue(300, 10.0, 10.0), margin=False)
    new_path = _write_new_rows(tmp_path, _catalogue(40, 10.5, 10.5, pk_start=1001))

    result = CliRunner().invoke(
        hats_rs_cli,
        ["update", str(hats.path), str(new_path), "--no-show-progress", "-q"],
    )

    assert result.exit_code == 0, result.output
    assert hats.get_product("object").properties.hats_nrows == 340
    _assert_index_valid(hats)
