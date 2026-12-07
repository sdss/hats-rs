#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Filename: test_convert.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests for the conversion of catalogues to HATS."""

from __future__ import annotations

import pathlib

import numpy
import polars
import yaml

from hats_rs.hats.hats import HATS

from .conftest import make_schema, random_patch


def test_convert_create_primary_key_with_rechunk(tmp_path: pathlib.Path):
    """A primary key created by the conversion is added before rechunking."""

    ra, dec = random_patch(500, 10.0, 10.0, size=3.0)
    df = polars.DataFrame({"ra": ra, "dec": dec, "mag": numpy.linspace(10, 20, 500)})

    src = tmp_path / "src"
    src.mkdir()
    df.write_parquet(src / "data.parquet")

    schema = make_schema("cat", df, "a_id")
    schema["create_primary_key"] = True

    hats = HATS.convert_to_hats(
        src / "data.parquet",
        tmp_path / "hats",
        schema=schema,
        format="parquet",
        initial_order=2,
        max_rows_per_pixel=150,
        rechunk=True,
        create_density_map=False,
        show_progress=False,
        quiet=True,
        n_workers=1,
    )

    data = hats.get_as_lazyframe().collect()
    assert sorted(data["a_id"].to_list()) == list(range(1, 501))

    # The pixels were split and the files are sorted by primary key after rechunking.
    assert data.select(polars.col.Norder.max()).item() > 2
    for pixel_file in (hats.path / "object" / "dataset").glob("**/*.parquet"):
        assert polars.read_parquet(pixel_file)["a_id"].is_sorted()

    convert_yaml = yaml.safe_load((hats.path / "object" / "_convert.yaml").read_text())
    phase_types = [phase["type"] for phase in convert_yaml["phases"]]
    assert phase_types.index("add_primary_key") < phase_types.index("rechunk")
    assert all(phase["complete"] for phase in convert_yaml["phases"])
