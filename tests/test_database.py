#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Filename: test_database.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests for loading HATS collections into the database.

The tests that need a database only run if the ``HATS_RS_TEST_DATABASE_URI``
environment variable points to a PostgreSQL database where the user can create
schemas. Each test uses its own schema, which is dropped at the end of the test.

"""

from __future__ import annotations

import os
import uuid

import numpy
import polars
import pytest
from click.testing import CliRunner
from polars.testing import assert_frame_equal

from hats_rs.cli import hats_rs_cli
from hats_rs.database.load import (
    _write_pixel_to_database,
    create_table_sql,
    polars_dtype_to_sql,
    write_hats_dataset_to_database,
)
from hats_rs.database.tools import _CSVRecordSplitter
from hats_rs.hats.hats import HATS

from .conftest import make_schema, random_patch


DATABASE_URI = os.environ.get("HATS_RS_TEST_DATABASE_URI")

requires_db = pytest.mark.skipif(
    DATABASE_URI is None,
    reason="HATS_RS_TEST_DATABASE_URI is not set.",
)


@pytest.mark.parametrize(
    "dtype,expected",
    [
        (polars.UInt64, "BIGINT"),
        (polars.UInt8, "SMALLINT"),
        (polars.Float32, "REAL"),
        (polars.String, "TEXT"),
        (polars.Datetime("ms", "UTC"), "TIMESTAMP WITH TIME ZONE"),
        (polars.Datetime("us"), "TIMESTAMP WITHOUT TIME ZONE"),
        (polars.Date, "DATE"),
        (polars.Array(polars.Float32, 3), "REAL[3]"),
        (polars.List(polars.Int32), "INTEGER[]"),
    ],
)
def test_polars_dtype_to_sql(dtype, expected):
    assert polars_dtype_to_sql(dtype) == expected


def test_polars_dtype_to_sql_unsupported():
    with pytest.raises(ValueError, match="Unsupported data type"):
        polars_dtype_to_sql(polars.Object, "col")


def test_create_table_sql():
    sql = create_table_sql(
        {"id": polars.Int64, "ra": polars.Float64},
        table_name="test",
        schema="catalogdb",
    )

    assert sql == (
        'CREATE TABLE "catalogdb"."test" (\n  "id" BIGINT,\n  "ra" DOUBLE PRECISION\n);'
    )


def test_write_pixel_to_database_batches(tmp_path, monkeypatch):
    pixel_path = tmp_path / "dataset" / "Norder=2" / "Dir=0" / "Npix=10"
    pixel_path.mkdir(parents=True)

    data = polars.DataFrame(
        {
            "id": numpy.arange(10, dtype=numpy.int64),
            "dec": numpy.linspace(0, 1, 10),
            "_healpix_29": numpy.arange(10, dtype=numpy.uint64),
        }
    )
    data.write_parquet(pixel_path / "0.parquet")

    written: list[tuple[polars.DataFrame, str]] = []

    def write_database(self, table_name, **kwargs):
        written.append((self, table_name))

    monkeypatch.setattr(polars.DataFrame, "write_database", write_database)

    columns = ["id", "decl", "healpix_29", "hats_norder", "hats_dir", "hats_npix"]

    _write_pixel_to_database(
        (2, 10),
        dataset_path=tmp_path,
        database_uri="postgresql://",
        schema="catalogdb",
        table_name="test",
        columns=columns,
        database_names={"dec": "decl"},
        load_hats_columns=True,
        chunk_size=4,
    )

    assert len(written) > 1
    assert {table_name for _, table_name in written} == {"catalogdb.test"}

    result = polars.concat([df for df, _ in written])
    expected = data.rename({"_healpix_29": "healpix_29", "dec": "decl"}).with_columns(
        polars.lit(2, dtype=polars.UInt8).alias("hats_norder"),
        polars.lit(0, dtype=polars.UInt32).alias("hats_dir"),
        polars.lit(10, dtype=polars.UInt64).alias("hats_npix"),
    )
    assert_frame_equal(result, expected)

    written.clear()
    _write_pixel_to_database(
        (2, 10),
        dataset_path=tmp_path,
        database_uri="postgresql://",
        schema="catalogdb",
        table_name="test",
        columns=["id", "dec"],
        database_names={},
        load_hats_columns=False,
    )
    assert_frame_equal(
        polars.concat([df for df, _ in written]),
        data.drop("_healpix_29"),
    )


CSV_DATA = b'1,a\n2,"multi\nline, with ""quotes"""\n3,\n4,"x\ny\nz"\n5,e\n'


def _split(tmp_path, blocks: list[bytes], chunk_size: int) -> list[bytes]:
    with _CSVRecordSplitter(tmp_path, "table", chunk_size) as splitter:
        for block in blocks:
            splitter.write(block)

    files = sorted(tmp_path.glob("table_*.csv"))
    assert [f.name for f in files] == [
        f"table_{ii:04d}.csv" for ii in range(1, len(files) + 1)
    ]

    return [f.read_bytes() for f in files]


@pytest.mark.parametrize("block_size", [1, 2, 3, 7, 1000])
def test_csv_record_splitter(tmp_path, block_size: int):
    blocks = [
        CSV_DATA[ii : ii + block_size] for ii in range(0, len(CSV_DATA), block_size)
    ]

    chunks = _split(tmp_path, blocks, chunk_size=2)

    assert chunks == [
        b'1,a\n2,"multi\nline, with ""quotes"""\n',
        b'3,\n4,"x\ny\nz"\n',
        b"5,e\n",
    ]

    # Each chunk is valid CSV with the expected number of records.
    frames = [
        polars.read_csv(
            chunk, has_header=False, schema={"id": polars.Int64, "s": polars.String}
        )
        for chunk in chunks
    ]
    assert [frame.height for frame in frames] == [2, 2, 1]
    assert frames[0]["s"][1] == 'multi\nline, with "quotes"'


def test_csv_record_splitter_fast_path(tmp_path):
    # Without quotes every line break ends a record.
    data = b"".join(f"{ii},{ii * 2}\n".encode() for ii in range(10))

    chunks = _split(tmp_path, [data[:13], data[13:]], chunk_size=4)

    assert [chunk.count(b"\n") for chunk in chunks] == [4, 4, 2]
    assert b"".join(chunks) == data


def test_csv_record_splitter_exact_multiple(tmp_path):
    chunks = _split(tmp_path, [b"1\n2\n3\n4\n"], chunk_size=2)

    # No empty trailing file.
    assert chunks == [b"1\n2\n", b"3\n4\n"]


def test_csv_record_splitter_unterminated_quote(tmp_path):
    with pytest.raises(ValueError, match="quoted CSV field"):
        _split(tmp_path, [b'1,"open\n2,b\n'], chunk_size=10)


def test_csv_record_splitter_invalid_chunk_size(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        _CSVRecordSplitter(tmp_path, "table", 0)


@pytest.fixture
def db_schema():
    """Creates a unique database schema and drops it after the test."""

    psycopg = pytest.importorskip("psycopg")

    schema = f"test_hats_{uuid.uuid4().hex[:12]}"
    yield schema

    with psycopg.connect(DATABASE_URI, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


@pytest.fixture
def sample_hats(tmp_path) -> HATS:
    """A small HATS collection with a renamed database column and an index."""

    ra, dec = random_patch(500, 10.0, 10.0)
    df = polars.DataFrame({"id": numpy.arange(500), "ra": ra, "dec": dec})

    src = tmp_path / "src" / "sample"
    src.mkdir(parents=True)
    df.write_parquet(src / "data.parquet")

    schema = make_schema("sample", df, "id")
    schema["source_catalogue"]["columns"]["dec"]["database_name"] = "decl"
    schema["database"]["indices"] = ["ra", ["ra", "decl"]]

    return HATS.convert_to_hats(
        src / "data.parquet",
        tmp_path / "hats" / "sample",
        schema=schema,
        format="parquet",
        initial_order=5,
        max_rows_per_pixel=None,
        create_density_map=False,
        show_progress=False,
        quiet=True,
        n_workers=1,
    )


@requires_db
def test_write_hats_dataset_to_database(sample_hats: HATS, db_schema: str):
    psycopg = pytest.importorskip("psycopg")
    assert DATABASE_URI is not None

    write_hats_dataset_to_database(
        sample_hats,
        DATABASE_URI,
        schema=db_schema,
        n_workers=2,
        show_progress=False,
        quiet=True,
    )

    with psycopg.connect(DATABASE_URI) as conn, conn.cursor() as cursor:
        cursor.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = %s AND table_name = 'sample' "
            "ORDER BY ordinal_position",
            (db_schema,),
        )
        columns = [row[0] for row in cursor.fetchall()]

        cursor.execute(f'SELECT COUNT(*), COUNT(DISTINCT id) FROM "{db_schema}".sample')
        n_rows, n_ids = cursor.fetchone()

        cursor.execute(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = %s",
            (db_schema,),
        )
        indices = [row[0] for row in cursor.fetchall()]

    assert columns == [
        "id",
        "ra",
        "decl",
        "healpix_29",
        "hats_norder",
        "hats_dir",
        "hats_npix",
    ]
    assert n_rows == n_ids == 500
    assert any("PRIMARY KEY" in idx or "_pkey" in idx for idx in indices)
    assert any("(ra, decl)" in idx for idx in indices)


@requires_db
def test_cli_load_hats(sample_hats: HATS, db_schema: str):
    psycopg = pytest.importorskip("psycopg")
    assert DATABASE_URI is not None

    result = CliRunner().invoke(
        hats_rs_cli,
        [
            "load-hats",
            DATABASE_URI,
            str(sample_hats.path),
            "--schema",
            db_schema,
            "--table",
            "loaded",
            "--no-hats-columns",
            "--no-create-indices",
            "-q",
        ],
    )
    assert result.exit_code == 0, result.output

    with psycopg.connect(DATABASE_URI) as conn, conn.cursor() as cursor:
        cursor.execute(f'SELECT * FROM "{db_schema}".loaded LIMIT 0')
        columns = [desc.name for desc in cursor.description]

    assert columns == ["id", "ra", "decl"]
