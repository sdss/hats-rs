#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-06-06
# @Filename: database.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import datetime
import functools
import multiprocessing
import pathlib
import re

from typing import TYPE_CHECKING, Any, Mapping

import polars
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.status import Status

from sdsstools.utils import Timer

from hats_rs.hats.tools import get_pixel_path


if TYPE_CHECKING:
    from psycopg import sql

    from hats_rs import HATS


__all__ = [
    "write_hats_dataset_to_database",
    "get_database_uri",
    "create_table_sql",
    "polars_dtype_to_sql",
    "get_database_names",
    "prepare_pixel_frame",
]


DTYPE_TO_SQL = {
    "UInt8": "SMALLINT",
    "UInt16": "INTEGER",
    "UInt32": "BIGINT",
    "UInt64": "BIGINT",
    "Int8": "SMALLINT",
    "Int16": "SMALLINT",
    "Int32": "INTEGER",
    "Int64": "BIGINT",
    "Float16": "REAL",
    "Float32": "REAL",
    "Float64": "DOUBLE PRECISION",
    "String": "TEXT",
    "Boolean": "BOOLEAN",
}


def _import_psycopg():
    """Imports psycopg, which is an optional dependency."""

    try:
        import psycopg
        from psycopg import sql
    except ImportError as err:
        raise ImportError(
            "Loading data into the database requires the 'db' extra. "
            "Install it with 'pip install hats-rs[db]'."
        ) from err

    return psycopg, sql


def get_database_uri(
    dbname: str,
    host: str | None = None,
    port: int | None = None,
    user: str | None = None,
    password: str | None = None,
):
    """Returns the URI to the database."""

    if user is None and password is None:
        auth: str = ""
    elif password is None:
        auth: str = f"{user}@"
    else:
        auth: str = f"{user}:{password}@"

    host_port: str = f"{host or ''}" if port is None else f"{host or ''}:{port}"

    return f"postgresql://{auth}{host_port}/{dbname}"


def polars_dtype_to_sql(dtype: Any, column_name: str | None = None) -> str:
    """Returns the PostgreSQL type for a Polars data type.

    Parameters
    ----------
    dtype
        The Polars data type.
    column_name
        The name of the column. Only used for error messages.

    Returns
    -------
    str
        The PostgreSQL type, e.g., ``BIGINT`` or ``REAL[3]``.

    """

    col_msg = f" for column {column_name!r}" if column_name else ""

    if isinstance(dtype, (polars.Array, polars.List)):
        inner_sql = DTYPE_TO_SQL.get(str(dtype.inner))
        if inner_sql is None:
            raise ValueError(f"Unsupported array/list type {dtype}{col_msg}.")
        if isinstance(dtype, polars.Array):
            return f"{inner_sql}[{dtype.size}]"
        return f"{inner_sql}[]"

    if isinstance(dtype, polars.Datetime) or dtype == polars.Datetime:
        if getattr(dtype, "time_zone", None) is not None:
            return "TIMESTAMP WITH TIME ZONE"
        return "TIMESTAMP WITHOUT TIME ZONE"

    if dtype == polars.Date:
        return "DATE"

    if (sql_type := DTYPE_TO_SQL.get(str(dtype))) is None:
        raise ValueError(f"Unsupported data type {dtype}{col_msg}.")

    return sql_type


def create_table_sql(
    columns: Mapping[str, Any] | polars.Schema,
    table_name: str,
    schema: str,
) -> str:
    """Generates a SQL statement to create a table.

    Parameters
    ----------
    columns
        A mapping of column names to Polars data types.
    table_name
        The name of the table.
    schema
        The database schema of the table.

    Returns
    -------
    str
        The SQL statement to create the table.

    """

    sql = f'CREATE TABLE "{schema}"."{table_name}" (\n'

    for column_name, dtype in columns.items():
        sql += f'  "{column_name}" {polars_dtype_to_sql(dtype, column_name)},\n'

    sql = sql.rstrip(",\n") + "\n);"

    return sql


def get_database_names(hats: HATS) -> dict[str, str]:
    """Maps the column names in a HATS collection to their names in the database.

    The column names in the collection are the original names or their ``rename_to``
    value. Their database names are the ``database_name`` of the schema column, or the
    same name if not set.

    """

    model = hats.schema.model
    columns = {**model.source_catalogue.columns, **model.extra_columns}

    names: dict[str, str] = {}
    for column_name, column in columns.items():
        hats_name = column.rename_to or column_name
        names[hats_name] = column.database_name or hats_name

    return names


def prepare_pixel_frame(
    pixel_path: pathlib.Path,
    norder: int,
    npix: int,
    database_names: Mapping[str, str],
    load_hats_columns: bool = True,
) -> polars.LazyFrame:
    """Returns a lazy frame with a pixel of a HATS dataset, ready to be loaded.

    The columns are renamed to their database names. If ``load_hats_columns``,
    ``_healpix_29`` is renamed to ``healpix_29`` and the ``hats_norder``, ``hats_dir``,
    and ``hats_npix`` columns are added; otherwise ``_healpix_29`` is dropped.

    """

    data = polars.scan_parquet(pixel_path, hive_partitioning=False)
    names = data.collect_schema().names()

    renames = {
        name: database_names[name]
        for name in names
        if name in database_names and database_names[name] != name
    }
    data = data.rename(renames)

    if "_healpix_29" in names:
        if load_hats_columns:
            data = data.rename({"_healpix_29": "healpix_29"})
        else:
            data = data.drop("_healpix_29")

    if load_hats_columns:
        data = data.with_columns(
            polars.lit(norder, dtype=polars.UInt8).alias("hats_norder"),
            polars.lit(npix // 10_000 * 10_000, dtype=polars.UInt32).alias("hats_dir"),
            polars.lit(npix, dtype=polars.UInt64).alias("hats_npix"),
        )

    return data


def write_hats_dataset_to_database(
    hats: HATS,
    database_uri: str,
    show_progress: bool = True,
    n_workers: int | None = None,
    table_name: str | None = None,
    schema: str | None = None,
    load_hats_columns: bool = True,
    create_table: bool = True,
    create_primary_key: bool = True,
    create_indices: bool = True,
    chunk_size: int = 1_000_000,
    quiet: bool = False,
) -> None:
    """Loads the object catalogue of a HATS collection into a database.

    The table is created, if it does not exist, from the columns of the Parquet files
    in the collection, renamed to the ``database_name`` of the schema columns.

    Parameters
    ----------
    hats
        The HATS collection to load.
    database_uri
        The URI of the database to load into.
    show_progress
        Whether to show a progress bar while loading the data.
    n_workers
        The number of worker processes to use. If None, uses a single process.
    table_name
        The name of the table to load the data into. Defaults to the table name
        defined in the HATS schema.
    schema
        The name of the database schema to load the data into. Defaults to the schema
        defined in the HATS schema.
    load_hats_columns
        Whether to load the HATS columns (``healpix_29``, ``hats_norder``,
        ``hats_dir``, ``hats_npix``).
    create_table
        Whether to create the table if it does not exist.
    create_primary_key
        Whether to create the primary key defined in the schema after the data has
        been loaded.
    create_indices
        Whether to create the indices defined in the ``database.indices`` section
        of the schema after the data has been loaded.
    chunk_size
        The maximum number of rows to write at once.
    quiet
        Whether to suppress logging output while loading the data.

    """

    psycopg, sql = _import_psycopg()

    cl = Console(quiet=quiet)

    dt = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    cl.print(rf"[blue]\[i][/] Starting DB write process on {dt} UTC.")

    dataset_path = hats.path / "object"
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"No dataset found at {dataset_path!r}.")

    schema = schema or hats.schema.model.database.schema_
    table_name = table_name or hats.schema.model.database.table_name
    tbl_qual = f"{schema}.{table_name}"

    partition_info = hats.read_partition_info()
    pixel_data: list[tuple[int, int]] = [
        (row["Norder"], row["Npix"]) for row in partition_info.iter_rows(named=True)
    ]
    if len(pixel_data) == 0:
        raise ValueError("The HATS collection has no pixels.")

    database_names = get_database_names(hats)

    # The table columns are those of the files, after renaming and adding the HATS
    # columns. We use the first pixel to get them.
    norder, npix = pixel_data[0]
    columns = prepare_pixel_frame(
        get_pixel_path(dataset_path, norder, npix),
        norder,
        npix,
        database_names,
        load_hats_columns=load_hats_columns,
    ).collect_schema()

    try:
        with psycopg.connect(database_uri) as conn, conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.tables
                    WHERE table_schema = %s AND table_name = %s
                )
                """,
                (schema, table_name),
            )
            table_exists = cursor.fetchone()
    except psycopg.OperationalError as exc:
        raise ConnectionError("Could not connect to the database.") from exc

    if table_exists is None or not table_exists[0]:
        if not create_table:
            raise ValueError(f"Table {tbl_qual} does not exist in the database.")

        with psycopg.connect(database_uri) as conn, conn.cursor() as cursor:
            cursor.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema))
            )
            # The statement is generated from the column names and types, which are
            # quoted, so it is safe to execute.
            cursor.execute(create_table_sql(columns, table_name, schema))  # type: ignore

        cl.print(f"[green][✔][/] Created table [blue]{tbl_qual}[/] in the database.")

    pbar = Progress(
        SpinnerColumn("bouncingBar", style="blue"),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=cl if not quiet else Console(),
        transient=True,
        disable=not show_progress or quiet,
    )

    write_pixel = functools.partial(
        _write_pixel_to_database,
        dataset_path=dataset_path,
        database_uri=database_uri,
        schema=schema,
        table_name=table_name,
        columns=columns.names(),
        database_names=database_names,
        load_hats_columns=load_hats_columns,
        chunk_size=chunk_size,
    )

    with Timer() as timer, pbar:
        task = pbar.add_task("Loading dataset into database...", total=len(pixel_data))
        with multiprocessing.Pool(n_workers or 1) as pool:
            for _ in pool.imap_unordered(write_pixel, pixel_data):
                pbar.update(task, advance=1)

    cl.print(
        f"[green][✔][/] Loaded dataset into database [blue]{tbl_qual}[/] "
        f"in {timer.elapsed:,.1f} seconds."
    )

    if create_primary_key and (primary_key := hats.schema.model.primary_key):
        create_primary_key_on_table(
            database_uri,
            table_name,
            database_names.get(primary_key, primary_key),
            schema=schema,
            console=cl,
        )

    if create_indices:
        create_indices_on_table(
            database_uri,
            table_name,
            list(hats.schema.model.database.indices),
            schema=schema,
            console=cl,
        )


def _write_pixel_to_database(
    pixel_data: tuple[int, int],
    dataset_path: pathlib.Path,
    database_uri: str,
    schema: str,
    table_name: str,
    columns: list[str],
    database_names: Mapping[str, str],
    load_hats_columns: bool,
    chunk_size: int = 1_000_000,
) -> None:
    """Writes a single pixel to the database. This is used for multiprocessing."""

    norder, npix = pixel_data

    data = prepare_pixel_frame(
        get_pixel_path(dataset_path, norder, npix),
        norder,
        npix,
        database_names,
        load_hats_columns=load_hats_columns,
    ).select(columns)

    # Write in batches to avoid loading the whole pixel into memory at once.
    for df in data.collect_batches(chunk_size=chunk_size):
        df.write_database(
            table_name=f"{schema}.{table_name}",
            connection=database_uri,
            if_table_exists="append",
            engine="adbc",
        )


def rich_status(
    console: Console,
    message: str,
    spinner: str = "bouncingBar",
    spinner_style="blue",
) -> Status:
    """Returns a custom status context manager for the console."""

    return console.status(message, spinner=spinner, spinner_style=spinner_style)


def function_to_composed(func: str) -> sql.Composed:
    """Converts a function call string to a psycopg ``Composed`` object."""

    _, sql = _import_psycopg()

    match = re.match(r"(\w+)\((.*)\)", func)
    if not match:
        raise ValueError(f"Invalid function call: {func}")

    func_name, args_str = match.groups()
    args = [arg.strip() for arg in args_str.split(",") if arg.strip()]

    return sql.Composed(
        [
            sql.Identifier(func_name),
            sql.SQL("("),
            sql.SQL(", ").join(sql.Identifier(arg) for arg in args),
            sql.SQL(")"),
        ]
    )


def create_primary_key_on_table(
    database_uri: str,
    table_name: str,
    primary_key: str | list[str],
    schema: str = "public",
    console: Console | None = None,
) -> None:
    """Creates a primary key on a table.

    Parameters
    ----------
    database_uri
        The URI of the database to connect to.
    table_name
        The name of the table.
    primary_key
        The column or list of columns to use as primary key.
    schema
        The schema of the table.
    console
        The console to use to output messages. If `None`, messages are not shown.

    """

    psycopg, sql = _import_psycopg()

    cl = console or Console(quiet=True)
    tbl_qual = f"{schema}.{table_name}"

    pk_columns = [primary_key] if isinstance(primary_key, str) else primary_key
    pk_str = ", ".join(pk_columns)

    with (
        Timer() as timer,
        rich_status(cl, f"Creating PK on [blue]{tbl_qual} ({pk_str})[/] ..."),
        psycopg.connect(database_uri) as conn,
        conn.cursor() as cursor,
    ):
        cursor.execute(
            sql.SQL("ALTER TABLE {} ADD PRIMARY KEY ({})").format(
                sql.Identifier(schema, table_name),
                sql.SQL(", ").join(sql.Identifier(col) for col in pk_columns),
            )
        )

    cl.print(
        f"[green][✔][/] Created PK on [blue]{tbl_qual}[/] "
        f"in {timer.elapsed:,.1f} seconds."
    )


def create_indices_on_table(
    database_uri: str,
    table_name: str,
    indices: list[str | list[str]],
    schema: str = "public",
    console: Console | None = None,
) -> None:
    """Creates indices on a table.

    Parameters
    ----------
    database_uri
        The URI of the database to connect to.
    table_name
        The name of the table.
    indices
        A list of indices to create. Each index can be a column name, a list of
        column names for a multi-column index, or a function call such as
        ``q3c_ang2ipix(ra, dec)``.
    schema
        The schema of the table.
    console
        The console to use to output messages. If `None`, messages are not shown.

    """

    if len(indices) == 0:
        return

    psycopg, sql = _import_psycopg()

    cl = console or Console(quiet=True)
    tbl_qual = f"{schema}.{table_name}"

    with (
        Timer() as timer,
        rich_status(cl, f"Creating indices on [blue]{tbl_qual}[/] ..."),
        psycopg.connect(database_uri) as conn,
        conn.cursor() as cursor,
    ):
        for index in indices:
            # Depending on the type of index (list of columns, single column, or
            # function), we need to create the appropriate SQL object.
            if isinstance(index, list):
                columns = sql.SQL(", ").join(sql.Identifier(col) for col in index)
            elif "(" in index:
                columns = function_to_composed(index)
            else:
                columns = sql.Identifier(index)

            with rich_status(cl, f"Creating index [blue]{index}[/] ..."):
                cursor.execute(
                    sql.SQL("CREATE INDEX ON {} ({})").format(
                        sql.Identifier(schema, table_name),
                        columns,
                    )
                )

    cl.print(
        f"[green][✔][/] Created indices on [blue]{tbl_qual}[/] "
        f"in {timer.elapsed:,.1f} seconds."
    )
