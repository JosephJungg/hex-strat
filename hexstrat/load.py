"""Load raw simulator output into the warehouse's `raw` schema, as-is (the L in ELT).

Usage:
    python -m hexstrat.load --src data/raw --db warehouse/hexstrat.duckdb               # full refresh
    python -m hexstrat.load --src data/raw --db warehouse/hexstrat.duckdb --run-id ID   # one run

Full refresh rebuilds each table from every file in --src.

With --run-id, only that run's files are loaded: its existing rows are deleted, then
its files are inserted, all in one transaction. Loading the same run twice leaves the
same rows, so an Airflow retry can't duplicate data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from hexstrat.simulate import check_run_id

# raw table -> file name prefix; files are <prefix>_<run_id>.parquet
TABLES = {
    "moves": "moves",
    "board_tiles": "board_tiles",
    "board_ports": "board_ports",
}

# run records: wins_by_bot is stored as JSON text, since its keys depend on the lineup
# and a STRUCT column would reject runs whose lineup has different bots.
RUNS_SELECT = "select * replace (to_json(wins_by_bot)::varchar as wins_by_bot) from read_json_auto(?)"


def load(src: Path, db: Path) -> dict[str, int]:
    db.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with duckdb.connect(str(db)) as con:
        con.execute("create schema if not exists raw")
        for table, prefix in TABLES.items():
            con.execute(
                f"create or replace table raw.{table} as select * from read_parquet(?, union_by_name = true)",
                [str(src / f"{prefix}_*.parquet")],
            )
            counts[table] = con.execute(f"select count(*) from raw.{table}").fetchone()[0]
        con.execute(f"create or replace table raw.runs as {RUNS_SELECT}", [str(src / "run_*.json")])
        counts["runs"] = con.execute("select count(*) from raw.runs").fetchone()[0]
    return counts


def _migrate_wins_by_bot(con: duckdb.DuckDBPyConnection) -> None:
    """Warehouses built before 2026-12 stored wins_by_bot as a STRUCT; convert it to JSON text."""
    dtype = con.execute(
        "select data_type from information_schema.columns"
        " where table_schema = 'raw' and table_name = 'runs' and column_name = 'wins_by_bot'"
    ).fetchone()[0]
    if dtype.startswith("STRUCT"):
        con.execute("alter table raw.runs alter wins_by_bot type varchar using to_json(wins_by_bot)::varchar")


def load_run(src: Path, db: Path, run_id: str) -> dict[str, int]:
    """Replace one run's rows in every raw table. Returns that run's row count per table."""
    check_run_id(run_id)
    files = {table: src / f"{prefix}_{run_id}.parquet" for table, prefix in TABLES.items()}
    files["runs"] = src / f"run_{run_id}.json"
    missing = [str(f) for f in files.values() if not f.exists()]
    if missing:
        raise FileNotFoundError(f"run {run_id} is incomplete, missing: {missing}")

    db.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with duckdb.connect(str(db)) as con:
        con.begin()
        try:
            con.execute("create schema if not exists raw")
            for table, path in files.items():
                select = RUNS_SELECT if table == "runs" else "select * from read_parquet(?)"
                exists = con.execute(
                    "select count(*) from information_schema.tables where table_schema = 'raw' and table_name = ?",
                    [table],
                ).fetchone()[0]
                if not exists:
                    # First load: create the table with the data. Don't create it empty
                    # (`... limit 0`) and insert in the same transaction: on DuckDB 2.0.0 a
                    # large insert into a table created that way is invisible to `where`
                    # filters on this connection, so counts and deletes miss its rows.
                    con.execute(f"create table raw.{table} as {select}", [str(path)])
                    continue
                if table == "runs":
                    _migrate_wins_by_bot(con)
                con.execute(f"delete from raw.{table} where run_id = ?", [run_id])
                con.execute(f"insert into raw.{table} by name {select}", [str(path)])
            # Reconcile before committing: the run's rows in each table must match its file
            # exactly, or the whole load rolls back and the task fails instead of passing quietly.
            for table, path in files.items():
                reader = "read_json_auto" if table == "runs" else "read_parquet"
                in_file = con.execute(f"select count(*) from {reader}(?)", [str(path)]).fetchone()[0]
                loaded = con.execute(f"select count(*) from raw.{table} where run_id = ?", [run_id]).fetchone()[0]
                if loaded != in_file:
                    raise RuntimeError(f"raw.{table}: {loaded:,} rows for run {run_id}, file has {in_file:,}")
                counts[table] = loaded
            con.commit()
        except Exception:
            con.rollback()
            raise
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("data/raw"))
    parser.add_argument("--db", type=Path, default=Path("warehouse/hexstrat.duckdb"))
    parser.add_argument("--run-id", default=None, help="load only this run (delete + insert); default: full refresh")
    args = parser.parse_args()
    if args.run_id:
        for table, n in load_run(args.src, args.db, args.run_id).items():
            print(f"raw.{table}: {n:,} rows for run {args.run_id}")
    else:
        for table, n in load(args.src, args.db).items():
            print(f"raw.{table}: {n:,} rows")


if __name__ == "__main__":
    main()
