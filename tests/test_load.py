import duckdb
import pandas as pd
import pytest

from hexstrat.load import load, load_run
from hexstrat.simulate import simulate


def _counts(db):
    with duckdb.connect(str(db)) as con:
        return {
            t: con.execute(f"select count(*) from raw.{t}").fetchone()[0]
            for t in ("moves", "board_tiles", "board_ports", "runs")
        }


def test_loading_a_run_twice_is_idempotent(tmp_path):
    src, db = tmp_path / "raw", tmp_path / "wh.duckdb"
    simulate(2, 1, ["R", "W", "R", "R"], src, run_id="run_a")
    load_run(src, db, "run_a")
    once = _counts(db)
    load_run(src, db, "run_a")
    assert _counts(db) == once
    assert once["runs"] == 1 and once["moves"] > 0


def test_runs_accumulate_and_match_full_refresh(tmp_path):
    src = tmp_path / "raw"
    simulate(2, 1, ["R", "W", "R", "R"], src, run_id="run_a")
    simulate(2, 2, ["R", "R", "R", "R"], src, run_id="run_b")  # different bots in wins_by_bot
    load_run(src, tmp_path / "inc.duckdb", "run_a")
    load_run(src, tmp_path / "inc.duckdb", "run_b")
    load(src, tmp_path / "full.duckdb")
    assert _counts(tmp_path / "inc.duckdb") == _counts(tmp_path / "full.duckdb")


def test_retry_after_rerun_replaces_rows(tmp_path):
    src, db = tmp_path / "raw", tmp_path / "wh.duckdb"
    simulate(3, 1, ["R", "W", "R", "R"], src, run_id="run_a")
    load_run(src, db, "run_a")
    simulate(1, 1, ["R", "W", "R", "R"], src, run_id="run_a")  # rerun overwrote the files
    load_run(src, db, "run_a")
    with duckdb.connect(str(db)) as con:
        assert con.execute("select count(distinct game_id) from raw.moves").fetchone()[0] == 1


def test_missing_files_fail_before_touching_the_warehouse(tmp_path):
    src, db = tmp_path / "raw", tmp_path / "wh.duckdb"
    simulate(1, 1, ["R", "W", "R", "R"], src, run_id="run_a")
    (src / "board_ports_run_a.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        load_run(src, db, "run_a")
    assert not db.exists()


def test_migrates_old_struct_runs_table(tmp_path):
    src, db = tmp_path / "raw", tmp_path / "wh.duckdb"
    simulate(1, 1, ["R", "W", "R", "R"], src, run_id="old")
    with duckdb.connect(str(db)) as con:  # schema written by the pre-Airflow full refresh
        con.execute("create schema raw")
        con.execute("create table raw.runs as select * from read_json_auto(?)", [str(src / "run_old.json")])
    simulate(1, 2, ["R", "R", "R", "R"], src, run_id="new")
    load_run(src, db, "new")
    with duckdb.connect(str(db)) as con:
        rows = dict(con.execute("select run_id, wins_by_bot from raw.runs").fetchall())
    assert set(rows) == {"old", "new"} and all(isinstance(v, str) for v in rows.values())


def test_row_count_mismatch_rolls_back(tmp_path, monkeypatch):
    src, db = tmp_path / "raw", tmp_path / "wh.duckdb"
    simulate(1, 1, ["R", "W", "R", "R"], src, run_id="run_a")
    load_run(src, db, "run_a")
    before = _counts(db)
    # A file whose rows carry another run's ID: the insert succeeds but reconciliation can't.
    moves = src / "moves_run_a.parquet"
    df = pd.read_parquet(moves)
    df["run_id"] = "someone_else"
    df.to_parquet(moves, index=False)
    with pytest.raises(RuntimeError, match="raw.moves"):
        load_run(src, db, "run_a")
    assert _counts(db) == before  # nothing from the failed load was committed
