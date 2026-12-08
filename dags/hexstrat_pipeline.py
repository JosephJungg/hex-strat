"""hex-strat pipeline: simulate games, load, build with dbt, retrain the placement model, gate on bot win rate.

    simulate ─► load_duckdb ─► dbt_build ─► train_model ─► evaluate_bot
            └─► snowflake_enabled ─► load_snowflake ─► dbt_build_snowflake   (param: snowflake)

Every task shells out to the pipeline's own venv (.venv/bin/python); Airflow runs in
.venv-airflow, so the two sets of dependency pins never meet.

Retry safety: the run ID comes from the DAG run (its run_after time), so a retried
task reuses it. simulate then overwrites the same files with the same games (seed
derived from the run ID), and load_duckdb deletes and re-inserts that run's rows.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.python import ShortCircuitOperator
from airflow.sdk import DAG, Param

REPO = Path(__file__).resolve().parents[1]
PY = ".venv/bin/python"

# Same for every retry of a DAG run; only letters and digits, so safe in file names.
RUN_ID = "{{ dag_run.run_after | ts_nodash }}"

# Values reach the shell as environment variables, never pasted into the command,
# so a param like "data/raw; rm -rf ~" stays a (bad) path instead of a command.
ENV = {
    "REPO": str(REPO),
    "RUN_ID": RUN_ID,
    "GAMES": "{{ params.games }}",
    "LINEUP": "{{ params.lineup }}",
    "RAW_DIR": "{{ params.raw_dir }}",
    "DB": "{{ params.db }}",
    "MODEL": "{{ params.model }}",
    "BOT_GAMES": "{{ params.bot_games }}",
    "OPPONENTS": "{{ params.opponents }}",
    "MIN_CI_LOW": "{{ params.min_ci_low }}",
}


def bash(task_id: str, command: str) -> BashOperator:
    # append_env keeps PATH and the SNOWFLAKE_* variables from the Airflow process.
    return BashOperator(task_id=task_id, bash_command=command, cwd=str(REPO), env=ENV, append_env=True)


def snowflake_enabled(params: dict) -> bool:
    return bool(params["snowflake"])


with DAG(
    dag_id="hexstrat_pipeline",
    doc_md=__doc__,
    schedule=None,  # triggered by hand for now; set e.g. "@daily" to run on a schedule
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,  # DuckDB allows one writer at a time
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    params={
        "games": Param(1000, type="integer", minimum=1, description="games to simulate"),
        "lineup": Param("R,W,R,R", type="string", pattern=r"^[RW](,[RW]){3}$"),
        "raw_dir": Param("data/raw", type="string", description="relative to the repo root"),
        "db": Param("warehouse/hexstrat.duckdb", type="string", description="relative to the repo root"),
        "model": Param("artifacts/placement_model.joblib", type="string"),
        "bot_games": Param(500, type="integer", minimum=50, description="evaluation games for the gate"),
        "opponents": Param("R", enum=["R", "W"]),
        # The old one-spot scorer won 76.3% against random bots; 0.70 fails a model that
        # falls clearly below it. Lower it when trying the DAG on a small warehouse.
        "min_ci_low": Param(0.70, type="number", minimum=0, maximum=1,
                            description="fail if the bot's 95% CI lower end is below this (chance = 0.25)"),
        "snowflake": Param(False, type="boolean", description="also load and build on Snowflake"),
    },
    tags=["hexstrat"],
) as dag:
    simulate = bash(
        "simulate",
        f'{PY} -m hexstrat.simulate --games "$GAMES" --lineup "$LINEUP" --out "$RAW_DIR" --run-id "$RUN_ID"',
    )
    load_duckdb = bash(
        "load_duckdb",
        f'{PY} -m hexstrat.load --src "$RAW_DIR" --db "$DB" --run-id "$RUN_ID"',
    )
    # dbt runs from dbt/, so hand it an absolute warehouse path.
    dbt_build = bash(
        "dbt_build",
        'case "$DB" in /*) ABS_DB="$DB" ;; *) ABS_DB="$REPO/$DB" ;; esac; '
        'cd dbt && HEXSTRAT_DB="$ABS_DB" ../.venv/bin/dbt build --profiles-dir .',
    )
    train_model = bash(
        "train_model",
        f'{PY} -m hexstrat.model --db "$DB" --out "$MODEL"',
    )
    evaluate_bot = bash(
        "evaluate_bot",
        f'{PY} -m hexstrat.bot --games "$BOT_GAMES" --opponents "$OPPONENTS" '
        '--model "$MODEL" --min-ci-low "$MIN_CI_LOW"',
    )

    check_snowflake = ShortCircuitOperator(task_id="snowflake_enabled", python_callable=snowflake_enabled)
    # Full refresh of every file in RAW_DIR (create or replace), so it's retry-safe too.
    load_snowflake = bash("load_snowflake", f'{PY} -m hexstrat.load_snowflake --src "$RAW_DIR"')
    # Own target path so it can't clash with the DuckDB build's dbt/target running in parallel.
    dbt_build_snowflake = bash(
        "dbt_build_snowflake",
        "cd dbt && ../.venv/bin/dbt build --target snowflake --profiles-dir . --target-path target/snowflake",
    )

    simulate >> load_duckdb >> dbt_build >> train_model >> evaluate_bot
    simulate >> check_snowflake >> load_snowflake >> dbt_build_snowflake
