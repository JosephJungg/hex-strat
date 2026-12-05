#!/usr/bin/env bash
# Run Airflow for hex-strat with project-local settings.
#
#   scripts/airflow.sh standalone                  # scheduler + API server + UI on :8080
#   scripts/airflow.sh dags list
#   scripts/airflow.sh dags test hexstrat_pipeline
#
# Airflow lives in its own venv (.venv-airflow) so its pinned dependencies
# never clash with the pipeline's (.venv). DAG tasks run pipeline code with
# .venv/bin/python, not with Airflow's interpreter.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export AIRFLOW_HOME="$REPO/airflow_home"          # metadata DB, logs, config (gitignored)
export AIRFLOW__CORE__DAGS_FOLDER="$REPO/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES     # macOS: avoids crashes in forked task processes

exec "$REPO/.venv-airflow/bin/airflow" "$@"
