# hex-strat

Simulated Catan games → a tested data pipeline → a model that recommends opening settlement placements, measured by a bot's win rate against baseline bots.

Games are simulated with [Catanatron](https://github.com/bcollazo/catanatron), an open-source engine. This project is not affiliated with the board game's publisher.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Tested on Python 3.13 with Catanatron 3.2.1. The PyPI package is the core engine only; it has no `catanatron-play` CLI, so hexstrat drives games through the Python API.

## Simulate games

```bash
.venv/bin/python -m hexstrat.simulate --games 100 --seed 42 --lineup R,W,R,R --out data/raw
```

Bots: `R` = random, `W` = weighted random. Seat order is shuffled per game. Each run writes:

- `moves_<run_id>.parquet`: one row per move, with the acting player's state just before it.
- `board_tiles_<run_id>.parquet`: one row per (game, node, adjacent land tile). The board is reshuffled every game, so a node id alone says nothing about a spot.
- `board_ports_<run_id>.parquet`: one row per (game, port node).
- `run_<run_id>.json`: run record with lineup, seed, game count, Catanatron version, date and wins per bot.

| Column | Meaning |
| --- | --- |
| `run_id`, `game_id`, `turn`, `move_index` | Where the move sits |
| `player`, `seat` | Acting color and seat (0 = first) |
| `action_type`, `action_value` | The move; value is JSON (node id, edge, trade, …) |
| `is_initial_build` | True for the opening placement phase |
| `res_wood` … `res_ore`, `settlements`, `cities`, `points`, `dev_cards` | Acting player's state before the move |
| `won`, `game_finished` | Training label; false for games that hit the turn limit |

100 games take about 2 seconds and give about 87,000 move rows.

## End-to-end slice

One thin path from simulation to a bot that plays, run from the repo root:

```bash
.venv/bin/python -m hexstrat.simulate --games 1000 --seed 42 --out data/raw   # ~18 s
.venv/bin/python -m hexstrat.load                                             # Parquet -> DuckDB raw schema (full refresh; --run-id loads one run)
(cd dbt && ../.venv/bin/dbt build --profiles-dir .)                            # models + tests
.venv/bin/python -m hexstrat.model                                            # train, report held-out metrics
.venv/bin/python -m hexstrat.bot --games 2000 --opponents R --model artifacts/placement_model.joblib   # win rate with 95% CI
```

| Stage | What it does |
| --- | --- |
| `hexstrat.load` | Loads raw files into `warehouse/hexstrat.duckdb`, schema `raw` |
| `stg_*` (dbt) | Typed staging views over raw tables; `stg_moves` also cleans faulty input (see Data quality) |
| `int_node_features` (dbt) | Per game and node: total pips, distinct resources, pips per resource, port |
| `fct_opening_placements` (dbt) | One row per opening settlement in finished games, with its features and `won` |
| `fct_player_openings` (dbt) | One row per player per finished game: both settlements as a pair (total and weaker spot's pips, pips per resource, resources covered, ports, seat) |
| `hexstrat.model` | Gradient-boosted trees on the pairs, picked over logistic regression by cross-validation; train/test split by `game_id` |
| `hexstrat.bot` | `PairModelBot`: picks its two opening settlements as the best-scoring pair, plays randomly afterwards |
| `hexstrat.scorer` | The earlier baseline: smoothed win rate by (pips, distinct resources) for one spot at a time; `--scorer` runs it in the bot |

The bot computes features in Python (`hexstrat/features.py`, `hexstrat/model.py`) while training data computes them in SQL. `tests/test_features.py` and `tests/test_model.py` run dbt and check both agree, for single spots and for pairs.

### Placement model results (10,000 simulated games, seed 42)

**Why pairs:** the two opening settlements work together. Among random-bot players, a pair that covers all five resources won 65% of games; a pair on a single resource, 1%.

**Training rows:** random-bot players only. The bot plays randomly after its opening, so they're the population it belongs to; the weighted-random bot wins 44% of games wherever it settles, which would teach the model about the bot rather than the spots.

**Offline**, on the same 6,135 held-out player-games (2,045 games) for both:

| | AUC | Log loss |
| --- | --- | --- |
| Pair model (gradient boosting) | **0.827** | **0.365** |
| Old scorer (mean of its two spots) | 0.790 | 0.435 |
| Always predict the base rate | 0.5 | 0.478 |

Cross-validated log loss on the training games: 0.373 for gradient boosting, 0.378 for logistic regression.

**In games** (2,000 each, evaluation seed 123, both bots run the same day):

| Opponents | Pair model bot | Old scorer bot |
| --- | --- | --- |
| 3 random bots | **89.9%** (95% CI 88.5–91.1%) | 77.2% (75.3–79.0%) |
| 3 weighted-random bots | **66.5%** (64.4–68.5%) | 53.1% (50.9–55.3%) |

The intervals don't overlap against either opponent type.

**Choosing the first settlement** is the hard part: its partner isn't placed yet. The bot scores every pair of legal, non-adjacent spots in one batch (about 2,700 per decision) and takes the first spot of the best pair. That's optimistic, since opponents place in between and could take the partner. Random opponents rarely do; against stronger ones, averaging over a spot's top few partners would be safer.

### Earlier scorer results (10,000 simulated games, seed 42)

- Spot quality predicts winning: opening spots touching 13+ pips belonged to the eventual winner 50% of the time; spots touching no numbers, 4%.
- Scorer on 2,045 held-out games (trained on 7,954): AUC 0.69, log loss 0.520 vs 0.562 for always predicting 25%.
- Bot vs 3 random bots: **76.3% win rate** (95% CI 74.3–78.1%, 2,000 games).
- Same-seat control: a random player in the bot's seat, with the same game seeds, won 24.8% (95% CI 23.0–26.8%, 1,998 finished games). The bot differs from it only in its two opening settlements, so the gap comes from placement.
- Bot vs 3 weighted-random bots: **54.0%** (95% CI 51.8–56.1%, 2,000 games), still about twice chance against stronger opponents.

Simulation is seeded, but bot moves after the opening use Python's unseeded global RNG, so evaluation results vary slightly between runs.

An earlier version of these results reported 47.4% vs random bots and 23.8% vs weighted-random bots. Those runs had a bug: the scorer saved its keys with float pips (`"6.0|3"`) while the bot looked them up with integer pips (`"6|3"`), so every spot scored the same and the bot just took the first legal settlement. Fixed in `bf74c78`.

## Running on Snowflake

The same dbt project builds on Snowflake. DuckDB stays the local development target (`dev`, the default); Snowflake is the `snowflake` target.

**One-time setup in Snowflake:** an X-Small warehouse `HEXSTRAT_WH` with a 60-second auto-suspend, a database `HEXSTRAT` with a `RAW` schema, and a resource monitor capping monthly credits. dbt creates the `STAGING`, `INTERMEDIATE` and `MARTS` schemas itself.

**Authentication** is by key pair, so scripts and dbt never prompt for a password or MFA. The private key stays in `~/.snowflake/`, outside the repo, and both the loader and `dbt/profiles.yml` read these environment variables:

```bash
export SNOWFLAKE_ACCOUNT="<orgname>-<accountname>"
export SNOWFLAKE_USER="<username>"
export SNOWFLAKE_PRIVATE_KEY_PATH="$HOME/.snowflake/rsa_key.p8"
```

**Load and build:**

```bash
.venv/bin/python -m hexstrat.load_snowflake --src data/raw     # Parquet -> HEXSTRAT.RAW
(cd dbt && ../.venv/bin/dbt build --target snowflake)          # models + tests on Snowflake
```

`hexstrat.load_snowflake` uploads each table's Parquet files to an internal stage with `PUT`, creates the table from the files' schema with `INFER_SCHEMA`, and fills it with `COPY INTO`. `run_*.json` isn't loaded, since no model uses it yet.

**Result on the 10,000-game run:** the raw tables match DuckDB row for row (8,447,807 moves, 1,140,000 tile rows, 180,000 port rows), all 26 models and tests pass, and `fct_opening_placements` matches the DuckDB build exactly on row count and column totals.

Not yet in the cloud: raw files go through Snowflake's internal stage rather than Azure Blob Storage.

## Orchestration with Airflow

`dags/hexstrat_pipeline.py` runs the whole pipeline as one DAG:

```
simulate ─► load_duckdb ─► dbt_build ─► train_model ─► evaluate_bot
        └─► snowflake_enabled ─► load_snowflake ─► dbt_build_snowflake
```

| Param | Default | Meaning |
| --- | --- | --- |
| `games` | 1000 | Games to simulate in this run |
| `lineup` | `R,W,R,R` | Bots for the simulated games |
| `bot_games`, `opponents` | 500, `R` | Evaluation games for the quality gate |
| `min_ci_low` | 0.70 | The run fails if the bot's 95% CI lower end is below this (chance is 0.25; the old scorer bot won 76%) |
| `snowflake` | false | Also load and build on Snowflake; otherwise that branch is skipped |
| `raw_dir`, `db`, `model` | `data/raw`, `warehouse/hexstrat.duckdb`, `artifacts/placement_model.joblib` | Paths, relative to the repo root |

**Retries can't duplicate data.** Airflow retries failed tasks, so every task is safe to run twice:

- The run ID comes from the DAG run's `run_after` time (`20261205T213749`), so a retried task reuses it. `simulate --run-id` overwrites the same four files, and the seed is derived from the run ID with SHA-256: a retry replays the same games, while the next run gets new ones.
- `load --run-id` deletes that run's rows and inserts its files in one transaction, after checking that each table's row count for the run matches its file. A mismatch rolls the whole load back and fails the task.
- `max_active_runs=1`, since DuckDB allows one writer at a time.
- `load_snowflake` is a full refresh (`create or replace`), so it's retry-safe as is.

**Quality gate.** `evaluate_bot` runs `hexstrat.bot --min-ci-low`, which exits with status 1 when the win-rate interval's lower end is below the threshold. A retrained model that plays clearly worse than the old scorer fails the run.

**Verified** with `dags test` against a separate warehouse, 1,000 games per run: all five DuckDB tasks succeeded and both Snowflake tasks were skipped. dbt passed 26 of 26, the scorer's held-out AUC was 0.68, and the bot won 73% of 300 games against random bots. Loading the same run again left exactly the same rows (842,482 moves), and a second DAG run added a second run with its own seed. The Snowflake branch hasn't been run from Airflow yet. After the switch to the placement model, a 2,000-game run on a fresh warehouse passed dbt (34 of 34) and the gate: logistic regression won cross-validation on that smaller dataset, and the bot won 89% of 300 games.

### Setup

Airflow 3.4 runs in its own venv, `.venv-airflow`. Airflow pins hundreds of dependencies, which would clash with the pipeline's pins (dbt, pandas), so DAG tasks call the pipeline through `.venv/bin/python` instead of importing it into Airflow.

```bash
python3.13 -m venv .venv-airflow
.venv-airflow/bin/pip install -r requirements-airflow.txt     # pins Airflow against its constraints file
scripts/airflow.sh db migrate                                 # one-time: create the metadata DB
scripts/airflow.sh standalone                                 # scheduler + UI on http://localhost:8080
```

`scripts/airflow.sh` wraps the `airflow` CLI with project settings: `AIRFLOW_HOME=airflow_home/` (metadata DB, logs and config; gitignored), DAGs read from `dags/`, example DAGs off. `standalone` prints the admin password on first start. `scripts/airflow.sh dags test <dag_id>` runs a whole DAG in one process without the scheduler.

## Data quality

To check that the pipeline survives messy input, `hexstrat.inject_faults` damages a copy of a run's raw files and logs every fault it injects. The damaged copy goes through the same load and dbt steps into a second warehouse, and `notebooks/fault_report.ipynb` checks the result against the clean warehouse, using the fault log as ground truth.

```bash
.venv/bin/python -m hexstrat.inject_faults --run-id <run_id> --seed 42           # -> data/raw_faulty
cp data/raw/board_*_<run_id>.parquet data/raw/run_<run_id>.json data/raw_faulty/
.venv/bin/python -m hexstrat.load --src data/raw_faulty --db warehouse/hexstrat_faulty.duckdb
(cd dbt && HEXSTRAT_DB=../warehouse/hexstrat_faulty.duckdb ../.venv/bin/dbt build)
```

### Faults injected (10,000-game run, seed 42)

| Fault | Count | How |
| --- | --- | --- |
| Duplicate rows | 42,239 | 0.5% of move rows copied and appended |
| Missing values | 42,450 | One cell blanked in 0.5% of rows, spread over `game_id`, `move_index`, `player`, `action_type`, `points` and the five `res_*` columns |

The fault log has one row per fault: type, table, `game_id`, `move_index`, column, original value, new value and seed. The same seed reproduces the same damage.

### Detection

The original tests caught only nulls in `game_id`, `player` and `action_type`: 12,573 of 84,689 faults (15%). No test checked that a move appears once per game, so all 42,239 duplicates went unnoticed. Adding a uniqueness test on `(game_id, move_index)` and `not_null` tests on the other blanked columns made every fault type fail on the damaged warehouse while all tests still pass on the clean one.

### Cleaning in `stg_moves`

| Problem | Handling |
| --- | --- |
| Null `game_id` or `move_index` | Row dropped: it can't be placed in a game |
| Duplicate `(game_id, move_index)` | One row kept, preferring the copy with no blanked values |
| Null `player` | Filled from the same seat in the same game |
| Null `points`, `res_*` | Forward-filled from the same player's previous move; 0 on a first move |
| Null `action_type` | Set to `UNKNOWN` |

Row counts reconcile exactly with the fault log. Staging removed 50,640 rows (8,490,046 raw → 8,439,406): 42,239 duplicates plus 8,486 rows with a null key, minus 85 duplicates whose copy also had a null key. The 8,401 dropped real moves are 0.1% of the clean data.

### Fill accuracy

Share of filled cells that match the original value:

| Column | Accuracy |
| --- | --- |
| `player` | 100% |
| `points` | 97.8% |
| `res_ore` | 83.3% |
| `res_brick` | 83.2% |
| `res_sheep` | 79.7% |
| `res_wheat` | 79.4% |
| `res_wood` | 78.5% |

Seat-to-colour is fixed within a game, so `player` is exact. Points change only when a player builds, so forward-filling them is nearly always right. Resource counts change between a player's own moves (dice income, the robber, discards), so about one forward-filled resource value in five is wrong. That noise touches only the 0.25% of rows that had a resource blanked.

### What was accepted

128 player-games are missing one of their two opening settlements, because that move's `action_type` became `UNKNOWN` or its key was null and the row was dropped. No player lost both. `two_opening_settlements_per_player` reports them as a warning rather than an error. The damaged warehouse builds with 25 passing tests and that 1 warning; the clean warehouse passes all 26.

### Impact on results

Win rate by color in `fct_opening_placements`:

| Player | Clean | Damaged, then Cleaned |
| --- | --- | --- |
| BLUE (weighted random) | 44.29% | 44.29% |
| RED | 18.80% | 18.79% |
| ORANGE | 18.75% | 18.75% |
| WHITE | 18.15% | 18.15% |

Every difference is under 0.01 percentage points, so conclusions drawn from the cleaned data match the clean data.
