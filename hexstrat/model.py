"""Placement model: predicts whether a player wins from their pair of opening settlements.

Usage:
    python -m hexstrat.model --db warehouse/hexstrat.duckdb --out artifacts/placement_model.joblib

Trains on marts.fct_player_openings (one row per player per game, both settlements
together), keeping only random-bot players: the bot plays randomly after its opening,
so random players are the population it belongs to. The weighted-random bot wins far
more often wherever it settles, which would teach the model about the bot, not the spot.

Two candidates, a logistic regression and gradient-boosted trees, are compared by
cross-validation on the training games (folds grouped by game). The winner is refit on
all training games and scored on held-out games, next to the old PlacementScorer on the
same rows. The split is the scorer's is_test_game, so the comparison is like for like.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hexstrat.features import RESOURCES, node_features
from hexstrat.scorer import PlacementScorer, is_test_game

FEATURES = [
    "pips_total",
    "pips_min",
    *[f"pips_{r.lower()}" for r in RESOURCES],
    "n_resources",
    "n_ports",
    "seat",
]

# Simulator colour order: lineup[i] is the bot type of COLORS[i] (see hexstrat.simulate).
COLORS = ["RED", "BLUE", "WHITE", "ORANGE"]


# ---------- features shared by training and the bot ----------

# Per node: [pips, pips_wood, pips_brick, pips_sheep, pips_wheat, pips_ore, has_port]
def node_matrix(catan_map, node_ids) -> np.ndarray:
    rows = []
    for node_id in node_ids:
        f = node_features(catan_map, node_id)
        rows.append([f["pips"], *(f[f"pips_{r.lower()}"] for r in RESOURCES), f["port_resource"] is not None])
    return np.array(rows, dtype=float).reshape(-1, 2 + len(RESOURCES))


def pair_matrix(a: np.ndarray, b: np.ndarray, seat: np.ndarray | int) -> np.ndarray:
    """Pair features (columns in FEATURES order) for rows a[i] + b[i] of node_matrix output.

    Must match dbt/models/marts/fct_player_openings.sql; tests/test_model.py checks they agree.
    """
    res = a[:, 1:6] + b[:, 1:6]
    seat = np.broadcast_to(np.asarray(seat, dtype=float), (len(a),))
    return np.column_stack(
        [
            a[:, 0] + b[:, 0],  # pips_total
            np.minimum(a[:, 0], b[:, 0]),  # pips_min
            res,  # pips per resource
            (res > 0).sum(axis=1),  # n_resources
            a[:, 6] + b[:, 6],  # n_ports
            seat,
        ]
    )


# ---------- training ----------

CANDIDATES = {
    "logistic_regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "gradient_boosting": lambda: HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0
    ),
}


def load_training_data(db: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random-bot player pairs, plus their single-settlement rows for the old scorer."""
    with duckdb.connect(str(db), read_only=True) as con:
        pairs = con.sql(
            "select f.*, r.lineup from marts.fct_player_openings f join raw.runs r using (run_id)"
        ).df()
        singles = con.sql(
            "select game_id, player, pips, n_resources, won from marts.fct_opening_placements"
        ).df()
    pairs["bot"] = [lineup[COLORS.index(p)] for lineup, p in zip(pairs["lineup"], pairs["player"])]
    pairs = pairs[pairs["bot"] == "R"].drop(columns=["lineup", "bot"]).reset_index(drop=True)
    pairs["won"] = pairs["won"].astype(int)
    pairs["test"] = pairs["game_id"].map(is_test_game)
    singles["pips"] = singles["pips"].astype(int)
    singles["test"] = singles["game_id"].map(is_test_game)
    return pairs, singles


def _old_scorer_on_pairs(singles: pd.DataFrame, test_pairs: pd.DataFrame) -> np.ndarray:
    """The previous scorer, trained the way it always was, scoring a pair as the mean of its two spots."""
    scorer = PlacementScorer.fit(singles[~singles["test"]])
    s = singles[singles["test"]].copy()
    s["score"] = [scorer.score(p, n) for p, n in zip(s["pips"], s["n_resources"])]
    per_pair = s.groupby(["game_id", "player"])["score"].mean()
    return per_pair.loc[list(zip(test_pairs["game_id"], test_pairs["player"]))].to_numpy()


def train(db: Path) -> tuple[object, dict]:
    pairs, singles = load_training_data(db)
    train_df, test_df = pairs[~pairs["test"]], pairs[pairs["test"]]
    X_train, y_train = train_df[FEATURES].to_numpy(float), train_df["won"].to_numpy()
    X_test, y_test = test_df[FEATURES].to_numpy(float), test_df["won"].to_numpy()

    cv = GroupKFold(n_splits=5)
    cv_log_loss = {
        name: -cross_val_score(
            make(), X_train, y_train, groups=train_df["game_id"], cv=cv, scoring="neg_log_loss"
        ).mean()
        for name, make in CANDIDATES.items()
    }
    chosen = min(cv_log_loss, key=cv_log_loss.get)
    model = CANDIDATES[chosen]().fit(X_train, y_train)

    p_model = model.predict_proba(X_test)[:, 1]
    p_old = _old_scorer_on_pairs(singles, test_df)
    base = np.full(len(y_test), y_train.mean())
    metrics = {
        "rows": "random-bot players, one row per player per finished game",
        "train_games": int(train_df["game_id"].nunique()),
        "test_games": int(test_df["game_id"].nunique()),
        "test_rows": int(len(test_df)),
        "cv_log_loss": {k: round(v, 4) for k, v in cv_log_loss.items()},
        "chosen": chosen,
        "test": {
            "model": {"auc": round(roc_auc_score(y_test, p_model), 4), "log_loss": round(log_loss(y_test, p_model), 4)},
            "old_scorer": {"auc": round(roc_auc_score(y_test, p_old), 4), "log_loss": round(log_loss(y_test, p_old), 4)},
            "base_rate": {"auc": 0.5, "log_loss": round(log_loss(y_test, base), 4)},
        },
    }
    return model, metrics


def save(model, metrics: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "metrics": metrics}, out)
    out.with_suffix(".json").write_text(json.dumps(metrics, indent=2))


def load(path: Path):
    """Load a model saved by save(). joblib unpickles: only load artifacts this project wrote."""
    bundle = joblib.load(path)
    if bundle["features"] != FEATURES:
        raise ValueError(f"{path} was trained on features {bundle['features']}, code expects {FEATURES}")
    return bundle["model"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=Path("warehouse/hexstrat.duckdb"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/placement_model.joblib"))
    args = parser.parse_args()
    model, metrics = train(args.db)
    save(model, metrics, args.out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
