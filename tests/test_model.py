"""The placement model: training/serving feature parity, the bot's pair search, artifact checks."""

import os
import shutil
import subprocess
import sys
from itertools import permutations
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import pytest
from catanatron import Color, Game, RandomPlayer
from catanatron.models.board import STATIC_GRAPH
from catanatron.state_functions import get_player_buildings

from hexstrat import model as pm
from hexstrat.bot import PairModelBot
from hexstrat.features import RESOURCES, node_features
from hexstrat.load import load_run
from hexstrat.simulate import simulate

REPO = Path(__file__).resolve().parents[1]
DBT = Path(sys.executable).parent / "dbt"
NODE_COLS = ["pips", *[f"pips_{r.lower()}" for r in RESOURCES]]


def test_pair_features_match_dbt(tmp_path):
    """pair_matrix (bot, Python) must build the same features as fct_player_openings (training, SQL)."""
    src, db = tmp_path / "raw", tmp_path / "wh.duckdb"
    simulate(4, 3, ["R", "W", "R", "R"], src, run_id="parity")
    load_run(src, db, "parity")
    project = tmp_path / "dbt"
    shutil.copytree(REPO / "dbt", project, ignore=shutil.ignore_patterns("target", "logs", "dbt_packages"))
    subprocess.run(
        [str(DBT), "run", "--select", "+fct_player_openings", "--profiles-dir", ".", "--quiet"],
        cwd=project,
        env={**os.environ, "HEXSTRAT_DB": str(db)},
        check=True,
    )
    with duckdb.connect(str(db), read_only=True) as con:
        spots = con.sql("select * from marts.fct_opening_placements order by game_id, player, placement_number").df()
        sql = con.sql("select * from marts.fct_player_openings").df().set_index(["game_id", "player"])

    checked = 0
    for (game_id, player), g in spots.groupby(["game_id", "player"]):
        if len(g) != 2:
            continue
        nodes = np.column_stack([g[NODE_COLS].to_numpy(float), g["port_resource"].notna().to_numpy(float)])
        py = pm.pair_matrix(nodes[:1], nodes[1:], g["seat"].iloc[0])[0]
        expected = sql.loc[(game_id, player), pm.FEATURES].to_numpy(float)
        np.testing.assert_array_equal(py, expected, err_msg=f"{game_id} {player}")
        checked += 1
    assert checked >= 4 * 4 - 2


class ResourceCountModel:
    """Stand-in model: prefers pairs covering more resources, then more pips. Deterministic."""

    def predict_proba(self, X):
        cols = {name: X[:, k] for k, name in enumerate(pm.FEATURES)}
        score = cols["n_resources"] * 100 + cols["pips_total"]
        p = score / (score.max() + 1)
        return np.column_stack([1 - p, p])


def _score(catan_map, a, b):
    rows = pm.node_matrix(catan_map, [a, b])
    return ResourceCountModel().predict_proba(pm.pair_matrix(rows[:1], rows[1:], 0))[0, 1]


def _game_at_bot_turn(seed=5):
    bot = PairModelBot(Color.RED, ResourceCountModel())
    game = Game([bot] + [RandomPlayer(c) for c in (Color.BLUE, Color.WHITE, Color.ORANGE)], seed=seed)
    while game.state.current_color() != Color.RED:
        game.play_tick()
    return bot, game


def test_first_pick_is_the_best_pairs_first_half():
    bot, game = _game_at_bot_turn()
    legal = [a.value for a in game.state.playable_actions]
    choice = bot.pick(game, legal)
    catan_map = game.state.board.map
    # Brute force, independent of the bot's vectorised search.
    best = max(
        (_score(catan_map, a, b), a)
        for a, b in permutations(legal, 2)
        if b not in STATIC_GRAPH.neighbors(a)
    )
    assert _score(catan_map, choice, max(
        (b for b in legal if b != choice and b not in STATIC_GRAPH.neighbors(choice)),
        key=lambda b: _score(catan_map, choice, b),
    )) == best[0]


def test_bot_plays_legal_openings_and_finishes_a_game():
    bot, game = _game_at_bot_turn(seed=11)
    while game.state.is_initial_build_phase:
        game.play_tick()
    first, second = get_player_buildings(game.state, Color.RED, "SETTLEMENT")
    assert second not in STATIC_GRAPH.neighbors(first)
    game.play()  # rest of the game is random play; it must not crash


def test_model_learns_that_resource_coverage_wins():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame(rng.integers(0, 10, size=(n, len(pm.FEATURES))), columns=pm.FEATURES)
    df["n_resources"] = rng.integers(1, 6, size=n)
    df["won"] = rng.random(n) < df["n_resources"] / 6
    model = pm.CANDIDATES["logistic_regression"]().fit(df[pm.FEATURES].to_numpy(float), df["won"])
    low, high = df[pm.FEATURES].iloc[[0, 0]].to_numpy(float)
    low[pm.FEATURES.index("n_resources")], high[pm.FEATURES.index("n_resources")] = 1, 5
    p_low, p_high = model.predict_proba(np.array([low, high]))[:, 1]
    assert p_high > p_low


def test_load_rejects_a_model_trained_on_other_features(tmp_path):
    path = tmp_path / "m.joblib"
    joblib.dump({"model": ResourceCountModel(), "features": ["pips"], "metrics": {}}, path)
    with pytest.raises(ValueError, match="features"):
        pm.load(path)
