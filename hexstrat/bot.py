"""Bots that pick their opening settlements with a learned model and play randomly otherwise.

Usage:
    python -m hexstrat.bot --games 2000 --opponents R --model artifacts/placement_model.joblib
    python -m hexstrat.bot --games 2000 --opponents R --scorer artifacts/placement_scorer.json

--model uses PairModelBot (hexstrat.model, judges both settlements as a pair); --scorer
uses the older PlacementBot (one spot at a time). Give one or the other.

Reports the bot's win rate with a 95% confidence interval. With 4 players, chance is 25%.

Quality gate: with --min-ci-low X, exits with status 1 if the lower end of the 95%
interval is below X, so a pipeline (Airflow) run fails instead of shipping a bad scorer.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from catanatron import ActionType, Color, Game, Player, RandomPlayer
from catanatron.models.board import STATIC_GRAPH
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.state_functions import get_player_buildings

from hexstrat import model as placement_model
from hexstrat.features import node_features
from hexstrat.scorer import PlacementScorer

OPPONENTS = {"R": RandomPlayer, "W": WeightedRandomPlayer}


class PlacementBot(Player):
    def __init__(self, color: Color, scorer: PlacementScorer):
        super().__init__(color)
        self.scorer = scorer

    def decide(self, game, playable_actions):
        if game.state.is_initial_build_phase:
            settlements = [a for a in playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT]
            if settlements:
                catan_map = game.state.board.map

                def score(action):
                    f = node_features(catan_map, action.value)
                    return self.scorer.score(f["pips"], f["n_resources"])

                return max(settlements, key=score)
        return random.choice(playable_actions)


class PairModelBot(Player):
    """Picks opening settlements as a pair with the placement model, then plays randomly.

    Second settlement: the first is already on the board, so score every legal spot
    paired with it and take the best.

    First settlement: its partner isn't chosen yet. Each candidate is valued by the best
    pair it could still form with a legal second spot (not the same node or a neighbour),
    then the best candidate is taken. This is optimistic: opponents place between our two
    settlements and may take that partner. Against random opponents that rarely happens;
    against stronger ones, averaging over the top few partners would be the safer choice.
    """

    def __init__(self, color: Color, model):
        super().__init__(color)
        self.model = model

    def decide(self, game, playable_actions):
        if game.state.is_initial_build_phase:
            settlements = [a for a in playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT]
            if settlements:
                nodes = [a.value for a in settlements]
                best = self.pick(game, nodes)
                return next(a for a in settlements if a.value == best)
        return random.choice(playable_actions)

    def pick(self, game, nodes: list[int]) -> int:
        catan_map = game.state.board.map
        seat = game.state.color_to_index[self.color]
        candidates = placement_model.node_matrix(catan_map, nodes)
        placed = get_player_buildings(game.state, self.color, "SETTLEMENT")
        if placed:
            first = placement_model.node_matrix(catan_map, placed[:1])
            pairs = placement_model.pair_matrix(np.repeat(first, len(nodes), axis=0), candidates, seat)
            return nodes[int(np.argmax(self.model.predict_proba(pairs)[:, 1]))]

        # Every (first, second) pair of distinct, non-adjacent legal spots, scored in one batch.
        i, j = np.nonzero(_compatible(nodes))
        if len(i) == 0:  # can't happen on a fresh board; fall back to the single best spot
            return nodes[int(np.argmax(candidates[:, 0]))]
        probs = self.model.predict_proba(placement_model.pair_matrix(candidates[i], candidates[j], seat))[:, 1]
        value = np.full(len(nodes), -np.inf)
        np.maximum.at(value, i, probs)
        return nodes[int(np.argmax(value))]


def _compatible(nodes: list[int]) -> np.ndarray:
    """ok[a, b]: nodes[a] and nodes[b] can both hold our settlements (distinct, not adjacent)."""
    index = {n: k for k, n in enumerate(nodes)}
    ok = ~np.eye(len(nodes), dtype=bool)
    for a, n in enumerate(nodes):
        for neighbour in STATIC_GRAPH.neighbors(n):
            if neighbour in index:
                ok[a, index[neighbour]] = False
    return ok


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = wins / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def evaluate(make_bot, games: int, opponent: str, seed: int) -> dict:
    """make_bot(color) -> the bot under test. Plays `games` games against 3 opponents of one type."""
    rng = random.Random(seed)
    colors = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]
    wins = finished = 0
    for _ in range(games):
        players = [make_bot(colors[0])] + [OPPONENTS[opponent](c) for c in colors[1:]]
        winner = Game(players, seed=rng.randrange(2**31)).play()
        if winner is not None:
            finished += 1
            wins += winner == colors[0]
    low, high = wilson_interval(wins, finished)
    return {
        "opponents": f"3x {OPPONENTS[opponent].__name__}",
        "games_finished": finished,
        "bot_wins": wins,
        "win_rate": round(wins / finished, 4),
        "ci95": [round(low, 4), round(high, 4)],
        "chance": 0.25,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--opponents", choices=sorted(OPPONENTS), default="R")
    parser.add_argument("--seed", type=int, default=123)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--model", type=Path, help="placement model (hexstrat.model): PairModelBot")
    policy.add_argument("--scorer", type=Path, help="placement scorer (hexstrat.scorer): PlacementBot")
    parser.add_argument("--min-ci-low", type=float, default=None, help="fail if the CI's lower end is below this")
    args = parser.parse_args()
    if args.model:
        model = placement_model.load(args.model)
        make_bot = lambda color: PairModelBot(color, model)  # noqa: E731
    else:
        scorer = PlacementScorer.load(args.scorer)
        make_bot = lambda color: PlacementBot(color, scorer)  # noqa: E731
    result = evaluate(make_bot, args.games, args.opponents, args.seed)
    print(json.dumps(result, indent=2))
    if args.min_ci_low is not None and not passes_gate(result, args.min_ci_low):
        print(f"FAIL: CI lower end {result['ci95'][0]} < required {args.min_ci_low}", file=sys.stderr)
        sys.exit(1)


def passes_gate(result: dict, min_ci_low: float) -> bool:
    return result["ci95"][0] >= min_ci_low


if __name__ == "__main__":
    main()
