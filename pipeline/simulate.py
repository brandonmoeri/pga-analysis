"""
Monte Carlo tournament simulation, turning the course fit model's predicted
strokes gained into made-cut, top-10 and win probabilities that are consistent
across a field: win probabilities sum to one, top-10s to ten (a little more,
because ties count), and nobody's win probability exceeds their top-10 one.

Each player's strokes gained in round r of an event is

    s_ir = mu_i + u_i + e_ir,    u_i ~ N(0, tau^2),  e_ir ~ N(0, sigma^2)

where mu_i is the course fit model's prediction, u_i the player's deviation for
the whole event (including the model's own error) and e_ir round-to-round noise.
Totals are rounded to whole strokes, so ties happen as they do in real events.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

N_ROUNDS = 4
CUT_AFTER = 2
TOP_N = 10
DEFAULT_SIMS = 10_000


@dataclass(frozen=True)
class SimParams:
    tau: float
    sigma: float


@dataclass
class EventSims:
    """Per-player probabilities, plus the per-sim thresholds that ``outsider_probs`` reuses."""

    make_cut: np.ndarray
    top_10: np.ndarray
    win: np.ndarray
    # Per sim, computed without the weakest entrant (the one an outsider replaces):
    cut_line: np.ndarray   # an outsider makes the cut with a 2-round total at or below this
    top_line: np.ndarray   # ... and finishes top 10 with a final total at or below this
    best: np.ndarray       # best final total among the others
    n_best: np.ndarray     # how many others share it


def _draws(rng: np.random.Generator, n_sims: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Standard normal draws: one event deviation per player, one per round."""
    return rng.standard_normal((n_sims, n)), rng.standard_normal((n_sims, n, N_ROUNDS))


def _strokes(mu: np.ndarray, z_event: np.ndarray, z_round: np.ndarray, params: SimParams) -> tuple[np.ndarray, np.ndarray]:
    """2-round and 4-round totals in whole strokes relative to the field (lower is better)."""
    sg = mu[None, :, None] + params.tau * z_event[:, :, None] + params.sigma * z_round
    cum = np.cumsum(sg, axis=2)
    return np.round(-cum[:, :, CUT_AFTER - 1]), np.round(-cum[:, :, -1])


def _kth_smallest(x: np.ndarray, k: int) -> np.ndarray:
    """k-th smallest value of each row (1-based), or +inf if a row has fewer than k values."""
    if k > x.shape[1]:
        return np.full(x.shape[0], np.inf)
    return np.partition(x, k - 1, axis=1)[:, k - 1]


def _finish(mid: np.ndarray, final: np.ndarray, cut_size: Optional[int]) -> np.ndarray:
    """Final totals with players who missed the cut set to +inf."""
    if cut_size is None:
        return final
    line = _kth_smallest(mid, cut_size)
    return np.where(mid <= line[:, None], final, np.inf)


def simulate_event(
    mu: np.ndarray,
    params: SimParams,
    cut_size: Optional[int] = 65,
    n_sims: int = DEFAULT_SIMS,
    seed: int = 0,
    draws: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> EventSims:
    """
    Simulate one event ``n_sims`` times.

    ``cut_size``: the top ``cut_size`` and ties after two rounds play on; None for no cut.
    ``draws``: standard normal draws from ``_draws`` to reuse (common random numbers
    when comparing parameters); drawn from ``seed`` when omitted.
    """
    mu = np.asarray(mu, dtype=float)
    n = len(mu)
    z_event, z_round = draws if draws is not None else _draws(np.random.default_rng(seed), n_sims, n)
    mid, final = _strokes(mu, z_event, z_round, params)
    fin = _finish(mid, final, cut_size)

    made = np.isfinite(fin)
    # Fewer than ten may make the cut, and then the 10th-best total is +inf, like a missed cut.
    top = made & (fin <= _kth_smallest(fin, TOP_N)[:, None])
    best = fin.min(axis=1, keepdims=True)
    leaders = fin == best
    # A tie for the lead goes to a playoff: each tied player wins it equally often.
    win = leaders / leaders.sum(axis=1, keepdims=True)

    # Thresholds for an outsider who takes the weakest entrant's place.
    weakest = int(np.argmin(mu))
    others_mid = np.delete(mid, weakest, axis=1)
    others_fin = np.delete(fin, weakest, axis=1)
    cut_line = (np.full(len(mid), np.inf) if cut_size is None
                else _kth_smallest(others_mid, cut_size))
    others_best = others_fin.min(axis=1, initial=np.inf)

    return EventSims(
        make_cut=made.mean(axis=0),
        top_10=top.mean(axis=0),
        win=win.mean(axis=0),
        cut_line=cut_line,
        # An outsider in the top 10 has fewer than ten others strictly ahead.
        top_line=_kth_smallest(others_fin, TOP_N),
        best=others_best,
        n_best=(others_fin == others_best[:, None]).sum(axis=1),
    )


def outsider_probs(sims: EventSims, mu: np.ndarray, params: SimParams, seed: int = 1) -> dict[str, np.ndarray]:
    """
    Probabilities for players outside the field, each as if they had replaced
    its weakest entrant, using the other entrants' simulated results.

    Exact for the cut. For top 10 and win it ignores the outsider bumping one
    other player out of the cut, which moves the others by at most one place.
    """
    mu = np.asarray(mu, dtype=float)
    n_sims = len(sims.best)
    z_event, z_round = _draws(np.random.default_rng(seed), n_sims, len(mu))
    mid, final = _strokes(mu, z_event, z_round, params)
    made = mid <= sims.cut_line[:, None]
    top = made & (final <= sims.top_line[:, None])
    best = sims.best[:, None]
    win = np.where(made & (final < best), 1.0, 0.0) + np.where(made & (final == best), 1 / (sims.n_best[:, None] + 1), 0.0)
    return {"make_cut": made.mean(axis=0), "top_10": top.mean(axis=0), "win": win.mean(axis=0)}
