"""Tests for the tournament simulation, on synthetic fields."""

import numpy as np
import pytest

from pipeline.simulate import SimParams, outsider_probs, simulate_event

PARAMS = SimParams(tau=0.8, sigma=3.0)


@pytest.fixture
def mu():
    return np.random.default_rng(0).normal(0, 1, 140)


def test_probabilities_add_up_across_the_field(mu):
    sims = simulate_event(mu, PARAMS, cut_size=65, n_sims=4_000)

    assert sims.win.sum() == pytest.approx(1, abs=1e-9)
    # Ties count, so a little over ten finish top 10 and a few over the cut size play the weekend.
    assert 10 <= sims.top_10.sum() <= 12
    assert 65 <= sims.make_cut.sum() <= 75
    assert (sims.win <= sims.top_10 + 1e-12).all()
    assert (sims.top_10 <= sims.make_cut + 1e-12).all()


def test_no_cut_means_everyone_plays_four_rounds(mu):
    sims = simulate_event(mu, PARAMS, cut_size=None, n_sims=1_000)
    assert (sims.make_cut == 1).all()
    assert sims.win.sum() == pytest.approx(1)


def test_better_players_have_better_chances():
    sims = simulate_event(np.array([2.0, 0.0, -2.0] + [0.0] * 60), PARAMS, cut_size=30, n_sims=4_000)
    for probs in (sims.make_cut, sims.top_10, sims.win):
        assert probs[0] > probs[1] > probs[2]


def test_same_seed_same_result(mu):
    a = simulate_event(mu, PARAMS, n_sims=500, seed=7)
    b = simulate_event(mu, PARAMS, n_sims=500, seed=7)
    assert np.array_equal(a.win, b.win) and np.array_equal(a.make_cut, b.make_cut)


def test_outsider_like_the_weakest_entrant_gets_its_chances(mu):
    mu = mu.copy()
    mu[0] = 2.5  # a contender, so top-10 and win chances are big enough to compare
    sims = simulate_event(mu, PARAMS, cut_size=65, n_sims=20_000)
    weakest = int(np.argmin(mu))

    out = outsider_probs(sims, np.array([mu[weakest], mu[0]]), PARAMS)

    assert out["make_cut"][0] == pytest.approx(sims.make_cut[weakest], abs=0.02)
    assert out["make_cut"][1] == pytest.approx(sims.make_cut[0], abs=0.02)
    assert out["top_10"][1] == pytest.approx(sims.top_10[0], abs=0.02)
    assert out["win"][1] == pytest.approx(sims.win[0], abs=0.01)
    for name in ("make_cut", "top_10", "win"):
        assert ((0 <= out[name]) & (out[name] <= 1)).all()


def test_single_player_field():
    sims = simulate_event(np.array([0.5]), PARAMS, cut_size=65, n_sims=100)
    assert sims.win[0] == 1 and sims.top_10[0] == 1 and sims.make_cut[0] == 1
