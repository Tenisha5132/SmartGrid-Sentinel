"""Checks of the properties the paper claims, on small runs.  python -m pytest test_gate.py"""
import numpy as np
import pytest

from gate import TOL, compromise_sets
from run import setup

PAIRS = compromise_sets(2)


@pytest.mark.parametrize("causal,trusted", [(False, 0), (True, 0), (True, 3)])
def test_true_state_is_never_ruled_out(causal, trusted):
    g, gate, rng, theta, flow, low, high, _ = setup("case39", 0.3, 0, causal, trusted)
    z = gate.measure(theta, rng)
    for C in PAIRS:
        forged, mine = z.copy(), np.isin(gate.own, C)
        forged[mine] += rng.normal(0, 5, mine.sum())  # arbitrary lies by C
        region = gate.prep(forged, C, low, high)
        assert region is not None
        A, b, lo, hi = region
        assert (A @ theta <= b + TOL).all()
        assert (flow >= lo - TOL).all() and (flow <= hi + TOL).all()


@pytest.mark.parametrize("case,seed", [("case39", 1), ("case89pegase", 1)])
def test_wider_schedule_never_releases_more(case, seed):
    released = []
    for delta in (0.15, 0.3):
        g, gate, rng, theta, flow, low, high, lines = setup(case, delta, seed, True, 0)
        z, cache = gate.measure(theta, rng), {}
        sets = compromise_sets(1) + PAIRS[:4]
        released.append({k for k in lines if gate.certify(z, k, sets, low, high, cache)})
    assert released[1] <= released[0]


def test_hardened_meters_never_release_less():
    released = []
    for trusted in (0, 4):
        g, gate, rng, theta, flow, low, high, lines = setup("case39", 0.3, 1, True, trusted)
        z, cache = gate.measure(theta, rng), {}
        released.append({k for k in lines if gate.certify(z, k, PAIRS, low, high, cache)})
    assert released[0] <= released[1]


def test_no_unsafe_release():
    for seed in range(4):
        g, gate, rng, theta, flow, low, high, lines = setup("case39", 0.3, seed, True, 0)
        z, cache = gate.measure(theta, rng), {}
        for k in lines:
            if gate.unsafe(flow, k, 1 + 1e-5):
                assert not gate.certify(z, k, PAIRS, low, high, cache)
