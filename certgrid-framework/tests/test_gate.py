import pytest

from certgrid.gate import *


@pytest.fixture(scope="module")
def case():
    data, rng = load_data(0), np.random.default_rng(4)
    sc = draw(data, rng, data["test"], hard=True)
    s = next(s for s in states(sc) if sc.loading(s) <= 1 and any(1.02 < sc.loading(sc.step(s, a)) < 9 for a in sc.left(s)))
    ck = Checker(sc, s)
    return sc, s, ck, sc.readings(s, rng)


def family(sc, k=1):
    return [sc.dark + (e,) for e in range(10) if e not in sc.dark]


def test_true_state_is_in_every_region(case):
    sc, s, ck, z = case
    x = ck.m.x(sc.truth(s)[0])
    for C in family(sc):
        A, b = ck.region(z, C)
        assert (A @ x <= b + 1e-9).all()


def test_opening_and_closing_a_line_agree(case):
    sc, _, _, _ = case
    P, Q = sc.D["P"][[sc.i]], sc.D["Q"][[sc.i]]
    k = int(LINES[0])
    before = sc._solve((frozenset(), None), P, Q)[3]
    sc._solve((frozenset({k}), None), P, Q)
    assert np.allclose(before, sc._solve((frozenset(), None), P, Q)[3])     # the admittances are restored


def test_error_allowance_covers_the_true_loading(case):
    sc, s, ck, _ = case
    x = ck.m.x(sc.truth(s)[0])
    for a in sc.left(s):
        if ck.after(a) is None or sc.loading(sc.step(s, a)) >= 9:
            continue
        W, f0, q, _, _, inn = ck.after(a)
        r = sc.truth(sc.step(s, a))[1]
        pf, qf = r[3 * n:3 * n + L], r[3 * n + 2 * L:3 * n + 3 * L]
        assert (np.hypot(pf, qf) <= np.hypot(f0 + W @ x, q) + ck.eta[a] + 1e-9)[inn].all()


def test_harmful_steps_are_blocked_whatever_one_area_reports(case):
    sc, s, ck, z = case
    bad = [a for a in sc.left(s) if sc.loading(sc.step(s, a)) > 1]
    rng = np.random.default_rng(0)
    for a in bad:
        for e in [e for e in range(10) if e not in sc.dark]:
            own = np.isin(OWN, (e,))
            fakes = [z + own * rng.normal(0, 1, len(z)), z * ~own]
            lie = ck.lie(a, (e,))
            if lie is not None:
                fakes.append(z + own * lie[0])
            assert not any(ck.certify(f, a, family(sc)) for f in fakes)


def test_dark_readings_are_never_used(case):
    sc, s, ck, z = case
    junk = np.where(np.isin(OWN, sc.dark), 1e3, z)
    for a in sc.left(s):
        assert ck.certify(z, a, family(sc)) == ck.certify(junk, a, family(sc))


def test_more_suspects_never_release_more(case):
    sc, s, ck, z = case
    for a in sc.left(s):
        assert ck.certify(z, a, [sc.dark]) or not ck.certify(z, a, family(sc))


def test_quick_bound_never_changes_a_decision():
    """The gate with the quick bound and the gate that solves every linear program agree, on honest and on false readings."""
    D, rng, seen = load_data(0), np.random.default_rng(4), []
    for _ in range(2):
        sc = draw(D, rng, D["test"], hard=True)
        s = max((s for s in states(sc) if sc.loading(s) <= 1), key=lambda s: sum(sc.loading(sc.step(s, a)) > 1 for a in sc.left(s)))
        fast, slow = Checker(sc, s), Checker(sc, s)
        slow.screen = lambda z, C: (np.full((len(NS), 1), np.inf), np.zeros(1))      # sends every line to the solver
        z = sc.readings(s, rng)
        fam = [sc.dark + (e,) for e in range(10) if e not in sc.dark]
        for a in sc.left(s):
            lie = fast.lie(a, fam[0][2:])
            for y in [z] + ([z + lie[0] * np.isin(OWN, fam[0][2:])] if lie else []):
                seen.append(fast.certify(y, a, fam))
                assert seen[-1] == slow.certify(y, a, fam)
    assert True in seen and False in seen


def test_voltage_allowance_covers_the_true_voltage(case):
    sc, s, ck, _ = case
    x, seen = ck.m.x(sc.truth(s)[0]), 0
    for a in sc.left(s):
        if ck.after(a) is None or sc.loading(sc.step(s, a)) >= 9:
            continue
        V, v0, cap = ck.volt(a)
        true = sc.truth(sc.step(s, a))[1][:n]
        assert (abs(true - 1) <= abs(v0 + V @ x) + (VLIM - cap) + 1e-9).all()
        seen += 1
    assert seen


def test_gate_blocks_a_step_that_would_break_a_voltage_limit(case, monkeypatch):
    """With the limit set just inside the true voltage after the step, the gate must refuse it."""
    sc, s, ck, z = case
    a = next(a for a in sc.left(s) if ck.certify(z, a, family(sc)))
    v = abs(sc.truth(sc.step(s, a))[1][:n] - 1).max()
    W, v0, cap = ck.volt(a)
    ck._volt[a] = W, v0, cap - VLIM + v - 1e-3
    assert not ck.certify(z, a, family(sc))
    ck._volt[a] = W, v0, cap


def test_nothing_is_released_when_no_explanation_fits(case):
    """Readings that contradict each other everywhere mean an assumption is broken."""
    sc, s, ck, z = case
    a = next(a for a in sc.left(s) if ck.certify(z, a, family(sc)))
    wild = z + 3 * np.random.default_rng(0).normal(size=len(z))
    assert not ck.explained(wild, family(sc)) and not ck.certify(wild, a, family(sc))
