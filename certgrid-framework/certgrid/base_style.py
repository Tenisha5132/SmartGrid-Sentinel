"""A check in the style of Wang et al. (Energies 2026, 19(10), 2420), our own version on our grid, not their code or results.
Level 1, decision agents: full AC power flow from the reported state, with line-flow and voltage limits. We add a bad-data test.
Level 2, execution agents: the sites at both ends of the switched line refuse if their own readings are outside the limits.
Level 3, collaboration agents: watch the readings after the step and fall back when an honest site sees an overload. By then the step
has been carried out, so the overload has happened. We record whether any honest, connected site would see it.
Frequency is not modelled in our grid."""
from certgrid.containment import *
from certgrid.grid import mat
from certgrid.paths import CASES, SETTINGS

BUS = mat(open(CASES / SETTINGS["file"]).read(), "bus")
VMAX, VMIN = BUS[:, 11], BUS[:, 12]
VT = 1e-3
# Our simulated grid normally runs up to 1.09 p.u., above the 1.06 of the case file. "wide" therefore allows 0.90 to 1.10.
# "strict" keeps 0.94 to 1.06, and refuses a step that breaks or worsens it, which also blocks many harmless steps.


class Style:
    def __init__(self, ck):
        self.ck = ck

    def level1(self, z, a, bdd, strict=False):
        ck, sc = self.ck, self.ck.sc
        x, res = ck.estimate(z)
        if res > bdd:
            return False
        P = ck.m.inj0 + ck.m.J @ x             # reported injections; MVAr as planned
        t, pl = sc.step(ck.s, a), sc.pl[None]
        one = {b: 1.0 for b in sc.blocks}
        now, then = sc._shed(ck.s[1], pl, one), sc._shed(t[1], pl, one)
        try:
            v0 = sc._solve(ck.s, P[None], -pl * QF + now[1])[0][0]
            vm, _, _, mva = sc._solve(t, P[None] + then[0] - now[0], -pl * QF + then[1])
        except RuntimeError:
            return False
        if not strict:
            return bool((mva[0] <= g.rate).all() and (vm[0] <= 1.1).all() and (vm[0] >= 0.9).all())
        return bool((mva[0] <= g.rate).all() and (vm[0] <= np.maximum(VMAX, v0) + VT).all() and (vm[0] >= np.minimum(VMIN, v0) - VT).all())

    def level2(self, z, a):
        if a[0] == "load":
            return True
        ends = {int(g.dom[g.F[a[1]]]), int(g.dom[g.T[a[1]]])} - set(self.ck.sc.dark)
        flow = np.r_[np.zeros(n), abs(z[n:n + L]) / g.rate, abs(z[n + L:]) / g.rate]
        return bool((flow[np.isin(OWN, list(ends))] <= 1).all())

    def accept(self, z, a, bdd, strict=False):
        return self.level1(z, a, bdd, strict) and self.level2(z, a)

    def seen(self, a, blind):
        """An overloaded line has an end at a site that is neither lying nor dark."""
        r = self.ck.sc.truth(self.ck.sc.step(self.ck.s, a))[1]
        p = lambda j: r[3 * n + j * L:3 * n + (j + 1) * L]
        over = np.where(np.maximum(np.hypot(p(0), p(2)), np.hypot(p(1), p(3))) > g.rate)[0]
        return any(int(d) not in blind for l in over for d in (g.dom[g.F[l]], g.dom[g.T[l]]))


def bdd_of(ck, N=200):
    r = np.random.default_rng(1)
    return float(np.quantile([ck.estimate(ck.sc.readings(ck.s, r))[1] for _ in range(N)], 0.99))
