"""A grid after a multi-site attack. An area is honest, dark (no readings, known) or lying (false readings, unknown).

A step closes one line or restores half of one dark area's load. Truth is always full AC power flow."""
from certgrid.physics import *


class Scenario:
    """Two dark areas, some of their lines open, all their load off. State = (open lines, restored load blocks)."""
    SLACK = 0.1                                   # load that is still off is known to this share

    def __init__(self, data, i, dark, out, rng):
        self.D, self.i, self.dark, self.rng = data, i, tuple(sorted(int(a) for a in dark)), rng
        self.pl = planned_load(data["plan"][i][None])[0]
        self.blocks = [(a, h) for a in self.dark for h in (0, 1) if self.pl[g.dom == a].sum() > 0.5]
        self.scale = {b: rng.uniform(0.9, 1.1) for b in self.blocks}   # restored load is known only to 10%
        self.start = (frozenset(int(k) for k in out), frozenset())
        self.actions = [("line", int(k)) for k in out] + [("load", b) for b in self.blocks]
        self._truth, self._cal, self._plan, self._etav = {}, {}, {}, {}

    @staticmethod
    def step(s, a):
        return (s[0] - {a[1]}, s[1]) if a[0] == "line" else (s[0], s[1] | {a[1]})

    def left(self, s):
        return [("line", k) for k in sorted(s[0])] + [("load", b) for b in self.blocks if b not in s[1]]

    def _shed(self, on, pl, scale):
        """Injection change from load that is still off. pl: (m, n); scale: per-block factors (m,)."""
        off = np.zeros_like(pl)
        for b in self.blocks:
            if b not in on:
                off[:, g.dom == b[0]] += 0.5 * np.asarray(scale[b]).reshape(-1, 1)
        d = pl * off
        return d - SHARE * d.sum(1, keepdims=True), QF * d

    def _solve(self, s, P, Q):
        with without(s[0]):
            vm, th = g.solve(P, Q, iters=25)
            r = g.readings(vm, th)
        pf, pt, qf, qt = (r[:, 3 * n + j * L:3 * n + (j + 1) * L] for j in range(4))
        return vm, th, r, np.maximum(np.hypot(pf, qf), np.hypot(pt, qt))

    def truth(self, s):
        if s not in self._truth:
            i, D = self.i, self.D
            dP, dQ = self._shed(s[1], self.pl[None], self.scale)
            try:
                vm, th, r, mva = self._solve(s, D["P"][[i]] + dP, D["Q"][[i]] + dQ)
                self._truth[s] = (th[0], r[0], float(max((mva[0] / g.rate).max(), abs(vm[0] - 1).max() / VLIM)))
            except RuntimeError:       # no AC solution: the step would collapse the grid
                self._truth[s] = (None, None, 9.0)
        return self._truth[s]

    def loading(self, s):
        """The worst of line loading over rating and voltage deviation over its limit. Above 1 the grid is not normal."""
        return self.truth(s)[2]

    def model(self, s):
        if s not in self._plan:
            self._plan[s] = self._models(s, [self.i])[0]
        return self._plan[s]

    def _models(self, s, idx):
        plan = self.D["plan"][idx]
        pl = planned_load(plan)
        one = {b: np.ones(len(idx)) for b in self.blocks}
        dP, dQ = self._shed(s[1], pl, one)
        vm, th, r, _ = self._solve(s, plan + dP, -pl * QF + dQ)
        with without(s[0]):
            return [Linear(vm[j], th[j], r[j], g.Y) for j in range(len(idx))]

    def limits(self, s, N=240):
        """Error limits for this grid layout, measured on past states: reading error, and after-step error per action."""
        if s not in self._cal:
            D, rng = self.D, self.rng
            idx = rng.choice(D["train"], N, replace=False)
            pl, sc = planned_load(D["plan"][idx]), {b: rng.uniform(1 - self.SLACK, 1 + self.SLACK, N) for b in self.blocks}

            def real(t):
                dP, dQ = self._shed(t[1], pl, sc)
                return self._solve(t, D["P"][idx] + dP, D["Q"][idx] + dQ)
            m0 = self._models(s, idx)
            _, th, r, _ = real(s)
            x = np.array([m.x(th[j]) for j, m in enumerate(m0)])
            eps = FAC * np.max([abs(r[j][COLS] - m.z0 - m.H @ x[j]) for j, m in enumerate(m0)], 0)
            eta, self._etav[s] = {}, {}
            for a in self.left(s):
                t = self.step(s, a)
                try:
                    vm, _, _, mva = real(t)
                    m1 = self._models(t, idx)
                    self.model(t)
                except RuntimeError:   # some past state has no AC solution after this step: never release it
                    eta[a], self._etav[s][a] = np.full(L, np.inf), np.full(n, np.inf)
                    continue
                e = [mva[j] - np.hypot(m1[j].flow((m0[j].J @ x[j])[NS]), m1[j].q) for j in range(N)]
                eta[a] = np.maximum(FAC * np.max(e, 0), 0) + 0.02
                ev = [abs(vm[j] - m1[j].vm - m1[j].KV @ (m0[j].J @ x[j])[NS]) for j in range(N)]
                self._etav[s][a] = FAC * np.max(ev, 0) + 5e-4
            self._cal[s] = (eps, eta)
        return self._cal[s]

    def band(self, s):
        """Allowed injections: the schedule band, moved by the load that is still off, plus 10% of that load."""
        dP, _ = self._shed(s[1], self.pl[None], {b: 1.0 for b in self.blocks})
        i, D = self.i, self.D
        return D["low"][i] + dP[0] - self.SLACK * abs(dP[0]), D["high"][i] + dP[0] + self.SLACK * abs(dP[0])

    def shape(self, s):
        """The same schedule region along the principal directions, as rows G and limits lo <= G p <= hi on injections p."""
        k, i = self.D["shape"], self.i
        m, h = k["moves"], self.D["half"][i]
        G = np.zeros((len(k["lo"]), n))
        G[:, m] = k["V"].T / h[m]
        off, slack = np.zeros(n), 0
        for b in self.blocks:
            if b not in s[1]:
                d = np.where(g.dom == b[0], 0.5 * self.pl, 0)
                d = d - SHARE * d.sum()
                off, slack = off + d, slack + self.SLACK * abs(G @ d)
        at = G @ (self.D["mid"][i] + off) + k["V"].T @ k["c"]
        return G, at + k["lo"] - slack, at + k["hi"] + slack

    def readings(self, s, rng):
        r = self.truth(s)[1]
        return (r + np.clip(rng.normal(size=len(r)), -KAP, KAP) * g.sigma)[COLS]


def draw(data, rng, pool, hard=False):
    """A random attack: two areas dark, three of their lines open. hard: some reachable recovery step overloads a line."""
    while True:
        i, dark = int(rng.choice(pool)), rng.choice(10, 2, replace=False)
        m = np.isin(g.dom, dark)
        near = [k for k in LINES if m[g.F[k]] or m[g.T[k]]]
        out = rng.choice(near, 3, replace=False)
        if planned_load(data["plan"][i][None])[0][m].sum() < 1 or not connected(set(out.tolist())):
            continue
        sc = Scenario(data, i, dark, out, rng)
        full = (frozenset(), frozenset(sc.blocks))
        if sc.loading(sc.start) > 1 or sc.loading(full) > 1:
            continue
        if hard and not any(sc.loading(s) <= 1 and sc.loading(sc.step(s, a)) > 1.02 for s in states(sc) for a in sc.left(s)):
            continue
        try:
            sc.limits(sc.start)
        except RuntimeError:
            continue
        return sc


def states(sc):
    seen, todo = {sc.start}, [sc.start]
    while todo:
        s = todo.pop()
        for a in sc.left(s):
            t = sc.step(s, a)
            if t not in seen:
                seen.add(t)
                todo.append(t)
    return seen
