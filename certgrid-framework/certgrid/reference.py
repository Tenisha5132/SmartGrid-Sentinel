"""A second reference for the gate that needs no day-ahead schedule.

The gate keeps its own record of verified past operation. The expected state now is the mean of the same time of day over the last DAYS days,
starting SKIP days back, so that nothing recorded during an incident is used. Loads must stay in a region around it, fitted on the training
months exactly as the schedule region is. Generators may move freely within +- r of their expected output, because dispatch changes from day to day."""
from certgrid.physics import *

DAY, DAYS, SKIP = 288, 7, 1
GEN = np.where(g.pg > 0)[0]
PURE = np.array([b for b in GEN if g.pd[b] == 0])


def reference(P):
    """Mean of the same time of day over past days, written as a plan (so that planned_load works on it)."""
    ref = np.full_like(P, np.nan)
    back = [DAY * (SKIP + d) for d in range(DAYS)]
    ref[max(back):] = np.mean([P[max(back) - b:len(P) - b] for b in back], 0)
    total = ref[:, PURE].sum(1) / (LOSS * SHARE[PURE].sum())
    load = LOSS * SHARE * total[:, None] - ref
    load[:, g.pd == 0] = 0
    load *= (total / load.sum(1))[:, None]
    return LOSS * SHARE * total[:, None] - load, total


def fit(D, r=0.3, days=None):
    """The data of load_data with the schedule replaced by the reference. r: how far each generator may move, as a share of its expected output."""
    plan, total = reference(D["P"])
    ok = ~np.isnan(plan[:, 0])
    train = D["train"][ok[D["train"]]]
    size = np.maximum(abs(planned_load(plan)) + LOSS * SHARE * total[:, None], 1e-9)
    half = 0.05 * size
    half[:, (abs(g.pd) + abs(g.pg) + g.gmax) == 0] = 0
    moves = half[-1] > 1e-3
    if r is not None:
        moves[GEN] = False
    u = ((D["P"] - plan)[:, moves] / half[:, moves])
    c = u[train].mean(0)
    V = np.linalg.eigh(np.cov((u[train] - c).T))[1]
    y = (u[train] - c) @ V
    shape = dict(moves=moves, c=c, V=V, lo=MARGIN * y.min(0) - 1e-4, hi=MARGIN * y.max(0) + 1e-4)
    blo, bhi = np.zeros(n), np.zeros(n)
    blo[moves], bhi[moves] = c + MARGIN * (u[train].min(0) - c), c + MARGIN * (u[train].max(0) - c)
    low, high = plan + blo * half - 1e-5, plan + bhi * half + 1e-5
    if r is not None:
        d = (D["P"] - plan)[:, GEN] / size[:, GEN]
        lo, hi = MARGIN * d[train].min(0), MARGIN * d[train].max(0)       # what the past shows, plus the free range
        gen = LOSS * SHARE[GEN] * total[:, None]
        low[:, GEN], high[:, GEN] = plan[:, GEN] + lo * size[:, GEN] - r * gen, plan[:, GEN] + hi * size[:, GEN] + r * gen
    return dict(plan=plan, low=low, high=high, mid=plan, half=half, shape=shape, P=D["P"], Q=D["Q"], train=train, test=D["test"])


def inside(D, idx):
    """Whether the true injections lie in the region, per moment."""
    P, k = D["P"][idx], D["shape"]
    box = ((P >= D["low"][idx]) & (P <= D["high"][idx])).all(1)
    y = ((P - D["mid"][idx])[:, k["moves"]] / D["half"][idx][:, k["moves"]] - k["c"]) @ k["V"]
    return box, ((y >= k["lo"]) & (y <= k["hi"])).all(1)


def make(Base, tag, r):
    """A Containment on the reference region. Its error limits are measured around the reference, with generators moved at random inside the free range."""
    import os, pickle
    from certgrid.paths import CACHE

    class Referenced(Base):
        def limits(self, s, N=240):
            path = CACHE / f"{tag}_{self.seed}_{'-'.join(map(str, sorted(s[0])))}.pkl"
            if not path.exists():
                keep = self.D
                if r:
                    P, rng = keep["P"].copy(), np.random.default_rng([self.seed, 6])
                    exp = LOSS * SHARE * (keep["plan"].sum(1) / (LOSS - 1))[:, None]
                    move = rng.uniform(-r, r, (len(P), len(GEN))) * exp[:, GEN]
                    move -= move.mean(1, keepdims=True)
                    P[:, GEN] += np.clip(move, -r * exp[:, GEN], r * exp[:, GEN])
                    self.D = {**keep, "P": P}
                try:
                    res = Base.__mro__[1].limits(self, s, N), self._etav[s]
                finally:
                    self.D = keep
                tmp = f"{path}.{os.getpid()}"
                with open(tmp, "wb") as f:
                    pickle.dump(res, f)
                os.replace(tmp, path)
            if s not in self._cal:
                self._cal[s], self._etav[s] = pickle.load(open(path, "rb"))
            return self._cal[s]
    return Referenced


def recovery(sc, D, r, slack):
    """The recovery scenario sc as the gate sees it without the schedule. D: data from fit(). slack: how well the reference knows the load that is off."""
    from certgrid.scenario import Scenario

    class Referenced(Scenario):
        SLACK = slack

        def limits(self, s, N=240):
            if s not in self._cal:
                keep, back = self.D, self.rng
                self.rng = np.random.default_rng([self.i, len(s[0]), len(s[1]), 8])
                if r:
                    P, rng = keep["P"].copy(), np.random.default_rng([self.i, 6])
                    exp = LOSS * SHARE * (keep["plan"][keep["train"]].sum(1) / (LOSS - 1))[:, None]
                    move = rng.uniform(-r, r, (len(exp), len(GEN))) * exp[:, GEN]
                    P[np.ix_(keep["train"], GEN)] += np.clip(move - move.mean(1, keepdims=True), -r * exp[:, GEN], r * exp[:, GEN])
                    self.D = {**keep, "P": P}
                try:
                    super().limits(s, N)
                finally:
                    self.D, self.rng = keep, back
            return self._cal[s]
    x = Referenced(D, sc.i, sc.dark, sc.start[0], np.random.default_rng(0))
    x.blocks = sc.blocks                          # the reference must offer the same steps
    return x
