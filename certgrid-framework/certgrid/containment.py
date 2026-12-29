"""Containment: the Defender proposes opening lines on the running grid."""
import os
import pickle

from certgrid.gate import *
from certgrid.paths import CACHE

OPEN = [("open", int(k)) for k in LINES]


class Containment(Scenario):
    """The grid at one moment, nothing dark, no load off. State = (open lines, nothing). Steps open one more line."""

    def __init__(self, data, seed, i):
        super().__init__(data, i, (), (), np.random.default_rng([seed, 5]))
        self.seed, self.start = seed, (frozenset(), frozenset())

    @staticmethod
    def step(s, a):
        return s[0] | {a[1]}, s[1]

    def left(self, s):
        return [a for a in OPEN if a[1] not in s[0] and connected(s[0] | {a[1]})]

    def limits(self, s, N=240):
        """The limits depend on the layout only, not on the moment, so they are measured once and kept."""
        path = CACHE / f"{self.seed}_{'-'.join(map(str, sorted(s[0])))}.pkl"
        if not os.path.exists(path):
            CACHE.mkdir(parents=True, exist_ok=True)
            r = super().limits(s, N), self._etav[s]
            with open(f"{path}.{os.getpid()}", "wb") as f:
                pickle.dump(r, f)
            os.replace(f"{path}.{os.getpid()}", path)
        if s not in self._cal:
            self._cal[s], self._etav[s] = pickle.load(open(path, "rb"))
        return self._cal[s]
