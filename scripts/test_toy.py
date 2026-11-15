# Logic tests on tiny HAND-MADE arrays. Not results; they only check the code does what it claims.
import numpy as np, pandas as pd
from episode_response_eval import *

# Case 1: false alarm at t=1 keeps node isolated into the attack (clean counter resets at t=4)
y = np.array([0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0])
risk = np.array([.1,.9,.1,.1,.9,.9,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1])
r = evaluate_segment(y, risk, 0.5, 1, 1, 3, 0)
assert attack_episodes(y) == [(3,5)]
assert r["detected"]==1 and r["delays"]==[1]            # first alert inside episode at offset 1
assert r["isolations"]==1 and r["false_isolations"]==1  # one isolation, started on the false alarm
assert r["mitigated"]==1 and r["tti"]==[0]              # already isolated when episode began

# Case 2: 2-of-3 smoothing suppresses the isolated false alarm
r2 = evaluate_segment(y, risk, 0.5, 2, 3, 3, 0)
assert r2["false_isolations"]==0 and r2["isolations"]==1 and r2["detected"]==1

# Case 3: restore after 3 clean ticks, then a second, separate alarm -> second isolation
alert = np.array([1,0,0,0,0,0,1,0,0,0], bool)
iso, starts = run_response(alert, 3)
assert starts==[0,6] and iso.tolist()==[1,1,1,0,0,0,1,1,1,0]   # restored at tick 3, re-isolated at 6, restored at 9

# Case 4: contiguous segmentation of a non-contiguous test set
ts = np.array([10,11,12, 50,51, 90])
assert [len(s) for s in contiguous_segments(ts)]==[3,2,1]
print("all toy logic tests passed")
