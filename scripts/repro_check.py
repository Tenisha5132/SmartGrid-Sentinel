import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import scripts.revision_common as rc
data = rc.load_data()
m, _, _ = rc.train_fedavg(data["splits"], 10, 3, exponent=1.0, seed=42)
risk = np.concatenate([1 - rc.predict_proba(m, data["splits"][c]["test"]["X"])[:, 0] for c in rc.CLIENTS])
y = np.concatenate([data["splits"][c]["test"]["y"] for c in rc.CLIENTS])
b = rc.metric_block(y, (risk > 0.5).astype(np.int64), risk)
print("original train_fedavg, seed 42: attack recall =", b["per_class"]["Attack"]["recall"])
