import sys; sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from finance_eval import SplitSpec, chronological_split, audit
d = pd.bdate_range("2020-01-01", periods=500)
y = np.random.default_rng(0).normal(0, .01, 500)
for h, emb in [(1,0),(5,0),(5,10),(20,0),(20,30)]:
    sp = SplitSpec(horizon=h, embargo=emb)
    tr, te = chronological_split(d, sp)
    u = np.sort(d.unique()); true_gap = np.searchsorted(u, d[te].min()) - np.searchsorted(u, d[tr].max()) - 1
    r = audit(d[tr], d[te], y[te], sp).to_frame()
    row = r[r.check.str.contains("Purge")].iloc[0]
    print(f"h={h:>2} emb={emb:>2}  real gap={true_gap:>2}  audit -> pass={row['pass']}  {row['detail'][:40]}")
# and a NON-purged split (leaky) with h=1:
tr = np.arange(350); te = np.arange(350, 500)
r = audit(d[tr], d[te], y[te], SplitSpec(horizon=1)).to_frame()
print("unpurged h=1 split ->", r[r.check.str.contains("Purge")]["pass"].item())
