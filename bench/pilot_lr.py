"""Pick the STDP learning rate WITHOUT touching test users.

Uses fold 0's *training* users only: 3-way user-grouped split inside them, STDP + inhibition (variant C)
trained on the inner-train users for each candidate lr, accuracy measured on the inner-validation users.
The candidates tried and their scores are written to results/pilot_lr.json and reported in the README.
"""
import json, os, sys, time, warnings
import numpy as np, torch
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore")
from bench import data, run_eval as R
from bench.sparse_snn import init_net, calibrate_gain

torch.set_num_threads(8)
recs = data.index()
N = len(recs)
y = np.array([r["label"] for r in recs]); users = np.array([r["user"] for r in recs])
tr0, te0 = next(iter(GroupKFold(5).split(np.zeros(N), y, users)))
itr, iva = next(iter(GroupKFold(4).split(tr0, y[tr0], users[tr0])))
itr, iva = tr0[itr], tr0[iva]
assert not (set(users[itr]) & set(users[iva])) and not (set(users[tr0]) & set(users[te0]))
rng = np.random.RandomState(0)
calib = [data.load_clip(int(i)) for i in rng.permutation(itr)[:12]]
gain, _ = calibrate_gain(0, calib)
base = init_net(0, gain=gain)
idx = np.concatenate([itr, iva])
out = []
LRS = [float(a) for a in sys.argv[1:]] or [0.01, 0.1, 1.0]
prev = []
_pj = os.path.join(data.ROOT, "results", "pilot_lr.json")
if sys.argv[1:] and os.path.exists(_pj):
    prev = json.load(open(_pj))["candidates"]   # extending the grid: keep earlier candidates
for lr in LRS:
    t = time.time()
    net = base.clone()
    R.train_stdp(net, itr, lr, True, np.random.RandomState(0), 300)
    F = {}
    for i in idx:
        F[int(i)] = R.snn_features(net, data.load_clip(int(i)), True)
    Xtr = np.array([F[int(i)][0] for i in itr]); Xva = np.array([F[int(i)][0] for i in iva])
    res = R.readout(Xtr, y[itr], users[itr], Xva, y[iva], 0)
    rate = float(np.mean([F[int(i)][2] for i in idx]))
    out.append(dict(lr=lr, val_acc=res["acc"], hidden_rate=rate, w_absmax=float(net.W1T.abs().max()), secs=time.time() - t))
    print(out[-1], flush=True)
out = prev + out
best = max(out, key=lambda d: d["val_acc"])
json.dump(dict(candidates=out, chosen_lr=best["lr"], inner_val_users=sorted(set(users[iva].tolist()))),
          open(os.path.join(data.ROOT, "results", "pilot_lr.json"), "w"), indent=1)
print("chosen lr", best["lr"])
