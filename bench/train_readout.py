"""Train the streaming gesture read-out used by the dashboard and the replay demo.

The spiking layer is the STDP + inhibition network from fold 0 / seed 0 of bench.run_eval, frozen.
Each 500 ms window is run on its own (membranes reset, as the server does), its hidden spike counts
become features, and a logistic regression gives class probabilities for that window. The running
prediction for a clip is the mean of the window probabilities seen so far.

The read-out is fitted on fold 0's training users and scored on fold 0's held-out users only.

    venv\\Scripts\\python.exe -m bench.train_readout
"""
import json, os
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from bench import data, gesture
from bench.sparse_snn import Net


def main():
    torch.set_num_threads(8)
    os.makedirs(gesture.MODEL_DIR, exist_ok=True)
    W1T = torch.load(os.path.join(data.ROOT, "results", "cache", "W1T_C_f0_s0.pt"), weights_only=True)
    # Round to the precision that is shipped, so training sees exactly the deployed weights.
    np.savez_compressed(gesture.WEIGHTS, W1T=W1T.numpy().astype(np.float16))
    net = gesture.load_net()

    recs = data.index()
    y = np.array([r["label"] for r in recs]); users = np.array([r["user"] for r in recs])
    tr, te = next(iter(GroupKFold(5).split(np.zeros(len(recs)), y, users)))
    assert not (set(users[tr]) & set(users[te]))

    X, owner = [], []
    for i in range(len(recs)):
        cl = data.load_clip(i)
        for k in range(cl.T // 50):
            r = net.run(cl, k * 50, k * 50 + 50, inhibition=True, record=True, count=False)
            X.append(gesture.features(r["S1"].numpy())); owner.append(i)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(recs)} clips", flush=True)
    X, owner = np.array(X), np.array(owner)
    wy, wu = y[owner], users[owner]
    is_tr = np.isin(owner, tr)

    Xtr, ytr, gtr = X[is_tr], wy[is_tr], wu[is_tr]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (X - mu) / sd
    best_c, best = None, -1
    for c in (0.001, 0.01, 0.1):
        accs = []
        for a, b in GroupKFold(3).split(Xtr, ytr, gtr):
            clf = LogisticRegression(C=c, max_iter=400).fit(Z[is_tr][a], ytr[a])
            accs.append(clf.score(Z[is_tr][b], ytr[b]))
        print(f"C={c}: inner accuracy {np.mean(accs):.3f}", flush=True)
        if np.mean(accs) > best:
            best, best_c = float(np.mean(accs)), c
    clf = LogisticRegression(C=best_c, max_iter=800).fit(Z[is_tr], ytr)
    np.savez_compressed(gesture.READOUT, mu=mu.astype(np.float32), sd=sd.astype(np.float32),
                        coef=clf.coef_.astype(np.float32), intercept=clf.intercept_.astype(np.float32),
                        test_users=np.unique(users[te]))

    ro = gesture.Readout()
    P = np.array([ro.probs_from_features(f) for f in X])
    window_acc = float((P[~is_tr].argmax(1) == wy[~is_tr]).mean())
    clip_ok, by_time = [], {}
    for i in te:
        p = P[owner == i]
        if not len(p):
            continue
        run = p.cumsum(0) / np.arange(1, len(p) + 1)[:, None]
        ok = run.argmax(1) == y[i]
        clip_ok.append(bool(ok[-1]))
        for k in (1, 2, 4, 6, 10):
            by_time.setdefault(k, []).append(bool(ok[min(k, len(ok)) - 1]))
    out = dict(fold=0, seed=0, test_users=sorted(int(u) for u in set(users[te])), test_clips=len(clip_ok),
               C=best_c, single_window_acc=window_acc, full_clip_acc=float(np.mean(clip_ok)),
               acc_after_seconds={str(k / 2): float(np.mean(v)) for k, v in by_time.items()})
    with open(os.path.join(data.ROOT, "results", "streaming_readout.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
