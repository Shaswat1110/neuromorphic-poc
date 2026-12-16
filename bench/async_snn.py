"""Asynchronous inference: no frames and no clock. Every camera event is processed when it arrives.

Each hidden neuron keeps a membrane potential and the timestamp of its last update. When an event arrives
at pixel p at time t (microseconds), the potentials leak for the time that actually elapsed and the weights
of pixel p are added. A neuron that crosses threshold spikes immediately, at that event's timestamp.
Lateral inhibition is applied at the moment of the spike. A prediction can be read at any instant.

This is a different dynamical system from the 10 ms clocked network (same STDP-trained weights), so it
gets its own linear read-out and its own accuracy number, on the same fold-0 held-out users.

    venv\\Scripts\\python.exe -m bench.async_snn
"""
import json, os, time
import numpy as np
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from bench import data, gesture

TAU_US = 14_427.0      # leak matching the clocked LIF: v halves every 10 ms
GAIN = 0.5             # the clocked LIF integrates input / tau with tau = 2
INHIB = 0.1
WINDOW_US = 500_000


@njit(cache=True)
def run_events(ts, pix, W, v, t_last, counts):
    """Feed events (sorted by time) through the layer. Mutates v and counts; returns the new clock."""
    H = W.shape[1]
    for e in range(ts.shape[0]):
        dt = ts[e] - t_last
        if dt > 0:
            k = np.exp(-dt / TAU_US)
            for h in range(H):
                v[h] *= k
            t_last = ts[e]
        row = W[pix[e]]
        fired = 0
        for h in range(H):
            v[h] += GAIN * row[h]
            if v[h] >= 1.0:
                fired += 1
        if fired:
            for h in range(H):
                if v[h] >= 1.0:
                    v[h] = 0.0
                    counts[h] += 1
                else:
                    v[h] -= INHIB * fired
    return t_last


def clip_windows(ev, W):
    """Hidden spike counts for each 500 ms of a clip, in two 250 ms halves, plus events per window."""
    t = ev["t"].astype(np.int64)
    t = t - t[0]
    pix = (ev["p"].astype(np.int64) * 16384 + ev["y"].astype(np.int64) * 128 + ev["x"].astype(np.int64))
    n = int(t[-1] // WINDOW_US)
    edges = np.searchsorted(t, np.arange(2 * n + 1) * (WINDOW_US // 2))
    feats, events, secs = [], [], 0.0
    v = np.zeros(W.shape[1], np.float32)
    clock = 0
    for k in range(n):
        halves = []
        for j in (2 * k, 2 * k + 1):
            a, b = edges[j], edges[j + 1]
            c = np.zeros(W.shape[1], np.int64)
            t0 = time.perf_counter()
            clock = run_events(t[a:b], pix[a:b], W, v, clock, c)
            secs += time.perf_counter() - t0
            halves.append(c)
        feats.append(np.log1p(np.concatenate(halves)))
        events.append(int(edges[2 * k + 2] - edges[2 * k]))
    return feats, events, secs


def main():
    W = np.load(gesture.WEIGHTS)["W1T"].astype(np.float32)
    run_events(np.zeros(1, np.int64), np.zeros(1, np.int64), W, np.zeros(W.shape[1], np.float32), 0,
               np.zeros(W.shape[1], np.int64))          # compile before timing
    recs = data.index()
    ds = data._dataset()
    y = np.array([r["label"] for r in recs]); users = np.array([r["user"] for r in recs])
    tr, te = next(iter(GroupKFold(5).split(np.zeros(len(recs)), y, users)))

    X, owner, n_events, secs = [], [], 0, 0.0
    for i in range(len(recs)):
        f, e, s = clip_windows(ds[i][0], W)
        X += f; owner += [i] * len(f); n_events += sum(e); secs += s
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(recs)} clips, {n_events / secs / 1e6:.2f} M events/s", flush=True)
    X, owner = np.array(X), np.array(owner)
    wy, wu = y[owner], users[owner]
    is_tr = np.isin(owner, tr)
    mu, sd = X[is_tr].mean(0), X[is_tr].std(0) + 1e-6
    Z = (X - mu) / sd
    Ztr, ytr, gtr = Z[is_tr], wy[is_tr], wu[is_tr]
    best_c, best = None, -1
    for c in (0.001, 0.01, 0.1):
        acc = np.mean([LogisticRegression(C=c, max_iter=400).fit(Ztr[a], ytr[a]).score(Ztr[b], ytr[b])
                       for a, b in GroupKFold(3).split(Ztr, ytr, gtr)])
        print(f"C={c}: inner accuracy {acc:.3f}", flush=True)
        if acc > best:
            best, best_c = acc, c
    clf = LogisticRegression(C=best_c, max_iter=800).fit(Ztr, ytr)
    P = clf.predict_proba(Z)
    ok = []
    for i in te:
        p = P[owner == i]
        if len(p):
            ok.append(int(p.mean(0).argmax()) == y[i])
    n_windows = len(X)
    out = dict(fold=0, test_clips=len(ok), full_clip_acc=float(np.mean(ok)),
               single_window_acc=float((P[~is_tr].argmax(1) == wy[~is_tr]).mean()),
               events=int(n_events), events_per_second=float(n_events / secs),
               microseconds_per_event=float(secs / n_events * 1e6),
               compute_ms_per_500ms=float(secs / n_windows * 1000),
               mean_events_per_500ms=float(n_events / n_windows),
               clocked_wait_ms="0-10 ms for the frame to close before an event is seen",
               threads=1)
    with open(os.path.join(data.ROOT, "results", "async_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
