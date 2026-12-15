"""User-disjoint accuracy evaluation of the (calibrated) SNN feature extractor.

Variants
  R      raw event counts, spatially pooled (no SNN)                    <- does the SNN add anything?
  A      random fixed fc1 (gain-calibrated so it spikes), no inhibition  <- what STDP must beat
  A_inh  same random weights, lateral inhibition at inference            <- isolates inhibition
  B      STDP-trained fc1, no inhibition
  C      STDP-trained fc1 + lateral inhibition (the project's configuration)

Protocol: GroupKFold over USERS. STDP (unsupervised) sees only each fold's training users.
Readout: standardised multinomial logistic regression, C picked by user-grouped CV inside the
training users only. Resumable: every (fold, seed, variant) result is stored in results/partial/.

    venv\\Scripts\\python.exe -m bench.run_eval --k 5 --seeds 0 1 2
"""
import argparse, json, os, time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bench import data
from bench.sparse_snn import H, N_PIX, STDP, calibrate_gain, init_net

ROOT = data.ROOT
PARTIAL = os.path.join(ROOT, "results", "partial")
N_SEG = 4


def segments(S1, n):
    T = S1.shape[0]
    edges = np.linspace(0, T, n + 1).astype(int)
    return np.concatenate([S1[a:b].sum(0) for a, b in zip(edges[:-1], edges[1:])])


def snn_features(net, clip, inhibition):
    r = net.run(clip, inhibition=inhibition, record=True, count=False)
    S1 = r["S1"].numpy()
    full = np.log1p(segments(S1, N_SEG))
    first = np.log1p(segments(S1[:50], 2))
    return full, first, float(S1.sum()) / (S1.shape[0] * H), (S1.sum(0) == 0).mean()


def raw_features(clip):
    """Pooled event counts: 16x16-pixel cells (8x8 grid) x 2 polarities x time segments."""
    pix = clip.pix
    pol = pix // (128 * 128)
    rem = pix % (128 * 128)
    y, x = rem // 128, rem % 128
    cell = (y // 16) * 8 + (x // 16)
    step = np.repeat(np.arange(clip.T), np.diff(clip.off))
    out = []
    for t0, t1, n in ((0, clip.T, N_SEG), (0, min(50, clip.T), 2)):
        m = (step >= t0) & (step < t1)
        seg = np.minimum(((step[m] - t0) * n) // max(t1 - t0, 1), n - 1)
        idx = (seg * 2 + pol[m]) * 64 + cell[m]
        out.append(np.log1p(np.bincount(idx, weights=clip.cnt[m], minlength=n * 2 * 64)))
    return out[0], out[1]


def readout(Xtr, ytr, gtr, Xte, yte, seed):
    best_c, best = 0.1, -1
    gkf = GroupKFold(3)
    for c in (0.003, 0.03, 0.3):
        accs = []
        for a, b in gkf.split(Xtr, ytr, gtr):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=300))
            clf.fit(Xtr[a], ytr[a])
            accs.append(clf.score(Xtr[b], ytr[b]))
        if np.mean(accs) > best:
            best, best_c = float(np.mean(accs)), c
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=500))
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return dict(acc=float((pred == yte).mean()), macro_f1=float(f1_score(yte, pred, average="macro")),
                C=best_c, inner_cv_acc=best, pred=pred.tolist())


def train_stdp(net, clips_idx, lr, inhibition, rng, n_clips):
    st = STDP(net, lr=lr)
    order = rng.permutation(clips_idx)[:n_clips]
    t = time.time()
    for i in order:
        st.reset()
        net.run(data.load_clip(int(i)), inhibition=inhibition, stdp=st)
    return time.time() - t


def extract_all(net, inhibition, n, label=""):
    F, F1, rates, silent = [], [], [], []
    for i in range(n):
        f, f1, r, s = snn_features(net, data.load_clip(i), inhibition)
        F.append(f); F1.append(f1); rates.append(r); silent.append(s)
    return np.array(F), np.array(F1), float(np.mean(rates)), float(np.mean(silent))


def save(name, obj):
    os.makedirs(PARTIAL, exist_ok=True)
    with open(os.path.join(PARTIAL, name + ".json"), "w") as f:
        json.dump(obj, f)


def done(name):
    return os.path.exists(os.path.join(PARTIAL, name + ".json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lr", type=float, default=None, help="STDP lr; default: pick by inner validation (pilot)")
    ap.add_argument("--target-rate", type=float, default=0.02)
    ap.add_argument("--stdp-clips", type=int, default=100000)
    ap.add_argument("--max-hours", type=float, default=9.0)
    ap.add_argument("--limit", type=int, default=None, help="use only first N clips (dry run)")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    t_start = time.time()
    torch.set_num_threads(8)

    recs = data.index()
    if args.limit:
        keep = np.random.RandomState(0).permutation(len(recs))[:args.limit]
        recs = [recs[i] for i in sorted(keep)]
        # the cache index is by original position, so map explicitly
        full = data.index()
        pos = {r["path"]: i for i, r in enumerate(full)}
        ids = [pos[r["path"]] for r in recs]
    else:
        ids = list(range(len(recs)))
    N = len(ids)
    y = np.array([recs[i]["label"] for i in range(N)])
    users = np.array([recs[i]["user"] for i in range(N)])
    cfg = dict(vars(args), n_clips=N, n_users=int(len(set(users))),
               chance=float(np.bincount(y).max() / N), classes=int(len(set(y))))
    save(f"{args.tag}_config", cfg)

    # Map local index -> cache id (identity unless --limit)
    global_id = np.array(ids)
    orig_load = data.load_clip
    data.load_clip = lambda i: orig_load(int(global_id[i]))

    folds = list(GroupKFold(args.k).split(np.zeros(N), y, users))
    for fi, (tr, te) in enumerate(folds):
        assert not (set(users[tr]) & set(users[te]))
        # ---------------- raw baseline (no SNN)
        name = f"{args.tag}_f{fi}_R"
        if not done(name):
            RF = [raw_features(data.load_clip(i)) for i in range(N)]
            R_full, R_first = np.array([a for a, _ in RF]), np.array([b for _, b in RF])
            res = readout(R_full[tr], y[tr], users[tr], R_full[te], y[te], 0)
            res1 = readout(R_first[tr], y[tr], users[tr], R_first[te], y[te], 0)
            save(name, dict(variant="R", fold=fi, seed=None, full=res, first500=res1,
                            test_users=sorted(set(users[te].tolist()))))
            print(f"[f{fi}] R acc={res['acc']:.3f} first500={res1['acc']:.3f}", flush=True)
        for seed in args.seeds:
            if (time.time() - t_start) / 3600 > args.max_hours:
                print("time cap reached, finalising with completed runs", flush=True)
                return
            rng = np.random.RandomState(1000 * seed + fi)
            calib = [data.load_clip(int(i)) for i in rng.permutation(tr)[:12]]   # training users only, no labels
            gain, rate0 = calibrate_gain(seed, calib, target_rate=args.target_rate)
            netA = init_net(seed, gain=gain)
            meta = dict(gain=gain, calib_rate=rate0)

            def run_variant(vname, net, inh, extra):
                name = f"{args.tag}_f{fi}_s{seed}_{vname}"
                if done(name):
                    return
                F, F1, rate, silent = extract_all(net, inh, N)
                res = readout(F[tr], y[tr], users[tr], F[te], y[te], seed)
                res1 = readout(F1[tr], y[tr], users[tr], F1[te], y[te], seed)
                w = net.W1T
                save(name, dict(variant=vname, fold=fi, seed=seed, full=res, first500=res1,
                                hidden_rate=rate, silent_frac=silent, test_users=sorted(set(users[te].tolist())),
                                w_absmax=float(w.abs().max()), w_std=float(w.std()), **meta, **extra))
                print(f"[f{fi} s{seed}] {vname:5s} acc={res['acc']:.3f} first500={res1['acc']:.3f} "
                      f"rate={rate:.4f} silent={silent:.2f}  ({(time.time()-t_start)/60:.0f} min)", flush=True)
                if vname == "C" and fi == 0 and seed == args.seeds[0]:
                    os.makedirs(os.path.join(ROOT, "results", "cache"), exist_ok=True)
                    torch.save(net.W1T, os.path.join(ROOT, "results", "cache", "W1T_C_f0_s0.pt"))

            run_variant("A", netA, False, {})
            run_variant("A_inh", netA, True, {})
            lr = args.lr or 0.1
            for vname, inh in (("B", False), ("C", True)):
                if done(f"{args.tag}_f{fi}_s{seed}_{vname}"):
                    continue
                net = netA.clone()
                dt = train_stdp(net, tr, lr, inh, np.random.RandomState(seed), args.stdp_clips)
                run_variant(vname, net, inh, dict(stdp_lr=lr, stdp_train_s=dt, stdp_clips=int(min(args.stdp_clips, len(tr)))))
    print(f"finished in {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
