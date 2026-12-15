"""Aggregate results/partial/*.json into results/results.json, results/results.md and a confusion matrix.

    venv\\Scripts\\python.exe -m bench.report [--tag main] [--update-readme]
"""
import argparse, glob, json, os
import numpy as np
from bench import data

ROOT = data.ROOT
NAMES = {
    "R": "Raw pooled event counts (no SNN)",
    "A": "SNN, random fixed weights",
    "A_inh": "SNN, random weights + lateral inhibition",
    "B": "SNN, STDP-trained",
    "C": "SNN, STDP-trained + lateral inhibition",
}
ORDER = ["R", "A", "A_inh", "B", "C"]


def load(tag):
    runs = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "partial", f"{tag}_f*_*.json"))):
        d = json.load(open(p))
        if "variant" in d:
            runs.append(d)
    cfg = json.load(open(os.path.join(ROOT, "results", "partial", f"{tag}_config.json")))
    return cfg, runs


def per_fold(runs, variant, key):
    by = {}
    for r in runs:
        if r["variant"] == variant:
            by.setdefault(r["fold"], []).append(r[key]["acc"])
    return {f: float(np.mean(v)) for f, v in by.items()}


def ms(xs):
    xs = np.array(list(xs))
    return float(xs.mean()), float(xs.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--update-readme", action="store_true")
    args = ap.parse_args()
    cfg, runs = load(args.tag)
    chance = cfg["chance"]
    summary = {}
    for v in ORDER:
        full, first = per_fold(runs, v, "full"), per_fold(runs, v, "first500")
        if not full:
            continue
        rs = [r for r in runs if r["variant"] == v]
        seeds = sorted({r["seed"] for r in rs if r["seed"] is not None})
        summary[v] = dict(
            name=NAMES[v], folds=sorted(full), seeds=seeds,
            acc_full_mean=ms(full.values())[0], acc_full_std=ms(full.values())[1],
            acc_first500_mean=ms(first.values())[0], acc_first500_std=ms(first.values())[1],
            f1_macro_mean=float(np.mean([r["full"]["macro_f1"] for r in rs])),
            per_fold_full={str(k): v for k, v in full.items()},
            hidden_rate_mean=float(np.mean([r["hidden_rate"] for r in rs])) if "hidden_rate" in rs[0] else None,
            silent_neuron_frac_mean=float(np.mean([r["silent_frac"] for r in rs])) if "silent_frac" in rs[0] else None,
        )
    paired = {}
    for a, b in (("C", "A"), ("B", "A"), ("C", "B"), ("C", "A_inh"), ("C", "R"), ("B", "R"), ("A", "R")):
        if a in summary and b in summary:
            fa, fb = per_fold(runs, a, "full"), per_fold(runs, b, "full")
            ks = sorted(set(fa) & set(fb))
            d = [fa[k] - fb[k] for k in ks]
            paired[f"{a}-{b}"] = dict(mean_diff=float(np.mean(d)), std_diff=float(np.std(d)),
                                      folds_a_better=int(sum(x > 0 for x in d)), n_folds=len(d))
    eff = None
    ep = os.path.join(ROOT, "results", "efficiency.json")
    if os.path.exists(ep):
        eff = json.load(open(ep))
    out = dict(config=cfg, chance=chance, summary=summary, paired_fold_differences=paired, efficiency=eff,
               pilot_lr=json.load(open(os.path.join(ROOT, "results", "pilot_lr.json")))
               if os.path.exists(os.path.join(ROOT, "results", "pilot_lr.json")) else None)
    json.dump(out, open(os.path.join(ROOT, "results", "results.json"), "w"), indent=1)

    # ---------- confusion matrix for variant C (pooled over folds, seed 0)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        recs = data.index()
        users = np.array([r["user"] for r in recs]); y = np.array([r["label"] for r in recs])
        cm = np.zeros((11, 11), int)
        for r in runs:
            if r["variant"] == "C" and r["seed"] == 0:
                te = [i for i in range(len(recs)) if users[i] in set(r["test_users"])]
                for t, p in zip(y[te], r["full"]["pred"]):
                    cm[t, p] += 1
        if cm.sum():
            fig, ax = plt.subplots(figsize=(5.2, 4.6))
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            ax.set_xlabel("predicted class"); ax.set_ylabel("true class")
            ax.set_title("STDP + inhibition, held-out users (pooled folds)", fontsize=9)
            fig.tight_layout()
            os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
            fig.savefig(os.path.join(ROOT, "docs", "confusion_C.png"), dpi=130)
    except Exception as e:  # plotting is optional
        print("confusion matrix skipped:", e)

    # ---------- markdown
    L = []
    k = len(next(iter(summary.values()))["folds"]) if summary else 0
    L.append(f"**Accuracy on users never seen in training** ({k}-fold, users held out together, "
             f"{cfg['n_users']} users, {cfg['n_clips']} clips, chance = {chance*100:.0f}%). "
             "Mean ± std across folds; SNN rows also average over seeds "
             f"{summary.get('C', {}).get('seeds', [])}.")
    L.append("")
    L.append("| Model | Full clip | First 500 ms only |")
    L.append("|---|---|---|")
    for v in ORDER:
        if v in summary:
            s = summary[v]
            L.append(f"| {s['name']} | {s['acc_full_mean']*100:.1f}% ± {s['acc_full_std']*100:.1f} | "
                     f"{s['acc_first500_mean']*100:.1f}% ± {s['acc_first500_std']*100:.1f} |")
    L.append("")
    if paired:
        L.append("Paired per-fold differences (same held-out users): " + "; ".join(
            f"{k.replace('-', ' vs ')}: {v['mean_diff']*100:+.1f} pts (better in {v['folds_a_better']}/{v['n_folds']} folds)"
            for k, v in paired.items()) + ".")
        L.append("")
    if eff:
        o, t1, t8, e = eff["ops_per_window"], eff["threads_1"], eff["threads_8"], eff["energy_estimate_uJ_per_window"]
        L.append(f"**Efficiency per 500 ms window** ({eff['n_windows']} random real windows, weights: {eff['weights']}).")
        L.append("")
        L.append("| Measure | Dense (original path) | Event-driven (this work) |")
        L.append("|---|---|---|")
        L.append(f"| Input pixels active | all {2*128*128:,} read every step | {o['active_pixel_fraction_mean']*100:.2f}% on average |")
        L.append(f"| Synaptic operations | {o['dense_macs']/1e6:.0f} M (multiply-accumulate) | {o['event_sops_mean']/1e6:.2f} M (accumulate only), **{o['op_reduction_x']:.0f}x fewer** |")
        L.append(f"| CPU time, 1 thread (median / p95) | {t1['dense_ms_median']:.1f} / {t1['dense_ms_p95']:.1f} ms | {t1['event_ms_median']:.1f} / {t1['event_ms_p95']:.1f} ms ({t1['speedup_median']:.1f}x) |")
        L.append(f"| CPU time, 8 threads (median / p95) | {t8['dense_ms_median']:.1f} / {t8['dense_ms_p95']:.1f} ms | {t8['event_ms_median']:.1f} / {t8['event_ms_p95']:.1f} ms ({t8['speedup_median']:.1f}x) |")
        L.append(f"| Real-time factor, 1 thread (compute / 500 ms) | {t1['real_time_factor_dense']:.3f} | {t1['real_time_factor_event']:.3f} |")
        L.append(f"| Energy estimate* | {e['dense']:.0f} µJ | {e['event_driven']:.1f} µJ ({e['ratio_x']:.0f}x) |")
        L.append("")
        L.append(f"*Estimate from operation counts with 45 nm literature constants (multiply-accumulate {e['constants_pJ']['MAC']} pJ, "
                 f"accumulate {e['constants_pJ']['AC']} pJ). Memory access is not included and nothing was measured on hardware. "
                 f"Dense and event-driven spike trains agreed (mismatching entries: {t1['spike_mismatches']} of {t1['hidden_spikes_compared']} hidden spikes, 1 thread).")
    md = "\n".join(L)
    open(os.path.join(ROOT, "results", "results.md"), "w", encoding="utf8").write(md)
    print(md)
    if args.update_readme:
        p = os.path.join(ROOT, "README.md")
        s = open(p, encoding="utf8").read()
        a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
        assert a in s and b in s, "README markers missing"
        s = s[:s.index(a) + len(a)] + "\n" + md + "\n" + s[s.index(b):]
        open(p, "w", encoding="utf8").write(s)


if __name__ == "__main__":
    main()
