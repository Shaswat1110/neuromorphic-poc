"""Record REAL per-window telemetry for the static replay demo (docs/demo/data.js).

Runs the trained network (fold 0, seed 0, STDP + inhibition weights, frozen) over one real clip per
gesture class taken from users that were held out of that fold's training, window by window
(50 steps = 500 ms), through both the dense reference path and the event-driven path on the same
input, and stores what was measured. Nothing is simulated or random: each number is a measurement
from this machine. Run on an otherwise idle machine, after bench.report.

    venv\\Scripts\\python.exe -m bench.record_demo
"""
import json, os, sys, time, platform
import numpy as np
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snn_core import ShallowSNN
from bench import data
from bench.efficiency import Win
from bench.sparse_snn import Net, H, C, N_PIX

CLASS_NAMES = ["hand clapping", "right hand wave", "left hand wave", "right arm clockwise",
               "right arm counter-clockwise", "left arm clockwise", "left arm counter-clockwise",
               "arm roll", "air drums", "air guitar", "other gestures"]


def main():
    torch.set_num_threads(1)
    recs = data.index()
    y = np.array([r["label"] for r in recs]); users = np.array([r["user"] for r in recs])
    tr, te = next(iter(GroupKFold(5).split(np.zeros(len(recs)), y, users)))
    assert not (set(users[tr]) & set(users[te]))
    W1T = torch.load(os.path.join(data.ROOT, "results", "cache", "W1T_C_f0_s0.pt"))
    m = ShallowSNN()
    with torch.no_grad():
        m.fc1.weight.copy_(W1T.t()); m.fc1.bias.zero_()
    net = Net(m.fc1.weight, m.fc1.bias, m.fc2.weight, m.fc2.bias)
    dense_macs = 50 * (N_PIX * H + H * C)
    gestures, mism, tot = [], 0, 0
    for cls in range(11):
        i = int(next(j for j in te if y[j] == cls))
        cl = data.load_clip(i)
        wins = []
        for k in range(cl.T // 50):
            t0 = k * 50
            w = Win(cl, t0, t0 + 50)
            x = torch.from_numpy(cl.dense_frames(t0, t0 + 50)).unsqueeze(1)
            with torch.no_grad():
                t = time.perf_counter(); s1d, s2d = m(x, apply_inhibition=True); dms = (time.perf_counter() - t) * 1000
            t = time.perf_counter(); r = net.run(w, inhibition=True, count=True, record=True); ems = (time.perf_counter() - t) * 1000
            mism += int((s1d[:, 0] != r["S1"]).sum()); tot += int(s1d.sum())
            wins.append(dict(spikes=int(r["n_s1"]), events=int(r["events"]),
                             sparsity=r["active_px"] / (50 * N_PIX), event_ms=round(ems, 2),
                             dense_ms=round(dms, 2), sops=int(r["events"] * H + r["n_s1"] * C),
                             dense_macs=dense_macs))
        gestures.append(dict(label=cls, name=CLASS_NAMES[cls], user=int(users[i]),
                             clip_index=i, windows=wins))
        print(cls, CLASS_NAMES[cls], "user", users[i], len(wins), "windows", flush=True)
    results = None
    rp = os.path.join(data.ROOT, "results", "results.json")
    if os.path.exists(rp):
        results = json.load(open(rp))
        for s in results["summary"].values():
            s.pop("per_fold_full", None)
        results.get("config", {}).pop("tag", None)
    payload = dict(
        recorded=dict(when=time.strftime("%Y-%m-%d %H:%M"), machine=platform.processor() or platform.machine(),
                      os=platform.platform(), torch=torch.__version__, threads=1, device="cpu",
                      weights="STDP + lateral inhibition, fold 0 / seed 0, frozen (trained on users not in these clips)",
                      dense_vs_event_spike_mismatches=mism, hidden_spikes_compared=tot,
                      note="Every number was measured on this machine on real DVSGesture clips; this page only replays them."),
        gestures=gestures, results=results)
    out = os.path.join(data.ROOT, "docs", "demo")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "data.js"), "w", encoding="utf8") as f:
        f.write("window.DEMO = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    print("wrote docs/demo/data.js", os.path.getsize(os.path.join(out, "data.js")) // 1024, "KB")


if __name__ == "__main__":
    main()
