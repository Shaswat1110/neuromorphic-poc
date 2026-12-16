"""Record REAL per-window telemetry for the static replay demo (docs/demo/data.js).

Runs the trained network (fold 0, seed 0, STDP + inhibition weights, frozen) over one real clip per
gesture class taken from users that were held out of that fold's training, window by window
(50 steps = 500 ms), through both the dense reference path and the event-driven path on the same
input, and stores what was measured. Nothing is simulated or random: each number is a measurement
from this machine. Run on an otherwise idle machine, after bench.report.

    venv\\Scripts\\python.exe -m bench.record_demo
"""
import base64, json, os, sys, time, platform
import numpy as np
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snn_core import ShallowSNN
from bench import data, gesture
from bench.efficiency import Win
from bench.sparse_snn import H, C, N_PIX

CLASS_NAMES = gesture.CLASS_NAMES
FRAME_STEPS = 3   # 30 ms of events per displayed frame


def event_frames(cl, n_steps):
    """Events for display: per 30 ms frame, one uint16 per active pixel (bits 0-13 position, bit 15 polarity)."""
    sizes, chunks = [], []
    for t0 in range(0, n_steps, FRAME_STEPS):
        a, b = cl.off[t0], cl.off[min(t0 + FRAME_STEPS, n_steps)]
        acc = np.bincount(cl.pix[a:b], weights=cl.cnt[a:b], minlength=N_PIX).reshape(2, -1)
        pos = np.flatnonzero(acc.sum(0))
        code = pos.astype(np.uint16) | ((acc[1, pos] >= acc[0, pos]).astype(np.uint16) << 15)
        sizes.append(len(code)); chunks.append(code)
    raw = np.concatenate(chunks).astype("<u2").tobytes()
    return dict(sizes=sizes, data=base64.b64encode(raw).decode())


def load_conv():
    """The convolutional SNN from bench.train_conv (fold 0), on the CPU."""
    from bench.train_conv import build
    net = build()
    net.load_state_dict(torch.load(os.path.join(data.ROOT, "results", "cache", "conv_f0.pt"), map_location="cpu", weights_only=True))
    return net.eval()


@torch.no_grad()
def conv_window_probs(net, cl):
    """Causal predictions: after each 500 ms, classify the most recent 2 s seen so far. [windows, 11]"""
    from spikingjelly.activation_based import functional
    n = cl.T // 50
    bins = np.zeros((n * 5, 2, 32, 32), np.float32)
    for t in range(n * 50):
        a, b = cl.off[t], cl.off[t + 1]
        pix = cl.pix[a:b]
        np.add.at(bins[t // 10], (pix // 16384, pix % 16384 // 128 // 4, pix % 128 // 4), cl.cnt[a:b])
    x = torch.from_numpy(np.log1p(np.minimum(bins, 255)))
    crops = torch.zeros(20, n, 2, 32, 32)
    for k in range(n):
        seen = x[max(0, (k + 1) * 5 - 20):(k + 1) * 5]
        crops[:len(seen), k] = seen
    functional.reset_net(net)
    return torch.softmax(net(crops).mean(0), -1).numpy()


def conv_streaming_accuracy(net, te, y):
    torch.set_num_threads(8)
    ok, by = [], {}
    for n, i in enumerate(te):
        cl = data.load_clip(int(i))
        if cl.T < 50:
            continue
        p = conv_window_probs(net, cl)
        run = p.cumsum(0).argmax(1) == y[i]
        ok.append(bool(run[-1]))
        for k in (1, 2, 4):
            by.setdefault(str(k / 2), []).append(bool(run[min(k, len(run)) - 1]))
        if (n + 1) % 50 == 0:
            print(f"conv: {n + 1}/{len(te)} clips", flush=True)
    torch.set_num_threads(1)
    return dict(fold=0, test_clips=len(ok), full_clip_acc=float(np.mean(ok)),
                acc_after_seconds={k: float(np.mean(v)) for k, v in by.items()})


def spike_frames(S1):
    """[steps, 256] spikes -> one 256-bit mask per 30 ms frame (which neurons fired), base64."""
    frames = [S1[t:t + FRAME_STEPS].any(0) for t in range(0, len(S1), FRAME_STEPS)]
    return base64.b64encode(np.packbits(np.array(frames), axis=1, bitorder="little").tobytes()).decode()


def main():
    torch.set_num_threads(1)
    recs = data.index()
    y = np.array([r["label"] for r in recs]); users = np.array([r["user"] for r in recs])
    tr, te = next(iter(GroupKFold(5).split(np.zeros(len(recs)), y, users)))
    assert not (set(users[tr]) & set(users[te]))
    net = gesture.load_net()
    readout = gesture.Readout()
    conv = load_conv()
    conv_stream = conv_streaming_accuracy(conv, te, y)
    print(conv_stream, flush=True)
    with open(os.path.join(data.ROOT, "results", "conv_streaming.json"), "w") as f:
        json.dump(conv_stream, f, indent=1)
    m = ShallowSNN()
    with torch.no_grad():
        m.fc1.weight.copy_(net.W1T.t()); m.fc1.bias.zero_()
        m.fc2.weight.zero_(); m.fc2.bias.zero_()
    clips_dir = os.path.join(data.ROOT, "docs", "demo", "clips")
    os.makedirs(clips_dir, exist_ok=True)
    dense_macs = 50 * (N_PIX * H + H * C)
    gestures, mism, tot = [], 0, 0
    for cls in range(11):
        i = int(next(j for j in te if y[j] == cls))
        cl = data.load_clip(i)
        wins, spikes = [], []
        conv_p = conv_window_probs(conv, cl)
        for k in range(cl.T // 50):
            t0 = k * 50
            w = Win(cl, t0, t0 + 50)
            x = torch.from_numpy(cl.dense_frames(t0, t0 + 50)).unsqueeze(1)
            with torch.no_grad():
                t = time.perf_counter(); s1d, s2d = m(x, apply_inhibition=True); dms = (time.perf_counter() - t) * 1000
            t = time.perf_counter(); r = net.run(w, inhibition=True, count=True, record=True); ems = (time.perf_counter() - t) * 1000
            spikes.append(r["S1"].numpy() > 0)
            mism += int((s1d[:, 0] != r["S1"]).sum()); tot += int(s1d.sum())
            wins.append(dict(spikes=int(r["n_s1"]), events=int(r["events"]),
                             sparsity=r["active_px"] / (50 * N_PIX), event_ms=round(ems, 2),
                             dense_ms=round(dms, 2), sops=int(r["events"] * H + r["n_s1"] * C),
                             dense_macs=dense_macs,
                             probs=[round(float(v), 4) for v in readout.probs(r["S1"].numpy())],
                             conv=[round(float(v), 4) for v in conv_p[k]]))
        with open(os.path.join(clips_dir, f"{cls}.js"), "w") as f:
            payload = dict(event_frames(cl, len(wins) * 50), spikes=spike_frames(np.concatenate(spikes)))
            f.write(f"window.CLIPS[{cls}] = " + json.dumps(payload) + ";\n")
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
        gestures=gestures, results=results,
        conv_streaming=conv_stream,
        streaming=json.load(open(os.path.join(data.ROOT, "results", "streaming_readout.json"))),
        conv={k: v for k, v in json.load(open(os.path.join(data.ROOT, "results", "conv_results.json"))).items() if k != "folds"})
    out = os.path.join(data.ROOT, "docs", "demo")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "data.js"), "w", encoding="utf8") as f:
        f.write("window.DEMO = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    print("wrote docs/demo/data.js", os.path.getsize(os.path.join(out, "data.js")) // 1024, "KB")


if __name__ == "__main__":
    main()
