"""Dense vs event-driven cost on real DVSGesture windows.

For each sampled 500 ms window (50 steps of 10 ms) the *same weights* are run through
  - the original dense path (snn_core.ShallowSNN.forward), and
  - the event-driven path (bench.sparse_snn.Net.run),
and we record: input sparsity, operation counts, wall time, spike agreement.
Run this on an otherwise idle machine (timings).

    venv\\Scripts\\python.exe -m bench.efficiency
"""
import json, os, statistics, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snn_core import ShallowSNN
from bench import data, energy
from bench.sparse_snn import Net, H, C, N_PIX


class Win:
    """A 50-step slice of a clip (what would arrive in one streaming window)."""
    def __init__(self, cl, t0, t1):
        a, b = int(cl.off[t0]), int(cl.off[t1])
        self.T = t1 - t0
        self.pix = cl.pix[a:b]
        self.cnt = cl.cnt[a:b]
        self.off = cl.off[t0:t1 + 1] - a


def pct(xs, q):
    return float(np.percentile(xs, q))


def main(n_windows=160, seed=0):
    rng = np.random.RandomState(seed)
    recs = data.index()
    wpath = os.path.join(data.ROOT, "results", "cache", "W1T_C_f0_s0.pt")
    if os.path.exists(wpath):
        W1T = torch.load(wpath)
        source = "STDP+inhibition weights (fold 0, seed 0)"
    else:
        from bench.sparse_snn import init_net
        W1T = init_net(0, gain=6.1).W1T
        source = "calibrated random weights (gain 6.1)"
    m = ShallowSNN()
    with torch.no_grad():
        m.fc1.weight.copy_(W1T.t())
        m.fc1.bias.zero_()
    net = Net(m.fc1.weight, m.fc1.bias, m.fc2.weight, m.fc2.bias)

    # sample windows spread over clips/users
    wins = []
    while len(wins) < n_windows:
        i = int(rng.randint(len(recs)))
        cl = data.load_clip(i)
        k = int(rng.randint(cl.T // 50))
        wins.append((i, cl, k * 50))
    prepared = []
    for i, cl, t0 in wins:
        x = torch.from_numpy(cl.dense_frames(t0, t0 + 50)).unsqueeze(1)
        prepared.append((x, Win(cl, t0, t0 + 50)))

    out = {"weights": source, "n_windows": n_windows}
    for threads in (1, 8):
        torch.set_num_threads(threads)
        for x, w in prepared[:5]:        # warm-up
            with torch.no_grad():
                m(x, apply_inhibition=True)
            net.run(w, inhibition=True, count=False)
        td, ts, mism, tot = [], [], 0, 0
        stats = []
        for x, w in prepared:
            t = time.perf_counter()
            with torch.no_grad():
                s1d, s2d = m(x, apply_inhibition=True)
            td.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            r = net.run(w, inhibition=True, count=False, record=True)
            ts.append((time.perf_counter() - t) * 1000)
            mism += int((s1d[:, 0] != r["S1"]).sum()) + int((s2d[:, 0] != r["S2"]).sum())
            tot += int(s1d.sum())
        out[f"threads_{threads}"] = dict(
            dense_ms_median=statistics.median(td), dense_ms_p95=pct(td, 95),
            event_ms_median=statistics.median(ts), event_ms_p95=pct(ts, 95),
            speedup_median=statistics.median(td) / statistics.median(ts),
            real_time_factor_dense=statistics.median(td) / 500.0,
            real_time_factor_event=statistics.median(ts) / 500.0)
        out[f"threads_{threads}"]["spike_mismatches"] = mism
        out[f"threads_{threads}"]["hidden_spikes_compared"] = tot

    # operation counts (count=True pass, thread-independent)
    ev, act, ns1, ns2 = [], [], [], []
    for x, w in prepared:
        r = net.run(w, inhibition=True, count=True)
        ev.append(r["events"]); act.append(r["active_px"]); ns1.append(r["n_s1"]); ns2.append(r["n_s2"])
    steps = 50
    dense_macs = steps * (N_PIX * H + H * C)
    sops = [e * H + s * C for e, s in zip(ev, ns1)]
    out["ops_per_window"] = dict(
        events_mean=float(np.mean(ev)), events_p5=pct(ev, 5), events_p95=pct(ev, 95),
        active_pixel_fraction_mean=float(np.mean(act) / (steps * N_PIX)),
        hidden_spikes_mean=float(np.mean(ns1)), hidden_rate=float(np.mean(ns1) / (steps * H)),
        dense_macs=dense_macs, event_sops_mean=float(np.mean(sops)),
        op_reduction_x=float(dense_macs / np.mean(sops)),
        neuron_updates=steps * (H + C))
    out["energy_estimate_uJ_per_window"] = dict(
        dense=energy.dense_energy_pj(dense_macs) / 1e6,
        event_driven=energy.event_energy_pj(float(np.mean(sops))) / 1e6,
        constants_pJ=dict(MAC=energy.E_MAC_PJ, AC=energy.E_AC_PJ),
        note="estimate from op counts and 45 nm literature constants; excludes memory access; not measured on hardware")
    out["energy_estimate_uJ_per_window"]["ratio_x"] = (
        out["energy_estimate_uJ_per_window"]["dense"] / out["energy_estimate_uJ_per_window"]["event_driven"])
    with open(os.path.join(data.ROOT, "results", "efficiency.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
