"""Optional: does the dense reference run on the GPU, and is it correct and faster?

Run with a PyTorch build that supports the GPU (for an RTX 50-series card, CUDA 12.8+ wheels):
    venv-gpu\\Scripts\\python.exe -m bench.gpu_check
Compares GPU vs CPU dense spike trains and times the dense forward on both. Result: results/gpu_check.json
"""
import json, os, statistics, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snn_core import ShallowSNN
from bench import data


def main(n=60):
    out = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        out["note"] = "CUDA not available in this environment"
        json.dump(out, open(os.path.join(data.ROOT, "results", "gpu_check.json"), "w"), indent=1)
        print(out); return
    out["device"] = torch.cuda.get_device_name(0)
    out["arch_list"] = torch.cuda.get_arch_list()
    wpath = os.path.join(data.ROOT, "results", "cache", "W1T_C_f0_s0.pt")
    W1T = torch.load(wpath) if os.path.exists(wpath) else None
    torch.manual_seed(0)
    cpu = ShallowSNN()
    with torch.no_grad():
        if W1T is not None:
            cpu.fc1.weight.copy_(W1T.t())
        else:
            cpu.fc1.weight.mul_(6.1)
        cpu.fc1.bias.zero_()
    gpu = ShallowSNN().to("cuda")
    gpu.load_state_dict(cpu.state_dict())
    rng = np.random.RandomState(0)
    tc, tg, mism, tot = [], [], 0, 0
    for k in range(n + 5):
        cl = data.load_clip(int(rng.randint(1077)))
        t0 = 50 * int(rng.randint(cl.T // 50))
        x = torch.from_numpy(cl.dense_frames(t0, t0 + 50)).unsqueeze(1)
        xg = x.to("cuda")
        with torch.no_grad():
            t = time.perf_counter(); a1, a2 = cpu(x, apply_inhibition=True); dc = (time.perf_counter() - t) * 1000
            torch.cuda.synchronize(); t = time.perf_counter()
            b1, b2 = gpu(xg, apply_inhibition=True); torch.cuda.synchronize(); dg = (time.perf_counter() - t) * 1000
        if k >= 5:
            tc.append(dc); tg.append(dg)
            mism += int((a1 != b1.cpu()).sum()) + int((a2 != b2.cpu()).sum()); tot += int(a1.sum())
    out.update(cpu_ms_median=statistics.median(tc), gpu_ms_median=statistics.median(tg),
               speedup=statistics.median(tc) / statistics.median(tg),
               spike_mismatches=mism, hidden_spikes_compared=tot, n_windows=n)
    json.dump(out, open(os.path.join(data.ROOT, "results", "gpu_check.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
