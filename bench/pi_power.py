"""Measure real power use of dense vs event-driven inference (Raspberry Pi or any small computer).

Needs only Python 3 and numpy. No PyTorch, no dataset: it uses the trained weights in models/ and 40 real
half-second windows in models/power_windows.npz.

You need an inline USB power meter between the charger and the Pi.

    python3 bench/pi_power.py

The script idles, then runs each method at the same real-time rate (one window every 500 ms) for a few
minutes and asks you for the average watts the meter showed in each phase. It then prints the power each
method adds over idle, and the energy per window. Running both at the same rate is the fair comparison:
it is what a device watching a camera would do.

    python3 bench/pi_power.py --seconds 10 --no-prompt    # quick check that it runs, timings only
"""
import argparse, os, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS, N_PIX, H = 50, 32768, 256


def load():
    W = np.load(os.path.join(ROOT, "models", "snn_fc1_stdp.npz"))["W1T"].astype(np.float32)
    z = np.load(os.path.join(ROOT, "models", "power_windows.npz"))
    wins = []
    for i in range(int(z["n"])):
        wins.append((z[f"pix{i}"].astype(np.int64), z[f"cnt{i}"].astype(np.float32), z[f"off{i}"].astype(np.int64)))
    return W, wins


def lif(currents):
    v = np.zeros(H, np.float32); s = np.zeros(H, np.float32); total = 0
    for k, cur in enumerate(currents):
        if k:
            v -= 0.1 * (s.sum() - s)
        v += (cur - v) / 2
        s = (v >= 1).astype(np.float32)
        v *= 1 - s
        total += int(s.sum())
    return total


def event_window(W, w):
    pix, cnt, off = w
    return lif(cnt[off[k]:off[k + 1]] @ W[pix[off[k]:off[k + 1]]] for k in range(STEPS))


def dense_window(W, x):
    return lif(x[k] @ W for k in range(STEPS))


def densify(w):
    pix, cnt, off = w
    x = np.zeros((STEPS, N_PIX), np.float32)
    for k in range(STEPS):
        x[k, pix[off[k]:off[k + 1]]] = cnt[off[k]:off[k + 1]]
    return x


def phase(name, seconds, fn, items):
    print(f"\n== {name}: {seconds} s. Watch the meter.", flush=True)
    busy, n, start = 0.0, 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        t0 = time.perf_counter()
        if fn:
            fn(items[n % len(items)])
            busy += time.perf_counter() - t0
        n += 1
        time.sleep(max(0.0, 0.5 - (time.perf_counter() - t0)))
    if fn:
        print(f"   {n} windows, {busy / n * 1000:.1f} ms of compute per window ({busy / n / 0.5:.1%} of real time)")


def ask(label):
    while True:
        try:
            return float(input(f"   Average watts during {label}: "))
        except ValueError:
            print("   Enter a number, like 2.84")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=int, default=180)
    ap.add_argument("--no-prompt", action="store_true")
    a = ap.parse_args()
    W, wins = load()
    dense = [densify(w) for w in wins[:8]]
    phases = [("idle", None, [None]), ("event-driven", lambda w: event_window(W, w), wins),
              ("dense", lambda x: dense_window(W, x), dense)]
    watts = {}
    for name, fn, items in phases:
        phase(name, a.seconds, fn, items)
        if not a.no_prompt:
            watts[name] = ask(name)
    if watts:
        print("\nmethod         extra power   energy per 500 ms window")
        for name in ("event-driven", "dense"):
            extra = watts[name] - watts["idle"]
            print(f"{name:14s} {extra:6.2f} W      {extra * 500:7.0f} mJ")


if __name__ == "__main__":
    main()
