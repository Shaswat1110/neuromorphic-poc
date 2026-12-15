"""Sparse event cache for DVSGesture (train split on disk).

Every clip is binned into 10 ms frames with the *same* tonic ToFrame transform the
original loader uses, then stored as a sparse list of (step, flat_pixel, count).
Flat pixel index = polarity * 128 * 128 + y * 128 + x, i.e. exactly what
``x.view(T, B, -1)`` produces in ``snn_core.ShallowSNN.forward``.
"""
import os
import numpy as np
import tonic

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASETS = os.path.join(ROOT, "datasets")
CACHE = os.path.join(ROOT, "results", "cache", "sparse")
SENSOR = (128, 128, 2)
TIME_WINDOW_US = 10_000
N_PIX = 2 * 128 * 128


def index():
    """Return list of dicts: path, label, user (int), session (str)."""
    ds = tonic.datasets.DVSGesture(save_to=DATASETS, train=True)
    out = []
    for p, y in zip(ds.data, ds.targets):
        folder = os.path.basename(os.path.dirname(p))  # e.g. user01_fluorescent_led
        user = int(folder.split("_")[0].replace("user", ""))
        out.append(dict(path=p, label=int(y), user=user, session=folder))
    return out


_DS = None


def _dataset():
    global _DS
    if _DS is None:
        _DS = tonic.datasets.DVSGesture(save_to=DATASETS, train=True)
    return _DS


def _cache_path(i):
    return os.path.join(CACHE, f"{i:05d}.npz")


def build_one(i, rec):
    cp = _cache_path(i)
    if os.path.exists(cp):
        return cp
    ev, _ = _dataset()[i]  # structured events (x, y, p, t), same parsing as the original loader
    frames = tonic.transforms.ToFrame(sensor_size=SENSOR, time_window=TIME_WINDOW_US)(ev)
    T = frames.shape[0]
    flat = frames.reshape(T, -1)
    step, pix = np.nonzero(flat)
    cnt = flat[step, pix]
    os.makedirs(CACHE, exist_ok=True)
    np.savez(cp, step=step.astype(np.uint16), pix=pix.astype(np.uint16),
             cnt=np.minimum(cnt, 255).astype(np.uint8), T=np.int32(T),
             label=np.int16(rec["label"]), user=np.int16(rec["user"]))
    return cp


def build_all(n_jobs=8):
    from joblib import Parallel, delayed
    recs = index()
    Parallel(n_jobs=n_jobs)(delayed(build_one)(i, r) for i, r in enumerate(recs))
    return recs


class Clip:
    """Sparse clip: events grouped by 10 ms step."""

    __slots__ = ("T", "label", "user", "pix", "cnt", "off")

    def __init__(self, path):
        z = np.load(path)
        self.T = int(z["T"])
        self.label = int(z["label"])
        self.user = int(z["user"])
        step = z["step"].astype(np.int64)
        self.pix = z["pix"].astype(np.int64)
        self.cnt = z["cnt"].astype(np.float32)
        # nonzero() returns row-major order, so steps are already sorted
        self.off = np.searchsorted(step, np.arange(self.T + 1))

    def dense_frames(self, t0=0, t1=None):
        """Dense [t1-t0, 2, 128, 128] float32 frames (for the dense reference path)."""
        t1 = self.T if t1 is None else t1
        out = np.zeros((t1 - t0, N_PIX), dtype=np.float32)
        for k, t in enumerate(range(t0, t1)):
            a, b = self.off[t], self.off[t + 1]
            out[k, self.pix[a:b]] = self.cnt[a:b]
        return out.reshape(t1 - t0, 2, 128, 128)


def load_clip(i):
    return Clip(_cache_path(i))


if __name__ == "__main__":
    import time
    t = time.time()
    recs = build_all()
    print(f"cached {len(recs)} clips in {time.time() - t:.1f}s")
