"""Convolutional spiking network trained with surrogate gradients, evaluated on held-out users.

Same five user-disjoint folds as bench.run_eval, so results are directly comparable. Everything about
training (architecture, epochs, schedule) is fixed in advance; the held-out users are scored once, after
the last epoch, and never used to pick a checkpoint. Resumable: one result file per fold.

    venv-gpu\\Scripts\\python.exe -m bench.train_conv            # all five folds
    venv-gpu\\Scripts\\python.exe -m bench.train_conv --smoke    # 1 epoch, fold 0, nothing saved
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from spikingjelly.activation_based import functional, layer, neuron, surrogate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "results", "cache", "sparse")
OUT = os.path.join(ROOT, "results", "partial_conv")
RES, BIN, T = 32, 10, 20          # 32x32 input, 100 ms bins (10 cached steps), 20 bins = 2 s per crop


def load_all():
    clips, labels, users = [], [], []
    for path in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        z = np.load(path)
        n = int(np.ceil(int(z["T"]) / BIN))
        pix = z["pix"].astype(np.int64)
        pol, rem = pix // 16384, pix % 16384
        idx = ((z["step"].astype(np.int64) // BIN * 2 + pol) * RES + rem // 128 // 4) * RES + rem % 128 // 4
        a = np.bincount(idx, weights=z["cnt"], minlength=n * 2 * RES * RES)
        clips.append(torch.from_numpy(np.minimum(a, 255).astype(np.uint8).reshape(n, 2, RES, RES)))
        labels.append(int(z["label"])); users.append(int(z["user"]))
    return clips, np.array(labels), np.array(users)


def crop(clip, start):
    x = clip[start:start + T]
    if len(x) < T:
        x = torch.cat([x, x.new_zeros(T - len(x), 2, RES, RES)])
    return x


def build():
    def block(i, o):
        return [layer.Conv2d(i, o, 3, padding=1, bias=False), layer.BatchNorm2d(o),
                neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True), layer.MaxPool2d(2)]
    net = nn.Sequential(*block(2, 32), *block(32, 64), *block(64, 128), layer.Flatten(),
                        layer.Dropout(0.5), layer.Linear(128 * 4 * 4, 256, bias=False),
                        neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True),
                        layer.Linear(256, 11))
    functional.set_step_mode(net, "m")
    return net


def forward(net, x, device):
    x = torch.log1p(x.to(device, non_blocking=True).float()).transpose(0, 1)
    functional.reset_net(net)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = net(x)
    return out.float().mean(0)


def augment(x, rng):
    dy, dx = rng.integers(-3, 4, size=2)
    return torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))


def run_fold(fi, tr, te, clips, y, epochs, device):
    torch.manual_seed(fi)
    rng = np.random.default_rng(fi)
    net = build().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        order, losses = rng.permutation(tr), []
        for b in range(0, len(order), 32):
            ids = order[b:b + 32]
            if len(ids) < 2:
                continue
            x = torch.stack([augment(crop(clips[i], int(rng.integers(0, max(1, len(clips[i]) - T + 1)))), rng) for i in ids])
            loss = F.cross_entropy(forward(net, x, device), torch.from_numpy(y[ids]).to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        sched.step()
        print(f"[f{fi}] epoch {ep + 1}/{epochs} loss {np.mean(losses):.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    net.eval()
    correct, first2 = [], []
    with torch.no_grad():
        for i in te:
            starts = list(range(0, max(1, len(clips[i]) - T + 1), T // 2))
            p = torch.softmax(forward(net, torch.stack([crop(clips[i], s) for s in starts]), device), -1)
            correct.append(int(p.mean(0).argmax()) == y[i])
            first2.append(int(p[0].argmax()) == y[i])
    return dict(fold=fi, epochs=epochs, test_clips=len(te), acc_full=float(np.mean(correct)),
                acc_first_2s=float(np.mean(first2)), minutes=(time.time() - t0) / 60,
                params=sum(p.numel() for p in net.parameters())), net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    device = "cuda"
    clips, y, users = load_all()
    assert len(clips) == 1077, len(clips)
    os.makedirs(OUT, exist_ok=True)
    folds = list(GroupKFold(5).split(np.zeros(len(y)), y, users))
    for fi, (tr, te) in enumerate(folds):
        assert not (set(users[tr]) & set(users[te]))
        path = os.path.join(OUT, f"f{fi}.json")
        if a.smoke:
            res, _ = run_fold(fi, tr, te, clips, y, 1, device); print(res); return
        if os.path.exists(path):
            continue
        res, net = run_fold(fi, tr, te, clips, y, a.epochs, device)
        res["test_users"] = sorted(int(u) for u in set(users[te]))
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        torch.save(net.state_dict(), os.path.join(ROOT, "results", "cache", f"conv_f{fi}.pt"))
        print(json.dumps(res), flush=True)
    rs = [json.load(open(os.path.join(OUT, f"f{i}.json"))) for i in range(5)]
    acc = np.array([r["acc_full"] for r in rs]); f2 = np.array([r["acc_first_2s"] for r in rs])
    summary = dict(model="convolutional SNN, surrogate gradient", folds=rs, params=rs[0]["params"],
                   acc_full_mean=float(acc.mean()), acc_full_std=float(acc.std()),
                   acc_first_2s_mean=float(f2.mean()), acc_first_2s_std=float(f2.std()))
    with open(os.path.join(ROOT, "results", "conv_results.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "folds"}, indent=1))


if __name__ == "__main__":
    main()
