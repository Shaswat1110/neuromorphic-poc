"""Export the model for the in-browser demo and check that the JavaScript engine matches Python.

Weights are quantised to int8 (8 MB). The script reports held-out accuracy with the quantised weights,
then runs docs/demo/live/engine.js under Node on real windows and compares its probabilities to Python's.

    venv\\Scripts\\python.exe -m bench.export_web
"""
import json, os, subprocess, tempfile
import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from bench import data, gesture
from bench.sparse_snn import C, H, Net

OUT = os.path.join(data.ROOT, "docs", "demo", "live", "model")

NODE_CHECK = r"""
const fs = require('fs');
const { Engine } = require(process.argv[1]);
const dir = process.argv[2], fix = JSON.parse(fs.readFileSync(process.argv[3]));
const w = fs.readFileSync(dir + '/weights.bin'), r = fs.readFileSync(dir + '/readout.bin');
const eng = new Engine(new Int8Array(w.buffer, w.byteOffset, w.length),
                       new Float32Array(r.buffer.slice(r.byteOffset, r.byteOffset + r.length)));
let worst = 0, agree = 0;
for (const c of fix) {
  const p = eng.probs(eng.window(c.steps).features);
  p.forEach((x, i) => worst = Math.max(worst, Math.abs(x - c.probs[i])));
  agree += p.indexOf(Math.max(...p)) === c.probs.indexOf(Math.max(...c.probs));
}
console.log(JSON.stringify({ windows: fix.length, same_answer: agree, worst_prob_diff: worst }));
"""


def main():
    torch.set_num_threads(4)
    os.makedirs(OUT, exist_ok=True)
    W = np.load(gesture.WEIGHTS)["W1T"].astype(np.float32)
    q = np.clip(np.round(W * 127), -127, 127).astype(np.int8)
    q.tofile(os.path.join(OUT, "weights.bin"))
    ro = gesture.Readout()
    np.concatenate([ro.mu, ro.sd, ro.coef.ravel(), ro.b]).astype("<f4").tofile(os.path.join(OUT, "readout.bin"))

    Wq = torch.from_numpy(q.astype(np.float32) / 127)
    net = Net(Wq.t(), torch.zeros(H), torch.zeros(C, H), torch.zeros(C))
    recs = data.index()
    y = np.array([r["label"] for r in recs]); users = np.array([r["user"] for r in recs])
    _, te = next(iter(GroupKFold(5).split(np.zeros(len(recs)), y, users)))
    ok, fixture = [], []
    for i in te:
        cl = data.load_clip(int(i))
        total = np.zeros(C)
        for k in range(cl.T // 50):
            r = net.run(cl, k * 50, k * 50 + 50, inhibition=True, record=True, count=False)
            p = ro.probs(r["S1"].numpy())
            total += p
            if k == 1 and len(fixture) < 40:
                steps = []
                for t in range(k * 50, k * 50 + 50):
                    a, b = cl.off[t], cl.off[t + 1]
                    steps.append(np.repeat(cl.pix[a:b], cl.cnt[a:b].astype(int)).tolist())
                fixture.append(dict(steps=steps, probs=p.tolist()))
        if cl.T >= 50:
            ok.append(int(total.argmax()) == y[i])

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(fixture, f)
    engine = os.path.join(data.ROOT, "docs", "demo", "live", "engine.js")
    js = subprocess.check_output(["node", "-e", NODE_CHECK, engine, OUT, f.name], text=True)
    os.unlink(f.name)
    out = dict(int8_full_clip_acc=float(np.mean(ok)), test_clips=len(ok), javascript=json.loads(js))
    with open(os.path.join(data.ROOT, "results", "web_export.json"), "w") as g:
        json.dump(out, g, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
