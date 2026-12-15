"""Correctness tests. Run:  venv\\Scripts\\python.exe -m bench.test_equivalence
(or with pytest). Efficiency numbers are only valid if these pass.
"""
import sys, os
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snn_core import ShallowSNN
from bench import data
from bench.sparse_snn import Net, STDP, N_PIX, H, C

GAIN = 25.0  # large enough that the network actually spikes (the default init is silent)


def _pair(seed=0):
    torch.manual_seed(seed)
    m = ShallowSNN()
    with torch.no_grad():
        m.fc1.weight.mul_(GAIN)
        m.fc1.bias.zero_()
    net = Net(m.fc1.weight, m.fc1.bias, m.fc2.weight, m.fc2.bias)
    return m, net


def _clip(i):
    return data.load_clip(i)


def test_dense_vs_sparse_forward():
    tot_spk, mism = 0, 0
    for inh in (False, True):
        for i in (0, 123, 300, 640, 900):
            m, net = _pair(seed=i)
            cl = _clip(i)
            t0 = min(40, cl.T - 50)
            x = torch.from_numpy(cl.dense_frames(t0, t0 + 50)).unsqueeze(1)   # [T,1,2,128,128]
            with torch.no_grad():
                s1d, s2d = m(x, apply_inhibition=inh)
            r = net.run(cl, t0, t0 + 50, inhibition=inh, record=True)
            s1d = s1d[:, 0]
            s2d = s2d[:, 0]
            tot_spk += int(s1d.sum())
            mism += int((s1d != r["S1"]).sum()) + int((s2d != r["S2"]).sum())
    assert tot_spk > 1000, f"network too quiet to be a meaningful test ({tot_spk} spikes)"
    print(f"forward: {tot_spk} hidden spikes compared, {mism} mismatching spike entries")
    assert mism == 0, "sparse path differs from dense reference"


def test_stdp_matches_library():
    from spikingjelly.activation_based.learning import stdp_linear_single_step
    m, net = _pair(seed=5)
    cl = _clip(200)
    t0 = 30
    st = STDP(net, lr=0.01)
    W_before = net.W1T.clone()
    r = net.run(cl, t0, t0 + 50, inhibition=True, stdp=st, win=1000, record=True, apply_final=False)  # accumulate only
    mine = st.delta().t()                       # [H, N_PIX]
    fc = torch.nn.Linear(N_PIX, H)
    fc.weight.data = W_before.t().contiguous()
    f = lambda w: 1.0 - w.abs()
    x = torch.from_numpy(cl.dense_frames(t0, t0 + 50)).reshape(50, 1, -1)
    tp = tq = None
    ref = torch.zeros(H, N_PIX)
    for k in range(50):
        tp, tq, dw = stdp_linear_single_step(fc, x[k], r["S1"][k:k + 1], tp, tq, 2.0, 2.0, f, f)
        ref += dw
    err = float((mine - ref).abs().max())
    print(f"stdp: max |dw_sparse - dw_library| = {err:.3e} (|dw| max {float(ref.abs().max()):.3e})")
    assert float(ref.abs().max()) > 0
    assert err < 1e-4 * max(1.0, float(ref.abs().max()))


def test_user_disjoint_folds():
    from sklearn.model_selection import GroupKFold
    recs = data.index()
    users = np.array([r["user"] for r in recs])
    for k in (3, 5):
        for tr, te in GroupKFold(k).split(np.zeros(len(users)), groups=users):
            assert not (set(users[tr]) & set(users[te])), "a user appears in both train and test"
    print("folds: no user appears in both train and test (k=3,5)")


if __name__ == "__main__":
    test_user_disjoint_folds()
    test_dense_vs_sparse_forward()
    test_stdp_matches_library()
    print("ALL TESTS PASSED")
