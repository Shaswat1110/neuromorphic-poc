"""Event-driven (sparse) implementation of the project's SNN, plus a sparse STDP rule.

The network is the one in ``snn_core.ShallowSNN`` (Linear 32768->256, LIF, Linear 256->11, LIF,
optional lateral inhibition on the hidden layer). The dense reference does a full
[32768 x 256] matmul every 10 ms step. Here, only pixels that actually received events
are touched: the input current is the sum of the weight rows of active pixels, weighted by
their event counts. Results are verified to be identical to the dense path in
``bench/test_equivalence.py``.

LIF dynamics match spikingjelly's ``LIFNode`` defaults used by the project
(tau=2, v_threshold=1, v_reset=0, decay_input=True, hard reset):
    v <- v + (x - v) / tau ;  spike = v >= v_th ;  v <- 0 where spike
"""
import time
import numpy as np
import torch

N_PIX = 2 * 128 * 128
H = 256
C = 11


class Net:
    def __init__(self, W1, b1, W2, b2, tau=2.0, vth=1.0, inhib=0.1):
        # W1: [H, N_PIX], W2: [C, H] (same layout as nn.Linear.weight)
        self.W1T = W1.detach().clone().t().contiguous()      # [N_PIX, H] so row gathers are contiguous
        self.b1 = b1.detach().clone()
        self.W2T = W2.detach().clone().t().contiguous()      # [H, C]
        self.b2 = b2.detach().clone()
        self.tau, self.vth, self.inhib = tau, vth, inhib

    def clone(self):
        n = object.__new__(Net)
        n.W1T, n.b1 = self.W1T.clone(), self.b1.clone()
        n.W2T, n.b2 = self.W2T.clone(), self.b2.clone()
        n.tau, n.vth, n.inhib = self.tau, self.vth, self.inhib
        return n

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def run(self, clip, t0=0, t1=None, inhibition=False, stdp=None, win=50,
            record=False, count=True, apply_final=True):
        """Process steps [t0, t1) of a sparse clip. Returns dict of results/counters.

        Membrane state is reset once at t0 (continuous streaming afterwards).
        If ``stdp`` is given, STDP accumulators are updated every step and the weights are
        updated every ``win`` steps (like the original loop, which updates once per 500 ms window).
        """
        t1 = clip.T if t1 is None else t1
        pix_all = torch.from_numpy(clip.pix)
        cnt_all = torch.from_numpy(clip.cnt)
        v1 = torch.zeros(H)
        v2 = torch.zeros(C)
        s1_prev = torch.zeros(H)
        S1 = torch.zeros(t1 - t0, H) if record else None
        S2 = torch.zeros(t1 - t0, C) if record else None
        s1_total = torch.zeros(H)
        s2_total = torch.zeros(C)
        events = 0.0
        active_px = 0
        n_s1 = 0.0
        n_s2 = 0.0
        tau = self.tau
        for k, t in enumerate(range(t0, t1)):
            a, b = int(clip.off[t]), int(clip.off[t + 1])
            if b > a:
                pix = pix_all[a:b]
                cnt = cnt_all[a:b]
                cur1 = self.b1 + cnt @ self.W1T[pix]
                if count:
                    events += float(cnt.sum())
                    active_px += b - a
            else:
                pix = cnt = None
                cur1 = self.b1
            if inhibition and k > 0:
                # lateral_weight = 0.1 off-diagonal, 0 on diagonal  ->  0.1 * (sum(s) - s)
                v1 = v1 - self.inhib * (s1_prev.sum() - s1_prev)
            v1 = v1 + (cur1 - v1) / tau
            s1 = (v1 >= self.vth).float()
            v1 = v1 * (1.0 - s1)
            idx = torch.nonzero(s1, as_tuple=True)[0]
            if idx.numel():
                cur2 = self.b2 + self.W2T[idx].sum(0)
            else:
                cur2 = self.b2
            v2 = v2 + (cur2 - v2) / tau
            s2 = (v2 >= self.vth).float()
            v2 = v2 * (1.0 - s2)
            s1_total += s1
            s2_total += s2
            if record:
                S1[k] = s1
                S2[k] = s2
            if count:
                n_s1 += float(idx.numel())
                n_s2 += float(s2.sum())
            if stdp is not None:
                stdp.step(pix, cnt, s1)
                if (k + 1) % win == 0:
                    stdp.apply(win)
            s1_prev = s1
        if stdp is not None and apply_final and (t1 - t0) % win:
            stdp.apply((t1 - t0) % win)
        steps = t1 - t0
        return dict(S1=S1, S2=S2, s1_total=s1_total, s2_total=s2_total, steps=steps, events=events,
                    active_px=active_px, n_s1=n_s1, n_s2=n_s2)


class STDP:
    """Sparse implementation of the rule in ``spikingjelly...stdp_linear_single_step``.

    Per step (same order as the library):
        trace_pre  <- trace_pre  - trace_pre/tau_pre   + in_spike
        trace_post <- trace_post - trace_post/tau_post + out_spike
        dw = -f_pre(w) * outer(trace_post, in_spike) + f_post(w) * outer(out_spike, trace_pre)
    with f(w) = 1 - |w| (soft bound, the intent of the original ``f_weight_update``).
    Accumulated over a window, applied as ``w += lr * dw / steps`` and clamped to [-1, 1].
    The *sign convention is potentiation = +*, i.e. the correct STDP direction. (The project's
    original code stored the library's `-dw` gradient and then *added* it, which inverts the rule,
    and it never called ``STDPLearner.step()`` at all.)
    """

    def __init__(self, net, lr=0.01, tau_pre=2.0, tau_post=2.0):
        self.net, self.lr = net, lr
        self.tau_pre, self.tau_post = tau_pre, tau_post
        self.reset()

    def reset(self):
        self.trace_pre = torch.zeros(N_PIX)
        self.trace_post = torch.zeros(H)
        self._new_window()

    def _new_window(self):
        self.A_pre = torch.zeros(N_PIX, H)        # sum_t in_spike_t (x) trace_post_t   [pix, hidden]
        self.sp, self.tr = [], []                 # spikes and pre-traces at steps with output spikes

    def step(self, pix, cnt, s1):
        self.trace_pre.mul_(1.0 - 1.0 / self.tau_pre)
        if pix is not None:
            self.trace_pre.index_add_(0, pix, cnt)
        self.trace_post = self.trace_post * (1.0 - 1.0 / self.tau_post) + s1
        if pix is not None:
            self.A_pre.index_add_(0, pix, cnt[:, None] * self.trace_post[None, :])
        if bool(s1.any()):
            self.sp.append(s1.clone())
            self.tr.append(self.trace_pre.clone())

    def delta(self):
        """Unscaled accumulated dw for the current window, layout [pix, hidden]."""
        W = self.net.W1T
        f = 1.0 - W.abs()
        A_post_T = (torch.stack(self.tr).t() @ torch.stack(self.sp)) if self.sp else torch.zeros(N_PIX, H)
        return f * (A_post_T - self.A_pre)

    def apply(self, steps):
        dw = self.delta()
        self.net.W1T.add_(self.lr * dw / steps).clamp_(-1.0, 1.0)
        self._new_window()
        self.last_dw_abs = float(dw.abs().mean())


def init_net(seed, gain=1.0, zero_bias=True):
    """Default nn.Linear-style init (uniform +-1/sqrt(fan_in)), scaled by ``gain``."""
    g = torch.Generator().manual_seed(seed)
    k1 = 1.0 / np.sqrt(N_PIX)
    k2 = 1.0 / np.sqrt(H)
    W1 = (torch.rand(H, N_PIX, generator=g) * 2 - 1) * k1 * gain
    b1 = torch.zeros(H) if zero_bias else (torch.rand(H, generator=g) * 2 - 1) * k1
    W2 = (torch.rand(C, H, generator=g) * 2 - 1) * k2
    b2 = (torch.rand(C, generator=g) * 2 - 1) * k2
    return Net(W1, b1, W2, b2)


def calibrate_gain(seed, clips, target_rate=0.02, steps=150, lo=1.0, hi=200.0, iters=12):
    """Scalar gain so the mean hidden firing rate (spikes / neuron / step, no inhibition) hits target.

    Needed because the default init never spikes at all (0 hidden spikes in the original demo).
    Uses no labels. Returns (gain, achieved_rate).
    """
    base = init_net(seed, gain=1.0)
    W0 = base.W1T.clone()

    def rate(g):
        base.W1T = W0 * g
        tot = 0.0
        n = 0
        for cl in clips:
            t1 = min(steps, cl.T)
            r = base.run(cl, 0, t1, inhibition=False, count=False)
            tot += float(r["s1_total"].sum())
            n += t1 * H
        return tot / n

    for _ in range(iters):
        mid = (lo * hi) ** 0.5
        if rate(mid) < target_rate:
            lo = mid
        else:
            hi = mid
    g = (lo * hi) ** 0.5
    return g, rate(g)
