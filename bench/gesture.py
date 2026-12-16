"""Gesture recognition on top of the frozen STDP-trained spiking layer (shared by server and demo)."""
import os
import numpy as np
import torch

from bench.sparse_snn import Net, H, C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models")
WEIGHTS = os.path.join(MODEL_DIR, "snn_fc1_stdp.npz")
READOUT = os.path.join(MODEL_DIR, "gesture_readout.npz")

CLASS_NAMES = ["Hand clap", "Right hand wave", "Left hand wave", "Right arm clockwise",
               "Right arm counter-clockwise", "Left arm clockwise", "Left arm counter-clockwise",
               "Arm roll", "Air drums", "Air guitar", "Other gesture"]


def load_net():
    W1T = torch.from_numpy(np.load(WEIGHTS)["W1T"].astype(np.float32))
    # The output LIF layer is not used for recognition; the read-out reads hidden spikes.
    return Net(W1T.t(), torch.zeros(H), torch.zeros(C, H), torch.zeros(C))


def features(S1):
    """[steps, H] hidden spikes of one 500 ms window -> log spike counts in each half."""
    half = len(S1) // 2
    return np.log1p(np.concatenate([S1[:half].sum(0), S1[half:].sum(0)]))


class Readout:
    def __init__(self):
        z = np.load(READOUT)
        self.mu, self.sd, self.coef, self.b = z["mu"], z["sd"], z["coef"], z["intercept"]
        self.test_users = set(int(u) for u in z["test_users"])

    def probs_from_features(self, f):
        s = self.coef @ ((f - self.mu) / self.sd) + self.b
        e = np.exp(s - s.max())
        return e / e.sum()

    def probs(self, S1):
        return self.probs_from_features(features(S1))
