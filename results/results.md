**Accuracy on users never seen in training** (5-fold, users held out together, 23 users, 1077 clips, chance = 9%). Mean ± std across folds; SNN rows also average over seeds [0, 1, 2].

| Model | Full clip | First 500 ms only |
|---|---|---|
| Raw pooled event counts (no SNN) | 66.7% ± 3.3 | 63.7% ± 4.8 |
| SNN, random fixed weights | 61.3% ± 3.8 | 45.7% ± 3.5 |
| SNN, random weights + lateral inhibition | 60.8% ± 4.2 | 45.0% ± 4.0 |
| SNN, STDP-trained | 83.1% ± 2.3 | 66.3% ± 4.7 |
| SNN, STDP-trained + lateral inhibition | 80.8% ± 2.5 | 63.8% ± 4.7 |

Paired per-fold differences (same held-out users): C vs A: +19.5 pts (better in 5/5 folds); B vs A: +21.8 pts (better in 5/5 folds); C vs B: -2.3 pts (better in 0/5 folds); C vs A_inh: +20.0 pts (better in 5/5 folds); C vs R: +14.2 pts (better in 5/5 folds); B vs R: +16.4 pts (better in 5/5 folds); A vs R: -5.4 pts (better in 0/5 folds).

**Efficiency per 500 ms window** (160 random real windows, weights: STDP+inhibition weights (fold 0, seed 0)).

| Measure | Dense (original path) | Event-driven (this work) |
|---|---|---|
| Input pixels active | all 32,768 read every step | 1.16% on average |
| Synaptic operations | 420 M (multiply-accumulate) | 7.55 M (accumulate only), **56x fewer** |
| CPU time, 1 thread (median / p95) | 51.6 / 58.3 ms | 10.2 / 16.7 ms (5.1x) |
| CPU time, 8 threads (median / p95) | 52.9 / 54.1 ms | 7.6 / 9.6 ms (7.0x) |
| Real-time factor, 1 thread (compute / 500 ms) | 0.103 | 0.020 |
| Energy estimate* | 1930 µJ | 6.8 µJ (284x) |

*Estimate from operation counts with 45 nm literature constants (multiply-accumulate 4.6000000000000005 pJ, accumulate 0.9 pJ). Memory access is not included and nothing was measured on hardware. Dense and event-driven spike trains agreed (mismatching entries: 0 of 189968 hidden spikes, 1 thread).