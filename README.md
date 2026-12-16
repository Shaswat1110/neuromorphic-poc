<div align="center">

# SpikeSense

**Gesture recognition with spiking neural networks, from event-camera data to your webcam.**

[**Live demo**](https://shaswat1110.github.io/spikesense/demo/) &nbsp;·&nbsp; [**Try it with your webcam**](https://shaswat1110.github.io/spikesense/demo/live/) &nbsp;·&nbsp; [**Results**](#results)

<a href="https://shaswat1110.github.io/spikesense/demo/">
  <img src="docs/preview.png" alt="SpikeSense demo: an event-camera recording of a hand wave next to the network's live guess" width="860">
</a>

</div>

## What it is

An event camera doesn't record frames. It reports only the pixels that changed. SpikeSense feeds those changes to a spiking neural network, which names the gesture being made and skips all the work for pixels where nothing happened.

- **92.4% accuracy** on people the model never saw, across 11 gestures (chance is 9%)
- **56x fewer synaptic operations** than processing every pixel, **5x faster** on one CPU thread
- **Asynchronous inference**, where each event is processed at its own timestamp
- **Runs in the browser**: use your webcam, teach it your own gestures, control slides or music with them

## Results

All accuracies use 5-fold cross-validation with people held out: nobody in a test fold appears in training. Dataset: IBM DVSGesture, 1,077 clips from 23 people.

### Accuracy

| Model | Accuracy |
|---|---|
| Event counts, no neural network | 66.7% ± 3.3 |
| Spiking network, random weights | 61.3% ± 3.8 |
| Spiking network, STDP + lateral inhibition | 80.8% ± 2.5 |
| Spiking network, STDP | 83.1% ± 2.3 |
| **Convolutional spiking network**, surrogate gradients (620k parameters) | **92.4% ± 3.5** |

<details>
<summary>Confusion matrix (STDP + lateral inhibition)</summary>
<br>
<img src="docs/confusion_C.png" alt="Confusion matrix across the 11 gesture classes" width="560">
</details>

### Efficiency

One-layer network, per 500 ms of input, laptop CPU, one thread.

| | Dense | Event-driven |
|---|---|---|
| Synaptic operations | 420 M | **7.55 M** |
| Compute time (median) | 51.6 ms | **10.2 ms** |
| Output | identical | identical |

Energy is estimated at roughly 284x lower from operation counts and 45 nm literature constants. It has not been measured on hardware; `bench/pi_power.py` is a ready-to-run measurement for a Raspberry Pi with a USB power meter.

### Recognising while the clip plays

Fold 0, 231 clips from five held-out people. This is one of the easier folds.

| Model | After 1 s | Whole clip |
|---|---|---|
| One-layer, clocked in 10 ms steps | 68% | 75.3% |
| One-layer, asynchronous (5.6 ms compute per 500 ms) | n/a | 76.6% |
| Convolutional | 84% | 97.4% |

## How it works

```mermaid
flowchart LR
    A[Event camera<br/>or webcam] -->|only the pixels<br/>that changed| B[Spiking neurons<br/>integrate and fire]
    B -->|spikes| C[Classifier]
    C --> D[Gesture]
    D --> E[Slides, music,<br/>anything else]
```

1. **Events in.** Each event is a pixel, a time and whether it got brighter or darker. About 1% of pixels are active at a time.
2. **Neurons spike.** Active pixels add charge to leaky integrate-and-fire neurons. A neuron that crosses its threshold fires. The one-layer model learns its weights without labels, using spike-timing-dependent plasticity (STDP).
3. **Spikes become a gesture.** A classifier scores the 11 gestures, and the guess firms up as more events arrive.

## Run it

The [demo](https://shaswat1110.github.io/spikesense/demo/) and [webcam page](https://shaswat1110.github.io/spikesense/demo/live/) need no installation.

**Control music with gestures** (Windows, no dependencies):

```bash
git clone https://github.com/Shaswat1110/spikesense.git
cd spikesense
python tools/gesture_remote.py
```

Open the address it prints, teach it a gesture and bind it to play/pause.

**Run the Python dashboard** (needs the dataset, about 14 GB):

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python download.py
python -m uvicorn server:app
```

Then open <http://127.0.0.1:8000>. Optional environment variables: `SNN_PATH` (`event` or `dense`), `SNN_DEVICE`, `SNN_STDP_LR`, `SUPABASE_URL`, `SUPABASE_KEY`.

## Reproduce the results

```bash
pip install -r requirements-bench.txt
python -m bench.data                          # cache the dataset as sparse events
python -m bench.test_equivalence              # event-driven == dense, STDP == SpikingJelly
python -m bench.run_eval --k 5 --seeds 0 1 2  # one-layer accuracy
python -m bench.report
python -m bench.efficiency                    # operations and timing
python -m bench.train_conv                    # convolutional model (CUDA)
python -m bench.train_readout                 # streaming classifier
python -m bench.async_snn                     # asynchronous inference
```

Raw numbers are in [`results/`](results).

## Project layout

```
bench/     training, evaluation and benchmarks
docs/      the website: recorded demo and in-browser webcam app
models/    trained weights for the one-layer network
results/   measured results as JSON
tools/     local helper that turns gestures into media keys
server.py  live dashboard backend (FastAPI + WebSocket)
```

## Limitations

- The network is simulated in software on ordinary hardware, not run on a neuromorphic chip.
- Evaluated by cross-validation on the DVSGesture training split. The official test split has not been used.
- The STDP learning rate was chosen once using fold 0's training people and reused, so the STDP results may be slightly optimistic.
- Accuracy on webcam input has not been measured. The built-in gestures come from a real event camera and transfer poorly, which is why the webcam app lets you teach your own.

## Background

Originally built by Team Pravak, a two-person team, for the NeuroNex hackathon. My teammate led the architecture and I did most of the implementation.

After the hackathon I audited it and found that the original network never actually spiked and STDP never updated a weight. I fixed both, then added the evaluation, the event-driven and asynchronous inference, the convolutional model and the web demos.

## Built with

PyTorch, SpikingJelly, Tonic, scikit-learn, FastAPI and vanilla JavaScript.
