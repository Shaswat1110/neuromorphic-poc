"""Live dashboard server: streams held-out DVSGesture clips through the spiking network and classifies them.

Each clip is played in 500 ms windows at real-time speed. For every window the server runs the
STDP-trained spiking layer, asks the read-out for class probabilities and publishes the camera events,
the running prediction and measured compute statistics over a websocket.
"""
import asyncio
import base64
import os
import random
import threading
import time

import numpy as np
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from supabase import Client, create_client

import ingestion  # noqa: F401  (sets the working DVSGesture download URLs)
from bench import data, gesture
from bench.sparse_snn import C, H, N_PIX, STDP
from snn_core import ShallowSNN

load_dotenv()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

url = os.environ.get("SUPABASE_URL")
key = os.environ.get("SUPABASE_KEY")
if url and key:
    supabase: Client = create_client(url, key)
else:
    print("Warning: Missing Supabase URL or Key in .env")
    supabase = None

STEPS = 50          # 10 ms steps per 500 ms window
FRAME_STEPS = 3     # 30 ms of events per displayed frame
telemetry_state = {
    "learning_active": False,
    "time_step": 0,
    "status": "Loading the dataset and model...",
    "classes": gesture.CLASS_NAMES,
}


def event_frames(clip, t0):
    """Events of one window for display: per 30 ms frame, one uint16 per active pixel (bit 15 = polarity)."""
    sizes, chunks = [], []
    for f0 in range(t0, t0 + STEPS, FRAME_STEPS):
        a, b = clip.off[f0], clip.off[min(f0 + FRAME_STEPS, t0 + STEPS)]
        acc = np.bincount(clip.pix[a:b], weights=clip.cnt[a:b], minlength=N_PIX).reshape(2, -1)
        pos = np.flatnonzero(acc.sum(0))
        code = pos.astype(np.uint16) | ((acc[1, pos] >= acc[0, pos]).astype(np.uint16) << 15)
        sizes.append(len(code))
        chunks.append(code)
    raw = np.concatenate(chunks).astype("<u2").tobytes()
    return {"sizes": sizes, "data": base64.b64encode(raw).decode()}


def sync_learning_flag():
    if supabase:
        try:
            response = supabase.table("snn_state").select("learning_active").limit(1).execute()
            if response.data:
                telemetry_state["learning_active"] = response.data[0].get("learning_active", False)
        except Exception as e:
            print("Supabase fetch error:", e)


def snn_loop():
    device = os.environ.get("SNN_DEVICE", "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("SNN_DEVICE requested CUDA but it is not available; using CPU")
        device = "cpu"
    path = os.environ.get("SNN_PATH", "event")

    readout = gesture.Readout()
    frozen = gesture.load_net()
    dense = None
    if path == "dense":
        dense = ShallowSNN().to(device)
        with torch.no_grad():
            dense.fc1.weight.copy_(frozen.W1T.t())
            dense.fc1.bias.zero_()

    recs = data.index()
    held_out = [i for i, r in enumerate(recs) if r["user"] in readout.test_users]
    rng = random.Random()
    learner_net, learner = None, None
    print(f"SNN worker started: {len(held_out)} held-out clips, {path} path.")

    while True:
        i = rng.choice(held_out)
        data.build_one(i, recs[i])
        clip = data.load_clip(i)
        total = np.zeros(C)
        n_windows = clip.T // STEPS
        for k in range(n_windows):
            start = time.perf_counter()
            sync_learning_flag()
            learning = telemetry_state["learning_active"]
            t0 = k * STEPS
            a, b = clip.off[t0], clip.off[t0 + STEPS]
            events = float(clip.cnt[a:b].sum())

            if learning:
                # STDP works on a copy, so switching it off restores the weights the read-out was fitted to.
                if learner_net is None:
                    learner_net = frozen.clone()
                    learner = STDP(learner_net, lr=float(os.environ.get("SNN_STDP_LR", "0.1")))
                learner.reset()
                c0 = time.perf_counter()
                r = learner_net.run(clip, t0, t0 + STEPS, inhibition=True, stdp=learner, record=True)
                compute_ms = (time.perf_counter() - c0) * 1000
                S1, used = r["S1"], "event"
            elif dense is not None:
                learner_net = learner = None
                x = torch.from_numpy(clip.dense_frames(t0, t0 + STEPS)).unsqueeze(1).to(device)
                c0 = time.perf_counter()
                with torch.no_grad():
                    s1, _ = dense(x, apply_inhibition=True)
                S1, used = s1[:, 0].cpu(), "dense"
                compute_ms = (time.perf_counter() - c0) * 1000
            else:
                learner_net = learner = None
                c0 = time.perf_counter()
                r = frozen.run(clip, t0, t0 + STEPS, inhibition=True, record=True)
                compute_ms = (time.perf_counter() - c0) * 1000
                S1, used = r["S1"], "event"

            probs = None
            if not learning:
                total += readout.probs(S1.numpy())
                probs = (total / (k + 1)).round(4).tolist()
            spikes = int(S1.sum())
            telemetry_state.update({
                "status": "",
                "time_step": telemetry_state["time_step"] + 1,
                "label": recs[i]["label"],
                "user": recs[i]["user"],
                "window": k + 1,
                "windows": n_windows,
                "probs": probs,
                "frames": event_frames(clip, t0),
                "spike_rate": spikes,
                "input_events": int(events),
                "compute_ms": round(compute_ms, 2),
                "sops": int(events * H + spikes * C),
                "dense_macs": int(STEPS * (N_PIX * H + H * C)),
                "device": device,
                "path": used,
            })
            time.sleep(max(0.0, 0.5 - (time.perf_counter() - start)))


def snn_worker():
    try:
        snn_loop()
    except Exception as e:
        telemetry_state["status"] = f"The network could not start: {type(e).__name__}: {e}"
        telemetry_state["time_step"] += 1
        raise


threading.Thread(target=snn_worker, daemon=True).start()


@app.get("/")
def get_dashboard():
    return FileResponse("index.html")


@app.websocket("/ws/spikes")
async def websocket_spikes(websocket: WebSocket):
    await websocket.accept()
    sent = None
    try:
        while True:
            now = (telemetry_state["time_step"], telemetry_state["learning_active"])
            if now != sent:
                sent = now
                await websocket.send_json(dict(telemetry_state))
            await asyncio.sleep(0.03)
    except WebSocketDisconnect:
        print("Client disconnected.")


@app.post("/toggle_learning")
async def toggle_learning():
    """Switch online STDP on or off (mirrored to Supabase when it is configured)."""
    new_state = not telemetry_state["learning_active"]
    if supabase:
        try:
            res = supabase.table("snn_state").select("id").limit(1).execute()
            if res.data:
                supabase.table("snn_state").update({"learning_active": new_state}).eq("id", res.data[0]["id"]).execute()
        except Exception as e:
            return {"status": "error", "message": str(e)}
    telemetry_state["learning_active"] = new_state
    return {"status": "success", "learning_active": new_state}
