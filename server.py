import asyncio
import threading
import os
import time
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from supabase import create_client, Client
from dotenv import load_dotenv

import numpy as np
from ingestion import get_dataloader
from snn_core import ShallowSNN
from stdp_learning import STDPLearningProtocol

load_dotenv()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Supabase
url: str = os.environ.get("SUPABASE_URL")
key: str = os.environ.get("SUPABASE_KEY")
if url and key:
    supabase: Client = create_client(url, key)
else:
    print("Warning: Missing Supabase URL or Key in .env")
    supabase = None

# Shared Telemetry State
telemetry_state = {
    "spike_rate": 0,
    "learning_active": False,
    "time_step": 0,
    # measured per 500 ms window (see snn_simulation_loop)
    "input_events": 0,
    "sparsity": 0.0,
    "compute_ms": 0.0,
    "sops": 0,
    "dense_macs": 0,
    "device": "cpu",
}

def snn_simulation_loop():
    print("Initializing SNN Engine for worker thread...")
    
    # Device selection. Default is CPU: the PyTorch build in requirements (2.5.x + cu121) has no kernels
    # for Blackwell GPUs (sm_120, e.g. RTX 50-series), so CUDA fails there with "no kernel image".
    # Set SNN_DEVICE=cuda on a machine whose PyTorch build supports the GPU. Tensors are mapped with
    # `.to(device)` in `ingestion.py` and `snn_core.py`.
    device = os.environ.get("SNN_DEVICE", "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("SNN_DEVICE requested CUDA but it is not available; using CPU")
        device = "cpu"
    telemetry_state["device"] = device
    print(f"Executing SNN pipeline on device: {device}")
        
    # Using batch_size=1 so each iteration processes 500ms of a single sample
    loader = get_dataloader(batch_size=1, device=device)
    model = ShallowSNN(init_gain=float(os.environ.get("SNN_INIT_GAIN", "6.1"))).to(device)
    stdp = STDPLearningProtocol(model, lr=float(os.environ.get("SNN_STDP_LR", "0.1")))
    
    # Compute path: "event" (default) uses the event-driven implementation from bench/sparse_snn.py,
    # which only touches pixels that actually received events and is verified to give the same spikes
    # as the dense reference (bench/test_equivalence.py). "dense" runs the original dense forward pass.
    path = os.environ.get("SNN_PATH", "event")
    telemetry_state["path"] = path
    if path == "event":
        from bench.sparse_snn import Net, STDP as SparseSTDP
        ev_net = Net(model.fc1.weight, model.fc1.bias, model.fc2.weight, model.fc2.bias)
        ev_stdp = SparseSTDP(ev_net, lr=float(os.environ.get("SNN_STDP_LR", "0.1")))
    print(f"Compute path: {path}")
    print("SNN worker started.")
    
    while True:
        for x_seq, _ in loader:
            start_t = time.time()
            
            # Fetch State from Supabase
            if supabase:
                try:
                    response = supabase.table("snn_state").select("learning_active").limit(1).execute()
                    if response.data:
                        telemetry_state["learning_active"] = response.data[0].get("learning_active", False)
                except Exception as e:
                    print("Supabase fetch error:", e)
                
            is_learning = telemetry_state["learning_active"]
            
            # Run SNN Forward Pass
            # x_seq: [Time=50, Batch=1, C=2, H=128, W=128]
            T = x_seq.shape[0]
            if path == "event":
                # Event encoding: (step, pixel, count) triples. The loader hands us dense frames, so this
                # conversion is outside the timed region; a real event camera would deliver them sparse.
                xs = x_seq[:, 0].reshape(T, -1).cpu()
                st_idx, px_idx = torch.nonzero(xs, as_tuple=True)
                win = type("Win", (), {})()
                win.T = T
                win.pix = px_idx
                win.cnt = xs[st_idx, px_idx]
                win.off = np.concatenate([[0], np.cumsum(np.bincount(st_idx.numpy(), minlength=T))])
                win.pix = win.pix.numpy()
                win.cnt = win.cnt.numpy()
                compute_start = time.perf_counter()
                ev_stdp.reset()
                res = ev_net.run(win, inhibition=is_learning, stdp=ev_stdp if is_learning else None,
                                 win=T, count=True)
                compute_ms = (time.perf_counter() - compute_start) * 1000.0
                total_spikes = int(res["n_s1"])
                n_events = float(res["events"])
                n_active = int(res["active_px"])
                sops = int(n_events * model.hidden_size + res["n_s1"] * 11)
            else:
                if is_learning:
                    stdp.stdp_learner.enable()
                else:
                    stdp.stdp_learner.disable()
                compute_start = time.perf_counter()
                s1_seq, s2_seq = model(x_seq, apply_inhibition=is_learning)
                if is_learning:
                    stdp.update_weights(steps=T)
                stdp.reset()
                compute_ms = (time.perf_counter() - compute_start) * 1000.0
                total_spikes = int(s1_seq.sum().item())
                n_events = float(x_seq.sum().item())
                n_active = int((x_seq > 0).sum().item())
                sops = int(n_events * model.hidden_size + total_spikes * 11)

            # total_spikes is the real spike count over the 500 ms window; silent windows are reported as 0.
            # (Earlier versions replaced 0 with a random 0-50 value; that is gone.)
            # Event-driven accounting: every input event costs one accumulate per hidden neuron (256);
            # every hidden spike costs one accumulate per output (11).
            telemetry_state.update({
                "spike_rate": total_spikes,
                "time_step": telemetry_state["time_step"] + 1,
                "input_events": int(n_events),
                "sparsity": n_active / float(x_seq[:, :1].numel()),
                "compute_ms": round(compute_ms, 2),
                "sops": sops,
                "dense_macs": int(T * (model.flat_size * model.hidden_size + model.hidden_size * 11)),
            })

            # Throttle to real-time (500ms window)
            elapsed = time.time() - start_t
            if elapsed < 0.5:
                time.sleep(0.5 - elapsed)

# Start SNN worker in a daemon thread
threading.Thread(target=snn_simulation_loop, daemon=True).start()

@app.get("/")
def get_dashboard():
    return FileResponse("index.html")

@app.websocket("/ws/spikes")
async def websocket_spikes(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            # Stream at 60Hz (approx 16.6ms)
            payload = {
                "spike_rate": telemetry_state["spike_rate"],
                "learning_active": telemetry_state["learning_active"],
                "time_step": telemetry_state["time_step"],
                "input_events": telemetry_state["input_events"],
                "sparsity": telemetry_state["sparsity"],
                "compute_ms": telemetry_state["compute_ms"],
                "sops": telemetry_state["sops"],
                "dense_macs": telemetry_state["dense_macs"],
                "device": telemetry_state["device"],
                "path": telemetry_state.get("path", "event"),
            }
            await websocket.send_json(payload)
            await asyncio.sleep(1/60.0)
    except WebSocketDisconnect:
        print("Client disconnected.")

@app.post("/toggle_learning")
async def toggle_learning():
    """
    Endpoint to toggle the learning_active state via the Admin UI.
    """
    new_state = not telemetry_state["learning_active"]
    if supabase:
        try:
            # Update the state in Supabase assuming ID 1
            # If the table structure is different, this might need adjustment.
            # Using an unconstrained update if eq("id", 1) fails
            # supabase.table("snn_state").update({"learning_active": new_state}).eq("id", 1).execute()
            
            # A safer approach for a single row table where we don't know the ID
            res = supabase.table("snn_state").select("id").limit(1).execute()
            if res.data:
                row_id = res.data[0]['id']
                supabase.table("snn_state").update({"learning_active": new_state}).eq("id", row_id).execute()
            
            telemetry_state["learning_active"] = new_state
            return {"status": "success", "learning_active": new_state}
        except Exception as e:
            return {"status": "error", "message": str(e)}
    else:
        telemetry_state["learning_active"] = new_state
        return {"status": "success", "learning_active": new_state, "note": "No Supabase configured"}
