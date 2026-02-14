import os
import sys
import numpy as np
import torch
from fastapi import FastAPI, HTTPException

# ---- Fix Python path (critical for Docker + CLI) ----
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.checkpoint import load_checkpoint

from src.agent.dqn_agent import DQNAgent
from src.api.schemas import PredictRequest, PredictResponse

# ---- Configuration ----
MODEL_PATH = os.getenv("MODEL_PATH", "models/latest_model.pth")

app = FastAPI(title="Atari DQN Inference API")

agent = None


@app.on_event("startup")
def load_model():
    global agent

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model not found at {MODEL_PATH}")

    # Pong has 6 actions; safe default for Atari
    agent = DQNAgent(num_actions=6)
    load_checkpoint(agent.q_network, path=MODEL_PATH)
    agent.q_network.eval()



@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    global agent

    if agent is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    state = np.array(request.state, dtype=np.float32)

    # ---- Validate shape ----
    if state.shape != (4, 84, 84):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid state shape {state.shape}, expected (4,84,84)",
        )

    try:
        action = agent.select_action(state, training=False)
        return PredictResponse(action=int(action))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
