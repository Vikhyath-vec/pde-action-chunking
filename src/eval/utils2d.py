"""Helpers for trained 2D models: loading a run and band-limited resampling of 2D fields."""
import json
import sys
import torch
sys.path[:0] = ["src", "experiments"]
from models.models2d import build_model2d
from data.pde1d import fourier_resample

fn = lambda x: x.flatten(-2).norm(dim=-1)


def load(rd):
    cfg = json.load(open(rd + "/config.json"))
    m = build_model2d(cfg["arch"], k=cfg["k"], c=cfg["c"], S=cfg["S"], h=cfg["h"], scale=cfg["scale"], modes=cfg["modes"] or None)
    m.load_state_dict(torch.load(rd + "/model.pt", map_location="cpu"))
    return m.eval().requires_grad_(False)


def lift(r, n):
    return fourier_resample(fourier_resample(r, n).transpose(-1, -2), n).transpose(-1, -2)
