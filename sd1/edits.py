"""Turn a candidate (layer, unit direction d) into a rank-1 weight edit in Astra's form.

Astra's edit on one down_proj matrix W (1024 x 3584): for each of 64 chosen columns j,
    W_j <- W_j - k * d * (d^T W_j)
i.e. column j's component along d is multiplied by (1 - k). The change is rank 1:
    delta = b a^T with b = -d (1024) and a_j = d^T W_j on the chosen columns, 0 elsewhere,
times the scale k. It is stored and applied as an UNMERGED rank-1 LoRA
(y = W x + k * (x . a) * b), the same mechanism Phase 0 showed matches the merged edit.

Column rule (from the brief): the 64 columns with the largest |d^T W_j|.

Read-only helpers plus `save_candidate`, which writes adapters/sd1/<name>/.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.tuner.lora import LoRALinear
from safetensors.numpy import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
ADAPTERS = ROOT / "adapters" / "sd1"
N_COLS = 64


def _mlp(model: nn.Module, layer: int) -> nn.Module:
    return model.language_model.model.layers[layer].mlp


def down_proj_weight(model: nn.Module, layer: int) -> np.ndarray:
    """Base (un-edited) down_proj weight of a layer as float32, shape (1024, 3584)."""
    lin = _mlp(model, layer).down_proj
    lin = lin.linear if isinstance(lin, LoRALinear) else lin
    return np.array(lin.weight.astype(mx.float32))


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n == 0:
        raise ValueError("direction has zero or non-finite norm")
    return v / n


def top_columns(W: np.ndarray, d: np.ndarray, n: int = N_COLS) -> np.ndarray:
    """The n columns (MLP neurons) whose output vector has the largest |d^T W_j|."""
    return np.sort(np.argsort(-np.abs(unit(d) @ W))[:n])


def rank1_factors(W: np.ndarray, d: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LoRA factors in mlx layout: lora_a (in x 1) = a, lora_b (1 x out) = -d. Scale k applied at runtime."""
    d = unit(d)
    a = np.zeros(W.shape[1], dtype=np.float64)
    a[cols] = d @ W[:, cols]
    return a[:, None].astype(np.float32), (-d)[None, :].astype(np.float32)


def attach(model: nn.Module, layer: int, lora_a: np.ndarray, lora_b: np.ndarray, scale: float):
    """Wrap layer's down_proj in a rank-1 LoRALinear. Returns an undo function."""
    mlp = _mlp(model, layer)
    original = mlp.down_proj
    if isinstance(original, LoRALinear):
        raise RuntimeError(f"layer {layer} down_proj already carries an edit")
    lora = LoRALinear.from_base(original, r=1, dropout=0.0, scale=scale)
    lora.lora_a, lora.lora_b = mx.array(lora_a), mx.array(lora_b)
    mlp.down_proj = lora
    mx.eval(lora.parameters())

    def undo() -> None:
        mlp.down_proj = original
    return undo


def jaccard(a, b) -> float:
    a, b = set(map(int, a)), set(map(int, b))
    return len(a & b) / len(a | b) if a | b else 0.0


def save_candidate(name: str, layer: int, d: np.ndarray, W: np.ndarray, meta: dict) -> Path:
    """Write adapters/sd1/<name>/{adapters.safetensors, edit.json}; returns the directory."""
    out = ADAPTERS / name
    out.mkdir(parents=True, exist_ok=True)
    d = unit(d)
    cols = top_columns(W, d)
    a, b = rank1_factors(W, d, cols)
    module = f"language_model.model.layers.{layer}.mlp.down_proj"
    save_file({f"{module}.lora_a": a, f"{module}.lora_b": b, "direction": d.astype(np.float32)},
              str(out / "adapters.safetensors"))
    (out / "edit.json").write_text(json.dumps(
        {"name": name, "layer": layer, "module": module, "cols": cols.tolist(),
         "form": "W_j <- W_j - k d (d^T W_j) on the 64 columns with largest |d^T W_j|; k = runtime scale",
         **meta}, indent=2) + "\n")
    return out


def load_candidate(name: str) -> tuple[dict, np.ndarray, np.ndarray]:
    cfg = json.loads((ADAPTERS / name / "edit.json").read_text())
    w = load_file(str(ADAPTERS / name / "adapters.safetensors"))
    return cfg, w[f"{cfg['module']}.lora_a"], w[f"{cfg['module']}.lora_b"]
