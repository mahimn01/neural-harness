"""Load one experiment arm as an mlx model.

Arms
  base              Qwen/Qwen3.5-0.8B as released
  edited            the published Astra-edited checkpoint (weights already merged). Built as
                    base + the two edited tensors copied byte-for-byte from that checkpoint
                    (models/edited_tensors.safetensors, sha256-checked against the model card
                    on every load); the other 486 tensors are byte-identical to base anyway.
  adapter@<scale>   base + the rank-1 LoRA from delta_to_lora.py, kept UNMERGED at runtime
                    (y = W x + scale * B (A x)); scale 1.0 should behave like `edited`
  merged@<scale>    base with scale * B A added into the bf16 weights before inference

Read-only: loads files from models/ and adapters/, writes nothing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.tuner.lora import LoRALinear

ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "models" / "base"
EDITED_TENSORS = ROOT / "models" / "edited_tensors.safetensors"
ADAPTER_DIR = ROOT / "adapters" / "astra_loop_fix" / "mlx"
# sha256 of the raw bf16 bytes, as published in the edited model's card.
EDITED_SHA256 = {
    "model.language_model.layers.15.mlp.down_proj.weight": "82e2d733ea64feaeb4af93a1e065641d3df98b494a8b7576ef2f52e90fe2ee53",
    "model.language_model.layers.19.mlp.down_proj.weight": "8ef3c61bc36af113ad58e89dbb0a4a14dcba5a45cb750c15ab515c82ddd12eb2",
}


def parse_arm(arm: str) -> tuple[str, float]:
    """'adapter@1.5' -> ('adapter', 1.5); 'base' -> ('base', 0.0)."""
    kind, _, scale = arm.partition("@")
    if kind not in {"base", "edited", "adapter", "merged"}:
        raise ValueError(f"unknown arm {arm!r}")
    if kind in {"adapter", "merged"} and not scale:
        raise ValueError(f"arm {arm!r} needs a scale, e.g. {kind}@1.0")
    return kind, float(scale) if scale else 0.0


def _get_module(model: nn.Module, path: str) -> tuple[nn.Module, str]:
    """Return (parent module, attribute name) for a dotted path such as language_model.model.layers.15.mlp.down_proj."""
    parts = path.split(".")
    obj = model
    for p in parts[:-1]:
        obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
    return obj, parts[-1]


def load_adapter_weights(adapter_dir: Path = ADAPTER_DIR) -> dict[str, tuple[mx.array, mx.array]]:
    """{module path: (lora_a [in x r], lora_b [r x out])} for exactly the edited modules."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    w = mx.load(str(adapter_dir / "adapters.safetensors"))
    return {m: (w[f"{m}.lora_a"], w[f"{m}.lora_b"]) for m in cfg["exact_modules"]}


def load_arm(arm: str):
    """Return (model, tokenizer) for an arm. The tokenizer is identical across arms."""
    kind, scale = parse_arm(arm)
    model, tokenizer = load(str(BASE_DIR))
    if kind == "edited":
        tensors = mx.load(str(EDITED_TENSORS))
        if set(tensors) != set(EDITED_SHA256):
            raise ValueError(f"{EDITED_TENSORS} holds {sorted(tensors)}, expected {sorted(EDITED_SHA256)}")
        for key, w in tensors.items():
            digest = hashlib.sha256(np.array(w.view(mx.uint16)).tobytes()).hexdigest()
            if digest != EDITED_SHA256[key]:
                raise ValueError(f"{key}: sha256 {digest} does not match the published edit")
            parent, name = _get_module(model, key.removesuffix(".weight").replace("model.language_model", "language_model.model"))
            getattr(parent, name).weight = w
    if kind in {"adapter", "merged"}:
        for path, (a, b) in load_adapter_weights().items():
            parent, name = _get_module(model, path)
            linear = getattr(parent, name)
            if kind == "adapter":
                # Runtime LoRA: base weight untouched, delta added in float32 then cast back.
                lora = LoRALinear.from_base(linear, r=a.shape[1], dropout=0.0, scale=scale)
                lora.lora_a, lora.lora_b = a, b
                setattr(parent, name, lora)
            else:
                # Merge in float32, round once to the layer's dtype (bf16).
                w = linear.weight
                linear.weight = (w.astype(mx.float32) + scale * (b.T @ a.T)).astype(w.dtype)
    model.eval()
    mx.eval(model.parameters())
    return model, tokenizer
