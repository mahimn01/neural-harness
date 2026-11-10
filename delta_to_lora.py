"""Turn the Astra weight edit into a LoRA adapter, and check that it is exact.

What it does
  1. Reads the base and edited Qwen3.5-0.8B safetensors byte-for-byte and lists every
     tensor whose raw bytes differ (no tolerance, so nothing is missed).
  2. For each changed matrix: counts changed entries, finds which rows/columns moved,
     and computes the singular values of delta = edited - base (float64 SVD).
  3. Keeps the smallest rank r whose low-rank part holds >= 99.99% of the delta's
     Frobenius norm, and splits it into LoRA factors B (out x r) and A (r x in).
  4. Verifies base + 1.0 * B @ A, rounded back to bf16, reproduces the edited weights.
  5. Writes the adapter (float32, a few hundred KB) in two layouts:
       adapters/astra_loop_fix/                PEFT layout (adapter_model.safetensors)
       adapters/astra_loop_fix/mlx/            mlx-lm layout (adapters.safetensors)
     plus adapters/astra_loop_fix/report.json with every number printed here.

Why: if the edit is exactly low-rank, it can live as a removable, scalable adapter
instead of a new 1.7 GB checkpoint.

Run:  .venv/bin/python delta_to_lora.py [--base models/base] [--edited models/edited]
Changes: only writes files under adapters/astra_loop_fix/. Never touches the models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

FROB_TARGET = 0.9999  # keep rank until ||delta_r||_F / ||delta||_F >= this


def read_safetensors_raw(path: Path) -> tuple[dict, bytes]:
    """Return (header, data blob) of a safetensors file without decoding tensors."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        blob = f.read()
    header.pop("__metadata__", None)
    return header, blob


def raw_bytes(header: dict, blob: bytes, key: str) -> bytes:
    start, end = header[key]["data_offsets"]
    return blob[start:end]


def bf16_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    """Exact bf16 -> float32 (bf16 is the top 16 bits of a float32)."""
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return u16.view(np.float32).reshape(shape)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round float32 -> bf16 with round-to-nearest-even; returns the uint16 bit pattern."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = ((u >> 16) & 1) + np.uint32(0x7FFF)
    return ((u + rounding) >> 16).astype(np.uint16)


def single_file(model_dir: Path) -> Path:
    files = sorted(model_dir.glob("*.safetensors"))
    if len(files) != 1:
        raise SystemExit(f"expected exactly one safetensors file in {model_dir}, found {files}")
    return files[0]


def analyse_and_factor(name: str, base: np.ndarray, edited: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    """Describe one delta matrix and return (stats, B, A) for its minimal-rank LoRA."""
    delta = edited.astype(np.float64) - base.astype(np.float64)
    changed = delta != 0
    cols = np.flatnonzero(changed.any(axis=0))
    rows = np.flatnonzero(changed.any(axis=1))

    # SVD of the delta. Only the changed columns carry signal, so factor that block
    # (identical singular values, much faster) and scatter A back to full width.
    U, S, Vt = np.linalg.svd(delta[:, cols], full_matrices=False)
    total = float(np.sqrt((S**2).sum()))
    captured = np.sqrt(np.cumsum(S**2)) / total
    rank = int(np.searchsorted(captured, FROB_TARGET) + 1)

    root = np.sqrt(S[:rank])
    B = (U[:, :rank] * root).astype(np.float32)  # out x r
    A = np.zeros((rank, delta.shape[1]), dtype=np.float32)  # r x in
    A[:, cols] = (root[:, None] * Vt[:rank]).astype(np.float32)

    # Is this a pure "subtract a multiple of one direction d from each edited column"?
    # Then each changed column of delta is c_j * d. Also test whether c_j = d . W_j
    # (i.e. the edit projects d out of those columns).
    d = U[:, 0]
    coef = delta[:, cols].T @ d  # c_j for each changed column
    proj = base[:, cols].astype(np.float64).T @ d  # d . W_j
    proj_fit = float(np.dot(coef, proj) / np.dot(proj, proj))
    proj_corr = float(np.corrcoef(coef, proj)[0, 1])

    stats = {
        "tensor": name,
        "shape": list(delta.shape),
        "entries_changed": int(changed.sum()),
        "rows_changed": int(rows.size),
        "cols_changed": int(cols.size),
        "changed_cols": cols.tolist(),
        "delta_frobenius": total,
        "base_frobenius_of_changed_cols": float(np.linalg.norm(base[:, cols])),
        "singular_values_top10": S[:10].tolist(),
        "sigma2_over_sigma1": float(S[1] / S[0]) if S.size > 1 else 0.0,
        "frob_captured_by_rank": {str(k + 1): float(captured[k]) for k in range(min(8, S.size))},
        "chosen_rank": rank,
        "coef_vs_projection_fit": proj_fit,
        "coef_vs_projection_corr": proj_corr,
    }
    return stats, B, A


def verify(base: np.ndarray, edited_raw: bytes, B: np.ndarray, A: np.ndarray, scale: float) -> dict:
    """Rebuild bf16 weights from base + scale*B@A and compare with the edited tensor."""
    rebuilt_f32 = (base.astype(np.float64) + scale * (B.astype(np.float64) @ A.astype(np.float64))).astype(np.float32)
    rebuilt_bits = f32_to_bf16_bits(rebuilt_f32)
    edited_bits = np.frombuffer(edited_raw, dtype=np.uint16).reshape(rebuilt_bits.shape)
    mismatch = rebuilt_bits != edited_bits
    edited = bf16_to_f32(edited_raw, list(rebuilt_bits.shape)).astype(np.float64)
    base64 = base.astype(np.float64)
    rebuilt = bf16_to_f32(rebuilt_bits.tobytes(), list(rebuilt_bits.shape)).astype(np.float64)
    abs_err = np.abs(rebuilt - edited)
    # One bf16 ulp at the larger of |base|, |edited| (bf16 keeps 8 significant bits).
    mag = np.maximum(np.abs(base64), np.abs(edited))
    ulp = np.ldexp(1.0, np.frexp(mag)[1] - 8)
    ulps = abs_err / np.where(ulp > 0, ulp, 1)
    touched = (base64 != edited) | mismatch
    delta_norm = np.linalg.norm(edited - base64)
    # Tolerance used for PASS: bf16 machine epsilon relative + one bf16 ulp at |w| ~ 2^-5
    # (a typical large down_proj weight). bf16 itself cannot be closer than this.
    rtol, atol = 2.0**-8, 2.0**-12
    return {
        "scale": scale,
        "bf16_bit_exact": bool(not mismatch.any()),
        "bf16_mismatched_entries": int(mismatch.sum()),
        "bit_exact_frac_of_changed": float(1 - mismatch[touched].mean()),
        "within_1ulp_frac_of_changed": float((ulps[touched] <= 1).mean()),
        "max_err_in_bf16_ulps": float(ulps.max()),
        "max_abs_err": float(abs_err.max()),
        "residual_frob_over_delta_frob": float(np.linalg.norm(rebuilt - edited) / delta_norm),
        "tolerance": {"rtol": rtol, "atol": atol},
        "pass_allclose": bool(np.allclose(rebuilt, edited, rtol=rtol, atol=atol)),
        "sha256_rebuilt_bf16": hashlib.sha256(rebuilt_bits.tobytes()).hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/base")
    ap.add_argument("--edited", default="models/edited")
    ap.add_argument("--out", default="adapters/astra_loop_fix")
    args = ap.parse_args()
    out = Path(args.out)

    # Step 1: byte-level diff of every tensor.
    hb, blob_b = read_safetensors_raw(single_file(Path(args.base)))
    he, blob_e = read_safetensors_raw(single_file(Path(args.edited)))
    if set(hb) != set(he):
        raise SystemExit(f"tensor names differ: only-base={set(hb) - set(he)}, only-edited={set(he) - set(hb)}")
    differing = []
    for key in sorted(hb):
        if hb[key]["dtype"] != he[key]["dtype"] or hb[key]["shape"] != he[key]["shape"]:
            raise SystemExit(f"{key}: dtype/shape differ {hb[key]} vs {he[key]}")
        if raw_bytes(hb, blob_b, key) != raw_bytes(he, blob_e, key):
            differing.append(key)
    print(f"{len(hb)} tensors compared, {len(differing)} differ:")
    for k in differing:
        print("  ", k, he[k]["dtype"], he[k]["shape"])

    # Step 2-4: factor and verify each changed matrix.
    report = {"tensors_compared": len(hb), "differing": differing, "frob_target": FROB_TARGET, "matrices": []}
    peft_tensors, mlx_tensors, directions = {}, {}, []
    for key in differing:
        if he[key]["dtype"] != "BF16" or len(he[key]["shape"]) != 2:
            raise SystemExit(f"{key}: expected a 2-D BF16 matrix, got {he[key]['dtype']} {he[key]['shape']}")
        shape = he[key]["shape"]
        base = bf16_to_f32(raw_bytes(hb, blob_b, key), shape)
        edited_raw = raw_bytes(he, blob_e, key)
        stats, B, A = analyse_and_factor(key, base, bf16_to_f32(edited_raw, shape))
        stats["sha256_edited_bf16"] = hashlib.sha256(edited_raw).hexdigest()
        stats["verify_scale_1.0"] = verify(base, edited_raw, B, A, 1.0)
        report["matrices"].append(stats)
        directions.append(B[:, 0] / np.linalg.norm(B[:, 0]))

        module = key.removesuffix(".weight")  # model.language_model.layers.N.mlp.down_proj
        peft_tensors[f"base_model.model.{module}.lora_A.weight"] = A
        peft_tensors[f"base_model.model.{module}.lora_B.weight"] = B
        mlx_module = module.replace("model.language_model", "language_model.model")
        mlx_tensors[f"{mlx_module}.lora_a"] = np.ascontiguousarray(A.T)  # in x r
        mlx_tensors[f"{mlx_module}.lora_b"] = np.ascontiguousarray(B.T)  # r x out

        v = stats["verify_scale_1.0"]
        print(f"\n{key}\n  entries changed {stats['entries_changed']:,} "
              f"({stats['rows_changed']} rows x {stats['cols_changed']} cols)")
        print("  singular values:", ", ".join(f"{s:.4g}" for s in stats["singular_values_top10"][:6]))
        print(f"  sigma2/sigma1 = {stats['sigma2_over_sigma1']:.3e}; rank kept = {stats['chosen_rank']}"
              f" (captures {stats['frob_captured_by_rank'][str(stats['chosen_rank'])]:.8f} of ||delta||_F)")
        print(f"  coef vs d.W_j: fit {stats['coef_vs_projection_fit']:.4f}, corr {stats['coef_vs_projection_corr']:.4f}")
        print(f"  rebuild @1.0: PASS={v['pass_allclose']} (rtol 2^-8, atol 2^-12); "
              f"bit-exact {v['bit_exact_frac_of_changed']:.2%} / <=1 ulp {v['within_1ulp_frac_of_changed']:.2%} "
              f"of changed entries; max {v['max_err_in_bf16_ulps']:.0f} ulp = {v['max_abs_err']:.2e}; "
              f"residual {v['residual_frob_over_delta_frob']:.2e} of ||delta||_F")
        print(f"  sha256 edited bf16 = {stats['sha256_edited_bf16']}")

    if len(directions) == 2:
        report["cosine_between_layer_directions"] = float(abs(directions[0] @ directions[1]))
        print(f"\n|cos| between the two edited directions: {report['cosine_between_layer_directions']:.4f}")

    # Step 5: write the adapter in PEFT and mlx-lm layouts.
    ranks = sorted({m["chosen_rank"] for m in report["matrices"]})
    if len(ranks) != 1:
        raise SystemExit(f"matrices need different ranks {ranks}; a single-rank adapter config cannot hold them")
    r = ranks[0]
    modules = [k.removesuffix(".weight") for k in differing]
    (out / "mlx").mkdir(parents=True, exist_ok=True)
    save_file(peft_tensors, str(out / "adapter_model.safetensors"))
    (out / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "Qwen/Qwen3.5-0.8B",
        "revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "r": r, "lora_alpha": r, "lora_dropout": 0.0, "bias": "none",
        "target_modules": modules, "fan_in_fan_out": False, "use_rslora": False,
    }, indent=2) + "\n")
    save_file(mlx_tensors, str(out / "mlx" / "adapters.safetensors"))
    (out / "mlx" / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora",
        "num_layers": 24,
        "lora_parameters": {"rank": r, "scale": 1.0, "dropout": 0.0, "keys": ["mlp.down_proj"]},
        "exact_modules": [m.replace("model.language_model", "language_model.model") for m in modules],
        "note": "Only the exact_modules carry weights; harness/lora.py attaches exactly those.",
    }, indent=2) + "\n")
    report["adapter_files"] = {
        f: {"bytes": (out / f).stat().st_size, "sha256": hashlib.sha256((out / f).read_bytes()).hexdigest()}
        for f in ["adapter_model.safetensors", "mlx/adapters.safetensors"]
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nadapter rank {r} written to {out}/ "
          f"({report['adapter_files']['adapter_model.safetensors']['bytes']:,} bytes)")


if __name__ == "__main__":
    main()
