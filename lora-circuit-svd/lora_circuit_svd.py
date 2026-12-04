#!/usr/bin/env python3
"""lora-circuit-svd: Exact QR-SVD Circuit Diagnostics & Norm-Matched Adapter Exporter.

Authors: Petr Shipitsin, Cohærence Research (https://cohaerence.art)
License: MIT

Zero-PyTorch pure-NumPy utility for inspecting low-rank PEFT (.safetensors) updates across
attention routing (`q_proj`, `k_proj`), attention output-writing (`v_proj`, `o_proj`), and MLP
projections, and exporting exact Frobenius-norm-matched control adapters for vLLM evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import shutil
import struct
from typing import Any

import numpy as np

PROJ_RE = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.(lora_A|lora_B)\.weight$")


def load_safetensors_numpy(path: pathlib.Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Read `.safetensors` (BF16 / F16 / F32) into float32 NumPy arrays without PyTorch."""
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    tensors: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        dt = info["dtype"]
        shape = tuple(info["shape"])
        s_off, e_off = info["data_offsets"]
        buf = raw[data_start + s_off : data_start + e_off]
        dtypes[key] = dt
        if dt == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).reshape(shape).copy()
        elif dt == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32).reshape(shape).copy()
        elif dt == "F32":
            arr = np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype: {dt}")
        tensors[key] = arr
    return tensors, dtypes


def float32_to_bf16_uint16(arr: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even float32 -> bfloat16 conversion."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounding_bias = np.uint32(0x7FFF) + lsb
    not_nan = (u32 & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
    rounded = np.where(not_nan, u32 + rounding_bias, u32)
    return (rounded >> 16).astype(np.uint16)


def save_safetensors_bf16(tensors: dict[str, np.ndarray], path: pathlib.Path) -> None:
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    blobs: list[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        arr = tensors[key]
        u16 = float32_to_bf16_uint16(arr)
        raw = u16.tobytes()
        header[key] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    h_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(h_bytes) % 8)) % 8
    h_bytes = h_bytes + (b" " * pad)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(h_bytes)))
        f.write(h_bytes)
        for b in blobs:
            f.write(b)


def exact_lowrank_svd(lora_a: np.ndarray, lora_b: np.ndarray, scale: float) -> np.ndarray:
    """Exact singular values of `scale * (B @ A)` via reduced QR on an `r x r` core."""
    _, r_b = np.linalg.qr(lora_b.astype(np.float64), mode="reduced")
    _, r_a = np.linalg.qr(lora_a.astype(np.float64).T, mode="reduced")
    core = (r_b @ r_a.T) * float(scale)
    return np.linalg.svd(core, compute_uv=False)


def analyze_adapter(
    adapter_dir: pathlib.Path,
    *,
    qk_scale: float = 0.78,
    vo_scale: float = 0.45,
    keqv_layers: tuple[int, ...] = (),
) -> dict[str, Any]:
    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {"r": 16, "lora_alpha": 32}
    rank = int(cfg.get("r", 16))
    alpha = float(cfg.get("lora_alpha", 32))
    base_scale = alpha / max(1, rank)

    tensors, _ = load_safetensors_numpy(adapter_dir / "adapter_model.safetensors")
    pairs: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for k, arr in tensors.items():
        m = PROJ_RE.search(k)
        if m:
            l_idx, proj, ab = int(m.group(1)), m.group(2), m.group(3)
            pairs.setdefault((l_idx, proj), {})[ab] = arr

    by_proj: dict[str, list[dict[str, float]]] = {}
    e_qk, e_vo, e_mlp = 0.0, 0.0, 0.0

    for (l_idx, proj), d in sorted(pairs.items()):
        if "lora_A" not in d or "lora_B" not in d:
            continue
        sv = exact_lowrank_svd(d["lora_A"], d["lora_B"], base_scale)
        frob_sq = float(np.sum(sv ** 2))
        spec = float(sv[0]) if len(sv) else 0.0
        srank = frob_sq / max(1e-12, spec ** 2)
        p = (sv ** 2) / max(1e-12, frob_sq)
        p_nz = p[p > 1e-15]
        erank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
        top1 = float((spec ** 2) / max(1e-12, frob_sq))

        by_proj.setdefault(proj, []).append({
            "layer": l_idx,
            "frob": math.sqrt(frob_sq),
            "spectral": spec,
            "stable_rank": srank,
            "effective_rank": erank,
            "top1_energy_share": top1,
        })
        if proj in ("q_proj", "k_proj"):
            e_qk += frob_sq
            if proj == "k_proj" and l_idx in keqv_layers and (l_idx, "v_proj") not in pairs:
                e_vo += frob_sq
        elif proj in ("v_proj", "o_proj"):
            e_vo += frob_sq
        else:
            e_mlp += frob_sq

    total_attn_e = e_qk + e_vo
    frob_unscaled = math.sqrt(total_attn_e + e_mlp)
    frob_asym = math.sqrt((qk_scale ** 2) * e_qk + (vo_scale ** 2) * e_vo + e_mlp)
    matched_uniform = math.sqrt(((qk_scale ** 2) * e_qk + (vo_scale ** 2) * e_vo) / max(1e-12, total_attn_e))

    summary_proj = {}
    for proj, items in by_proj.items():
        n = max(1, len(items))
        summary_proj[proj] = {
            "count": len(items),
            "mean_frob": round(sum(x["frob"] for x in items) / n, 5),
            "mean_spectral": round(sum(x["spectral"] for x in items) / n, 5),
            "mean_stable_rank": round(sum(x["stable_rank"] for x in items) / n, 4),
            "mean_effective_rank": round(sum(x["effective_rank"] for x in items) / n, 4),
            "mean_top1_energy_share": round(sum(x["top1_energy_share"] for x in items) / n, 4),
        }

    return {
        "rank": rank,
        "lora_alpha": alpha,
        "tensor_count": len(tensors),
        "keqv_mirrored_layers": list(keqv_layers),
        "qk_frob_energy_share": round(e_qk / max(1e-12, total_attn_e), 4),
        "vo_frob_energy_share": round(e_vo / max(1e-12, total_attn_e), 4),
        "global_frob_unscaled": round(frob_unscaled, 6),
        "global_frob_asymmetric": round(frob_asym, 6),
        "asymmetric_scales": {"qk_scale": qk_scale, "vo_scale": vo_scale},
        "exact_norm_matched_uniform_scale": round(matched_uniform, 6),
        "projection_summary": summary_proj,
    }


def export_variant(
    src_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    *,
    qk_scale: float,
    vo_scale: float,
    keqv_layers: tuple[int, ...] = (),
    vllm_gemma4_remap: bool = False,
    base_model_override: str | None = None,
) -> None:
    tensors, _ = load_safetensors_numpy(src_dir / "adapter_model.safetensors")
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    out: dict[str, np.ndarray] = {}
    for k, arr in tensors.items():
        nk = k.replace("base_model.model.model.language_model.", "base_model.model.language_model.model.") if vllm_gemma4_remap else k
        if (".v_proj." in nk or ".o_proj." in nk) and ".lora_B" in nk:
            out[nk] = arr * float(vo_scale)
        elif (".q_proj." in nk or ".k_proj." in nk) and ".lora_B" in nk:
            out[nk] = arr * float(qk_scale)
        else:
            out[nk] = arr.copy()

    if keqv_layers:
        ratio = float(vo_scale) / max(1e-8, float(qk_scale))
        prefix = "base_model.model.language_model.model.layers" if vllm_gemma4_remap else "base_model.model.model.language_model.layers"
        for idx in keqv_layers:
            kp = f"{prefix}.{idx}.self_attn.k_proj"
            vp = f"{prefix}.{idx}.self_attn.v_proj"
            if f"{kp}.lora_A.weight" in out and f"{vp}.lora_A.weight" not in out:
                out[f"{vp}.lora_A.weight"] = out[f"{kp}.lora_A.weight"].copy()
                out[f"{vp}.lora_B.weight"] = out[f"{kp}.lora_B.weight"] * ratio

    save_safetensors_bf16(out, dst_dir / "adapter_model.safetensors")
    cfg_p = src_dir / "adapter_config.json"
    if cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        if base_model_override:
            cfg["base_model_name_or_path"] = base_model_override
        (dst_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def parse_layers(s: str) -> tuple[int, ...]:
    if not s.strip():
        return ()
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def main() -> int:
    ap = argparse.ArgumentParser(description="QR-SVD circuit diagnostics & Frobenius-norm-matched LoRA control exporter.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Compute exact QR-SVD spectrum and Frobenius-matched uniform scale.")
    p_an.add_argument("adapter_dir", type=pathlib.Path)
    p_an.add_argument("--qk-scale", type=float, default=0.78)
    p_an.add_argument("--vo-scale", type=float, default=0.45)
    p_an.add_argument("--keqv-layers", type=str, default="", help="Comma-separated shared K=V layer indices (e.g. 5,11,17,23,29,35,41,47,53,59 for Gemma-4-31B).")
    p_an.add_argument("--json-out", type=pathlib.Path, default=None)

    p_ex = sub.add_parser("export-controls", help="Export 2x2 control suite (unscaled, asymmetric, uniform_matched, inverted).")
    p_ex.add_argument("adapter_dir", type=pathlib.Path)
    p_ex.add_argument("output_root", type=pathlib.Path)
    p_ex.add_argument("--qk-scale", type=float, default=0.78)
    p_ex.add_argument("--vo-scale", type=float, default=0.45)
    p_ex.add_argument("--keqv-layers", type=str, default="")
    p_ex.add_argument("--vllm-gemma4-remap", action="store_true")
    p_ex.add_argument("--base-model-path", type=str, default=None)

    args = ap.parse_args()
    keqv = parse_layers(args.keqv_layers)
    rep = analyze_adapter(args.adapter_dir, qk_scale=args.qk_scale, vo_scale=args.vo_scale, keqv_layers=keqv)

    if args.cmd == "analyze":
        txt = json.dumps(rep, indent=2)
        print(txt)
        if args.json_out:
            args.json_out.write_text(txt + "\n", encoding="utf-8")
        return 0

    u_scale = rep["exact_norm_matched_uniform_scale"]
    variants = [
        ("ctrl_unscaled_100_100", 1.0, 1.0),
        ("ctrl_asymmetric", args.qk_scale, args.vo_scale),
        ("ctrl_uniform_matched", u_scale, u_scale),
        ("ctrl_inverted", args.vo_scale, args.qk_scale),
    ]
    for name, qk_s, vo_s in variants:
        export_variant(
            args.adapter_dir,
            args.output_root / name,
            qk_scale=qk_s,
            vo_scale=vo_s,
            keqv_layers=keqv,
            vllm_gemma4_remap=args.vllm_gemma4_remap,
            base_model_override=args.base_model_path,
        )
    (args.output_root / "svd_control_manifest.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"Exported 4 norm-controlled adapters (uniform_matched={u_scale:.6f}) -> {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
