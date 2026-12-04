"""CPU spectral audit of the linear update stored in a PEFT LoRA adapter.

The QR reduction follows the MIT-licensed lora-circuit-svd utility by Petr
Shipitsin and Cohærence Research. No base weights, inference or PyTorch required.
"""

import json
import math
import re
import struct
from pathlib import Path

import numpy as np


_FACTOR = re.compile(r"^(?P<module>.+)\.lora_(?P<side>A|B)(?:\.(?P<slot>[^.]+))?\.weight$")
_LAYER = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.")
_DTYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "F64": "<f8"}


def exact_lowrank_svd(a, b, scale=1.0):
    """Return singular values of scale * B @ A from reduced QR factors."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or min(*a.shape, *b.shape) == 0 or a.shape[0] != b.shape[1]:
        raise ValueError("Expected A[r,in] and B[out,r] with matching positive rank.")
    if not (np.isfinite(scale) and np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("LoRA scale and factors must be finite.")
    rb = np.linalg.qr(b, mode="r")
    ra = np.linalg.qr(a.T, mode="r")
    return np.linalg.svd((rb @ ra.T) * scale, compute_uv=False)


def _read_header(stream, size):
    prefix = stream.read(8)
    if len(prefix) != 8:
        raise ValueError("Truncated safetensors header.")
    length, = struct.unpack("<Q", prefix)
    if not 0 < length <= min(size - 8, 100_000_000):
        raise ValueError("Invalid safetensors header length.")
    header = json.loads(stream.read(length).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header.")
    header.pop("__metadata__", None)
    return header, 8 + length


def _read_factor(stream, start, size, info):
    dtype = info["dtype"]
    shape = info["shape"]
    if dtype not in _DTYPES or len(shape) != 2 or any(type(d) is not int or d < 1 for d in shape):
        raise ValueError("LoRA factors must be two-dimensional BF16, F16, F32 or F64 tensors.")
    lo, hi = info["data_offsets"]
    disk_dtype = np.dtype(_DTYPES[dtype])
    if not (type(lo) is int and type(hi) is int and 0 <= lo < hi <= size - start):
        raise ValueError("Invalid factor offsets in safetensors file.")
    if hi - lo != math.prod(shape) * disk_dtype.itemsize:
        raise ValueError("Factor byte count differs from declared shape.")
    stream.seek(start + lo)
    values = np.frombuffer(stream.read(hi - lo), dtype=disk_dtype)
    if dtype == "BF16":
        values = (values.astype(np.uint32) << 16).view(np.float32)
    return values.reshape(shape)


def _profile(s):
    squared = s ** 2
    energy = float(squared.sum())
    if not np.isfinite(energy):
        raise ValueError("Could not represent the adapter energy in float64.")
    distribution = squared[squared > 0] / energy if energy else np.array([])
    return {
        "singular_values": s.tolist(),
        "frob": math.sqrt(energy),
        "spectral": float(s[0]),
        "energy": energy,
        "top1_energy_share": float(squared[0] / energy) if energy else None,
        "stable_rank": float(energy / squared[0]) if energy else None,
        "effective_rank": float(np.exp(-distribution @ np.log(distribution))) if energy else None,
    }


def _summary(rows):
    result = {}
    for row in rows:
        result.setdefault(row["projection"], []).append(row)
    for proj, matrices in result.items():
        summary = {"count": len(matrices), "nonzero_count": sum(m["energy"] > 0 for m in matrices)}
        for field in ("frob", "spectral", "stable_rank", "effective_rank", "top1_energy_share"):
            values = [m[field] for m in matrices if m[field] is not None]
            summary["mean_" + field] = sum(values) / len(values) if values else None
        result[proj] = summary
    return result


def _pattern_value(module, patterns, default):
    # PEFT patterns are suffix regular expressions, resolved in insertion order.
    for pattern, value in patterns.items():
        if re.match(rf"(.*\.)?({pattern})$", module):
            return value
    return default


def audit_adapter(adapter_dir, *, shared_kv_layers=()):
    """Audit stored linear LoRA pairs and optional logical V uses in shared K/V layers."""
    directory = Path(adapter_dir)
    config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    if str(config.get("peft_type", "LORA")).upper() != "LORA" or config.get("use_dora") or config.get("use_qalora"):
        raise ValueError("Only ordinary linear LoRA and rank-stabilized LoRA are supported.")
    if "lora_alpha" not in config or "r" not in config:
        raise ValueError("adapter_config.json must provide r and lora_alpha.")
    weight_path = directory / "adapter_model.safetensors"
    weight_size = weight_path.stat().st_size
    shared = set(shared_kv_layers)
    if any(type(idx) is not int or idx < 0 for idx in shared):
        raise ValueError("Shared K/V layers must be nonnegative integer layer indices.")
    rows = []
    with weight_path.open("rb") as stream:
        header, start = _read_header(stream, weight_size)
        pairs = {}
        slots = set()
        for key in header:
            match = _FACTOR.fullmatch(key)
            if match:
                slots.add(match["slot"])
                pairs.setdefault(match["module"], {})[match["side"]] = key
            elif any(part in key for part in (".lora_", ".lora_embedding_")):
                raise ValueError(f"Unsupported LoRA tensor layout: {key}")
        if not pairs or len(slots) != 1:
            raise ValueError("Expected one adapter with at least one pair of linear LoRA factors.")
        for module, keys in sorted(pairs.items()):
            if set(keys) != {"A", "B"}:
                raise ValueError(f"Missing LoRA factor in {module}.")
            a, b = [_read_factor(stream, start, weight_size, header[keys[side]]) for side in ("A", "B")]
            rank = _pattern_value(module, config.get("rank_pattern", {}), config["r"])
            alpha = _pattern_value(module, config.get("alpha_pattern", {}), config["lora_alpha"])
            if type(rank) is not int or rank != a.shape[0]:
                raise ValueError(f"Stored rank and configured rank differ for {module}.")
            scale = float(alpha) / (math.sqrt(rank) if config.get("use_rslora") else rank)
            layer = _LAYER.search(module)
            rows.append(dict(module=module, projection=module.rsplit(".", 1)[-1],
                             layer=int(layer[1]) if layer else None, rank=rank, scale=scale,
                             **_profile(exact_lowrank_svd(a, b, scale))))
    logical = list(rows)
    modules = {row["module"] for row in rows}
    seen_k = set()
    mirrors = []
    for row in rows:
        if row["projection"] == "k_proj" and row["layer"] in shared:
            seen_k.add(row["layer"])
            dest = row["module"][:-len("k_proj")] + "v_proj"
            if dest not in modules:
                mirrors.append(dest)
                logical.append(dict(row, module=dest, projection="v_proj"))
    if seen_k != shared:
        raise ValueError(f"Missing K projection for shared layers {sorted(shared - seen_k)}.")
    return {
        "spectrum_method": "singular values of scale * R_B @ R_A.T",
        "matrix_count": len(rows),
        "unanalysed_tensor_count": len(header) - 2 * len(rows),
        "stored_global_frob": math.sqrt(sum(row["energy"] for row in rows)),
        "logical_global_frob": math.sqrt(sum(row["energy"] for row in logical)),
        "derived_logical_v_modules": mirrors,
        "projection_summary": _summary(rows),
        "logical_projection_summary": _summary(logical),
        "matrices": rows,
    }
