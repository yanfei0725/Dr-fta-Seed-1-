"""Convert HF safetensors back to SXW v2 (FP32 canonical master weights).

Inverse of scripts/sxw_to_safetensors.py. Preserves tensor order from the header,
recomputes the SXW v2 FNV-1a payload checksum, and embeds the original SXW metadata.
"""
import argparse
import json
import struct
from pathlib import Path
import numpy as np
from safetensors import safe_open

FNV_OFFSET = 1469598103934665603
FNV_PRIME = 1099511628211
MASK64 = (1 << 64) - 1


def fnv1a(data: bytes) -> int:
    h = FNV_OFFSET
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & MASK64
    return h


def convert(src: Path, dst: Path, order_src: Path | None = None) -> dict:
    with safe_open(str(src), framework="np") as f:
        meta = dict(f.metadata() or {})
        names = [k for k in f.keys() if k != "__metadata__"]
        if order_src is not None:
            with safe_open(str(order_src), framework="np") as fo:
                names = [k for k in fo.keys() if k != "__metadata__"]
        tensors = []
        payload = bytearray()
        checksum = FNV_OFFSET
        for name in names:
            a = np.asarray(f.get_tensor(name), dtype="<f4")
            b = a.tobytes()
            tensors.append({"name": name, "shape": list(a.shape), "numel": int(a.size)})
            checksum = (fnv1a(b) ^ ((checksum * FNV_PRIME) & MASK64)) & MASK64
            payload.extend(b)
    header = {
        "format": "sxpl4d.sxw.v2",
        "step": int(meta.get("source_step", "0") or 0),
        "param_count": len(tensors),
        "total_params": sum(t["numel"] for t in tensors),
        "total_bytes": len(payload),
        "model_hash": meta.get("model_hash", ""),
        "tokenizer_hash": meta.get("tokenizer_hash", ""),
        "payload_checksum": str(checksum),
        "config": json.loads(meta.get("config", "{}")),
        "tensors": tensors,
    }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    assert len(hb) <= (16 << 20)
    pad = (-(16 + len(hb))) % 64
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as out:
        out.write(b"SXPL4D2\0")
        out.write(struct.pack("<Q", len(hb)))
        out.write(hb)
        out.write(b"\0" * pad)
        out.write(payload)
        out.write(struct.pack("<Q", checksum))
    return {"src": str(src), "dst": str(dst), "bytes": dst.stat().st_size,
            "tensors": len(tensors), "total_params": header["total_params"], "checksum": str(checksum)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--order", default=None)
    a = ap.parse_args()
    print(json.dumps(convert(Path(a.src), Path(a.dst), Path(a.order) if a.order else None), indent=2))


if __name__ == "__main__":
    main()
