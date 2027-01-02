"""Convert SXW v2 (or v1) master weights to HuggingFace safetensors without changing any FP32 bytes.

SXW v2 layout (see include/core/sxw.hpp):
  [8 magic "SXPL4D2\\0"][uint64 hlen][header JSON][pad to 64B][packed FP32 payload][uint64 FNV-1a footer]

Safetensors layout:
  [uint64 LE header_len][header JSON][packed FP32 payload]
  header = {name: {"dtype":"F32","shape":[...],"data_offsets":[begin,end]}, ...}
"""
import argparse
import json
import struct
from pathlib import Path

FNV_OFFSET = 1469598103934665603
FNV_PRIME = 1099511628211
MASK64 = (1 << 64) - 1


def fnv1a(data: bytes) -> int:
    h = FNV_OFFSET
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & MASK64
    return h


def convert(src: Path, dst: Path) -> dict:
    raw = src.read_bytes()
    assert len(raw) > 40, "SXW too short"
    magic = raw[:8]
    is_v2 = magic == b"SXPL4D2\0"
    assert is_v2 or magic == b"SXPL4D1\0", f"bad magic {magic!r}"
    hlen = struct.unpack_from("<Q", raw, 8)[0]
    assert 0 < hlen <= (16 << 20), "bad header length"
    hdr = json.loads(raw[16:16 + hlen].decode("utf-8"))
    pos = (16 + hlen + 63) & ~63
    tensors = hdr["tensors"]
    total_bytes = int(hdr["total_bytes"])
    payload = raw[pos:pos + total_bytes]
    assert len(payload) == total_bytes, "truncated payload"

    if is_v2:
        assert len(raw) >= pos + total_bytes + 8, "missing footer"
        footer = struct.unpack_from("<Q", raw, pos + total_bytes)[0]
        chk = FNV_OFFSET
        off = 0
        for t in tensors:
            n = int(t["numel"]) * 4
            chk = (fnv1a(payload[off:off + n]) ^ ((chk * FNV_PRIME) & MASK64)) & MASK64
            off += n
        assert chk == footer, "SXW v2 payload checksum mismatch"

    st_hdr = {}
    off = 0
    meta = {
        "source_format": "sxpl4d.sxw.v2" if is_v2 else "sxpl4d.sxw.v1",
        "source_step": str(hdr.get("step", "")),
        "model_hash": str(hdr.get("model_hash", "")),
        "tokenizer_hash": str(hdr.get("tokenizer_hash", "")),
        "payload_checksum": str(hdr.get("payload_checksum", "")),
        "config": json.dumps(hdr.get("config", {}), separators=(",", ":")),
    }
    for t in tensors:
        n = int(t["numel"]) * 4
        assert n == 4 * int(t["numel"])
        st_hdr[t["name"]] = {
            "dtype": "F32",
            "shape": [int(x) for x in t["shape"]],
            "data_offsets": [off, off + n],
        }
        off += n
    assert off == total_bytes, "tensor size sum != total_bytes"
    st_hdr["__metadata__"] = meta
    hb = json.dumps(st_hdr, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(hb)) % 8  # safetensors requires 8-byte aligned header
    hb += b" " * pad

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(payload)

    return {
        "src": str(src), "dst": str(dst), "src_bytes": len(raw), "dst_bytes": dst.stat().st_size,
        "tensors": len(tensors), "total_params": int(hdr["total_params"]),
        "payload_bytes": total_bytes, "checksum": "OK" if is_v2 else "v1_unchecked",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    info = convert(Path(a.src), Path(a.dst))
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
