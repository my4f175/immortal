"""Pure-Python DJL weights.bin + model.json parser for Epsilon-Prism checkpoints (zero Java/DJL)."""
from __future__ import annotations

import json
import pathlib
import struct
from typing import Dict, List, Tuple

import numpy as np
import torch


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.n = len(data)

    def read_u8(self) -> int:
        v = self.data[self.pos]
        self.pos += 1
        return v

    def read_u16(self) -> int:
        (v,) = struct.unpack_from(">H", self.data, self.pos)
        self.pos += 2
        return v

    def read_i32(self) -> int:
        (v,) = struct.unpack_from(">i", self.data, self.pos)
        self.pos += 4
        return v

    def read_i64(self) -> int:
        (v,) = struct.unpack_from(">q", self.data, self.pos)
        self.pos += 8
        return v

    def read_utf(self) -> str:
        length = self.read_u16()
        s = self.data[self.pos : self.pos + length].decode("utf-8")
        self.pos += length
        return s

    def read_bytes(self, n: int) -> bytes:
        b = self.data[self.pos : self.pos + n]
        self.pos += n
        return b

    def peek_u16(self) -> int:
        return struct.unpack_from(">H", self.data, self.pos)[0]

    def eof(self) -> bool:
        return self.pos >= self.n


def _read_ndarray(r: _Reader) -> Tuple[str, torch.Tensor]:
    magic = r.read_utf()
    if magic != "NDAR":
        raise ValueError(f"Expected NDAR magic at pos {r.pos}, got {magic!r}")
    version = r.read_i32()
    if version not in (2, 3):
        raise ValueError(f"Unsupported NDArray version {version}")
    name = ""
    if version >= 3:
        has_name = r.read_u8()
        if has_name:
            name = r.read_utf()
    fmt = r.read_utf()
    if fmt != "DENSE":
        raise ValueError(f"Unsupported sparse format {fmt!r}")
    dtype_str = r.read_utf()
    ndim = r.read_i32()
    shape = tuple(r.read_i64() for _ in range(ndim))
    if version >= 2:
        layout_len = r.read_i32()
        # Java DataOutputStream.writeChars writes UTF-16BE (2 bytes per char)
        _ = r.read_bytes(layout_len * 2)
    endian_byte = r.read_u8()
    endian = "<" if endian_byte == ord("<") else ">"
    nbytes = r.read_i32()
    raw = r.read_bytes(nbytes)

    dtype_map = {
        "FLOAT32": (np.float32, torch.float32),
        "FLOAT64": (np.float64, torch.float64),
        "FLOAT16": (np.float16, torch.float16),
        "INT32": (np.int32, torch.int32),
        "INT64": (np.int64, torch.int64),
        "UINT8": (np.uint8, torch.uint8),
        "INT8": (np.int8, torch.int8),
    }
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype_str!r}")
    np_dt, torch_dt = dtype_map[dtype_str]
    arr = np.frombuffer(raw, dtype=np.dtype(np_dt).newbyteorder(endian)).reshape(shape).copy()
    return name, torch.from_numpy(arr).to(torch_dt)


def parse_djl_weights_stream(data: bytes) -> List[Tuple[str, torch.Tensor]]:
    """Parse DJL AbstractBlock.saveParameters stream into ordered list of (param_name, tensor).

    DJL AbstractBlock.saveParameters format:
      - byte block_version (usually 1 or 2)
      - byte input_shapes_flag (optional in some versions; here Prism uses AbstractBlock default:
        writeByte(version), writeInt(inputShapes.length), ... then for each param:
        writeChar('P'), writeByte(version=1), writeUTF(paramName), [writeByte(1) + NDArray.encode()],
        then recursively for each child block).
    Because every Parameter is unambiguously delimited by 0x00 'P' + version(1) + name + NDAR,
    we walk the exact block hierarchy AND verify we consume every single byte to EOF!
    """
    # Let's parse strictly following DJL AbstractBlock.saveParameters:
    # Block header: byte version (1) + int num_input_shapes (0)
    # Wait: let's parse recursively OR sequentially with exact block-header recognition.
    r = _Reader(data)
    params: List[Tuple[str, torch.Tensor]] = []
    block_idx = -1

    while not r.eof():
        # Check if next 2 bytes are 'P' (0x0050) -> Parameter entry!
        if r.pos + 2 <= r.n and r.peek_u16() == ord("P"):
            _ = r.read_u16()  # 'P'
            p_ver = r.read_u8()
            if p_ver != 1:
                raise ValueError(f"Unexpected Parameter version {p_ver} at pos {r.pos}")
            p_name = r.read_utf()
            # Parameter.load checks if next is NDAR directly (actually in DJL Parameter.save:
            # writeChar('P'); writeByte(VERSION=1); writeUTF(name); array.encode() if initialized else ...
            # Wait: check whether there's a flag byte or directly "NDAR"!
            nd_name, tensor = _read_ndarray(r)
            params.append((f"b{block_idx}.{p_name}", tensor))
        else:
            # New AbstractBlock header: byte version + int num_input_shapes (+ shapes if > 0)
            b_ver = r.read_u8()
            n_shapes = r.read_i32()
            for _ in range(n_shapes):
                ndim = r.read_i32()
                for _ in range(ndim):
                    _ = r.read_i64()
            block_idx += 1

    if r.pos != r.n:
        raise ValueError(f"Trailing bytes in weights.bin: pos={r.pos} != len={r.n}")
    return params


def load_prism_checkpoint(ckpt_dir: str | pathlib.Path) -> Tuple[dict, Dict[str, torch.Tensor]]:
    """Load Epsilon-Prism checkpoint directory (model.json + weights.bin) into clean named state_dict."""
    ckpt = pathlib.Path(ckpt_dir)
    if (ckpt / "m0" / "model.json").exists():
        ckpt = ckpt / "m0"
    meta = json.loads((ckpt / "model.json").read_text(encoding="utf-8"))
    raw = (ckpt / "weights.bin").read_bytes()
    ordered = parse_djl_weights_stream(raw)

    # Map block indices to PrismNetwork's exact child registration order:
    # b0 = PrismNetwork (0 own params)
    # b1 = stateEmbedding
    # b2 .. b(1+depth) = encoder0 .. encoder{depth-1}
    # b(2+depth) = finalNorm
    # b(3+depth) = candidate
    # [if reread: b(4+depth) = reread]
    # next = discardValue, gates, reading, outcome
    shape = meta["shape"]
    depth = int(shape["depth"])
    reread = bool(shape.get("reread", False))

    block_names = ["root", "stateEmbedding"]
    for i in range(depth):
        block_names.append(f"encoder{i}")
    block_names.append("finalNorm")
    block_names.append("candidate")
    if reread:
        block_names.append("reread")
    block_names.extend(["discardValue", "gates", "reading", "outcome"])

    named: Dict[str, torch.Tensor] = {}
    for raw_key, t in ordered:
        b_str, p_name = raw_key.split(".", 1)
        b_idx = int(b_str[1:])
        prefix = block_names[b_idx] if b_idx < len(block_names) else b_str
        key = f"{prefix}.{p_name}"
        named[key] = t
    return meta, named


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "/root/immortal/weights/epsilon-prism-v760"
    meta, sd = load_prism_checkpoint(path)
    print("META:", json.dumps(meta))
    total = 0
    infer_total = 0
    for k, v in sd.items():
        n = v.numel()
        total += n
        if not k.startswith(("reading.", "outcome.")):
            infer_total += n
        print(f"  {k:36s} {str(list(v.shape)):18s} {str(v.dtype):14s} min={v.min().item():+.4f} max={v.max().item():+.4f}")
    print(f"TOTAL params={total:,} | INFERENCE params={infer_total:,} | tensors={len(sd)}")
