#!/usr/bin/env python3
import json
import math
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aplrr3_fast import Aplrr3Codec


def run_all_tests() -> None:
    codec = Aplrr3Codec(auto_build=True)

    # 1. Boundary & tail matrix across all ring modes (0, 8, 16, 24, 32)
    payloads = [
        b"",
        b"A",
        b"AB",
        b"ABC",
        b"ABCD",
        bytes(range(63)),
        bytes(range(64)),
        bytes(range(65)),
        (b"XYZ123" * 700)[:4095],
        (b"XYZ123" * 700)[:4096],
        (b"XYZ123" * 700)[:4097],
        b"\x00" * 16384,
    ]
    for p in payloads:
        for r in (0, 8, 16, 24, 32):
            packed, _ = codec.compress(p, ring_mode=r, fast_mode=False)
            assert codec.decompress(packed) == p, f"Failed len={len(p)} ring={r}"

    # 2. Structured JSON, 24-bit PCM, 32-bit integers, and 2D/3D frames
    json_blob = ("\n".join(json.dumps({"id": i, "node": f"ap-south-{i%4}", "ok": True}) for i in range(500))).encode()
    pk_json, _ = codec.compress(json_blob, ring_mode=0, fast_mode=False)
    assert codec.decompress(pk_json) == json_blob

    pcm24 = bytearray(4096 * 3)
    for t in range(4096):
        v = int(round(2000000.0 * math.sin(2.0 * math.pi * t / 64.0))) & 0xFFFFFF
        pcm24[3 * t] = v & 0xFF
        pcm24[3 * t + 1] = (v >> 8) & 0xFF
        pcm24[3 * t + 2] = (v >> 16) & 0xFF
    pk_24, r24 = codec.compress(bytes(pcm24), ring_mode=24, fast_mode=True)
    assert r24 == 24 and codec.decompress(pk_24) == bytes(pcm24)

    vid3d = bytes(((f * 5 + x + y) & 0xFF) for f in range(4) for y in range(32) for x in range(32))
    pk_3d, _ = codec.compress(vid3d, ring_mode=8, fast_mode=True, row_stride=32, frame_stride=1024)
    assert codec.decompress(pk_3d) == vid3d

    # 3. Corruption guard check
    for bad in (b"", b"BAD!", b"APLR\x06\x00\x00\x00\x00\x00\x00"):
        try:
            codec.decompress(bad)
            raise AssertionError("Malformed frame was not rejected")
        except RuntimeError:
            pass

    print("ALL REPOSITORY UNIT & ROUND-TRIP TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
