#!/usr/bin/env python3
"""
Python ctypes FFI bindings and CLI for the C++17 Multi-Ring (8/16/24/32-bit) &
2D/3D Spatio-Temporal ST-APLRR-5 + H-TCMB-4096 codec (Wire Format v7).
"""

import argparse
import ctypes
import json
import math
import platform
import random
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Optional, Tuple


def _default_lib_path() -> Path:
    here = Path(__file__).resolve().parent
    if platform.system() == "Windows":
        return here / "aplrr3_core.dll"
    if platform.system() == "Darwin":
        return here / "libaplrr3_core.dylib"
    return here / "libaplrr3_core.so"


def build_shared_library(cpp_path: Optional[Path] = None, out_path: Optional[Path] = None) -> Path:
    here = Path(__file__).resolve().parent
    src = cpp_path or (here / "aplrr3_core.cpp")
    dst = out_path or _default_lib_path()

    if not src.exists():
        raise FileNotFoundError(f"C++17 source file not found: {src}")

    if platform.system() == "Windows":
        if shutil.which("g++"):
            cmd = ["g++", "-O3", "-std=c++17", "-fopenmp", "-shared", str(src), "-o", str(dst)]
        elif shutil.which("cl"):
            cmd = ["cl", "/O2", "/std:c++17", "/openmp", "/LD", str(src), f"/Fe:{dst}"]
        else:
            raise RuntimeError("Neither g++ nor MSVC cl.exe found on PATH.")
    else:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise RuntimeError("Neither g++ nor clang++ found on PATH.")
        cmd = [cxx, "-O3", "-std=c++17", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(dst)]

    subprocess.run(cmd, check=True)
    return dst


class Aplrr3Codec:
    """High-speed Python wrapper around the C++17 Multi-Ring & 2D/3D ST-APLRR-5 library."""

    def __init__(self, lib_path: Optional[Path] = None, auto_build: bool = True):
        target = Path(lib_path) if lib_path else _default_lib_path()
        if not target.exists():
            if auto_build:
                target = build_shared_library(out_path=target)
            else:
                raise FileNotFoundError(f"Shared library not found: {target}")

        self._lib = ctypes.CDLL(str(target.resolve()))
        self._lib.aplrr3_free_buffer.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        self._lib.aplrr3_free_buffer.restype = None

        self._lib.aplrr3_compress_nd.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.aplrr3_compress_nd.restype = ctypes.c_int32

        self._lib.aplrr3_decompress.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.aplrr3_decompress.restype = ctypes.c_int32

    def compress(
        self,
        data: bytes,
        ring_mode: int = 0,
        num_taps: int = 12,
        fast_mode: bool = True,
        row_stride: int = 0,
        frame_stride: int = 0,
    ) -> Tuple[bytes, int]:
        """
        Compress `data` into a self-contained `.aplr` binary frame (Wire Format v7).
        Args:
            data: Raw input bytes.
            ring_mode: 0 = auto (8/16/24/32), 8 = Z_256, 16 = Z_65536, 24 = Z_16777216, 32 = Z_4294967296.
            num_taps: Number of causal phase/velocity/curvature taps (default: 12).
            fast_mode: True = 16 KB probe selection; False = exhaustive sweep.
            row_stride: Optional 2D image row stride in bytes (e.g., width * channels).
            frame_stride: Optional 3D video frame stride in bytes (e.g., width * height * channels).
        Returns:
            (compressed_bytes, chosen_ring_bits) where chosen_ring_bits is 8, 16, 24, or 32.
        """
        n = len(data)
        src_buf = (ctypes.c_uint8 * n).from_buffer_copy(data)
        dst_ptr = ctypes.POINTER(ctypes.c_uint8)()
        dst_len = ctypes.c_size_t(0)
        chosen_ring = ctypes.c_int32(0)

        rc = self._lib.aplrr3_compress_nd(
            src_buf,
            n,
            int(ring_mode),
            int(num_taps),
            1 if fast_mode else 0,
            int(row_stride),
            int(frame_stride),
            ctypes.byref(dst_ptr),
            ctypes.byref(dst_len),
            ctypes.byref(chosen_ring),
        )
        if rc != 0:
            raise RuntimeError(f"aplrr3_compress_nd failed with error code {rc}")

        try:
            packed = ctypes.string_at(dst_ptr, dst_len.value)
        finally:
            self._lib.aplrr3_free_buffer(dst_ptr)
        return packed, int(chosen_ring.value)

    def decompress(self, packed: bytes) -> bytes:
        """Decompress an `.aplr` binary frame back into exact original bytes."""
        n = len(packed)
        src_buf = (ctypes.c_uint8 * n).from_buffer_copy(packed)
        dst_ptr = ctypes.POINTER(ctypes.c_uint8)()
        dst_len = ctypes.c_size_t(0)

        rc = self._lib.aplrr3_decompress(
            src_buf,
            n,
            ctypes.byref(dst_ptr),
            ctypes.byref(dst_len),
        )
        if rc != 0:
            raise RuntimeError(f"aplrr3_decompress failed with error code {rc}")

        try:
            restored = ctypes.string_at(dst_ptr, dst_len.value)
        finally:
            self._lib.aplrr3_free_buffer(dst_ptr)
        return restored


def main() -> None:
    parser = argparse.ArgumentParser(description="C++17 Multi-Ring & 2D/3D ST-APLRR-5 CLI")
    parser.add_argument("-f", "--file", type=Path, required=True, help="Input file")
    parser.add_argument("-o", "--out", type=Path, default=None, help="Output file path")
    parser.add_argument("-d", "--decompress", action="store_true", help="Decompress .aplr file")
    parser.add_argument("--ring", choices=["auto", "8", "16", "24", "32"], default="auto", help="Ring bit-width")
    parser.add_argument("--row-stride", type=int, default=0, help="2D image row stride in bytes")
    parser.add_argument("--frame-stride", type=int, default=0, help="3D video frame stride in bytes")
    parser.add_argument("--exhaustive", action="store_true", help="Exhaustive candidate sweep")
    args = parser.parse_args()

    codec = Aplrr3Codec(auto_build=True)
    raw = args.file.read_bytes()

    if args.decompress:
        t0 = time.perf_counter()
        restored = codec.decompress(raw)
        ms = (time.perf_counter() - t0) * 1000.0
        out_path = args.out or args.file.with_suffix(".restored")
        out_path.write_bytes(restored)
        print(f"Decompressed {args.file} -> {out_path} ({len(restored):,} B in {ms:.2f} ms)")
    else:
        ring_int = 0 if args.ring == "auto" else int(args.ring)
        t0 = time.perf_counter()
        packed, chosen_ring = codec.compress(
            raw,
            ring_mode=ring_int,
            fast_mode=not args.exhaustive,
            row_stride=args.row_stride,
            frame_stride=args.frame_stride,
        )
        ms_enc = (time.perf_counter() - t0) * 1000.0
        assert codec.decompress(packed) == raw, "Lossless verification failed!"
        if args.out is not None:
            args.out.write_bytes(packed)
        saved = (len(raw) - len(packed)) / len(raw) * 100.0 if raw else 0.0
        print(f"Compressed {args.file}: {len(raw):,} B -> {len(packed):,} B ({saved:+.2f}% saved, ring={chosen_ring}-bit, {ms_enc:.2f} ms)")


if __name__ == "__main__":
    main()
