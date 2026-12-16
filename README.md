# ST-APLRR-5 + H-TCMB-4096

**Spatio-Temporal Adaptive Phase-Locked Ring Resonance (`ST-APLRR-5`) with Hierarchical Tree-Structured Combinatorial Multinomial Bijection (`H-TCMB-4096`)** — a lossless C++17 + OpenMP compression engine with zero-dependency Python `ctypes` FFI bindings and CLI (Wire Format `0x07`).

## Core Architecture

1. **Multi-Ring Modular Prediction (`8`, `16`, `24`, and `32`-bit Rings):**
   * **8-bit ($\mathbb{Z}_{256}$):** Spatio-temporal cross-cycle transition table (`st_table[65536]`), 64-anchor Order-4 causal context table (`256 KB` horizon), Order-2 velocity-tracked context table, hysteresis dual-stride resonators, and spectral phase/velocity/curvature taps.
   * **16-bit ($\mathbb{Z}_{65536}$), 24-bit ($\mathbb{Z}_{16777216}$), and 32-bit ($\mathbb{Z}_{4294967296}$):** Overflow-safe 64-bit modular tri-lock resonators (0th-order phase, 1st-order velocity, 2nd-order curvature) across multi-byte words with unaligned tail preservation.
2. **2D Spatial & 3D Temporal Stride Predictors (`aplrr3_compress_nd`):**
   * Supports arbitrary 2D `row_stride` (left, top, horizontal velocity, planar Paeth-ring gradient) and 3D `frame_stride` (previous frame, 2-frame temporal velocity, 3D spatio-temporal motion gradient) with automatic 1D fallback.
3. **Combinatorial Entropy Back-End (`H-TCMB-4096` + Mode-4 Sparse Binomial-Rank):**
   * Stack-allocated `StackBigUint` multi-precision ranking (`LeafBigUint` & `BlockBigUint`) with OpenMP parallel block encoding/decoding across 4,096-byte macro-blocks.
   * **Mode 1:** Constant-block run collapse (4 bytes per 4 KB block).
   * **Mode 2:** Incompressible raw passthrough guard.
   * **Mode 3:** Recursive balanced binary-split mixed-radix tree + 64-byte multinomial leaf ranking.
   * **Mode 4:** Sparse Binomial-Rank bijection $\binom{m}{R}$ for blocks with $1 \le R \le 255$ non-zero innovations.

## Quick Start

### Build the C++17 Shared Library

```bash
# Linux / WSL
g++ -O3 -std=c++17 -fopenmp -Wall -Wextra -Werror -shared -fPIC aplrr3_core.cpp -o libaplrr3_core.so

# macOS (Homebrew GCC / Clang with libomp)
g++ -O3 -std=c++17 -fopenmp -Wall -Wextra -Werror -shared -fPIC aplrr3_core.cpp -o libaplrr3_core.dylib

# Windows (MinGW-w64 g++)
g++ -O3 -std=c++17 -fopenmp -Wall -Wextra -Werror -shared aplrr3_core.cpp -o aplrr3_core.dll

# Windows (MSVC Developer Prompt)
cl /O2 /std:c++17 /openmp /LD aplrr3_core.cpp /Fe:aplrr3_core.dll
```

### CLI Usage

```bash
# Auto-select optimal ring width (8/16/24/32-bit) and compress
python3 aplrr3_fast.py -f input.json -o input.aplr

# Force 24-bit PCM audio ring or 32-bit integer ring
python3 aplrr3_fast.py -f studio_96khz.pcm --ring 24 -o studio.aplr
python3 aplrr3_fast.py -f db_pages.bin --ring 32 -o db.aplr

# 2D image or 3D raw video spatio-temporal compression
python3 aplrr3_fast.py -f frame.rgb --row-stride 768 -o frame.aplr
python3 aplrr3_fast.py -f clip.yuv --row-stride 160 --frame-stride 28800 -o clip.aplr

# Decompress any .aplr frame (parameters auto-read from header)
python3 aplrr3_fast.py -d -f clip.aplr -o clip_restored.yuv
```

### Run Verification & Benchmarks

```bash
python3 tests/test_codec.py
python3 benchmark_everyday_files.py
```
