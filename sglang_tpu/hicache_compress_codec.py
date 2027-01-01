# SPDX-License-Identifier: Apache-2.0
"""Bit-exact lossless FP8 E4M3 host KV compression codec for TPU HiCache.

Splits every byte ``x`` into its 5-bit ``(Sign, Exponent)`` prefix ``x >> 3``
(32 symbols) and its raw 3-bit ``Mantissa`` ``x & 7``:
- The 5-bit ``(S, E)`` stream is compressed with a length-limited (``MAX_BITS=8``)
  canonical Huffman code calibrated per ``(layer, channel-group)`` segment from
  the first N backed-up pages, decoded branchlessly with an 11-bit multi-symbol
  L1-resident lookup table (decoding up to 3 symbols per lookup across 4
  interleaved independent bitstreams).
- The 3-bit mantissas are bit-packed 8-at-a-time into 3 bytes (``8 * 3 -> 24``
  bits), using single-instruction BMI2 ``_pext_u64`` / ``_pdep_u64`` on x86-64
  CPUs (e.g. Xeon Emerald Rapids) with a bit-identical portable C fallback.
- Every segment and every page falls back cleanly to raw storage whenever
  compression does not shrink the payload (or before calibration), guaranteeing
  100% bit-exact lossless round-trips for any byte pattern (FP8, BF16, zeros,
  NaNs, or incompressible random data).

Auto-compiles the embedded C shared library once with
``gcc -O3 -march=native -shared -fPIC`` into a user cache directory (atomic
tmp-file + ``os.replace`` so concurrent TP ranks never race), and falls back to
a wire-compatible pure-NumPy implementation when a C compiler is unavailable.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import platform
import shutil
import struct
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# Wire-format constants shared identically by the C library and NumPy fallback.
PAGE_MODE_RAW = 0
PAGE_MODE_HUFF5_M3 = 1
_SEG_COMPRESSED_BIT = 0x80000000
_SEG_LEN_MASK = 0x7FFFFFFF

# Huffman code parameters: 32 symbols (5-bit S+E), max code length 8 bits,
# 10-bit multi-symbol decode LUT (decodes up to 3 symbols per lookup).
# Encode and decode LUTs live in separate contiguous arrays so encoder and
# decoder working sets each fit inside a Xeon core's 2 MiB L2 cache even for
# 46-layer SWA pools (~1.5 MiB enc, ~1.9 MiB dec).
_NUM_SYMBOLS = 32
_MAX_CODE_BITS = 8
_DEC_LUT_BITS = 10
_DEC_LUT_SIZE = 1 << _DEC_LUT_BITS
_HUFF5_ENC_TABLE_BYTES = 3200
_HUFF5_DEC_TABLE_BYTES = 4160

# Default per-channel-group segment size (8 KiB). Matches TPU 4 KiB / 8 KiB
# HBM sub-tiles so K/V heads and skewed channel groups each get their own
# L1-resident Huffman table while keeping header overhead under 0.25%.
DEFAULT_GROUP_BYTES = 8192

# Minimum segment length eligible for 4-stream Huffman+M3 encoding. Below 64 B,
# the 16-byte stream-length header outweighs typical exponent savings.
_MIN_COMPRESS_SEG_BYTES = 64

# Trailing zeroed padding guaranteed past compressed bytes in decode scratch
# buffers so 64-bit unaligned loads stay strictly in-bounds.
DECODE_SCRATCH_PADDING_BYTES = 64


_C_CODEC_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef __BMI2__
#include <immintrin.h>
#endif

#define PAGE_MODE_RAW 0
#define PAGE_MODE_HUFF5_M3 1
#define SEG_COMPRESSED_BIT 0x80000000U
#define SEG_LEN_MASK       0x7FFFFFFFU
#define MIN_COMPRESS_SEG_BYTES 64U

#define DEC_LUT_BITS 10
#define DEC_LUT_SIZE (1U << DEC_LUT_BITS)
#define DEC_LUT_MASK (DEC_LUT_SIZE - 1U)

typedef struct {
    uint16_t enc_code[32];    /* offset    0, size   64 */
    uint8_t  enc_len[32];     /* offset   64, size   32 */
    uint8_t  _pad0[32];       /* offset   96, size   32 */
    uint16_t enc2_code[1024]; /* offset  128, size 2048 */
    uint8_t  enc2_len[1024];  /* offset 2176, size 1024 */
} Huff5EncTable;

typedef struct {
    uint32_t dec_lut[1024];   /* offset    0, size 4096 */
    uint8_t  enc_len[32];     /* offset 4096, size   32 */
    uint8_t  _pad0[32];       /* offset 4128, size   32 */
} Huff5DecTable;

_Static_assert(sizeof(Huff5EncTable) == 3200, "Huff5EncTable layout mismatch");
_Static_assert(sizeof(Huff5DecTable) == 4160, "Huff5DecTable layout mismatch");

static inline uint64_t load64_le(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void store64_le(uint8_t *p, uint64_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline uint32_t load32_le(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void store32_le(uint8_t *p, uint32_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline uint64_t load64_safe(const uint8_t *p, const uint8_t *end) {
    if (p + 8 <= end) {
        return load64_le(p);
    }
    uint64_t v = 0;
    size_t rem = (p < end) ? (size_t)(end - p) : 0;
    for (size_t i = 0; i < rem; i++) {
        v |= ((uint64_t)p[i]) << (8U * i);
    }
    return v;
}

static inline uint32_t pack8_mantissas(uint64_t w) {
#ifdef __BMI2__
    return (uint32_t)_pext_u64(w, 0x0707070707070707ULL);
#else
    return (uint32_t)(
        ((w >>  0) & 7ULL)        | (((w >>  8) & 7ULL) <<  3) |
        (((w >> 16) & 7ULL) <<  6) | (((w >> 24) & 7ULL) <<  9) |
        (((w >> 32) & 7ULL) << 12) | (((w >> 40) & 7ULL) << 15) |
        (((w >> 48) & 7ULL) << 18) | (((w >> 56) & 7ULL) << 21)
    );
#endif
}

static inline uint64_t unpack8_mantissas(uint32_t m24) {
#ifdef __BMI2__
    return _pdep_u64((uint64_t)m24, 0x0707070707070707ULL);
#else
    uint64_t m = m24;
    return ((m >>  0) & 7ULL)        | (((m >>  3) & 7ULL) <<  8) |
           (((m >>  6) & 7ULL) << 16) | (((m >>  9) & 7ULL) << 24) |
           (((m >> 12) & 7ULL) << 32) | (((m >> 15) & 7ULL) << 40) |
           (((m >> 18) & 7ULL) << 48) | (((m >> 21) & 7ULL) << 56);
#endif
}

static inline uint64_t extract8_se_bits(uint64_t w) {
#ifdef __BMI2__
    return _pext_u64(w, 0xF8F8F8F8F8F8F8F8ULL);
#else
    return (((w >>  3) & 31ULL) <<  0) | (((w >> 11) & 31ULL) <<  5) |
           (((w >> 19) & 31ULL) << 10) | (((w >> 27) & 31ULL) << 15) |
           (((w >> 35) & 31ULL) << 20) | (((w >> 43) & 31ULL) << 25) |
           (((w >> 51) & 31ULL) << 30) | (((w >> 59) & 31ULL) << 35);
#endif
}

/* Accumulate 5-bit (S, E) symbol histograms for every (layer, group) segment.
   hist_out has shape [num_segments, 32] (uint64_t). */
void tpu_kv_hist5_layers(
    const uint8_t * const *layer_ptrs,
    const size_t *layer_sizes,
    size_t num_layers,
    size_t group_bytes,
    uint64_t *hist_out
) {
    size_t seg_idx = 0;
    for (size_t l = 0; l < num_layers; l++) {
        const uint8_t *base = layer_ptrs[l];
        size_t rem = layer_sizes[l];
        size_t off = 0;
        while (rem > 0) {
            size_t seg_len = (rem < group_bytes) ? rem : group_bytes;
            uint64_t *h = hist_out + seg_idx * 32U;
            const uint8_t *p = base + off;
            size_t i = 0;
            for (; i + 4 <= seg_len; i += 4) {
                h[p[i + 0] >> 3]++;
                h[p[i + 1] >> 3]++;
                h[p[i + 2] >> 3]++;
                h[p[i + 3] >> 3]++;
            }
            for (; i < seg_len; i++) {
                h[p[i] >> 3]++;
            }
            off += seg_len;
            rem -= seg_len;
            seg_idx++;
        }
    }
}

/* Encode one segment of n bytes (n >= 64) into dst using 4 interleaved streams.
   tmp_h must hold at least n + 128 bytes. dst must hold at least 2*n + 64 bytes. */
static size_t encode_4x_seg(
    const uint8_t * restrict src,
    size_t n,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_h,
    const Huff5EncTable * restrict tbl
) {
    size_t n_fast = n & ~(size_t)31U;
    size_t n_tail = n - n_fast;
    size_t q = n_fast >> 2;
    size_t mq = (q >> 3) * 3U;
    size_t h_stride = q + 24U;
    const uint16_t *e2c = tbl->enc2_code;
    const uint8_t  *e2l = tbl->enc2_len;

    const uint8_t *s0 = src;
    const uint8_t *s1 = src + q;
    const uint8_t *s2 = src + 2U * q;
    const uint8_t *s3 = src + 3U * q;

    uint8_t *m0 = dst + 16U;
    uint8_t *m1 = m0 + mq;
    uint8_t *m2 = m1 + mq;
    uint8_t *m3 = m2 + mq;

    uint8_t *h0_base = tmp_h;
    uint8_t *h1_base = tmp_h + h_stride;
    uint8_t *h2_base = tmp_h + 2U * h_stride;
    uint8_t *h3_base = tmp_h + 3U * h_stride;
    uint8_t *h0 = h0_base, *h1 = h1_base, *h2 = h2_base, *h3 = h3_base;

    uint64_t bb0 = 0, bb1 = 0, bb2 = 0, bb3 = 0;
    uint32_t bc0 = 0, bc1 = 0, bc2 = 0, bc3 = 0;

    #define ENC8(s_ptr, m_ptr, h_ptr, bb, bc, is_last) do { \
        uint64_t w = load64_le((s_ptr)); \
        uint32_t m24 = pack8_mantissas(w); \
        if (!(is_last)) { \
            store32_le((m_ptr), m24); \
        } else { \
            (m_ptr)[0] = (uint8_t)(m24); \
            (m_ptr)[1] = (uint8_t)(m24 >> 8); \
            (m_ptr)[2] = (uint8_t)(m24 >> 16); \
        } \
        (m_ptr) += 3U; \
        uint64_t syms = extract8_se_bits(w); \
        uint32_t p0 = (uint32_t)(syms & 0x3FFULL); \
        uint32_t p1 = (uint32_t)((syms >> 10) & 0x3FFULL); \
        uint32_t p2 = (uint32_t)((syms >> 20) & 0x3FFULL); \
        uint32_t p3 = (uint32_t)((syms >> 30) & 0x3FFULL); \
        uint64_t c0 = e2c[p0]; uint32_t l0 = e2l[p0]; \
        uint64_t c1 = e2c[p1]; uint32_t l1 = e2l[p1]; \
        (bb) |= ((c0 | (c1 << l0)) << (bc)); \
        (bc) += l0 + l1; \
        store64_le((h_ptr), (bb)); \
        uint32_t adv = (bc) >> 3; \
        (h_ptr) += adv; \
        (bb) >>= (adv << 3); \
        (bc) &= 7U; \
        uint64_t c2 = e2c[p2]; uint32_t l2 = e2l[p2]; \
        uint64_t c3 = e2c[p3]; uint32_t l3 = e2l[p3]; \
        (bb) |= ((c2 | (c3 << l2)) << (bc)); \
        (bc) += l2 + l3; \
        store64_le((h_ptr), (bb)); \
        adv = (bc) >> 3; \
        (h_ptr) += adv; \
        (bb) >>= (adv << 3); \
        (bc) &= 7U; \
    } while (0)

    size_t i = 0;
    for (; i + 16U <= q; i += 8U) {
        ENC8(s0 + i, m0, h0, bb0, bc0, 0);
        ENC8(s1 + i, m1, h1, bb1, bc1, 0);
        ENC8(s2 + i, m2, h2, bb2, bc2, 0);
        ENC8(s3 + i, m3, h3, bb3, bc3, 0);
    }
    if (i < q) {
        ENC8(s0 + i, m0, h0, bb0, bc0, 1);
        ENC8(s1 + i, m1, h1, bb1, bc1, 1);
        ENC8(s2 + i, m2, h2, bb2, bc2, 1);
        ENC8(s3 + i, m3, h3, bb3, bc3, 1);
    }
    #undef ENC8

    if (bc0) *h0++ = (uint8_t)(bb0 & 0xFFU);
    if (bc1) *h1++ = (uint8_t)(bb1 & 0xFFU);
    if (bc2) *h2++ = (uint8_t)(bb2 & 0xFFU);
    if (bc3) *h3++ = (uint8_t)(bb3 & 0xFFU);

    uint32_t h_lens[4] = {
        (uint32_t)(h0 - h0_base),
        (uint32_t)(h1 - h1_base),
        (uint32_t)(h2 - h2_base),
        (uint32_t)(h3 - h3_base),
    };
    memcpy(dst, h_lens, 16U);
    uint8_t *out = dst + 16U + 4U * mq;
    memcpy(out, h0_base, h_lens[0]); out += h_lens[0];
    memcpy(out, h1_base, h_lens[1]); out += h_lens[1];
    memcpy(out, h2_base, h_lens[2]); out += h_lens[2];
    memcpy(out, h3_base, h_lens[3]); out += h_lens[3];
    if (n_tail > 0) {
        memcpy(out, src + n_fast, n_tail);
        out += n_tail;
    }
    return (size_t)(out - dst);
}

/* Decode one compressed segment of n bytes (n >= 64) from src[0..payload_len) into dst[0..n). */
static int decode_4x_seg(
    const uint8_t * restrict src,
    size_t payload_len,
    size_t n,
    uint8_t * restrict dst,
    const Huff5DecTable * restrict tbl
) {
    size_t n_fast = n & ~(size_t)31U;
    size_t n_tail = n - n_fast;
    size_t q = n_fast >> 2;
    size_t mq = (q >> 3) * 3U;

    if (payload_len < 16U + 4U * mq + n_tail) {
        return -10;
    }
    uint32_t h_lens[4];
    memcpy(h_lens, src, 16U);
    uint64_t expected_len = 16ULL + 4ULL * (uint64_t)mq
        + (uint64_t)h_lens[0] + (uint64_t)h_lens[1]
        + (uint64_t)h_lens[2] + (uint64_t)h_lens[3]
        + (uint64_t)n_tail;
    if (expected_len != (uint64_t)payload_len) {
        return -11;
    }

    const uint8_t *m_base = src + 16U;
    const uint8_t *h0 = m_base + 4U * mq;
    const uint8_t *h1 = h0 + h_lens[0];
    const uint8_t *h2 = h1 + h_lens[1];
    const uint8_t *h3 = h2 + h_lens[2];
    const uint8_t *h_end = h3 + h_lens[3];

    uint8_t *d0 = dst;
    uint8_t *d1 = dst + q;
    uint8_t *d2 = dst + 2U * q;
    uint8_t *d3 = dst + 3U * q;

    uint8_t *e0 = (q > 20U) ? (d0 + (q - 20U)) : d0;
    uint8_t *e1 = (q > 20U) ? (d1 + (q - 20U)) : d1;
    uint8_t *e2 = (q > 20U) ? (d2 + (q - 20U)) : d2;
    uint8_t *e3 = (q > 20U) ? (d3 + (q - 20U)) : d3;

    const uint32_t *lut = tbl->dec_lut;
    size_t bp0 = 0, bp1 = 0, bp2 = 0, bp3 = 0;

    size_t lim0 = (h_lens[0] >= 8U) ? (((size_t)h_lens[0] - 8U) << 3) : 0U;
    size_t lim1 = (h_lens[1] >= 8U) ? (((size_t)h_lens[1] - 8U) << 3) : 0U;
    size_t lim2 = (h_lens[2] >= 8U) ? (((size_t)h_lens[2] - 8U) << 3) : 0U;
    size_t lim3 = (h_lens[3] >= 8U) ? (((size_t)h_lens[3] - 8U) << 3) : 0U;

    while (d0 < e0 && d1 < e1 && d2 < e2 && d3 < e3
           && bp0 <= lim0 && bp1 <= lim1 && bp2 <= lim2 && bp3 <= lim3) {
        uint64_t b0 = load64_le(h0 + (bp0 >> 3)) >> (bp0 & 7U);
        uint64_t b1 = load64_le(h1 + (bp1 >> 3)) >> (bp1 & 7U);
        uint64_t b2 = load64_le(h2 + (bp2 >> 3)) >> (bp2 & 7U);
        uint64_t b3 = load64_le(h3 + (bp3 >> 3)) >> (bp3 & 7U);

        uint32_t v, bits;
        #define MSTEP(b, bp, d) \
            v = lut[(b) & DEC_LUT_MASK]; \
            store32_le((d), v >> 8); \
            (d) += (v >> 4) & 0xFU; \
            bits = v & 0xFU; \
            (b) >>= bits; \
            (bp) += bits;

        /* 5 lookups per refill: 5 * 10 = 50 <= 57 available bits. */
        MSTEP(b0, bp0, d0); MSTEP(b1, bp1, d1); MSTEP(b2, bp2, d2); MSTEP(b3, bp3, d3);
        MSTEP(b0, bp0, d0); MSTEP(b1, bp1, d1); MSTEP(b2, bp2, d2); MSTEP(b3, bp3, d3);
        MSTEP(b0, bp0, d0); MSTEP(b1, bp1, d1); MSTEP(b2, bp2, d2); MSTEP(b3, bp3, d3);
        MSTEP(b0, bp0, d0); MSTEP(b1, bp1, d1); MSTEP(b2, bp2, d2); MSTEP(b3, bp3, d3);
        MSTEP(b0, bp0, d0); MSTEP(b1, bp1, d1); MSTEP(b2, bp2, d2); MSTEP(b3, bp3, d3);
        #undef MSTEP
    }

    const uint8_t *hs[4] = {h0, h1, h2, h3};
    const uint8_t *h_ends[4] = {h1, h2, h3, h_end};
    uint8_t *ds[4] = {d0, d1, d2, d3};
    uint8_t *d_ends[4] = {dst + q, dst + 2U * q, dst + 3U * q, dst + 4U * q};
    size_t bps[4] = {bp0, bp1, bp2, bp3};

    for (int k = 0; k < 4; k++) {
        uint8_t *d = ds[k];
        uint8_t *de = d_ends[k];
        size_t bp = bps[k];
        const uint8_t *hk = hs[k];
        const uint8_t *hke = h_ends[k];
        while (d + 4 <= de) {
            uint64_t b = load64_safe(hk + (bp >> 3), hke) >> (bp & 7U);
            uint32_t v = lut[b & DEC_LUT_MASK];
            store32_le(d, v >> 8);
            d += (v >> 4) & 0xFU;
            bp += v & 0xFU;
        }
        while (d < de) {
            uint64_t b = load64_safe(hk + (bp >> 3), hke) >> (bp & 7U);
            uint32_t v = lut[b & DEC_LUT_MASK];
            uint32_t cnt = (v >> 4) & 0xFU;
            uint32_t rem = (uint32_t)(de - d);
            if (cnt <= rem) {
                uint32_t syms = v >> 8;
                for (uint32_t j = 0; j < cnt; j++) {
                    *d++ = (uint8_t)(syms >> (8U * j));
                }
                bp += v & 0xFU;
            } else {
                uint8_t sym_sh3 = (uint8_t)(v >> 8);
                *d++ = sym_sh3;
                bp += tbl->enc_len[sym_sh3 >> 3];
            }
        }
    }

    const uint8_t *mp = m_base;
    uint8_t *dp = dst;
    size_t i = 0;
    for (; i + 16U <= n_fast; i += 8U) {
        uint64_t w = load64_le(dp + i);
        uint32_t m24 = load32_le(mp) & 0xFFFFFFU;
        mp += 3U;
        store64_le(dp + i, w | unpack8_mantissas(m24));
    }
    if (i < n_fast) {
        uint64_t w = load64_le(dp + i);
        uint32_t m24 = (uint32_t)mp[0]
            | ((uint32_t)mp[1] << 8)
            | ((uint32_t)mp[2] << 16);
        store64_le(dp + i, w | unpack8_mantissas(m24));
    }
    if (n_tail > 0) {
        memcpy(dst + n_fast, h_end, n_tail);
    }
    return 0;
}

static size_t write_raw_page(
    const uint8_t * const *layer_ptrs,
    const size_t *layer_sizes,
    size_t num_layers,
    uint8_t *dst
) {
    dst[0] = PAGE_MODE_RAW;
    size_t pos = 1U;
    for (size_t l = 0; l < num_layers; l++) {
        size_t sz = layer_sizes[l];
        if (sz > 0) {
            memcpy(dst + pos, layer_ptrs[l], sz);
            pos += sz;
        }
    }
    return pos;
}

/* Compress all layers of one page directly from zero-copy layer pointers.
   Returns written byte count (<= 1 + raw_page_bytes), or 0 if dst_cap is too small. */
size_t tpu_kv_compress_layers(
    const uint8_t * const *layer_ptrs,
    const size_t *layer_sizes,
    size_t num_layers,
    size_t group_bytes,
    uint8_t table_epoch,
    const Huff5EncTable *tables,
    size_t num_tables,
    uint8_t *dst,
    size_t dst_cap,
    uint8_t *seg_scratch,
    uint8_t *tmp_h
) {
    size_t raw_total = 0;
    for (size_t l = 0; l < num_layers; l++) {
        raw_total += layer_sizes[l];
    }
    size_t raw_limit = 1U + raw_total;
    if (dst_cap < raw_limit) {
        return 0;
    }
    if (tables == NULL || table_epoch == 0 || raw_total == 0) {
        return write_raw_page(layer_ptrs, layer_sizes, num_layers, dst);
    }

    if (4U >= raw_limit) {
        return write_raw_page(layer_ptrs, layer_sizes, num_layers, dst);
    }
    dst[0] = PAGE_MODE_HUFF5_M3;
    dst[1] = table_epoch;
    dst[2] = 0;
    dst[3] = 0;
    size_t out_pos = 4U;
    size_t seg_idx = 0;

    for (size_t l = 0; l < num_layers; l++) {
        const uint8_t *base = layer_ptrs[l];
        size_t rem = layer_sizes[l];
        size_t off = 0;
        while (rem > 0) {
            size_t seg_len = (rem < group_bytes) ? rem : group_bytes;
            if (seg_idx >= num_tables) {
                return write_raw_page(layer_ptrs, layer_sizes, num_layers, dst);
            }
            const Huff5EncTable *tbl = tables + seg_idx;
            if (seg_len >= MIN_COMPRESS_SEG_BYTES) {
                size_t comp_len = encode_4x_seg(base + off, seg_len, seg_scratch, tmp_h, tbl);
                if (comp_len < seg_len) {
                    if (out_pos + 4U + comp_len >= raw_limit) {
                        return write_raw_page(layer_ptrs, layer_sizes, num_layers, dst);
                    }
                    store32_le(dst + out_pos, SEG_COMPRESSED_BIT | (uint32_t)comp_len);
                    out_pos += 4U;
                    memcpy(dst + out_pos, seg_scratch, comp_len);
                    out_pos += comp_len;
                    off += seg_len;
                    rem -= seg_len;
                    seg_idx++;
                    continue;
                }
            }
            /* Per-segment raw fallback */
            if (out_pos + 4U + seg_len >= raw_limit) {
                return write_raw_page(layer_ptrs, layer_sizes, num_layers, dst);
            }
            store32_le(dst + out_pos, (uint32_t)seg_len);
            out_pos += 4U;
            memcpy(dst + out_pos, base + off, seg_len);
            out_pos += seg_len;
            off += seg_len;
            rem -= seg_len;
            seg_idx++;
        }
    }
    return out_pos;
}

/* Decompress one page directly into zero-copy layer pointers.
   Returns 0 on success, negative error code on corruption/bounds mismatch. */
int tpu_kv_decompress_layers(
    const uint8_t *src,
    size_t src_len,
    uint8_t * const *layer_ptrs,
    const size_t *layer_sizes,
    size_t num_layers,
    size_t group_bytes,
    const Huff5DecTable *tables,
    size_t num_tables
) {
    if (src_len < 1U) {
        return -1;
    }
    size_t raw_total = 0;
    for (size_t l = 0; l < num_layers; l++) {
        raw_total += layer_sizes[l];
    }
    uint8_t mode = src[0];
    if (mode == PAGE_MODE_RAW) {
        if (src_len != 1U + raw_total) {
            return -2;
        }
        size_t pos = 1U;
        for (size_t l = 0; l < num_layers; l++) {
            size_t sz = layer_sizes[l];
            if (sz > 0) {
                memcpy(layer_ptrs[l], src + pos, sz);
                pos += sz;
            }
        }
        return 0;
    }
    if (mode != PAGE_MODE_HUFF5_M3) {
        return -3;
    }
    if (src_len < 4U || tables == NULL) {
        return -4;
    }
    size_t in_pos = 4U;
    size_t seg_idx = 0;

    for (size_t l = 0; l < num_layers; l++) {
        uint8_t *base = layer_ptrs[l];
        size_t rem = layer_sizes[l];
        size_t off = 0;
        while (rem > 0) {
            size_t seg_len = (rem < group_bytes) ? rem : group_bytes;
            if (seg_idx >= num_tables || in_pos + 4U > src_len) {
                return -5;
            }
            uint32_t hdr = load32_le(src + in_pos);
            in_pos += 4U;
            uint32_t is_comp = hdr & SEG_COMPRESSED_BIT;
            size_t payload_len = (size_t)(hdr & SEG_LEN_MASK);
            if (in_pos + payload_len > src_len) {
                return -6;
            }
            if (is_comp) {
                if (seg_len < MIN_COMPRESS_SEG_BYTES) {
                    return -7;
                }
                int rc = decode_4x_seg(
                    src + in_pos, payload_len, seg_len, base + off, tables + seg_idx
                );
                if (rc != 0) {
                    return rc;
                }
            } else {
                if (payload_len != seg_len) {
                    return -8;
                }
                memcpy(base + off, src + in_pos, seg_len);
            }
            in_pos += payload_len;
            off += seg_len;
            rem -= seg_len;
            seg_idx++;
        }
    }
    if (in_pos != src_len) {
        return -9;
    }
    return 0;
}

void tpu_kv_arena_scatter(
    uint8_t * restrict arena_base,
    size_t chunk_bytes,
    const uint32_t * restrict chunk_ids,
    size_t num_chunks,
    const uint8_t * restrict src,
    size_t nbytes
) {
    size_t rem = nbytes;
    const uint8_t *sp = src;
    for (size_t i = 0; i < num_chunks && rem > 0; i++) {
        size_t take = (rem < chunk_bytes) ? rem : chunk_bytes;
        memcpy(arena_base + (size_t)chunk_ids[i] * chunk_bytes, sp, take);
        sp += take;
        rem -= take;
    }
}

void tpu_kv_arena_gather(
    const uint8_t * restrict arena_base,
    size_t chunk_bytes,
    const uint32_t * restrict chunk_ids,
    size_t num_chunks,
    uint8_t * restrict dst,
    size_t nbytes
) {
    size_t rem = nbytes;
    uint8_t *dp = dst;
    for (size_t i = 0; i < num_chunks && rem > 0; i++) {
        size_t take = (rem < chunk_bytes) ? rem : chunk_bytes;
        memcpy(dp, arena_base + (size_t)chunk_ids[i] * chunk_bytes, take);
        dp += take;
        rem -= take;
    }
}

typedef struct {
    uint64_t weight;
    uint8_t  sym_cnt[32];
} PMItem;

static void build_one_table_from_hist(
    const uint64_t *hist,
    Huff5EncTable *enc_out,
    Huff5DecTable *dec_out
) {
    PMItem items[32];
    for (int s = 0; s < 32; s++) {
        items[s].weight = hist[s] + 1ULL;
        memset(items[s].sym_cnt, 0, 32);
        items[s].sym_cnt[s] = 1;
    }
    for (int i = 1; i < 32; i++) {
        PMItem key = items[i];
        int j = i - 1;
        while (j >= 0 && items[j].weight > key.weight) {
            items[j + 1] = items[j];
            j--;
        }
        items[j + 1] = key;
    }

    PMItem prev[64];
    PMItem pkgs[32];
    PMItem merged[64];
    int prev_n = 0;
    for (int bit = 0; bit < 8; bit++) {
        int pkg_n = prev_n >> 1;
        for (int k = 0; k < pkg_n; k++) {
            pkgs[k].weight = prev[2 * k].weight + prev[2 * k + 1].weight;
            for (int s = 0; s < 32; s++) {
                pkgs[k].sym_cnt[s] = (uint8_t)(
                    prev[2 * k].sym_cnt[s] + prev[2 * k + 1].sym_cnt[s]
                );
            }
        }
        int i = 0, j = 0, m = 0;
        while (i < 32 && j < pkg_n) {
            if (items[i].weight <= pkgs[j].weight) {
                merged[m++] = items[i++];
            } else {
                merged[m++] = pkgs[j++];
            }
        }
        while (i < 32) merged[m++] = items[i++];
        while (j < pkg_n) merged[m++] = pkgs[j++];
        memcpy(prev, merged, (size_t)m * sizeof(PMItem));
        prev_n = m;
    }

    uint8_t lengths[32];
    memset(lengths, 0, 32);
    for (int k = 0; k < 62; k++) {
        for (int s = 0; s < 32; s++) {
            lengths[s] = (uint8_t)(lengths[s] + prev[k].sym_cnt[s]);
        }
    }

    int order[32];
    for (int s = 0; s < 32; s++) order[s] = s;
    for (int i = 1; i < 32; i++) {
        int s = order[i];
        int j = i - 1;
        while (j >= 0 && (lengths[order[j]] > lengths[s]
                          || (lengths[order[j]] == lengths[s] && order[j] > s))) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = s;
    }

    uint16_t dec_lut1[256];
    memset(enc_out->_pad0, 0, sizeof(enc_out->_pad0));
    memset(dec_out->_pad0, 0, sizeof(dec_out->_pad0));

    uint32_t code = 0;
    uint8_t prev_len = lengths[order[0]];
    for (int i = 0; i < 32; i++) {
        int sym = order[i];
        uint8_t len = lengths[sym];
        code <<= (len - prev_len);
        prev_len = len;
        uint32_t rev = 0, tmp = code;
        for (uint8_t b = 0; b < len; b++) {
            rev = (rev << 1) | (tmp & 1U);
            tmp >>= 1;
        }
        enc_out->enc_code[sym] = (uint16_t)rev;
        enc_out->enc_len[sym] = len;
        dec_out->enc_len[sym] = len;
        uint16_t val = (uint16_t)((((uint32_t)sym << 3) << 8) | (uint32_t)len);
        uint32_t step = 1U << len;
        for (uint32_t idx = rev; idx < 256U; idx += step) {
            dec_lut1[idx] = val;
        }
        code++;
    }

    for (int s0 = 0; s0 < 32; s0++) {
        uint16_t c0 = enc_out->enc_code[s0];
        uint8_t l0 = enc_out->enc_len[s0];
        for (int s1 = 0; s1 < 32; s1++) {
            int idx = s0 | (s1 << 5);
            enc_out->enc2_code[idx] = (uint16_t)(
                c0 | (uint16_t)(enc_out->enc_code[s1] << l0)
            );
            enc_out->enc2_len[idx] = (uint8_t)(l0 + enc_out->enc_len[s1]);
        }
    }

    for (uint32_t pat = 0; pat < DEC_LUT_SIZE; pat++) {
        uint32_t cur = pat;
        uint32_t used = 0;
        uint32_t cnt = 0;
        uint32_t packed = 0;
        for (int j = 0; j < 3; j++) {
            uint16_t entry = dec_lut1[cur & 0xFFU];
            uint32_t len = entry & 0xFFU;
            if (used + len > DEC_LUT_BITS) {
                break;
            }
            packed |= ((uint32_t)(entry >> 8)) << (8U * (uint32_t)j);
            used += len;
            cur >>= len;
            cnt++;
        }
        dec_out->dec_lut[pat] = used | (cnt << 4) | (packed << 8);
    }
}

/* Build canonical Huffman encode & decode LUTs for all segments in C (< 0.5 ms
   for 460 SWA tables vs ~880 ms in Python loops). */
void tpu_kv_build_tables_from_hists(
    const uint64_t *hists,
    size_t num_tables,
    Huff5EncTable *enc_tables,
    Huff5DecTable *dec_tables
) {
    for (size_t t = 0; t < num_tables; t++) {
        build_one_table_from_hist(hists + t * 32U, enc_tables + t, dec_tables + t);
    }
}
"""


_LIB_LOCK = threading.Lock()
_CACHED_LIB: ctypes.CDLL | None = None
_LIB_LOAD_ATTEMPTED = False


def _codec_cache_dir() -> str:
    base = os.environ.get("SGLANG_TPU_CODEC_CACHE_DIR")
    if base:
        return base
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return os.path.join(xdg, "sglang_tpu", "codecs")
    home = os.path.expanduser("~")
    if home and os.path.isdir(home) and os.access(home, os.W_OK):
        return os.path.join(home, ".cache", "sglang_tpu", "codecs")
    return os.path.join(tempfile.gettempdir(), "sglang_tpu_codecs")


def _configure_c_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.tpu_kv_hist5_layers.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.tpu_kv_hist5_layers.restype = None

    lib.tpu_kv_compress_layers.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tpu_kv_compress_layers.restype = ctypes.c_size_t

    lib.tpu_kv_decompress_layers.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.tpu_kv_decompress_layers.restype = ctypes.c_int

    lib.tpu_kv_arena_scatter.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.tpu_kv_arena_scatter.restype = None

    lib.tpu_kv_arena_gather.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.tpu_kv_arena_gather.restype = None

    lib.tpu_kv_build_tables_from_hists.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tpu_kv_build_tables_from_hists.restype = None
    return lib


def load_native_codec_lib() -> ctypes.CDLL | None:
    """Compile (once, race-safely) and load the native C codec shared library.

    Returns ``None`` when ``gcc`` is unavailable or compilation fails so callers
    can fall back transparently to the pure-NumPy implementation.
    """
    global _CACHED_LIB, _LIB_LOAD_ATTEMPTED
    if _LIB_LOAD_ATTEMPTED:
        return _CACHED_LIB
    with _LIB_LOCK:
        if _LIB_LOAD_ATTEMPTED:
            return _CACHED_LIB
        _LIB_LOAD_ATTEMPTED = True
        compiler = shutil.which("gcc") or shutil.which("cc")
        if not compiler:
            logger.warning(
                "No C compiler found for TPU HiCache lossless codec; "
                "falling back to pure-NumPy codec."
            )
            return None

        machine = platform.machine() or "unknown"
        flags = ["-O3", "-march=native", "-shared", "-fPIC", "-std=c11"]
        sig = hashlib.sha256(
            (_C_CODEC_SRC + "|" + machine + "|" + " ".join(flags)).encode("utf-8")
        ).hexdigest()[:16]
        cache_dir = _codec_cache_dir()
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, f"libtpu_kv_huff5_{sig}.so")

        if not os.path.exists(so_path):
            uid = f"{os.getpid()}.{threading.get_ident()}"
            c_tmp = os.path.join(cache_dir, f"tpu_kv_huff5_{sig}.{uid}.c")
            so_tmp = os.path.join(cache_dir, f"libtpu_kv_huff5_{sig}.{uid}.so")
            try:
                with open(c_tmp, "w", encoding="utf-8") as f:
                    f.write(_C_CODEC_SRC)
                cmd = [compiler, *flags, c_tmp, "-o", so_tmp]
                res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if res.returncode != 0:
                    # Retry without -march=native for exotic virtualized CPUs.
                    fallback_flags = ["-O3", "-shared", "-fPIC", "-std=c11"]
                    res = subprocess.run(
                        [compiler, *fallback_flags, c_tmp, "-o", so_tmp],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                if res.returncode != 0:
                    logger.warning(
                        "Failed to compile TPU HiCache lossless C codec (%s); "
                        "falling back to pure-NumPy codec.",
                        res.stderr.strip()[:400],
                    )
                    return None
                os.replace(so_tmp, so_path)
            except OSError as exc:
                logger.warning(
                    "Unable to build TPU HiCache lossless C codec (%s); "
                    "falling back to pure-NumPy codec.",
                    exc,
                )
                return None
            finally:
                for p in (c_tmp, so_tmp):
                    try:
                        if os.path.exists(p):
                            os.unlink(p)
                    except OSError:
                        pass

        try:
            _CACHED_LIB = _configure_c_lib(ctypes.CDLL(so_path))
            logger.info("Loaded native TPU HiCache lossless codec: %s", so_path)
        except OSError as exc:
            logger.warning(
                "Failed to load native TPU HiCache lossless C codec (%s); "
                "falling back to pure-NumPy codec.",
                exc,
            )
            _CACHED_LIB = None
        return _CACHED_LIB


def _package_merge_code_lengths(
    counts: Sequence[int], *, max_bits: int = _MAX_CODE_BITS
) -> list[int]:
    """Compute optimal length-limited Huffman code lengths via Package-Merge.

    Every one of the 32 symbols receives a strictly positive smoothed weight
    (``count + 1``) so even symbols unseen during calibration receive a valid
    prefix code in ``[1, max_bits]`` satisfying exact Kraft equality
    ``sum(2^(max_bits - L_i)) == 2^max_bits``.
    """
    n = len(counts)
    assert n == _NUM_SYMBOLS
    items = sorted((max(0, int(counts[s])) + 1, (s,)) for s in range(n))
    prev: list[tuple[int, tuple[int, ...]]] = []
    for _ in range(max_bits):
        pkgs = [
            (prev[i][0] + prev[i + 1][0], prev[i][1] + prev[i + 1][1])
            for i in range(0, len(prev) - 1, 2)
        ]
        prev = sorted(items + pkgs, key=lambda x: x[0])

    lengths = [0] * n
    for _, syms in prev[: 2 * n - 2]:
        for s in syms:
            lengths[s] += 1

    assert all(1 <= length <= max_bits for length in lengths), lengths
    assert sum(1 << (max_bits - length) for length in lengths) == (1 << max_bits)
    return lengths


@dataclass(frozen=True)
class Huff5Table:
    """Canonical 5-bit Huffman tables for one ``(layer, channel-group)`` segment."""

    enc_code: np.ndarray  # uint16[32], LSB-first bit-reversed canonical code
    enc_len: np.ndarray  # uint8[32], code length in [1, 8]
    dec_lut1: np.ndarray  # uint16[256], ((sym << 3) << 8) | len
    packed_enc_struct: bytes  # exact 3,200-byte Huff5EncTable binary image
    packed_dec_struct: bytes  # exact 4,160-byte Huff5DecTable binary image

    @classmethod
    def from_counts(cls, counts: Sequence[int]) -> Huff5Table:
        lengths = _package_merge_code_lengths(counts, max_bits=_MAX_CODE_BITS)
        order = sorted(range(_NUM_SYMBOLS), key=lambda s: (lengths[s], s))

        enc_code = np.zeros(_NUM_SYMBOLS, dtype=np.uint16)
        enc_len = np.zeros(_NUM_SYMBOLS, dtype=np.uint8)
        dec_lut1 = np.zeros(1 << _MAX_CODE_BITS, dtype=np.uint16)

        code = 0
        prev_len = lengths[order[0]]
        for sym in order:
            length = lengths[sym]
            code <<= length - prev_len
            prev_len = length
            # Reverse the `length` bits so the decoder reads from LSB directly.
            rev = 0
            tmp = code
            for _ in range(length):
                rev = (rev << 1) | (tmp & 1)
                tmp >>= 1
            enc_code[sym] = rev
            enc_len[sym] = length
            val = ((sym << 3) << 8) | length
            step = 1 << length
            for idx in range(rev, 1 << _MAX_CODE_BITS, step):
                dec_lut1[idx] = val
            code += 1

        # Pair encode LUT indexed by (s0 | (s1 << 5)): 1024 entries.
        enc2_code = np.zeros(1024, dtype=np.uint16)
        enc2_len = np.zeros(1024, dtype=np.uint8)
        for s0 in range(_NUM_SYMBOLS):
            c0 = int(enc_code[s0])
            l0 = int(enc_len[s0])
            for s1 in range(_NUM_SYMBOLS):
                idx = s0 | (s1 << 5)
                enc2_code[idx] = c0 | (int(enc_code[s1]) << l0)
                enc2_len[idx] = l0 + int(enc_len[s1])

        # 10-bit multi-symbol decode LUT (up to 3 symbols per lookup).
        dec_lut_multi = np.zeros(_DEC_LUT_SIZE, dtype=np.uint32)
        for pat in range(_DEC_LUT_SIZE):
            cur = pat
            used = 0
            cnt = 0
            packed = 0
            for j in range(3):
                entry = int(dec_lut1[cur & 0xFF])
                length = entry & 0xFF
                if used + length > _DEC_LUT_BITS:
                    break
                packed |= (entry >> 8) << (8 * j)
                used += length
                cur >>= length
                cnt += 1
            dec_lut_multi[pat] = used | (cnt << 4) | (packed << 8)

        packed_enc = (
            enc_code.astype("<u2").tobytes()
            + enc_len.astype("u1").tobytes()
            + bytes(32)
            + enc2_code.astype("<u2").tobytes()
            + enc2_len.astype("u1").tobytes()
        )
        packed_dec = (
            dec_lut_multi.astype("<u4").tobytes()
            + enc_len.astype("u1").tobytes()
            + bytes(32)
        )
        assert len(packed_enc) == _HUFF5_ENC_TABLE_BYTES, len(packed_enc)
        assert len(packed_dec) == _HUFF5_DEC_TABLE_BYTES, len(packed_dec)
        return cls(
            enc_code=enc_code,
            enc_len=enc_len,
            dec_lut1=dec_lut1,
            packed_enc_struct=packed_enc,
            packed_dec_struct=packed_dec,
        )


class CodecTableSet:
    """Immutable snapshot of per-segment Huffman tables for one calibration epoch."""

    def __init__(
        self,
        epoch: int,
        tables: list[Huff5Table] | None = None,
        *,
        enc_buf: np.ndarray | None = None,
        dec_buf: np.ndarray | None = None,
        num_tables: int | None = None,
    ) -> None:
        if not (1 <= epoch <= 255):
            raise ValueError(f"table epoch must be in [1, 255], got {epoch}")
        self.epoch = epoch
        if tables is not None:
            self.tables: tuple[Huff5Table, ...] = tuple(tables)
            self.num_tables = len(tables)
            enc_raw = b"".join(t.packed_enc_struct for t in tables)
            dec_raw = b"".join(t.packed_dec_struct for t in tables)
            self._c_enc_buf = np.frombuffer(enc_raw, dtype=np.uint8).copy()
            self._c_dec_buf = np.frombuffer(dec_raw, dtype=np.uint8).copy()
        else:
            assert (
                enc_buf is not None and dec_buf is not None and num_tables is not None
            )
            self.tables = ()
            self.num_tables = int(num_tables)
            self._c_enc_buf = enc_buf
            self._c_dec_buf = dec_buf
        self.c_enc_ptr = (
            int(self._c_enc_buf.ctypes.data) if self._c_enc_buf.size > 0 else 0
        )
        self.c_dec_ptr = (
            int(self._c_dec_buf.ctypes.data) if self._c_dec_buf.size > 0 else 0
        )

    @classmethod
    def from_hists(
        cls,
        epoch: int,
        hists: np.ndarray,
        native_lib: ctypes.CDLL | None,
    ) -> CodecTableSet:
        """Build per-segment canonical Huffman tables from ``uint64[num_seg, 32]`` histograms."""
        num_seg = int(hists.shape[0])
        if native_lib is not None and num_seg > 0:
            h_contig = np.ascontiguousarray(hists, dtype=np.uint64)
            enc_buf = np.empty(num_seg * _HUFF5_ENC_TABLE_BYTES, dtype=np.uint8)
            dec_buf = np.empty(num_seg * _HUFF5_DEC_TABLE_BYTES, dtype=np.uint8)
            native_lib.tpu_kv_build_tables_from_hists(
                int(h_contig.ctypes.data),
                num_seg,
                int(enc_buf.ctypes.data),
                int(dec_buf.ctypes.data),
            )
            return cls(epoch, enc_buf=enc_buf, dec_buf=dec_buf, num_tables=num_seg)
        tables = [Huff5Table.from_counts(hists[s].tolist()) for s in range(num_seg)]
        return cls(epoch, tables)


# ---------------------------------------------------------------------------
# Pure-NumPy / Python reference codec (wire-identical to the C library)
# ---------------------------------------------------------------------------


def _numpy_encode_4x_seg(src: np.ndarray, tbl: Huff5Table) -> bytes:
    n = src.size
    n_fast = n & ~31
    n_tail = n - n_fast
    q = n_fast >> 2
    ec = tbl.enc_code.tolist()
    el = tbl.enc_len.tolist()

    # Pack 3-bit mantissas across the 4 contiguous quarters: 8 bytes -> 3 bytes.
    m = (src[:n_fast] & 7).astype(np.uint32).reshape(-1, 8)
    m24 = (
        m[:, 0]
        | (m[:, 1] << 3)
        | (m[:, 2] << 6)
        | (m[:, 3] << 9)
        | (m[:, 4] << 12)
        | (m[:, 5] << 15)
        | (m[:, 6] << 18)
        | (m[:, 7] << 21)
    )
    m_bytes = np.empty((m24.size, 3), dtype=np.uint8)
    m_bytes[:, 0] = m24 & 0xFF
    m_bytes[:, 1] = (m24 >> 8) & 0xFF
    m_bytes[:, 2] = (m24 >> 16) & 0xFF
    m_blob = m_bytes.tobytes()

    se_all = (src[:n_fast] >> 3).tolist()
    h_streams: list[bytes] = []
    h_lens: list[int] = []
    for k in range(4):
        out = bytearray()
        bitbuf = 0
        bitcnt = 0
        start = k * q
        for sym in se_all[start : start + q]:
            bitbuf |= ec[sym] << bitcnt
            bitcnt += el[sym]
            while bitcnt >= 8:
                out.append(bitbuf & 0xFF)
                bitbuf >>= 8
                bitcnt -= 8
        if bitcnt > 0:
            out.append(bitbuf & 0xFF)
        b = bytes(out)
        h_streams.append(b)
        h_lens.append(len(b))

    tail = src[n_fast:].tobytes() if n_tail > 0 else b""
    return struct.pack("<4I", *h_lens) + m_blob + b"".join(h_streams) + tail


def _numpy_decode_4x_seg(payload: memoryview, n: int, tbl: Huff5Table) -> np.ndarray:
    n_fast = n & ~31
    n_tail = n - n_fast
    q = n_fast >> 2
    mq = (q >> 3) * 3
    if len(payload) < 16 + 4 * mq + n_tail:
        raise ValueError("Truncated compressed segment header")
    h_lens = struct.unpack_from("<4I", payload, 0)
    if 16 + 4 * mq + sum(h_lens) + n_tail != len(payload):
        raise ValueError("Corrupt compressed segment stream lengths")

    m_raw = np.frombuffer(payload[16 : 16 + 4 * mq], dtype=np.uint8).reshape(-1, 3)
    m24 = (
        m_raw[:, 0].astype(np.uint32)
        | (m_raw[:, 1].astype(np.uint32) << 8)
        | (m_raw[:, 2].astype(np.uint32) << 16)
    )
    mant = np.empty((m24.size, 8), dtype=np.uint8)
    for bit_i in range(8):
        mant[:, bit_i] = (m24 >> (3 * bit_i)) & 7
    mant_flat = mant.reshape(-1)

    lut = tbl.dec_lut1.tolist()
    se_out = bytearray(n_fast)
    h_off = 16 + 4 * mq
    for k in range(4):
        hlen = h_lens[k]
        hb = bytes(payload[h_off : h_off + hlen])
        h_off += hlen
        dst_base = k * q
        bp = 0
        for i in range(q):
            byte_i = bp >> 3
            bit_i = bp & 7
            # Read up to 2 bytes safely for an 8-bit window.
            w = hb[byte_i] if byte_i < hlen else 0
            if byte_i + 1 < hlen:
                w |= hb[byte_i + 1] << 8
            entry = lut[(w >> bit_i) & 0xFF]
            se_out[dst_base + i] = entry >> 8
            bp += entry & 0xFF

    out = np.empty(n, dtype=np.uint8)
    out[:n_fast] = np.frombuffer(se_out, dtype=np.uint8) | mant_flat
    if n_tail > 0:
        out[n_fast:] = np.frombuffer(payload[h_off : h_off + n_tail], dtype=np.uint8)
    return out


class CodecScratch:
    """Reusable per-worker scratch buffers so steady-state coding allocates zero memory."""

    def __init__(self, raw_page_bytes: int, group_bytes: int) -> None:
        self.raw_page_bytes = raw_page_bytes
        self.group_bytes = group_bytes
        # Output buffer holds compressed page (always <= 1 + raw_page_bytes) plus
        # safety padding for unaligned decode loads.
        cap = max(64, 1 + raw_page_bytes + DECODE_SCRATCH_PADDING_BYTES)
        self.io_buf = np.zeros(cap, dtype=np.uint8)
        self.io_ptr = int(self.io_buf.ctypes.data)
        self.io_cap = 1 + raw_page_bytes
        # Per-segment temporary buffers stay hot in L1d (~25 KiB for 8 KiB groups).
        seg_cap = max(256, 2 * group_bytes + 128)
        self.seg_scratch = np.empty(seg_cap, dtype=np.uint8)
        self.seg_scratch_ptr = int(self.seg_scratch.ctypes.data)
        tmp_cap = max(256, group_bytes + 256)
        self.tmp_h = np.empty(tmp_cap, dtype=np.uint8)
        self.tmp_h_ptr = int(self.tmp_h.ctypes.data)


class FP8LosslessCodec:
    """Thread-safe lossless FP8 E4M3 page codec with runtime calibration.

    Calibrates per-``(layer, channel-group)`` 5-bit canonical Huffman tables
    from the first ``calibration_pages`` backed-up pages (storing pages raw
    until calibrated, and optionally refreshing once at ``refresh_pages`` so
    warmup-only distributions adapt to steady-state traffic). Earlier table
    epochs remain retained so already-compressed pages always decode bit-exact.
    """

    def __init__(
        self,
        layer_block_bytes: Sequence[int],
        *,
        group_bytes: int = DEFAULT_GROUP_BYTES,
        calibration_pages: int = 16,
        refresh_pages: int | None = 128,
        force_numpy: bool = False,
    ) -> None:
        if group_bytes < _MIN_COMPRESS_SEG_BYTES:
            raise ValueError(
                f"group_bytes must be >= {_MIN_COMPRESS_SEG_BYTES}, got {group_bytes}"
            )
        self.layer_block_bytes = tuple(int(b) for b in layer_block_bytes)
        self.num_layers = len(self.layer_block_bytes)
        self.raw_page_bytes = sum(self.layer_block_bytes)
        self.group_bytes = int(group_bytes)
        self.calibration_pages = max(1, int(calibration_pages))
        self.refresh_pages = (
            max(self.calibration_pages + 1, int(refresh_pages))
            if refresh_pages is not None and refresh_pages > 0
            else None
        )

        self.num_segments = sum(
            (b + self.group_bytes - 1) // self.group_bytes
            for b in self.layer_block_bytes
            if b > 0
        )
        self._layer_sizes_c = np.array(self.layer_block_bytes, dtype=np.uintp)
        self._layer_sizes_ptr = (
            int(self._layer_sizes_c.ctypes.data) if self.num_layers > 0 else 0
        )

        self._lib = None if force_numpy else load_native_codec_lib()
        self.using_native = self._lib is not None

        # Calibration state (guarded by _cal_lock; active table read lock-free).
        # _hist gathers the initial calibration window [0, calibration_pages);
        # _refresh_hist gathers the post-warmup window [calibration_pages,
        # refresh_pages) separately so synthetic warmup pages cannot skew the
        # steady-state epoch=2 tables.
        self._cal_lock = threading.Lock()
        self._hist = np.zeros(
            (max(1, self.num_segments), _NUM_SYMBOLS), dtype=np.uint64
        )
        self._refresh_hist = np.zeros(
            (max(1, self.num_segments), _NUM_SYMBOLS), dtype=np.uint64
        )
        self._observed_pages = 0
        self._next_epoch = 1
        self._active_tables: CodecTableSet | None = None
        self._tables_by_epoch: dict[int, CodecTableSet] = {}

    @property
    def active_epoch(self) -> int:
        tbl = self._active_tables
        return 0 if tbl is None else tbl.epoch

    @property
    def is_calibrated(self) -> bool:
        return self._active_tables is not None

    def make_scratch(self) -> CodecScratch:
        return CodecScratch(self.raw_page_bytes, self.group_bytes)

    def _should_sample(self) -> bool:
        limit = (
            self.refresh_pages
            if self.refresh_pages is not None
            else self.calibration_pages
        )
        return self._observed_pages < limit

    def observe_layers(self, layer_ptrs: Sequence[int]) -> None:
        """Accumulate 5-bit (S, E) histograms from raw layer pointers and
        publish calibrated Huffman tables once calibration thresholds are hit."""
        if self.num_segments == 0 or not self._should_sample():
            return
        local_hist = np.zeros((self.num_segments, _NUM_SYMBOLS), dtype=np.uint64)
        if self._lib is not None:
            ptrs_arr = np.array(layer_ptrs, dtype=np.uintp)
            self._lib.tpu_kv_hist5_layers(
                int(ptrs_arr.ctypes.data),
                self._layer_sizes_ptr,
                self.num_layers,
                self.group_bytes,
                int(local_hist.ctypes.data),
            )
        else:
            seg_idx = 0
            for l_idx, (ptr, sz) in enumerate(
                zip(layer_ptrs, self.layer_block_bytes, strict=True)
            ):
                if sz == 0:
                    continue
                arr = _view_ptr(ptr, sz)
                off = 0
                while off < sz:
                    end = min(sz, off + self.group_bytes)
                    local_hist[seg_idx] = np.bincount(
                        arr[off:end] >> 3, minlength=_NUM_SYMBOLS
                    )
                    off = end
                    seg_idx += 1

        with self._cal_lock:
            limit = (
                self.refresh_pages
                if self.refresh_pages is not None
                else self.calibration_pages
            )
            if self._observed_pages >= limit:
                return
            if self._observed_pages < self.calibration_pages:
                self._hist += local_hist
            else:
                self._refresh_hist += local_hist
            self._observed_pages += 1
            if self._observed_pages == self.calibration_pages:
                hist_snapshot = self._hist.copy()
            elif (
                self.refresh_pages is not None
                and self._observed_pages == self.refresh_pages
            ):
                hist_snapshot = self._refresh_hist.copy()
            else:
                return
            next_epoch = self._next_epoch
            self._next_epoch += 1
            observed_at_trigger = self._observed_pages

        # Build canonical Huffman tables outside _cal_lock (<0.5 ms in C).
        table_set = CodecTableSet.from_hists(next_epoch, hist_snapshot, self._lib)
        with self._cal_lock:
            self._tables_by_epoch[next_epoch] = table_set
            if self._active_tables is None or next_epoch > self._active_tables.epoch:
                self._active_tables = table_set
        logger.info(
            "TPU HiCache lossless codec calibrated epoch=%d (%d segments, %d observed pages)",
            next_epoch,
            self.num_segments,
            observed_at_trigger,
        )

    def compress_from_ptrs(
        self,
        layer_ptrs: Sequence[int],
        scratch: CodecScratch,
        *,
        observe: bool = True,
    ) -> tuple[int, bool]:
        """Compress one page directly from per-layer raw pointers into ``scratch.io_buf``.

        Args:
            layer_ptrs: Raw host addresses (one per layer), matching
                ``self.layer_block_bytes``.
            scratch: Thread-local reusable ``CodecScratch``.
            observe: Whether to feed calibration histograms before threshold.

        Returns:
            ``(written_bytes, is_raw_fallback)`` where compressed payload sits
            in ``scratch.io_buf[:written_bytes]``.
        """
        if observe and self._should_sample():
            self.observe_layers(layer_ptrs)

        table_set = self._active_tables
        if self._lib is not None:
            ptrs_arr = np.array(layer_ptrs, dtype=np.uintp)
            nbytes = int(
                self._lib.tpu_kv_compress_layers(
                    int(ptrs_arr.ctypes.data),
                    self._layer_sizes_ptr,
                    self.num_layers,
                    self.group_bytes,
                    0 if table_set is None else table_set.epoch,
                    0 if table_set is None else table_set.c_enc_ptr,
                    0 if table_set is None else table_set.num_tables,
                    scratch.io_ptr,
                    scratch.io_cap,
                    scratch.seg_scratch_ptr,
                    scratch.tmp_h_ptr,
                )
            )
            if nbytes <= 0:
                raise RuntimeError("Native TPU HiCache codec compression failed")
            return nbytes, (int(scratch.io_buf[0]) == PAGE_MODE_RAW)

        # Pure-NumPy fallback producing the exact same wire format.
        layers = [
            _view_ptr(ptr, sz)
            for ptr, sz in zip(layer_ptrs, self.layer_block_bytes, strict=True)
        ]
        blob = self._numpy_compress_layers(layers, table_set)
        nbytes = len(blob)
        scratch.io_buf[:nbytes] = np.frombuffer(blob, dtype=np.uint8)
        return nbytes, (blob[0] == PAGE_MODE_RAW)

    def decompress_to_ptrs(
        self,
        comp_buf: np.ndarray,
        comp_len: int,
        layer_ptrs: Sequence[int],
    ) -> None:
        """Decompress ``comp_buf[:comp_len]`` directly into per-layer raw pointers."""
        if comp_len < 1:
            raise ValueError("Empty compressed page buffer")
        mode = int(comp_buf[0])
        table_set: CodecTableSet | None = None
        if mode == PAGE_MODE_HUFF5_M3:
            if comp_len < 4:
                raise ValueError("Truncated compressed page header")
            epoch = int(comp_buf[1])
            table_set = self._tables_by_epoch.get(epoch)
            if table_set is None:
                raise KeyError(f"Unknown Huffman table epoch {epoch}")
        elif mode != PAGE_MODE_RAW:
            raise ValueError(f"Unknown compressed page mode {mode}")

        if self._lib is not None:
            ptrs_arr = np.array(layer_ptrs, dtype=np.uintp)
            rc = int(
                self._lib.tpu_kv_decompress_layers(
                    int(comp_buf.ctypes.data),
                    comp_len,
                    int(ptrs_arr.ctypes.data),
                    self._layer_sizes_ptr,
                    self.num_layers,
                    self.group_bytes,
                    0 if table_set is None else table_set.c_dec_ptr,
                    0 if table_set is None else table_set.num_tables,
                )
            )
            if rc != 0:
                raise RuntimeError(
                    f"Native TPU HiCache codec decompression failed with rc={rc}"
                )
            return

        # Pure-NumPy fallback.
        layers = [
            _view_ptr(ptr, sz)
            for ptr, sz in zip(layer_ptrs, self.layer_block_bytes, strict=True)
        ]
        self._numpy_decompress_layers(
            memoryview(comp_buf)[:comp_len], layers, table_set
        )

    # Convenience high-level byte-array API (used by tests and fallback paths).
    def compress_page_bytes(
        self, layer_buffers: Sequence[np.ndarray], *, observe: bool = True
    ) -> tuple[bytes, bool]:
        cont = [
            np.ascontiguousarray(buf, dtype=np.uint8).ravel() for buf in layer_buffers
        ]
        ptrs = [int(a.ctypes.data) if a.size > 0 else 0 for a in cont]
        scratch = self.make_scratch()
        nbytes, is_raw = self.compress_from_ptrs(ptrs, scratch, observe=observe)
        return bytes(memoryview(scratch.io_buf)[:nbytes]), is_raw

    def decompress_page_bytes(self, compressed: bytes) -> list[np.ndarray]:
        # Allocate tight output buffers plus padded input for safe native decode.
        comp_arr = np.zeros(
            len(compressed) + DECODE_SCRATCH_PADDING_BYTES, dtype=np.uint8
        )
        comp_arr[: len(compressed)] = np.frombuffer(compressed, dtype=np.uint8)
        outputs = [np.empty(sz, dtype=np.uint8) for sz in self.layer_block_bytes]
        ptrs = [int(a.ctypes.data) if a.size > 0 else 0 for a in outputs]
        self.decompress_to_ptrs(comp_arr, len(compressed), ptrs)
        return outputs

    def _numpy_compress_layers(
        self, layers: Sequence[np.ndarray], table_set: CodecTableSet | None
    ) -> bytes:
        raw_limit = 1 + self.raw_page_bytes

        def raw_blob() -> bytes:
            out = bytearray(raw_limit)
            out[0] = PAGE_MODE_RAW
            pos = 1
            for arr in layers:
                if arr.size > 0:
                    out[pos : pos + arr.size] = arr.tobytes()
                    pos += arr.size
            return bytes(out)

        if table_set is None or self.raw_page_bytes == 0 or 4 >= raw_limit:
            return raw_blob()

        out = bytearray(struct.pack("<BBH", PAGE_MODE_HUFF5_M3, table_set.epoch, 0))
        seg_idx = 0
        for arr in layers:
            sz = arr.size
            off = 0
            while off < sz:
                end = min(sz, off + self.group_bytes)
                seg = arr[off:end]
                seg_len = end - off
                tbl = table_set.tables[seg_idx]
                if seg_len >= _MIN_COMPRESS_SEG_BYTES:
                    comp = _numpy_encode_4x_seg(seg, tbl)
                    if len(comp) < seg_len:
                        if len(out) + 4 + len(comp) >= raw_limit:
                            return raw_blob()
                        out += struct.pack("<I", _SEG_COMPRESSED_BIT | len(comp))
                        out += comp
                        off = end
                        seg_idx += 1
                        continue
                if len(out) + 4 + seg_len >= raw_limit:
                    return raw_blob()
                out += struct.pack("<I", seg_len)
                out += seg.tobytes()
                off = end
                seg_idx += 1
        return bytes(out)

    def _numpy_decompress_layers(
        self,
        src: memoryview,
        layers: Sequence[np.ndarray],
        table_set: CodecTableSet | None,
    ) -> None:
        mode = src[0]
        if mode == PAGE_MODE_RAW:
            if len(src) != 1 + self.raw_page_bytes:
                raise ValueError("Truncated raw page payload")
            pos = 1
            for arr in layers:
                if arr.size > 0:
                    arr[:] = np.frombuffer(src[pos : pos + arr.size], dtype=np.uint8)
                    pos += arr.size
            return

        assert table_set is not None
        in_pos = 4
        seg_idx = 0
        for arr in layers:
            sz = arr.size
            off = 0
            while off < sz:
                end = min(sz, off + self.group_bytes)
                seg_len = end - off
                if in_pos + 4 > len(src):
                    raise ValueError("Truncated segment header")
                (hdr,) = struct.unpack_from("<I", src, in_pos)
                in_pos += 4
                is_comp = bool(hdr & _SEG_COMPRESSED_BIT)
                payload_len = hdr & _SEG_LEN_MASK
                if in_pos + payload_len > len(src):
                    raise ValueError("Truncated segment payload")
                payload = src[in_pos : in_pos + payload_len]
                in_pos += payload_len
                if is_comp:
                    arr[off:end] = _numpy_decode_4x_seg(
                        payload, seg_len, table_set.tables[seg_idx]
                    )
                else:
                    if payload_len != seg_len:
                        raise ValueError("Mismatched raw segment length")
                    arr[off:end] = np.frombuffer(payload, dtype=np.uint8)
                off = end
                seg_idx += 1
        if in_pos != len(src):
            raise ValueError("Trailing bytes after compressed page")

    # Arena scatter/gather helpers (native C when available, NumPy fallback otherwise).
    def arena_scatter(
        self,
        arena_buf: np.ndarray,
        chunk_bytes: int,
        chunk_ids: np.ndarray,
        src_buf: np.ndarray,
        nbytes: int,
    ) -> None:
        if nbytes == 0:
            return
        if self._lib is not None:
            self._lib.tpu_kv_arena_scatter(
                int(arena_buf.ctypes.data),
                chunk_bytes,
                int(chunk_ids.ctypes.data),
                int(chunk_ids.size),
                int(src_buf.ctypes.data),
                nbytes,
            )
            return
        pos = 0
        for cid in chunk_ids.tolist():
            take = min(chunk_bytes, nbytes - pos)
            dst_off = cid * chunk_bytes
            arena_buf[dst_off : dst_off + take] = src_buf[pos : pos + take]
            pos += take

    def arena_gather(
        self,
        arena_buf: np.ndarray,
        chunk_bytes: int,
        chunk_ids: np.ndarray,
        dst_buf: np.ndarray,
        nbytes: int,
    ) -> None:
        if nbytes == 0:
            return
        if self._lib is not None:
            self._lib.tpu_kv_arena_gather(
                int(arena_buf.ctypes.data),
                chunk_bytes,
                int(chunk_ids.ctypes.data),
                int(chunk_ids.size),
                int(dst_buf.ctypes.data),
                nbytes,
            )
            return
        pos = 0
        for cid in chunk_ids.tolist():
            take = min(chunk_bytes, nbytes - pos)
            src_off = cid * chunk_bytes
            dst_buf[pos : pos + take] = arena_buf[src_off : src_off + take]
            pos += take


def _view_ptr(ptr: int, nbytes: int) -> np.ndarray:
    """Zero-copy uint8 NumPy view over a raw host memory address."""
    if nbytes == 0:
        return np.empty(0, dtype=np.uint8)
    buf = (ctypes.c_uint8 * nbytes).from_address(ptr)
    return np.ctypeslib.as_array(buf)
