//===- gdn_chunked.h ------------------------------------------------------*- C++ -*-===//
//
// U28 GDN chunked (WY) formulation — host glue ported from
// NPU/designs/opt3/gdn_chunk_multi_design.py (_chunk_step + helpers), for
// the ggml-aie GATED_DELTA_NET handler. Self-contained (no ggml headers):
// device dispatch is injected via callbacks so the glue is testable
// standalone against the golden dumps (gdn_golden_dump.py →
// /tmp/u28-int/goldens/*.bin) and bindable to xrt::kernel runs.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

namespace gdn_chunked {

// portable f32 <-> uint32 (llama builds below C++20: no std::bit_cast)
static inline uint32_t f32_bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static inline float bits_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

constexpr int kDim = 128;   // S_v = d (fixed geometry)
constexpr int kChunk = 64;  // C
constexpr int kNt = kChunk / 16;  // 4 token tiles
constexpr int kNs = kDim / 16;    // 8 state tiles

// ---- bf16 round-to-nearest-even (matches numpy ml_dtypes / aie conv_even)
static inline float to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1;
    u += 0x7fff + lsb;
    return bits_f32(u & 0xffff0000u);
}

// ---- panel pack layouts (fast_pack_A / fast_pack_B, bit-identical)
// A block (16, KD) -> KD/8 panels of 128 bf16:
//   panel p: for rh in 2: for rih in 8: for kk in 8: A[rh*8+rih][p*8+kk]
static inline void pack_a_block(const float * blk /*16*KD row-major*/,
                                int kd, uint16_t * out /*kd/8 * 128 bf16 bits*/) {
    for (int p = 0; p < kd / 8; ++p)
        for (int rh = 0; rh < 2; ++rh)
            for (int rih = 0; rih < 8; ++rih)
                for (int kk = 0; kk < 8; ++kk) {
                    float v = to_bf16(blk[(rh * 8 + rih) * kd + p * 8 + kk]);
                    *out++ = uint16_t(f32_bits(v) >> 16);
                }
}

// B block (KD, 16) -> KD/8 panels of 128 bf16:
//   panel p: for ch in 2: for kk in 8: for cih in 8: B[p*8+kk][ch*8+cih]
static inline void pack_b_block(const float * blk /*KD*16 row-major*/,
                                int kd, uint16_t * out) {
    for (int p = 0; p < kd / 8; ++p)
        for (int ch = 0; ch < 2; ++ch)
            for (int kk = 0; kk < 8; ++kk)
                for (int cih = 0; cih < 8; ++cih) {
                    float v = to_bf16(blk[(p * 8 + kk) * 16 + ch * 8 + cih]);
                    *out++ = uint16_t(f32_bits(v) >> 16);
                }
}

// C panel (256 f32) -> block (16,16):
//   block[a*8+c][b*8+d] = panel[((a*2+b)*8+c)*8+d]
static inline void unpack_c_block(const float * panel, float * blk /*16*16*/) {
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 8; ++c)
                for (int d = 0; d < 8; ++d)
                    blk[(a * 8 + c) * 16 + (b * 8 + d)] =
                        panel[((a * 2 + b) * 8 + c) * 8 + d];
}

// ---- per-block scratch stacks -------------------------------------------------
// d1: 192 blocks [y 96 | G 48 | qk 16 | s0q 32]; A (16,kDim), B (kDim,16)
struct Stacks {
    std::vector<float> a, b;   // n * 16 * kd / n * kd * 16
    int n = 0, kd = 0;
};

static void d1_stacks(const float * S /*d*d*/, const float * q, const float * k,
                      const float * ktil_y /*C*d*/, Stacks & out) {
    constexpr int d = kDim, C = kChunk, nt = kNt, ns = kNs;
    out.n = 192; out.kd = d;
    out.a.assign(out.n * 16 * d, 0.f);
    out.b.assign(out.n * d * 16, 0.f);
    float * A = out.a.data(), * B = out.b.data();
    auto push_pair = [&](int blk, const float * a16kd, const float * bkd16) {
        std::memcpy(A + blk * 16 * d, a16kd, 16 * d * 4);
        std::memcpy(B + blk * d * 16, bkd16, d * 16 * 4);
    };
    // scratch tiles
    std::vector<float> kt_hi(nt * 16 * d), kt_lo(nt * 16 * d);
    std::vector<float> st_hi(ns * 16 * d), st_lo(ns * 16 * d);
    std::vector<float> stT_hi(ns * d * 16), stT_lo(ns * d * 16), stT(ns * d * 16);
    std::vector<float> k_hi(nt * 16 * d), k_lo(nt * 16 * d);
    std::vector<float> kT_hi(nt * d * 16), kT_lo(nt * d * 16), kT(nt * d * 16);
    for (int i = 0; i < nt * 16 * d; ++i) {
        float h = to_bf16(ktil_y[i]); kt_hi[i] = h; kt_lo[i] = ktil_y[i] - h;
        float h2 = to_bf16(k[i]);      k_hi[i] = h2; k_lo[i] = k[i] - h2;
    }
    for (int i = 0; i < ns * 16 * d; ++i) {
        float h = to_bf16(S[i]); st_hi[i] = h; st_lo[i] = S[i] - h;
    }
    // transposes (t, d, 16)
    for (int t = 0; t < ns; ++t)
        for (int r = 0; r < d; ++r)
            for (int c = 0; c < 16; ++c) {
                stT_hi[(t * d + r) * 16 + c] = st_hi[(t * 16 + c) * d + r];
                stT_lo[(t * d + r) * 16 + c] = st_lo[(t * 16 + c) * d + r];
                stT[(t * d + r) * 16 + c]    = S[(t * 16 + c) * d + r];
            }
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < d; ++r)
            for (int c = 0; c < 16; ++c) {
                kT_hi[(t * d + r) * 16 + c] = k_hi[(t * 16 + c) * d + r];
                kT_lo[(t * d + r) * 16 + c] = k_lo[(t * 16 + c) * d + r];
                kT[(t * d + r) * 16 + c]    = k[(t * 16 + c) * d + r];
            }
    // y: 96 blocks — A repeat(kt, ns): block (t,i)= kt tile t; B tile(stT, nt)
    int blk = 0;
    for (int rep = 0; rep < 3; ++rep) {          // hi / lo / hi pairing
        const float * asrc = rep == 2 ? kt_lo.data() : kt_hi.data();  // A: [hi,hi,lo]
        const float * bsrc = rep == 1 ? stT_lo.data() : stT_hi.data();
        for (int t = 0; t < nt; ++t)
            for (int i = 0; i < ns; ++i, ++blk) {
                std::memcpy(A + blk * 16 * d, asrc + t * 16 * d, 16 * d * 4);
                std::memcpy(B + blk * d * 16, bsrc + i * d * 16, d * 16 * 4);
            }
    }
    // G: 48 blocks — A repeat(k, nt) [nt*nt], B tile(kT, nt)
    for (int rep = 0; rep < 3; ++rep) {
        const float * asrc = rep == 2 ? k_lo.data() : k_hi.data();  // A: [hi,hi,lo]
        const float * bsrc = rep == 1 ? kT_lo.data() : kT_hi.data();
        for (int t = 0; t < nt; ++t)
            for (int i = 0; i < nt; ++i, ++blk) {
                std::memcpy(A + blk * 16 * d, asrc + t * 16 * d, 16 * d * 4);
                std::memcpy(B + blk * d * 16, bsrc + i * d * 16, d * 16 * 4);
            }
    }
    // qk: 16 blocks — A repeat(q, nt), B tile(kT f32, nt)
    for (int t = 0; t < nt; ++t)
        for (int i = 0; i < nt; ++i, ++blk) {
            std::memcpy(A + blk * 16 * d, q + t * 16 * d, 16 * d * 4);
            std::memcpy(B + (size_t)blk * d * 16, kT.data() + (size_t)i * d * 16, d * 16 * 4);
        }
    // s0q: 32 blocks — A repeat(q, ns), B tile(stT f32, nt)
    for (int t = 0; t < nt; ++t)
        for (int i = 0; i < ns; ++i, ++blk) {
            std::memcpy(A + blk * 16 * d, q + t * 16 * d, 16 * d * 4);
            std::memcpy(B + (size_t)blk * d * 16, stT.data() + (size_t)i * d * 16, d * 16 * 4);
        }
}

// d1 unpack: C1 (192,16,16) -> y (C,d), G (C,C), qk (C,C), s0q (C,d)
struct D1Out { std::vector<float> y, g, qk, s0q; };
static void d1_unpack(const float * C1 /*192*256 panels, one head*/,
                      D1Out & out) {
    constexpr int d = kDim, C = kChunk, nt = kNt, ns = kNs;
    out.y.assign(C * d, 0.f); out.g.assign(C * C, 0.f);
    out.qk.assign(C * C, 0.f); out.s0q.assign(C * d, 0.f);
    std::vector<float> blk(256);
    auto acc3 = [&](int base, int tiles, float * dst, int dr, int dc) {
        for (int i = 0; i < tiles; ++i)
            for (int rep = 0; rep < 3; ++rep) {
                unpack_c_block(C1 + (base + rep * tiles + i) * 256, blk.data());
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c)
                        dst[(r / dr * 0 + (i * 16 + r)) * dc + (c % 16)] += blk[r * 16 + c];
            }
    };
    // y: 3 reps of nt*ns tiles -> sum -> (nt,ns,16,16) transpose -> (C,d)
    for (int i = 0; i < nt * ns; ++i)
        for (int rep = 0; rep < 3; ++rep) {
            std::memcpy(blk.data(), C1 + (size_t)(rep * nt * ns + i) * 256, 256 * 4);
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    out.y[((i / ns) * 16 + r) * d + (i % ns) * 16 + c] += blk[r * 16 + c];
        }
    int o = 3 * nt * ns;
    for (int i = 0; i < nt * nt; ++i)
        for (int rep = 0; rep < 3; ++rep) {
            std::memcpy(blk.data(), C1 + (size_t)(o + rep * nt * nt + i) * 256, 256 * 4);
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    out.g[((i / nt) * 16 + r) * C + (i % nt) * 16 + c] += blk[r * 16 + c];
        }
    o += 3 * nt * nt;
    for (int i = 0; i < nt * nt; ++i) {
        std::memcpy(blk.data(), C1 + (size_t)(o + i) * 256, 256 * 4);
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c)
                out.qk[((i / nt) * 16 + r) * C + (i % nt) * 16 + c] = blk[r * 16 + c];
    }
    o += nt * nt;
    for (int i = 0; i < nt * ns; ++i) {
        std::memcpy(blk.data(), C1 + (size_t)(o + i) * 256, 256 * 4);
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c)
                out.s0q[((i / ns) * 16 + r) * d + (i % ns) * 16 + c] = blk[r * 16 + c];
    }
    (void)acc3;
}

// d3 stacks: 96 blocks [SC 64 | iw 32], KD = kChunk
static void d3_stacks(const float * w /*C,d*/, const float * ktil_sc /*C,d*/,
                      const float * intra /*C,C*/, Stacks & out) {
    constexpr int d = kDim, C = kChunk, nt = kNt, ns = kNs;
    out.n = 96; out.kd = C;
    out.a.assign(out.n * 16 * C, 0.f);
    out.b.assign(out.n * C * 16, 0.f);
    float * A = out.a.data(), * B = out.b.data();
    // wT tile: w^T as (ns, 16, C): wT[s][j][t] = w[t][s*16+j]
    // A_sc: repeat(wT, ns): (jb, ib) — block (jb*ns+ib) = wT tile jb
    for (int jb = 0; jb < ns; ++jb)
        for (int ib = 0; ib < ns; ++ib) {
            float * a = A + (jb * ns + ib) * 16 * C;
            for (int j = 0; j < 16; ++j)
                for (int t = 0; t < C; ++t)
                    a[j * C + t] = w[t * d + jb * 16 + j];
        }
    // B_sc: tile(Bk, ns) where Bk[i] = ktil_sc cols i*16..+16 -> (C,16)
    for (int jb = 0; jb < ns; ++jb)
        for (int ib = 0; ib < ns; ++ib) {
            float * b = B + (jb * ns + ib) * C * 16;
            for (int t = 0; t < C; ++t)
                for (int j = 0; j < 16; ++j)
                    b[t * 16 + j] = ktil_sc[t * d + ib * 16 + j];
        }
    // iw: A repeat(intra tiles (nt,16,C), ns) 32; B tile(W col tiles (C,16), nt)
    int base = ns * ns;
    for (int tb = 0; tb < nt; ++tb)
        for (int i = 0; i < ns; ++i) {
            float * a = A + (base + tb * ns + i) * 16 * C;
            for (int r = 0; r < 16; ++r)
                for (int t = 0; t < C; ++t)
                    a[r * C + t] = intra[(tb * 16 + r) * C + t];
        }
    for (int tb = 0; tb < nt; ++tb)
        for (int i = 0; i < ns; ++i) {
            float * b = B + (base + tb * ns + i) * C * 16;
            for (int t = 0; t < C; ++t)
                for (int j = 0; j < 16; ++j)
                    b[t * 16 + j] = w[t * d + i * 16 + j];
        }
}

// ---- device interface -----------------------------------------------------
// gemm: packed A/B (bf16 bits, nblk panels of kd/8*128 each) -> C (nblk*256 f32)
using GemmFn = std::function<void(const uint16_t *, const uint16_t *, float *,
                                  int nblk, int kd)>;
// solve: L (nsol*C*C f32), U (nsol*C*(d/2) bf16 bits) -> W (same, bf16 bits)
using SolveFn = std::function<void(const float *, const uint16_t *, uint16_t *,
                                   int nsol)>;

// one chunk-step for ONE head (caller loops heads/ chunks)
static void chunk_step_head(const float * S, const float * q, const float * k,
                            const float * v, const float * g, const float * beta,
                            float * S_new, float * attn /*C*d*/,
                            const GemmFn & gemm, const SolveFn & solve,
                            std::vector<float> & wk,
                            std::vector<uint16_t> & wka, std::vector<uint16_t> & wkb,
                            std::vector<float> & wkc) {
    constexpr int d = kDim, C = kChunk;
    wk.assign(256, 0.f);  // C-panel scratch for the assemble step
    // gam = cumprod(exp(g)) in f64 -> f32
    std::vector<float> gam(C);
    { double acc = 1.0; for (int t = 0; t < C; ++t) { acc *= std::exp((double)g[t]); gam[t] = (float)acc; } }
    // ktil_y = k * gam[t]
    std::vector<float> ktil_y(C * d);
    for (int i = 0; i < C * d; ++i) ktil_y[i] = k[i] * gam[i / d];

    // ---- d1
    Stacks s1; d1_stacks(S, q, k, ktil_y.data(), s1);
    const int n1 = s1.n;  // 192 (single head; handler batches H heads)
    wka.resize((size_t)n1 * (d / 8) * 128);
    wkb.resize((size_t)n1 * (d / 8) * 128);
    for (int b = 0; b < n1; ++b) {
        pack_a_block(s1.a.data() + (size_t)b * 16 * d, d,
                     wka.data() + (size_t)b * (d / 8) * 128);
        pack_b_block(s1.b.data() + (size_t)b * d * 16, d,
                     wkb.data() + (size_t)b * (d / 8) * 128);
    }
    wkc.assign((size_t)n1 * 256, 0.f);
    gemm(wka.data(), wkb.data(), wkc.data(), n1, d);
    std::vector<float> C1((size_t)n1 * 256);
    for (int b = 0; b < n1; ++b)
        unpack_c_block(wkc.data() + (size_t)b * 256, C1.data() + (size_t)b * 256);

    D1Out d1; d1_unpack(C1.data(), d1);
    // bmat = tril(gam_i / gam_j)
    std::vector<float> bmat(C * C, 0.f);
    for (int i = 0; i < C; ++i)
        for (int j = 0; j <= i; ++j)
            bmat[i * C + j] = gam[i] / gam[j];
    // u = beta_i * (v - y)
    std::vector<float> u(C * d);
    for (int i = 0; i < C; ++i)
        for (int j = 0; j < d; ++j)
            u[i * d + j] = beta[i] * (v[i * d + j] - d1.y[i * d + j]);
    // Ltil = tril(bmat * beta_i * G, -1)
    std::vector<float> Ltil(C * C, 0.f);
    for (int i = 0; i < C; ++i)
        for (int j = 0; j < i; ++j)
            Ltil[i * C + j] = bmat[i * C + j] * beta[i] * d1.g[i * C + j];

    // ---- solve (two halves as two instances)
    constexpr int dh = d / 2;
    std::vector<float> Lin(2 * C * C);
    std::vector<uint16_t> Uin(2 * C * dh);
    std::vector<uint16_t> Wout(2 * C * dh);
    std::memcpy(Lin.data(), Ltil.data(), C * C * 4);
    std::memcpy(Lin.data() + C * C, Ltil.data(), C * C * 4);
    for (int i = 0; i < C * dh; ++i) {
        const int t = i / dh, j = i % dh;  // u is (C, d) row-major
        float h0 = to_bf16(u[(size_t)t * d + j]);
        float hl = to_bf16(u[(size_t)t * d + dh + j]);
        Uin[i] = uint16_t(f32_bits(h0) >> 16);
        Uin[(size_t)C * dh + i] = uint16_t(f32_bits(hl) >> 16);
    }
    solve(Lin.data(), Uin.data(), Wout.data(), 2);
    // w[t][col]: first half from Wout[0], second from Wout[1]
    std::vector<float> w(C * d);
    for (int i = 0; i < C; ++i) {
        for (int j = 0; j < dh; ++j)
            w[i * d + j] = bits_f32(uint32_t(Wout[i * dh + j]) << 16);
        for (int j = 0; j < dh; ++j)
            w[i * d + dh + j] = bits_f32(uint32_t(Wout[(size_t)C * dh + i * dh + j]) << 16);
    }

    // ---- d3
    std::vector<float> ktil_sc(C * d);
    const float glast = gam[C - 1];
    for (int i = 0; i < C * d; ++i) ktil_sc[i] = k[i] * (glast / gam[i / d]);
    std::vector<float> intra(C * C, 0.f);
    for (int i = 0; i < C; ++i)
        for (int j = 0; j <= i; ++j)
            intra[i * C + j] = bmat[i * C + j] * d1.qk[i * C + j];
    Stacks s3; d3_stacks(w.data(), ktil_sc.data(), intra.data(), s3);
    const int n3 = s3.n;
    wka.resize((size_t)n3 * (C / 8) * 128);
    wkb.resize((size_t)n3 * (C / 8) * 128);
    for (int b = 0; b < n3; ++b) {
        pack_a_block(s3.a.data() + (size_t)b * 16 * C, C,
                     wka.data() + (size_t)b * (C / 8) * 128);
        pack_b_block(s3.b.data() + (size_t)b * C * 16, C,
                     wkb.data() + (size_t)b * (C / 8) * 128);
    }
    wkc.assign((size_t)n3 * 256, 0.f);
    gemm(wka.data(), wkb.data(), wkc.data(), n3, C);
    std::vector<float> C3((size_t)n3 * 256);
    for (int b = 0; b < n3; ++b)
        unpack_c_block(wkc.data() + (size_t)b * 256, C3.data() + (size_t)b * 256);

    // ---- assemble
    constexpr int ns = kNs, nt = kNt;
    const float scale = 1.0f / std::sqrt((float)d);
    // C3 arrives as row-major 16x16 BLOCKS (panels were unpacked after the
    // gemm). Python's tile read is reshape(ns,ns,16,16).transpose(0,2,1,3):
    // SC row = tile-i*16+r, col = tile-j*16+c.
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            const float * blk = C3.data() + ((size_t)i * ns + j) * 256;
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    S_new[(i * 16 + r) * d + (j * 16 + c)] =
                        glast * S[(i * 16 + r) * d + (j * 16 + c)] + blk[r * 16 + c];
        }
    for (int t = 0; t < nt; ++t)
        for (int j = 0; j < ns; ++j) {
            const float * blk = C3.data() + ((size_t)ns * ns + t * ns + j) * 256;
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    attn[(t * 16 + r) * d + (j * 16 + c)] =
                        (blk[r * 16 + c] + gam[t * 16 + r] * d1.s0q[(t * 16 + r) * d + j * 16 + c]) * scale;
        }
}

// (namespace stays open for chunk_step_batched below)

// ---------------------------------------------------------------------------
// gemm emits C PANELS; d1_unpack/assemble consume BLOCKS — convert in place.
static inline void panels_to_blocks(float * pn, int n) {
    float tmp[256];
    for (int b = 0; b < n; ++b) {
        unpack_c_block(pn + (size_t)b * 256, tmp);
        std::memcpy(pn + (size_t)b * 256, tmp, 256 * 4);
    }
}

// batched entry: H heads in ONE set of dispatches (the design's shape:
// gemm d1 packs H*192 blocks, solve takes 2H instances, gemm d3 H*96).
// Per-head math is identical to chunk_step_head — batching only groups the
// packed panels and dispatches (validated vs per-head in gdn_glue_test).
// ---------------------------------------------------------------------------
static void chunk_step_batched(int H,
                               const float * S,  // [H, d*d]
                               const float * q,  // [H, C*d]
                               const float * k, const float * v,
                               const float * g,  // [H, C]
                               const float * beta,
                               float * attn_out, // [H, C*d] OUT
                               float * S_new,    // [H, d*d] OUT
                               const GemmFn & gemm, const SolveFn & solve,
                               std::vector<uint16_t> & pA, std::vector<uint16_t> & pB,
                               std::vector<float> & c1, std::vector<float> & c3,
                               std::vector<float> & lin, std::vector<uint16_t> & uin,
                               std::vector<uint16_t> & wout,
                               std::vector<float> & gam_all,
                               std::vector<float> & qk_all) {
    constexpr int d = kDim, C = kChunk, nt = kNt, ns = kNs, dh = d / 2;
    const int n1 = H * 192, n3 = H * 96;

    // ---- gammas + d1 stacks (per head), packed contiguous
    gam_all.resize((size_t)H * C);
    qk_all.resize((size_t)H * C * C);
    // f64 cumulative sums: gam products underflow to 0 on real g (min=0
    // observed) which made glast/gam NaN — RATIOS must come from cum
    // differences: b_ij = exp(cum_i - cum_j) (<= 1 for decaying g).
    static thread_local std::vector<double> cum_all;
    cum_all.resize((size_t)H * C);
    pA.resize((size_t)n1 * (d / 8) * 128);
    pB.resize((size_t)n1 * (d / 8) * 128);
    Stacks s1;
    for (int h = 0; h < H; ++h) {
        float * gam = gam_all.data() + (size_t)h * C;
        double * cum = cum_all.data() + (size_t)h * C;
        double acc = 1.0, cacc = 0.0;
        for (int t = 0; t < C; ++t) {
            const double gt = (double)g[(size_t)h * C + t];
            acc *= std::exp(gt);
            cacc += gt;
            cum[t] = cacc;
            gam[t] = (float)acc;   // value use only (underflow->0 is correct);
        }
        std::vector<float> ktil_y((size_t)C * d);
        for (int i = 0; i < C * d; ++i) ktil_y[i] = k[(size_t)h * C * d + i] * gam[i / d];
        d1_stacks(S + (size_t)h * d * d, q + (size_t)h * C * d,
                  k + (size_t)h * C * d, ktil_y.data(), s1);
        for (int b = 0; b < n1 / H; ++b) {
            pack_a_block(s1.a.data() + (size_t)b * 16 * d, d,
                         pA.data() + ((size_t)h * (n1 / H) + b) * (d / 8) * 128);
            pack_b_block(s1.b.data() + (size_t)b * d * 16, d,
                         pB.data() + ((size_t)h * (n1 / H) + b) * (d / 8) * 128);
        }
    }
    c1.assign((size_t)n1 * 256, 0.f);
    gemm(pA.data(), pB.data(), c1.data(), n1, d);
    panels_to_blocks(c1.data(), n1);

    // ---- solve prep (per head) + one solve dispatch
    lin.assign((size_t)2 * H * C * C, 0.f);
    uin.resize((size_t)2 * H * C * dh);
    wout.resize((size_t)2 * H * C * dh);
    std::vector<float> ws((size_t)H * C * d, 0.f);  // solved w per head (f32 view)
    for (int h = 0; h < H; ++h) {
        D1Out d1; d1_unpack(c1.data() + (size_t)(h * (n1 / H)) * 256, d1);
        std::memcpy(qk_all.data() + (size_t)h * C * C, d1.qk.data(), (size_t)C * C * 4);
        const float * gam = gam_all.data() + (size_t)h * C;
        const double * cum = cum_all.data() + (size_t)h * C;
        const float * bet = beta + (size_t)h * C;
        const float * vv = v + (size_t)h * C * d;
        // Ltil, U halves
        float * Ls = lin.data() + (size_t)(2 * h) * C * C;
        float * Ls1 = lin.data() + (size_t)(2 * h + 1) * C * C;
        std::vector<float> Ltil(C * C, 0.f);
        for (int i = 0; i < C; ++i)
            for (int j = 0; j < i; ++j) {
                // b_ij = exp(cum_i - cum_j)  (== gam_i/gam_j without the
                // underflow-to-0 division hazard)
                float bmatv = std::exp((float)(cum[i] - cum[j]));
                Ltil[(size_t)i * C + j] = bmatv * bet[i] * d1.g[(size_t)i * C + j];
            }
        std::memcpy(Ls, Ltil.data(), (size_t)C * C * 4);
        std::memcpy(Ls1, Ltil.data(), (size_t)C * C * 4);
        uint16_t * U0 = uin.data() + (size_t)(2 * h) * C * dh;
        uint16_t * U1 = uin.data() + (size_t)(2 * h + 1) * C * dh;
        for (int i = 0; i < C; ++i)
            for (int j = 0; j < dh; ++j) {
                float u0 = to_bf16(bet[i] * (vv[(size_t)i * d + j] - d1.y[(size_t)i * d + j]));
                float u1 = to_bf16(bet[i] * (vv[(size_t)i * d + dh + j] - d1.y[(size_t)i * d + dh + j]));
                U0[(size_t)i * dh + j] = uint16_t(f32_bits(u0) >> 16);
                U1[(size_t)i * dh + j] = uint16_t(f32_bits(u1) >> 16);
            }
    }
    solve(lin.data(), uin.data(), wout.data(), 2 * H);
    for (int h = 0; h < H; ++h)
        for (int i = 0; i < C; ++i) {
            const uint16_t * w0 = wout.data() + (size_t)(2 * h) * C * dh;
            const uint16_t * w1 = wout.data() + (size_t)(2 * h + 1) * C * dh;
            for (int j = 0; j < dh; ++j) {
                ws[((size_t)h * C + i) * d + j] =
                    bits_f32(uint32_t(w0[(size_t)i * dh + j]) << 16);
                ws[((size_t)h * C + i) * d + dh + j] =
                    bits_f32(uint32_t(w1[(size_t)i * dh + j]) << 16);
            }
        }

    // ---- d3 stacks (per head) + one dispatch
    pA.resize((size_t)n3 * (C / 8) * 128);
    pB.resize((size_t)n3 * (C / 8) * 128);
    Stacks s3;
    for (int h = 0; h < H; ++h) {
        const double * cum = cum_all.data() + (size_t)h * C;
        const float * kk = k + (size_t)h * C * d;
        const float * qk = qk_all.data() + (size_t)h * C * C;
        std::vector<float> ktil_sc((size_t)C * d);
        // Gamma_C / Gamma_t = exp(cum[C-1] - cum[t])  (bounded <= 1, never 0/0)
        for (int t = 0; t < C; ++t) {
            const float ratio = std::exp((float)(cum[C - 1] - cum[t]));
            for (int r = 0; r < d; ++r)
                ktil_sc[(size_t)t * d + r] = kk[(size_t)t * d + r] * ratio;
        }
        std::vector<float> intra((size_t)C * C, 0.f);
        for (int i = 0; i < C; ++i)
            for (int j = 0; j <= i; ++j)
                intra[(size_t)i * C + j] =
                    std::exp((float)(cum[i] - cum[j])) * qk[(size_t)i * C + j];
        d3_stacks(ws.data() + (size_t)h * C * d, ktil_sc.data(), intra.data(), s3);
        for (int b = 0; b < n3 / H; ++b) {
            pack_a_block(s3.a.data() + (size_t)b * 16 * C, C,
                         pA.data() + ((size_t)h * (n3 / H) + b) * (C / 8) * 128);
            pack_b_block(s3.b.data() + (size_t)b * C * 16, C,
                         pB.data() + ((size_t)h * (n3 / H) + b) * (C / 8) * 128);
        }
    }
    c3.assign((size_t)n3 * 256, 0.f);
    gemm(pA.data(), pB.data(), c3.data(), n3, C);
    panels_to_blocks(c3.data(), n3);

    // ---- assemble (per head) into caller buffers
    const float scale = 1.0f / std::sqrt((float)d);
    for (int h = 0; h < H; ++h) {
        const float * gam = gam_all.data() + (size_t)h * C;
        const float * gmat = S + (size_t)h * d * d;
        const float * C1h = c1.data() + (size_t)(h * (n1 / H)) * 256;
        const float * C3h = c3.data() + (size_t)(h * (n3 / H)) * 256;
        float * Sn = S_new + (size_t)h * d * d;
        float * at = attn_out + (size_t)h * C * d;
        D1Out d1; d1_unpack(C1h, d1);
        const double * cum_h = cum_all.data() + (size_t)h * C;
        (void)cum_h;
        const float glast = gam[C - 1];  // value semantics: underflow->0 is correct
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j) {
                const float * blk = C3h + ((size_t)i * ns + j) * 256;
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c)
                        Sn[(i * 16 + r) * d + (j * 16 + c)] =
                            glast * gmat[(i * 16 + r) * d + (j * 16 + c)] + blk[r * 16 + c];
            }
        for (int t = 0; t < nt; ++t)
            for (int j = 0; j < ns; ++j) {
                const float * blk = C3h + ((size_t)ns * ns + t * ns + j) * 256;
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c)
                        at[(t * 16 + r) * d + (j * 16 + c)] =
                            (blk[r * 16 + c] + gam[t * 16 + r] * d1.s0q[(size_t)(t * 16 + r) * d + j * 16 + c]) * scale;
            }
    }
}

}  // namespace gdn_chunked
