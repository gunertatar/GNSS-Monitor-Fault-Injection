// Correlator-level GNSS spoofing monitor -- integer-only HLS kernel, version 6dmr (Vitis HLS 2022.1).
// Version 6dmr = version 5b with selective duplication of the three convolution layers:
//   * the convolution parameters (w0..w2, b0..b2, sh0..sh2) are stored twice, in separate on-chip memories
//     (copy A and copy B), both written by load() from the same parameter image;
//   * every convolution step is computed for both copies in the same pipelined loop iteration (separate
//     multipliers, accumulators and activation buffers), so the duplication costs area, not cycles;
//   * the outputs of the last convolution (a3 and a3b) are compared while the first fully connected layer
//     reads them; every window whose two outputs differ increments the error count n_err of the call.
// The logits are computed from copy A only, so they are bit-exact with version 5b and scripts/06_int8.py.
// A fault in either copy that changes the convolution output is detected; a fault that leaves the
// convolution output unchanged cannot change a logit.
// Version 5b: weight memories partitioned to the parallelism (area); version 5: streaming line-buffer
// convolutions (static memory accesses, small RAMs, II = 1).
#include "gnss_monitor.h"

#ifndef OPAR
#define OPAR 16
#endif
#ifndef FPAR
#define FPAR 32
#endif
#define NOG (C1 / OPAR)
#define PRAGMA_SUB(x) _Pragma(#x)
#define DO_PRAGMA(x) PRAGMA_SUB(x)   // expands OPAR inside HLS pragmas
#define NFG (NFC / FPAR)

static q8 sat8(ap_int<64> v) {
#pragma HLS INLINE
    return v > 127 ? q8(127) : (v < -128 ? q8(-128) : q8(v));
}

static act_t relu_shift(wacc_t acc, ap_uint<6> sh) {
#pragma HLS INLINE
    wacc_t a = acc < 0 ? wacc_t(0) : acc;
    if (sh > 0) a = (a + (wacc_t(1) << (sh - 1))) >> sh;
    return a > AMAX ? act_t(AMAX) : act_t(a);
}

// ------------------------------------------------------------------ integer feature path
static void features(const ap_int<32> I[NT], const ap_int<32> Q[NT], q8 fre[NT], q8 fim[NT]) {
    const ap_int<32> Ip = I[NT / 2], Qp = Q[NT / 2];
    const ap_uint<41> den = ap_uint<41>(ap_int<42>(Ip) * Ip + ap_int<42>(Qp) * Qp);
    const int bl = 41 - den.countLeadingZeros();
    const int e = bl - 32;
    ap_uint<32> den_n = e >= 0 ? ap_uint<32>(den >> e) : ap_uint<32>(den << (-e));
    const ap_uint<49> one48 = ap_uint<49>(1) << 48;
    const ap_uint<17> r = one48 / den_n;
FEAT:
    for (int k = 0; k < NT; k++) {
#pragma HLS PIPELINE II = 1
        ap_int<64> re = ap_int<64>(I[k]) * Ip + ap_int<64>(Q[k]) * Qp;
        ap_int<64> im = ap_int<64>(Q[k]) * Ip - ap_int<64>(I[k]) * Qp;
        ap_int<64> ren = e >= 0 ? ap_int<64>(re >> e) : ap_int<64>(re << (-e));
        ap_int<64> imn = e >= 0 ? ap_int<64>(im >> e) : ap_int<64>(im << (-e));
        const ap_int<64> LIM = ap_int<64>(1) << 34;
        ren = ren > LIM ? LIM : (ren < -LIM ? ap_int<64>(-LIM) : ren);
        imn = imn > LIM ? LIM : (imn < -LIM ? ap_int<64>(-LIM) : imn);
        fre[k] = sat8((ren * r + (ap_int<64>(1) << 41)) >> 42);
        fim[k] = sat8((imn * r + (ap_int<64>(1) << 41)) >> 42);
    }
}

// ------------------------------------------------------------------ INT8-weight CNN
static q8 w0[C1][2 * NW][5], w1[C1][C1][5], w2[C1][C1][5], w3h[NFC][NH], w3r[NFC][NW], w4[NFC];
static acc_t b0[C1], b1[C1], b2[C1], b3[NFC], b4;
static ap_uint<6> sh0, sh1, sh2, alh, alr, sh3;
// copy B of the convolution parameters
static q8 w0b[C1][2 * NW][5], w1b[C1][C1][5], w2b[C1][C1][5];
static acc_t b0b[C1], b1b[C1], b2b[C1];
static ap_uint<6> sh0b, sh1b, sh2b;

#ifndef __SYNTHESIS__
// test hook for the C test bench only: invert one bit of one stored convolution word.
// copy 0 = A, 1 = B; tensor 0..2 = w0..w2, 3..5 = b0..b2, 6..8 = sh0..sh2; idx = flat index as in the image.
extern "C" void dmr_flip(int copy, int tensor, int idx, int bit) {
    q8 *w[2][3] = {{&w0[0][0][0], &w1[0][0][0], &w2[0][0][0]}, {&w0b[0][0][0], &w1b[0][0][0], &w2b[0][0][0]}};
    acc_t *b[2][3] = {{b0, b1, b2}, {b0b, b1b, b2b}};
    ap_uint<6> *s[2][3] = {{&sh0, &sh1, &sh2}, {&sh0b, &sh1b, &sh2b}};
    if (tensor < 3) w[copy][tensor][idx][bit] = !w[copy][tensor][idx][bit];
    else if (tensor < 6) b[copy][tensor - 3][idx][bit] = !b[copy][tensor - 3][idx][bit];
    else (*s[copy][tensor - 6])[bit] = !(*s[copy][tensor - 6])[bit];
}
#endif

static void load(const ap_int<32> *p) {
    for (int i = 0; i < C1 * 2 * NW * 5; i++) {
        const q8 v = p[P_W0 + i];
        w0[i / (2 * NW * 5)][(i / 5) % (2 * NW)][i % 5] = v;
        w0b[i / (2 * NW * 5)][(i / 5) % (2 * NW)][i % 5] = v;
    }
    for (int i = 0; i < C1; i++) { b0[i] = p[P_B0 + i]; b0b[i] = p[P_B0 + i]; }
    for (int i = 0; i < C1 * C1 * 5; i++) {
        const q8 v = p[P_W1 + i];
        w1[i / (C1 * 5)][(i / 5) % C1][i % 5] = v;
        w1b[i / (C1 * 5)][(i / 5) % C1][i % 5] = v;
    }
    for (int i = 0; i < C1; i++) { b1[i] = p[P_B1 + i]; b1b[i] = p[P_B1 + i]; }
    for (int i = 0; i < C1 * C1 * 5; i++) {
        const q8 v = p[P_W2 + i];
        w2[i / (C1 * 5)][(i / 5) % C1][i % 5] = v;
        w2b[i / (C1 * 5)][(i / 5) % C1][i % 5] = v;
    }
    for (int i = 0; i < C1; i++) { b2[i] = p[P_B2 + i]; b2b[i] = p[P_B2 + i]; }
    for (int i = 0; i < NFC * NH; i++) w3h[i / NH][i % NH] = p[P_W3H + i];
    for (int i = 0; i < NFC * NW; i++) w3r[i / NW][i % NW] = p[P_W3R + i];
    for (int i = 0; i < NFC; i++) b3[i] = p[P_B3 + i];
    for (int i = 0; i < NFC; i++) w4[i] = p[P_W4 + i];
    b4 = p[P_B4];
    sh0 = p[P_SH + 0]; sh1 = p[P_SH + 1]; sh2 = p[P_SH + 2];
    sh0b = p[P_SH + 0]; sh1b = p[P_SH + 1]; sh2b = p[P_SH + 2];
    alh = p[P_SH + 3]; alr = p[P_SH + 4]; sh3 = p[P_SH + 5];
}

static acc_t cnn(const q8 x[2 * NW][L0], const q8 relp[NW], ap_uint<1> &diff) {
    // Streaming (line-buffer) convolutions as in version 5b, each step done for copy A and copy B.
    act_t a1[C1][L0], a2[C1][L1], a3[C1][L2];
    act_t a1b[C1][L0], a2b[C1][L1], a3b[C1][L2];
    DO_PRAGMA(HLS ARRAY_PARTITION variable = a1 dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = a2 dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = a3 dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = a1b dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = a2b dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = a3b dim = 1 cyclic factor = OPAR)
    acc_t p0[C1][L0], p1[C1][L1], p2[C1][L2];
    acc_t p0b[C1][L0], p1b[C1][L1], p2b[C1][L2];
    DO_PRAGMA(HLS ARRAY_PARTITION variable = p0 dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = p1 dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = p2 dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = p0b dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = p1b dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = p2b dim = 1 cyclic factor = OPAR)
CONV0:
    for (int g = 0; g < NOG; g++)
        for (int c = 0; c < 2 * NW; c++) {
            q8 win[5];
#pragma HLS ARRAY_PARTITION variable = win complete
            for (int t = 0; t < L0 + 2; t++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = p0 inter false
#pragma HLS DEPENDENCE variable = p0b inter false
                const q8 v = t < L0 ? x[c][t] : q8(0);
                for (int k = 0; k < 4; k++) win[k] = t == 0 ? q8(0) : win[k + 1];
                win[4] = v;                       // win = x[t-4 .. t] (zero outside 0..L0-1)
                if (t >= 2) {
                    const int l = t - 2;
                    for (int u = 0; u < OPAR; u++) {
                        const int o = g * OPAR + u;
                        acc_t tt = 0, ttb = 0;
                        for (int k = 0; k < 5; k++) {
                            tt += ap_int<16>(win[k]) * w0[o][c][k];
                            ttb += ap_int<16>(win[k]) * w0b[o][c][k];
                        }
                        const acc_t sacc = (c == 0 ? b0[o] : p0[o][l]) + tt;
                        const acc_t saccb = (c == 0 ? b0b[o] : p0b[o][l]) + ttb;
                        p0[o][l] = sacc;
                        p0b[o][l] = saccb;
                        if (c == 2 * NW - 1) {
                            a1[o][l] = relu_shift(sacc, sh0);
                            a1b[o][l] = relu_shift(saccb, sh0b);
                        }
                    }
                }
            }
        }
CONV1:
    for (int g = 0; g < NOG; g++)
        for (int c = 0; c < C1; c++) {
            act_t win[6], winb[6];
#pragma HLS ARRAY_PARTITION variable = win complete
#pragma HLS ARRAY_PARTITION variable = winb complete
            for (int t = 0; t < L1 + 1; t++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = p1 inter false
#pragma HLS DEPENDENCE variable = p1b inter false
                const act_t v0 = 2 * t < L0 ? a1[c][2 * t] : act_t(0);
                const act_t v1 = 2 * t + 1 < L0 ? a1[c][2 * t + 1] : act_t(0);
                const act_t v0b = 2 * t < L0 ? a1b[c][2 * t] : act_t(0);
                const act_t v1b = 2 * t + 1 < L0 ? a1b[c][2 * t + 1] : act_t(0);
                for (int k = 0; k < 4; k++) {
                    win[k] = t == 0 ? act_t(0) : win[k + 2];
                    winb[k] = t == 0 ? act_t(0) : winb[k + 2];
                }
                win[4] = v0;
                win[5] = v1;                      // win = a1[2t-4 .. 2t+1]
                winb[4] = v0b;
                winb[5] = v1b;
                if (t >= 1) {
                    const int l = t - 1;          // taps 2l-2 .. 2l+2 = win[0..4]
                    for (int u = 0; u < OPAR; u++) {
                        const int o = g * OPAR + u;
                        acc_t tt = 0, ttb = 0;
                        for (int k = 0; k < 5; k++) {
                            tt += ap_int<ACT_BITS + 1>(win[k]) * w1[o][c][k];
                            ttb += ap_int<ACT_BITS + 1>(winb[k]) * w1b[o][c][k];
                        }
                        const acc_t sacc = (c == 0 ? b1[o] : p1[o][l]) + tt;
                        const acc_t saccb = (c == 0 ? b1b[o] : p1b[o][l]) + ttb;
                        p1[o][l] = sacc;
                        p1b[o][l] = saccb;
                        if (c == C1 - 1) {
                            a2[o][l] = relu_shift(sacc, sh1);
                            a2b[o][l] = relu_shift(saccb, sh1b);
                        }
                    }
                }
            }
        }
CONV2:
    for (int g = 0; g < NOG; g++)
        for (int c = 0; c < C1; c++) {
            act_t win[6], winb[6];
#pragma HLS ARRAY_PARTITION variable = win complete
#pragma HLS ARRAY_PARTITION variable = winb complete
            for (int t = 0; t < L2 + 1; t++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = p2 inter false
#pragma HLS DEPENDENCE variable = p2b inter false
                const act_t v0 = 2 * t < L1 ? a2[c][2 * t] : act_t(0);
                const act_t v1 = 2 * t + 1 < L1 ? a2[c][2 * t + 1] : act_t(0);
                const act_t v0b = 2 * t < L1 ? a2b[c][2 * t] : act_t(0);
                const act_t v1b = 2 * t + 1 < L1 ? a2b[c][2 * t + 1] : act_t(0);
                for (int k = 0; k < 4; k++) {
                    win[k] = t == 0 ? act_t(0) : win[k + 2];
                    winb[k] = t == 0 ? act_t(0) : winb[k + 2];
                }
                win[4] = v0;
                win[5] = v1;
                winb[4] = v0b;
                winb[5] = v1b;
                if (t >= 1) {
                    const int l = t - 1;
                    for (int u = 0; u < OPAR; u++) {
                        const int o = g * OPAR + u;
                        acc_t tt = 0, ttb = 0;
                        for (int k = 0; k < 5; k++) {
                            tt += ap_int<ACT_BITS + 1>(win[k]) * w2[o][c][k];
                            ttb += ap_int<ACT_BITS + 1>(winb[k]) * w2b[o][c][k];
                        }
                        const acc_t sacc = (c == 0 ? b2[o] : p2[o][l]) + tt;
                        const acc_t saccb = (c == 0 ? b2b[o] : p2b[o][l]) + ttb;
                        p2[o][l] = sacc;
                        p2b[o][l] = saccb;
                        if (c == C1 - 1) {
                            a3[o][l] = relu_shift(sacc, sh2);
                            a3b[o][l] = relu_shift(saccb, sh2b);
                        }
                    }
                }
            }
        }
    // fully connected 1 (conv features c * L2 + l, then relative power), output groups of FPAR neurons;
    // the two copies of the convolution output are compared while they are read
    wacc_t acch[NFC], accr[NFC];
#pragma HLS ARRAY_PARTITION variable = acch complete
#pragma HLS ARRAY_PARTITION variable = accr complete
    ap_uint<1> d = 0;
FC1H:
    for (int g = 0; g < NFG; g++)
        for (int c = 0; c < C1; c++)
            for (int l = 0; l < L2; l++) {
#pragma HLS PIPELINE II = 1
                const act_t h = a3[c][l];
                d |= ap_uint<1>(h != a3b[c][l]);
                for (int u = 0; u < FPAR; u++) {
                    const int o = g * FPAR + u;
                    acch[o] = (c == 0 && l == 0 ? wacc_t(0) : acch[o]) + ap_int<ACT_BITS + 1>(h) * w3h[o][c * L2 + l];
                }
            }
    diff = d;
FC1R:
    for (int g = 0; g < NFG; g++)
        for (int i = 0; i < NW; i++) {
#pragma HLS PIPELINE II = 1
            for (int u = 0; u < FPAR; u++) {
                const int o = g * FPAR + u;
                accr[o] = (i == 0 ? wacc_t(0) : accr[o]) + ap_int<16>(relp[i]) * w3r[o][i];
            }
        }
    wacc_t out = b4;
FC2:
    for (int o = 0; o < NFC; o++) {
#pragma HLS PIPELINE II = 1
        wacc_t z = (acch[o] << alh) + (accr[o] << alr) + b3[o];
        out += ap_int<ACT_BITS + 1>(relu_shift(z, sh3)) * w4[o];
    }
    return acc_t(out);
}

// ------------------------------------------------------------------ top level
static q8 ring_re[NCH_MAX][NW][NT], ring_im[NCH_MAX][NW][NT], ring_rp[NCH_MAX][NW];
static ap_uint<4> wptr[NCH_MAX];

extern "C" void gnss_monitor(const ap_int<32> *rec, const ap_int<32> *params, ap_int<32> *logits,
                             int n_acc, int load_params, int reset_state, int *n_err) {
#pragma HLS INTERFACE m_axi port = rec offset = slave bundle = gmem0 depth = 50400
#pragma HLS INTERFACE m_axi port = params offset = slave bundle = gmem1 depth = 10247
#pragma HLS INTERFACE m_axi port = logits offset = slave bundle = gmem0 depth = 600
#pragma HLS INTERFACE s_axilite port = n_acc
#pragma HLS INTERFACE s_axilite port = load_params
#pragma HLS INTERFACE s_axilite port = reset_state
#pragma HLS INTERFACE s_axilite port = n_err
#pragma HLS INTERFACE s_axilite port = return
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w0 dim = 1 cyclic factor = OPAR)
#pragma HLS ARRAY_PARTITION variable = w0 dim = 3 complete
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w1 dim = 1 cyclic factor = OPAR)
#pragma HLS ARRAY_PARTITION variable = w1 dim = 3 complete
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w2 dim = 1 cyclic factor = OPAR)
#pragma HLS ARRAY_PARTITION variable = w2 dim = 3 complete
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w0b dim = 1 cyclic factor = OPAR)
#pragma HLS ARRAY_PARTITION variable = w0b dim = 3 complete
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w1b dim = 1 cyclic factor = OPAR)
#pragma HLS ARRAY_PARTITION variable = w1b dim = 3 complete
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w2b dim = 1 cyclic factor = OPAR)
#pragma HLS ARRAY_PARTITION variable = w2b dim = 3 complete
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w3h dim = 1 cyclic factor = FPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w3r dim = 1 cyclic factor = FPAR)
#pragma HLS ARRAY_PARTITION variable = w4 complete
#pragma HLS ARRAY_PARTITION variable = b0 complete
#pragma HLS ARRAY_PARTITION variable = b1 complete
#pragma HLS ARRAY_PARTITION variable = b2 complete
#pragma HLS ARRAY_PARTITION variable = b0b complete
#pragma HLS ARRAY_PARTITION variable = b1b complete
#pragma HLS ARRAY_PARTITION variable = b2b complete
#pragma HLS ARRAY_PARTITION variable = b3 complete
    if (load_params) load(params);
    if (reset_state)
        for (int c = 0; c < NCH_MAX; c++) wptr[c] = 0;
    int n_out = 0, errs = 0;
ACC:
    for (int n = 0; n < n_acc; n++) {
        ap_int<32> hdr = rec[(ap_uint<40>)n * REC], rp = rec[(ap_uint<40>)n * REC + 1];
        ap_int<32> I[NT], Q[NT];
        for (int k = 0; k < 2 * NT; k++) {
#pragma HLS PIPELINE II = 1
            ap_int<32> v = rec[(ap_uint<40>)n * REC + 2 + k];
            if (k < NT) I[k] = v; else Q[k - NT] = v;
        }
        const int chan = hdr & 0xFF;
        const bool emit = (hdr >> 8) & 1;
        q8 fre[NT], fim[NT];
        features(I, Q, fre, fim);
        const int w = wptr[chan];
        for (int k = 0; k < NT; k++) {
#pragma HLS PIPELINE II = 1
            ring_re[chan][w][k] = fre[k];
            ring_im[chan][w][k] = fim[k];
        }
        ring_rp[chan][w] = q8(rp);
        wptr[chan] = (w + 1 == NW) ? 0 : w + 1;
        if (emit) {
            q8 x[2 * NW][L0], rpw[NW];
GATHER:
            for (int j = 0; j < NW; j++)
                for (int k = 0; k < NT; k++) {
#pragma HLS PIPELINE II = 1
                    int s = w + 1 + j;
                    s = s >= NW ? s - NW : s;
                    x[2 * j][k] = ring_re[chan][s][k];
                    x[2 * j + 1][k] = ring_im[chan][s][k];
                    if (k == 0) rpw[j] = ring_rp[chan][s];
                }
            ap_uint<1> diff;
            logits[n_out++] = cnn(x, rpw, diff);
            errs += diff;
        }
    }
    *n_err = errs;
}
