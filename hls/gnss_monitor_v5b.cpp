// Correlator-level GNSS spoofing monitor -- integer-only HLS kernel, version 5 (Vitis HLS 2022.1).
// Version 5b: as version 5, weight memories partitioned to the parallelism (area); version 5: streaming line-buffer convolutions (static memory accesses, small RAMs, II = 1);
// arithmetic identical to versions 1-4 and to scripts/06_int8.py.
// Version 3 = version 2 with banked (instead of fully partitioned) activation buffers, which removes the
// wide read multiplexers (area); arithmetic unchanged.
// Same arithmetic as version 1 and as scripts/06_int8.py (bit-exact); changes are structural only:
//   * perfectly nested convolution loops (the accumulator is initialised and written inside the pipelined
//     loop), so that HLS flattens them and the pipeline is filled once per layer instead of once per position;
//   * separate ring buffers for Re, Im and the relative power (two reads per cycle when gathering a window);
//   * compile-time parallelism: OPAR output channels per cycle in the convolutions, FPAR in the first fully
//     connected layer (KV260: 16 / 32; PYNQ-Z1 (Zynq-7020): smaller values, see run_hls.tcl).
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

static void load(const ap_int<32> *p) {
    for (int i = 0; i < C1 * 2 * NW * 5; i++) w0[i / (2 * NW * 5)][(i / 5) % (2 * NW)][i % 5] = p[P_W0 + i];
    for (int i = 0; i < C1; i++) b0[i] = p[P_B0 + i];
    for (int i = 0; i < C1 * C1 * 5; i++) w1[i / (C1 * 5)][(i / 5) % C1][i % 5] = p[P_W1 + i];
    for (int i = 0; i < C1; i++) b1[i] = p[P_B1 + i];
    for (int i = 0; i < C1 * C1 * 5; i++) w2[i / (C1 * 5)][(i / 5) % C1][i % 5] = p[P_W2 + i];
    for (int i = 0; i < C1; i++) b2[i] = p[P_B2 + i];
    for (int i = 0; i < NFC * NH; i++) w3h[i / NH][i % NH] = p[P_W3H + i];
    for (int i = 0; i < NFC * NW; i++) w3r[i / NW][i % NW] = p[P_W3R + i];
    for (int i = 0; i < NFC; i++) b3[i] = p[P_B3 + i];
    for (int i = 0; i < NFC; i++) w4[i] = p[P_W4 + i];
    b4 = p[P_B4];
    sh0 = p[P_SH + 0]; sh1 = p[P_SH + 1]; sh2 = p[P_SH + 2];
    alh = p[P_SH + 3]; alr = p[P_SH + 4]; sh3 = p[P_SH + 5];
}

static acc_t cnn(const q8 x[2 * NW][L0], const q8 relp[NW]) {
    // Streaming (line-buffer) convolutions, input channel outer: each cycle reads one new input value (two for
    // the stride-2 layers, from a dual-port memory) into a 5/6-element shift register that provides the five
    // taps. All memory accesses are static, so activations and partial sums stay in small RAMs.
    act_t a1[C1][L0], a2[C1][L1], a3[C1][L2];
    DO_PRAGMA(HLS ARRAY_PARTITION variable = a1 dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = a2 dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = a3 dim = 1 cyclic factor = OPAR)
    acc_t p0[C1][L0], p1[C1][L1], p2[C1][L2];
    DO_PRAGMA(HLS ARRAY_PARTITION variable = p0 dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = p1 dim = 1 cyclic factor = OPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = p2 dim = 1 cyclic factor = OPAR)
CONV0:
    for (int g = 0; g < NOG; g++)
        for (int c = 0; c < 2 * NW; c++) {
            q8 win[5];
#pragma HLS ARRAY_PARTITION variable = win complete
            for (int t = 0; t < L0 + 2; t++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = p0 inter false
                const q8 v = t < L0 ? x[c][t] : q8(0);
                for (int k = 0; k < 4; k++) win[k] = t == 0 ? q8(0) : win[k + 1];
                win[4] = v;                       // win = x[t-4 .. t] (zero outside 0..L0-1)
                if (t >= 2) {
                    const int l = t - 2;
                    for (int u = 0; u < OPAR; u++) {
                        const int o = g * OPAR + u;
                        acc_t tt = 0;
                        for (int k = 0; k < 5; k++) tt += ap_int<16>(win[k]) * w0[o][c][k];
                        const acc_t sacc = (c == 0 ? b0[o] : p0[o][l]) + tt;
                        p0[o][l] = sacc;
                        if (c == 2 * NW - 1) a1[o][l] = relu_shift(sacc, sh0);
                    }
                }
            }
        }
CONV1:
    for (int g = 0; g < NOG; g++)
        for (int c = 0; c < C1; c++) {
            act_t win[6];
#pragma HLS ARRAY_PARTITION variable = win complete
            for (int t = 0; t < L1 + 1; t++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = p1 inter false
                const act_t v0 = 2 * t < L0 ? a1[c][2 * t] : act_t(0);
                const act_t v1 = 2 * t + 1 < L0 ? a1[c][2 * t + 1] : act_t(0);
                for (int k = 0; k < 4; k++) win[k] = t == 0 ? act_t(0) : win[k + 2];
                win[4] = v0;
                win[5] = v1;                      // win = a1[2t-4 .. 2t+1]
                if (t >= 1) {
                    const int l = t - 1;          // taps 2l-2 .. 2l+2 = win[0..4]
                    for (int u = 0; u < OPAR; u++) {
                        const int o = g * OPAR + u;
                        acc_t tt = 0;
                        for (int k = 0; k < 5; k++) tt += ap_int<ACT_BITS + 1>(win[k]) * w1[o][c][k];
                        const acc_t sacc = (c == 0 ? b1[o] : p1[o][l]) + tt;
                        p1[o][l] = sacc;
                        if (c == C1 - 1) a2[o][l] = relu_shift(sacc, sh1);
                    }
                }
            }
        }
CONV2:
    for (int g = 0; g < NOG; g++)
        for (int c = 0; c < C1; c++) {
            act_t win[6];
#pragma HLS ARRAY_PARTITION variable = win complete
            for (int t = 0; t < L2 + 1; t++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = p2 inter false
                const act_t v0 = 2 * t < L1 ? a2[c][2 * t] : act_t(0);
                const act_t v1 = 2 * t + 1 < L1 ? a2[c][2 * t + 1] : act_t(0);
                for (int k = 0; k < 4; k++) win[k] = t == 0 ? act_t(0) : win[k + 2];
                win[4] = v0;
                win[5] = v1;
                if (t >= 1) {
                    const int l = t - 1;
                    for (int u = 0; u < OPAR; u++) {
                        const int o = g * OPAR + u;
                        acc_t tt = 0;
                        for (int k = 0; k < 5; k++) tt += ap_int<ACT_BITS + 1>(win[k]) * w2[o][c][k];
                        const acc_t sacc = (c == 0 ? b2[o] : p2[o][l]) + tt;
                        p2[o][l] = sacc;
                        if (c == C1 - 1) a3[o][l] = relu_shift(sacc, sh2);
                    }
                }
            }
        }
    // fully connected 1 (conv features c * L2 + l, then relative power), output groups of FPAR neurons
    wacc_t acch[NFC], accr[NFC];
#pragma HLS ARRAY_PARTITION variable = acch complete
#pragma HLS ARRAY_PARTITION variable = accr complete
FC1H:
    for (int g = 0; g < NFG; g++)
        for (int c = 0; c < C1; c++)
            for (int l = 0; l < L2; l++) {
#pragma HLS PIPELINE II = 1
                const act_t h = a3[c][l];
                for (int u = 0; u < FPAR; u++) {
                    const int o = g * FPAR + u;
                    acch[o] = (c == 0 && l == 0 ? wacc_t(0) : acch[o]) + ap_int<ACT_BITS + 1>(h) * w3h[o][c * L2 + l];
                }
            }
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
                             int n_acc, int load_params, int reset_state) {
#pragma HLS INTERFACE m_axi port = rec offset = slave bundle = gmem0 depth = 50400
#pragma HLS INTERFACE m_axi port = params offset = slave bundle = gmem1 depth = 10247
#pragma HLS INTERFACE m_axi port = logits offset = slave bundle = gmem0 depth = 600
#pragma HLS INTERFACE s_axilite port = n_acc
#pragma HLS INTERFACE s_axilite port = load_params
#pragma HLS INTERFACE s_axilite port = reset_state
#pragma HLS INTERFACE s_axilite port = return
    // weight memories partitioned only as far as the parallelism needs (OPAR output channels x 5 taps per cycle in
    // the convolutions, FPAR neurons per cycle in the first fully connected layer)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w0 dim = 1 cyclic factor = OPAR)
#pragma HLS ARRAY_PARTITION variable = w0 dim = 3 complete
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w1 dim = 1 cyclic factor = OPAR)
#pragma HLS ARRAY_PARTITION variable = w1 dim = 3 complete
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w2 dim = 1 cyclic factor = OPAR)
#pragma HLS ARRAY_PARTITION variable = w2 dim = 3 complete
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w3h dim = 1 cyclic factor = FPAR)
    DO_PRAGMA(HLS ARRAY_PARTITION variable = w3r dim = 1 cyclic factor = FPAR)
#pragma HLS ARRAY_PARTITION variable = w4 complete
#pragma HLS ARRAY_PARTITION variable = b0 complete
#pragma HLS ARRAY_PARTITION variable = b1 complete
#pragma HLS ARRAY_PARTITION variable = b2 complete
#pragma HLS ARRAY_PARTITION variable = b3 complete
    if (load_params) load(params);
    if (reset_state)
        for (int c = 0; c < NCH_MAX; c++) wptr[c] = 0;
    int n_out = 0;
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
            logits[n_out++] = cnn(x, rpw);
        }
    }
}
