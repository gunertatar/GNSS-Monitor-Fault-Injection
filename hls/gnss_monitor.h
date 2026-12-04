// Correlator-level GNSS spoofing monitor -- integer-only HLS kernel.
// Bit-exact counterpart of scripts/06_int8.py (int_features + QNet.forward).
#pragma once
#include <ap_int.h>

#define NT 41          // correlator taps per accumulation
#define NW 10          // accumulations per window (100 ms)
#define NF 83          // features per accumulation: 41 Re, 41 Im, relative power
#define NCH_MAX 32     // channels with an on-chip ring buffer
#define C1 16          // conv width
#define L0 41
#define L1 21
#define L2 11
#define NH (C1 * L2)   // 176 flattened conv features
#define NFC 32

// accumulation record: 84 x int32 = [ (emit << 8) | chan, relp_q (int8), I[41], Q[41] ]
#define REC 84

// parameter blob (int32 words), produced by scripts/07_export_hls.py
#define P_W0 0
#define P_B0 (P_W0 + C1 * 2 * NW * 5)
#define P_W1 (P_B0 + C1)
#define P_B1 (P_W1 + C1 * C1 * 5)
#define P_W2 (P_B1 + C1)
#define P_B2 (P_W2 + C1 * C1 * 5)
#define P_W3H (P_B2 + C1)
#define P_W3R (P_W3H + NFC * NH)
#define P_B3 (P_W3R + NFC * NW)
#define P_W4 (P_B3 + NFC)
#define P_B4 (P_W4 + NFC)
#define P_SH (P_B4 + 1)          // sh0 sh1 sh2 al_h al_r sh3
#define P_LEN (P_SH + 6)

#ifndef ACT_BITS
#define ACT_BITS 16    // activation width after ReLU (8 or 16), matches scripts/06_int8.py ACT_BITS
#endif
#define AMAX ((1 << (ACT_BITS - 1)) - 1)

typedef ap_int<8> q8;                 // input features and weights
typedef ap_uint<ACT_BITS> act_t;      // non-negative activations in [0, AMAX]
typedef ap_int<32> acc_t;             // convolution accumulators (|acc| < 2^31 for both widths)
typedef ap_int<48> wacc_t;            // fully connected accumulators incl. scale alignment

#ifdef DMR   // version 6dmr: selective duplication of the convolutions, error count per call
extern "C" void gnss_monitor(const ap_int<32> *rec, const ap_int<32> *params, ap_int<32> *logits,
                             int n_acc, int load_params, int reset_state, int *n_err);
extern "C" void dmr_flip(int copy, int tensor, int idx, int bit);
#else
extern "C" void gnss_monitor(const ap_int<32> *rec, const ap_int<32> *params, ap_int<32> *logits,
                             int n_acc, int load_params, int reset_state);
#endif
