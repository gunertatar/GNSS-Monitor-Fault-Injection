// C test bench of version 6dmr (selective duplication of the convolutions).
//  1. fault-free: the stream in calls of 600 records; every logit must equal the golden logit, n_err must be 0.
//  2. single-bit faults in the stored convolution parameters, copy A or copy B, drawn at random with a fixed
//     seed (weights, biases and shifts in proportion to their bits): the first <fault_records> records are
//     streamed one record per call, so that n_err is the flag of a single window. Required for every fault:
//       - a window whose logit differs from the golden logit is flagged (no undetected change);
//       - a fault in copy B never changes a logit (the logits come from copy A).
// usage: <params.bin> <stream.bin> <expected.bin> <clean_records> <fault_records> <n_faults> <seed>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#ifndef DMR
#define DMR
#endif
#include "gnss_monitor.h"

static std::vector<int> read_bin(const std::string &f, long max_words = -1) {
    FILE *fp = fopen(f.c_str(), "rb");
    if (!fp) { printf("cannot open %s\n", f.c_str()); exit(2); }
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp) / 4;
    if (max_words >= 0 && n > max_words) n = max_words;
    fseek(fp, 0, SEEK_SET);
    std::vector<int> v(n);
    if (fread(v.data(), 4, n, fp) != (size_t)n) { printf("short read %s\n", f.c_str()); exit(2); }
    fclose(fp);
    return v;
}

static unsigned long long rng_state;
static unsigned rnd() {   // xorshift64*, fixed seed: the fault list is reproducible
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    return (unsigned)((rng_state * 2685821657736338717ULL) >> 32);
}

int main(int argc, char **argv) {
    if (argc < 8) { printf("usage: params stream expected clean_records fault_records n_faults seed\n"); return 2; }
    std::vector<int> params = read_bin(argv[1]);
    const long clean_rec = atol(argv[4]), fault_rec = atol(argv[5]);
    const int n_faults = atoi(argv[6]);
    rng_state = 0x9E3779B97F4A7C15ULL ^ (unsigned long long)atol(argv[7]);
    const long max_rec = clean_rec > fault_rec ? clean_rec : fault_rec;
    std::vector<int> stream = read_bin(argv[2], max_rec * REC);
    std::vector<int> expect = read_bin(argv[3]);
    if ((long)params.size() != P_LEN) { printf("param length %zu != %d\n", params.size(), P_LEN); return 2; }
    std::vector<ap_int<32>> P(params.begin(), params.end());
    const long n_rec = (long)stream.size() / REC;
    const int CH = 600;
    std::vector<ap_int<32>> rec(CH * REC), lg(CH);
    int n_err = 0;

    // 1. fault-free
    long out_i = 0, mism = 0, errs = 0;
    const long nc = clean_rec < n_rec ? clean_rec : n_rec;
    for (long s = 0; s < nc; s += CH) {
        int n = (int)((nc - s) < CH ? (nc - s) : CH), n_emit = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < REC; j++) rec[i * REC + j] = stream[(s + i) * REC + j];
            if ((stream[(s + i) * REC] >> 8) & 1) n_emit++;
        }
        gnss_monitor(rec.data(), P.data(), lg.data(), n, s == 0, s == 0, &n_err);
        errs += n_err;
        for (int k = 0; k < n_emit; k++, out_i++)
            if ((int)lg[k] != expect[out_i]) mism++;
    }
    printf("CLEAN records %ld logits %ld mismatches %ld n_err %ld\n", nc, out_i, mism, errs);
    bool ok = mism == 0 && errs == 0 && out_i > 0;

    // 2. faults
    const int WBITS[3] = {C1 * 2 * NW * 5 * 8, C1 * C1 * 5 * 8, C1 * C1 * 5 * 8};
    const int WLEN[3] = {C1 * 2 * NW * 5, C1 * C1 * 5, C1 * C1 * 5};
    const int total_bits = WBITS[0] + WBITS[1] + WBITS[2] + 3 * C1 * 32 + 3 * 6;
    const long nf = fault_rec < n_rec ? fault_rec : n_rec;
    long undetected_windows = 0, b_changed = 0, f_flagged = 0, f_changed = 0, windows = 0;
    for (int f = 0; f < n_faults; f++) {
        const int copy = rnd() & 1;
        int r = (int)(rnd() % (unsigned)total_bits), tensor, idx, bit;
        if (r < WBITS[0] + WBITS[1] + WBITS[2]) {
            tensor = r < WBITS[0] ? 0 : (r < WBITS[0] + WBITS[1] ? 1 : 2);
            for (int t = 0; t < tensor; t++) r -= WBITS[t];
            idx = r / 8; bit = r % 8;
            if (idx >= WLEN[tensor]) { printf("index error\n"); return 2; }
        } else if ((r -= WBITS[0] + WBITS[1] + WBITS[2]) < 3 * C1 * 32) {
            tensor = 3 + r / (C1 * 32); idx = (r % (C1 * 32)) / 32; bit = r % 32;
        } else {
            r -= 3 * C1 * 32; tensor = 6 + r / 6; idx = 0; bit = r % 6;
        }
        gnss_monitor(rec.data(), P.data(), lg.data(), 0, 1, 1, &n_err);   // load both copies, reset the rings
        dmr_flip(copy, tensor, idx, bit);
        long o = 0, flagged = 0, changed = 0, undet = 0;
        for (long s = 0; s < nf; s++) {
            for (int j = 0; j < REC; j++) rec[j] = stream[s * REC + j];
            const bool emit = (stream[s * REC] >> 8) & 1;
            gnss_monitor(rec.data(), P.data(), lg.data(), 1, 0, 0, &n_err);
            if (!emit) continue;
            const bool ch = (int)lg[0] != expect[o];
            flagged += n_err != 0;
            changed += ch;
            undet += ch && n_err == 0;
            o++;
        }
        windows = o;
        if (flagged) f_flagged++;
        if (changed) f_changed++;
        if (copy == 1 && changed) b_changed++;
        undetected_windows += undet;
        printf("FAULT %d copy %c tensor %d idx %d bit %d: windows %ld flagged %ld changed %ld undetected %ld\n", f,
               copy ? 'B' : 'A', tensor, idx, bit, o, flagged, changed, undet);
        // restore: the next fault starts from a fresh load
    }
    printf("FAULTS %d windows_each %ld faults_flagged %ld faults_changing_logits %ld copyB_changing_logits %ld "
           "undetected_changed_windows %ld\n", n_faults, windows, f_flagged, f_changed, b_changed, undetected_windows);
    ok = ok && undetected_windows == 0 && b_changed == 0;
    printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
