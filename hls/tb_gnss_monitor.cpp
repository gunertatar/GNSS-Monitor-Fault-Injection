// C-simulation / co-simulation test bench: streams the accumulation records through the kernel in
// chunks (as the host would) and compares every emitted logit with the golden model (bit-exact).
// usage (csim_design -argv): <vector_dir> [max_records]
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "gnss_monitor.h"

static std::vector<int> read_bin(const std::string &f) {
    FILE *fp = fopen(f.c_str(), "rb");
    if (!fp) { printf("cannot open %s\n", f.c_str()); exit(2); }
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp) / 4;
    fseek(fp, 0, SEEK_SET);
    std::vector<int> v(n);
    if (fread(v.data(), 4, n, fp) != (size_t)n) { printf("short read %s\n", f.c_str()); exit(2); }
    fclose(fp);
    return v;
}

int main(int argc, char **argv) {
    std::string dir = argc > 1 ? argv[1] : "vectors";
    std::vector<int> params = read_bin(dir + "/params.bin");
    std::vector<int> stream = read_bin(dir + "/stream.bin");
    std::vector<int> expect = read_bin(dir + "/expected.bin");
    long n_rec = stream.size() / REC;
    if (argc > 2) { long m = atol(argv[2]); if (m < n_rec) n_rec = m; }
    if ((long)params.size() != P_LEN) { printf("param length %zu != %d\n", params.size(), P_LEN); return 2; }
    std::vector<ap_int<32>> P(params.begin(), params.end());
    const int CH = 600;                       // records per kernel call
    long out_i = 0, mism = 0, checked = 0;
    std::vector<ap_int<32>> rec(CH * REC), lg(CH);
    for (long s = 0; s < n_rec; s += CH) {
        int n = (int)((n_rec - s) < CH ? (n_rec - s) : CH);
        int n_emit = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < REC; j++) rec[i * REC + j] = stream[(s + i) * REC + j];
            if ((stream[(s + i) * REC] >> 8) & 1) n_emit++;
        }
        gnss_monitor(rec.data(), P.data(), lg.data(), n, s == 0, s == 0);
        for (int k = 0; k < n_emit; k++, out_i++) {
            if (out_i >= (long)expect.size()) { printf("more outputs than expected\n"); return 3; }
            checked++;
            if ((int)lg[k] != expect[out_i]) {
                if (mism < 10) printf("mismatch at output %ld: kernel %d golden %d\n", out_i, (int)lg[k], expect[out_i]);
                mism++;
            }
        }
    }
    printf("records %ld, logits checked %ld, mismatches %ld\n", n_rec, checked, mism);
    return mism == 0 && checked > 0 ? 0 : 1;
}
