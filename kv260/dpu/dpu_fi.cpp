// Parameter-memory fault injection for the DPU path on the KV260 (Vitis AI 3.0 / VART, DPUCZDX8G B4096).
// The quantized parameters of the compiled model are the CONST register context REG_0 of the DPU subgraph:
// the runtime copies this block to DDR and the DPU reads its weights and biases from there. A fault inverts
// one bit of that block (or, for the occupancy map, inverts a whole byte range); the runner is then created
// from the modified subgraph and the evaluation windows are run. The int8 DPU outputs of every fault are
// written in fault order to <out>/outputs.bin ([n_faults][n_windows] int8); the analysis is done on the host.
// Windows: [n][10][83] int8 features (41 Re, 41 Im at 2^-6, relp at 2^-5), as in the DPU baseline.
// build: g++ -std=c++17 -O2 dpu_fi.cpp -o dpu_fi -lvart-runner -lxir -lglog -lpthread
// usage: ./dpu_fi <xmodel> <windows.bin> <index.bin int32> <faults.txt> <out_dir> <threads>
//   faults.txt: "b <byte> <bit>" (single-bit upset) or "r <start> <len>" (invert a byte range), one per line;
//   the first line may be "none" (fault-free run, used as a check that every thread reproduces it).
// The outputs of every fault are written to outputs.bin as soon as the fault is finished, and done.bin holds one
// byte per fault; a run that is interrupted is resumed by starting it again with the same arguments.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <vart/runner.hpp>
#include <vart/runner_ext.hpp>
#include <vart/tensor_buffer.hpp>
#include <xir/attrs/attrs.hpp>
#include <xir/graph/graph.hpp>

using Params = std::map<std::string, std::vector<char>>;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static inline int8_t q8(double v) { long r = std::lround(v); return (int8_t)std::max(-128L, std::min(127L, r)); }

static xir::Subgraph *dpu_subgraph(xir::Graph *g) {
    for (auto *s : g->get_root_subgraph()->children_topological_sort())
        if (s->has_attr("device") && s->get_attr<std::string>("device") == "DPU") return const_cast<xir::Subgraph *>(s);
    return nullptr;
}

struct Fault { char kind; long a, b; };

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage\n"); return 1; }
    const std::string xm = argv[1], out_dir = argv[5];
    const int T = std::max(1, atoi(argv[6]));
    // windows and the evaluation subset
    FILE *fp = fopen(argv[2], "rb");
    fseek(fp, 0, SEEK_END); long nall = ftell(fp) / 830; fseek(fp, 0, SEEK_SET);
    std::vector<int8_t> Wall(nall * 830);
    if (fread(Wall.data(), 1, Wall.size(), fp) != Wall.size()) return 2;
    fclose(fp);
    fp = fopen(argv[3], "rb");
    fseek(fp, 0, SEEK_END); long nw = ftell(fp) / 4; fseek(fp, 0, SEEK_SET);
    std::vector<int32_t> idx(nw);
    if (fread(idx.data(), 4, nw, fp) != (size_t)nw) return 2;
    fclose(fp);
    std::vector<Fault> F;
    {
        std::ifstream f(argv[4]); std::string l;
        while (std::getline(f, l)) {
            if (l.empty() || l[0] == '#') continue;
            std::istringstream s(l); std::string k; s >> k;
            Fault x{'n', 0, 0};
            if (k == "b") { x.kind = 'b'; s >> x.a >> x.b; }
            else if (k == "r") { x.kind = 'r'; s >> x.a >> x.b; }
            F.push_back(x);
        }
    }
    const long nf = F.size();
    std::vector<double> TT(nf);
    const std::string fo_path = out_dir + "/outputs.bin", fd_path = out_dir + "/done.bin";
    int fo = open(fo_path.c_str(), O_RDWR | O_CREAT, 0644), fd = open(fd_path.c_str(), O_RDWR | O_CREAT, 0644);
    if (fo < 0 || fd < 0) { perror("open"); return 3; }
    if (ftruncate(fo, (off_t)nf * nw) || ftruncate(fd, nf)) { perror("ftruncate"); return 3; }
    std::vector<char> DONE(nf, 0);
    if (pread(fd, DONE.data(), nf, 0) != nf) return 3;
    std::vector<long> todo;
    for (long k = 0; k < nf; k++) if (!DONE[k]) todo.push_back(k);
    fprintf(stderr, "%ld faults, %ld to do\n", nf, (long)todo.size());
    std::atomic<long> next(0), done(0);
    std::mutex mx;
    double t0 = now();
    auto worker = [&](int tid) {
        auto g = xir::Graph::deserialize(xm);          // own copy of the graph per thread
        auto *sg = dpu_subgraph(g.get());
        const Params base = sg->get_attr<Params>("reg_id_to_parameter_value");
        auto attrs = xir::Attrs::create();
        long q, i;
        std::vector<int8_t> row(nw);
        while ((q = next++) < (long)todo.size()) {
            i = todo[q];
            double a = now();
            Params p = base;
            auto &r0 = p["REG_0"];
            const Fault &x = F[i];
            if (x.kind == 'b') r0[x.a] ^= (char)(1 << x.b);
            else if (x.kind == 'r') for (long k = x.a; k < x.a + x.b && k < (long)r0.size(); k++) r0[k] = ~r0[k];
            sg->set_attr<Params>("reg_id_to_parameter_value", p);
            {
                auto r = vart::RunnerExt::create_runner(sg, attrs.get());
                auto in = r->get_inputs(), out = r->get_outputs();
                int it = 0, ir = 1, ft = 0, fr = 0;
                for (int k = 0; k < (int)in.size(); k++) {
                    auto t = in[k]->get_tensor();
                    if (t->get_shape().back() == 20) { it = k; ft = t->get_attr<int>("fix_point"); }
                    else { ir = k; fr = t->get_attr<int>("fix_point"); }
                }
                const double st = std::ldexp(1.0, ft - 6), sr = std::ldexp(1.0, fr - 5);
                for (long w = 0; w < nw; w++) {
                    const int8_t *src = &Wall[(size_t)idx[w] * 830];
                    uint64_t pa, pb, po; size_t sz;
                    std::tie(pa, sz) = in[it]->data({0, 0, 0, 0});
                    std::tie(pb, sz) = in[ir]->data({0, 0, 0, 0});
                    int8_t *ptp = (int8_t *)pa, *prp = (int8_t *)pb;
                    for (int e = 0; e < 10; e++)
                        for (int l = 0; l < 41; l++) {
                            ptp[l * 20 + 2 * e] = q8(src[e * 83 + l] * st);
                            ptp[l * 20 + 2 * e + 1] = q8(src[e * 83 + 41 + l] * st);
                        }
                    for (int e = 0; e < 10; e++) prp[e] = q8(src[e * 83 + 82] * sr);
                    for (auto *t : in) t->sync_for_write(0, t->get_tensor()->get_data_size());
                    auto job = r->execute_async(in, out);
                    r->wait((int)job.first, -1);
                    out[0]->sync_for_read(0, out[0]->get_tensor()->get_data_size());
                    std::tie(po, sz) = out[0]->data({0, 0, 0, 0});
                    row[w] = ((const int8_t *)po)[0];
                }
            }
            if (pwrite(fo, row.data(), nw, (off_t)i * nw) != nw) { perror("pwrite"); exit(4); }
            fdatasync(fo);
            const char one = 1;
            if (pwrite(fd, &one, 1, i) != 1) { perror("pwrite"); exit(4); }
            TT[i] = now() - a;
            long d = ++done;
            if (d % 100 == 0) { std::lock_guard<std::mutex> lk(mx); fprintf(stderr, "%ld/%ld %.1f s\n", d, (long)todo.size(), now() - t0); }
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < T; t++) th.emplace_back(worker, t);
    for (auto &x : th) x.join();
    close(fo); close(fd);
    FILE *ft = fopen((out_dir + "/times.bin").c_str(), "wb");
    fwrite(TT.data(), 8, nf, ft);
    fclose(ft);
    printf("%ld faults x %ld windows in %.1f s\n", nf, nw, now() - t0);
    return 0;
}
