// PDX-BOND (exact) baseline on our binary data, using the PDX sigmod-branch headers
// (MSVC port made by cpp/pdx_port.sh, algorithms unchanged).
// Usage: pdx_bench <bin_dir> <name> <flat|ivf> [order=3] [threads=0]
//   order: 0 SEQUENTIAL (= PCA order on our rotated data), 1 DISTANCE_TO_MEANS,
//          3 DISTANCE_TO_MEANS_IMPROVED (PDX-BOND default), 5 DIMENSION_ZONES
// One query at a time (as in PDX); multi-thread = queries in parallel, one searcher per thread.
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pdx/bond.hpp"

using Clock = std::chrono::steady_clock;

template <class T>
static std::vector<T> read_vec(const std::string& path, size_t count) {
    std::vector<T> v(count);
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    f.read(reinterpret_cast<char*>(v.data()), count * sizeof(T));
    return v;
}

constexpr int MAX_SLOTS = 32;

template <int S, class F>
static void with_slot(F&& f, PDX::IndexPDXIVFFlat& idx, PDX::PDXearchDimensionsOrder ord) {
    auto sp = std::make_unique<PDX::PDXBondSearcher<S>>(idx, 0.80f, 0, 0, ord);
    f(*sp);
}

template <class F, int... I>
static void dispatch(int tid, F&& f, PDX::IndexPDXIVFFlat& idx, PDX::PDXearchDimensionsOrder ord,
                     std::integer_sequence<int, I...>) {
    ((tid == I ? with_slot<I>(f, idx, ord) : void()), ...);
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: pdx_bench <bin_dir> <name> <flat|ivf> [order] [threads]\n"); return 1; }
    std::string dir = argv[1], name = argv[2], kind = argv[3];
    int order = argc > 4 ? std::atoi(argv[4]) : 3;
    int threads = argc > 5 ? std::atoi(argv[5]) : 0;
    if (threads <= 0) threads = omp_get_max_threads();
    int N, D, nq;
    { std::ifstream f(dir + "/" + name + ".txt"); f >> N >> D >> nq; }
    // QNAME: take queries / ground truth from another set (e.g. {name}_selfq for the kNN-graph run)
    const std::string qn = getenv("QNAME") ? getenv("QNAME") : name;
    if (qn != name) { int a, b; std::ifstream f(dir + "/" + qn + ".txt"); f >> a >> b >> nq; }
    const int k = 10;
    auto Q = read_vec<float>(dir + "/" + qn + "_query.f32", (size_t)nq * D);
    auto GD = read_vec<float>(dir + "/" + qn + "_gt.f32", (size_t)nq * k);

    std::string path = dir + "/" + name + "_pdx_" + kind + ".bin";
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return 1; }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::unique_ptr<char[]> buf(new char[sz]);
    f.read(buf.get(), sz);
    PDX::IndexPDXIVFFlat idx;
    idx.Load(buf.get());
    auto ord = static_cast<PDX::PDXearchDimensionsOrder>(order);

    std::vector<float> res((size_t)nq * k);
    auto recall_of = [&]() {
        double r = 0;
        for (int i = 0; i < nq; ++i) {
            float g10 = GD[(size_t)i * k + k - 1];
            int ok = 0;
            for (int j = 0; j < k; ++j) ok += std::sqrt(res[(size_t)i * k + j]) <= g10 * (1 + 1e-4f) + 1e-5f;
            r += ok / (double)k;
        }
        return r / nq;
    };
    auto run = [&](auto& s, int i) {
        auto out = s.Search(&Q[(size_t)i * D], k);
        for (int j = 0; j < k; ++j)
            res[(size_t)i * k + j] = j < (int)out.size() ? out[j].distance : INFINITY;
    };

    // 1 thread, best of 3 (instantiation SLOT 0)
    auto s1p = std::make_unique<PDX::PDXBondSearcher<0>>(idx, 0.80f, 0, 0, ord);
    auto& s1 = *s1p;
    for (int i = 0; i < std::min(nq, 20); ++i) run(s1, i);
    double lat = 1e9;
    for (int rep = 0; rep < 3; ++rep) {
        auto t0 = Clock::now();
        for (int i = 0; i < nq; ++i) run(s1, i);
        lat = std::min(lat, std::chrono::duration<double>(Clock::now() - t0).count() / nq * 1000);
    }
    double rec1 = recall_of();

    // all threads, best of 3: thread t uses PDXBondSearcher<t> (its own static scratch arrays)
    if (threads > MAX_SLOTS) threads = MAX_SLOTS;
    double thr = 1e9;
    for (int rep = 0; rep < 3; ++rep) {
        std::fill(res.begin(), res.end(), 0.f);
        auto t0 = Clock::now();
#pragma omp parallel num_threads(threads)
        {
            dispatch(omp_get_thread_num(), [&](auto& s) {
#pragma omp for schedule(dynamic, 4)
                for (int i = 0; i < nq; ++i) run(s, i);
            }, idx, ord, std::make_integer_sequence<int, MAX_SLOTS>{});
        }
        thr = std::min(thr, std::chrono::duration<double>(Clock::now() - t0).count() / nq * 1000);
    }
    double recP = recall_of();
    std::printf("%s PDX-BOND %s order=%d groups=%u: 1 thread %.3f ms/q (recall %.4f) | %d threads %.4f ms/q (recall %.4f)\n",
                name.c_str(), kind.c_str(), order, idx.num_vectorgroups, lat, rec1, threads, thr, recP);
    return 0;
}
