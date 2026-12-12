// Exact k-d tree baseline (nanoflann, eps = 0) on our PCA-rotated binary data.
// The PCA rotation helps a k-d tree (splits on high-variance axes), so this is a strong k-d setup.
// Usage: kd_bench <bin_dir> <name> [leaf_size=32] [threads=0] [nq_max=200]
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "nanoflann.hpp"

using Clock = std::chrono::steady_clock;

struct Cloud {
    const float* X;
    size_t N, D;
    size_t kdtree_get_point_count() const { return N; }
    float kdtree_get_pt(size_t i, size_t d) const { return X[i * D + d]; }
    template <class BBOX> bool kdtree_get_bbox(BBOX&) const { return false; }
};

template <class T>
static std::vector<T> read_vec(const std::string& path, size_t count) {
    std::vector<T> v(count);
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    f.read(reinterpret_cast<char*>(v.data()), count * sizeof(T));
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: kd_bench <bin_dir> <name> [leaf] [threads] [nq_max]\n"); return 1; }
    std::string dir = argv[1], name = argv[2];
    int leaf = argc > 3 ? std::atoi(argv[3]) : 32;
    int threads = argc > 4 ? std::atoi(argv[4]) : 0;
    int nqmax = argc > 5 ? std::atoi(argv[5]) : 200;
    if (threads <= 0) threads = omp_get_max_threads();
    int N, D, nq;
    { std::ifstream f(dir + "/" + name + ".txt"); f >> N >> D >> nq; }
    const int k = 10;
    auto X = read_vec<float>(dir + "/" + name + "_base.f32", (size_t)N * D);
    auto Q = read_vec<float>(dir + "/" + name + "_query.f32", (size_t)nq * D);
    auto GD = read_vec<float>(dir + "/" + name + "_gt.f32", (size_t)nq * k);
    nq = std::min(nq, nqmax);

    Cloud c{X.data(), (size_t)N, (size_t)D};
    using Tree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, Cloud>, Cloud, -1, uint32_t>;
    auto t0 = Clock::now();
    Tree tree(D, c, nanoflann::KDTreeSingleIndexAdaptorParams(leaf));
    double build = std::chrono::duration<double>(Clock::now() - t0).count();

    std::vector<float> res((size_t)nq * k);
    auto one = [&](int i) {
        uint32_t idx[16];
        float dist[16];
        nanoflann::KNNResultSet<float, uint32_t> rs(k);
        rs.init(idx, dist);
        tree.findNeighbors(rs, &Q[(size_t)i * D], nanoflann::SearchParameters(0.0f));
        for (int j = 0; j < k; ++j) res[(size_t)i * k + j] = dist[j];
    };
    auto recall = [&]() {
        double r = 0;
        for (int i = 0; i < nq; ++i) {
            float g10 = GD[(size_t)i * k + k - 1];
            int ok = 0;
            for (int j = 0; j < k; ++j) ok += std::sqrt(res[(size_t)i * k + j]) <= g10 * (1 + 1e-4f) + 1e-5f;
            r += ok / (double)k;
        }
        return r / nq;
    };
    t0 = Clock::now();
    for (int i = 0; i < nq; ++i) one(i);
    double lat = std::chrono::duration<double>(Clock::now() - t0).count() / nq * 1000;
    double r1 = recall();
    t0 = Clock::now();
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int i = 0; i < nq; ++i) one(i);
    double thr = std::chrono::duration<double>(Clock::now() - t0).count() / nq * 1000;
    double rP = recall();
    std::printf("RESULT %s method=kdtree leaf=%d build=%.2fs nq=%d threads=1 ms=%.4f recall=%.4f | threads=%d ms=%.4f recall=%.4f\n",
                name.c_str(), leaf, build, nq, lat, r1, threads, thr, rP);
    return 0;
}
