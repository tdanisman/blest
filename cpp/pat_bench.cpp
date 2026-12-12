// Principal Axis Tree (McNames, IEEE TPAMI 23(9), 2001) -- our C++/AVX2 re-implementation, exact k-NN.
//  * every internal node: LOCAL principal axis of its own points (power iteration on a sample),
//    points split into nc equal-count children along that axis;
//  * depth-first search, children visited in order of their lower bound;
//  * lower bound: the query is successively projected onto each visited child's slab
//    (convex set => <q - q', x - q'> <= 0 for x in the slab, so squared gaps add up); slabs use the
//    child's actual [min, max] projection (at least as tight as McNames' split values);
//  * leaves: partial distance search (PDS), AVX2, abandon checked every 16 dims.
// Data are our globally PCA-rotated binaries, so PDS also sees high-variance dims first (favours PAT).
// Usage: pat_bench <bin_dir> <name> [nc=16] [leaf=64] [threads=0] [reps=3]
#include <immintrin.h>
#include <omp.h>
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static void print_mem(const char* tag) {
    PROCESS_MEMORY_COUNTERS pmc;
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    std::printf("MEM %s working_set_MB=%.1f peak_MB=%.1f\n", tag, pmc.WorkingSetSize / 1048576.0, pmc.PeakWorkingSetSize / 1048576.0);
}
static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

template <class T>
static std::vector<T> read_vec(const std::string& path, size_t count) {
    std::vector<T> v(count);
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    f.read(reinterpret_cast<char*>(v.data()), count * sizeof(T));
    return v;
}

static inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}
static inline float dot(const float* a, const float* b, int n) {   // n multiple of 8
    __m256 s = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s);
    return hsum(s);
}

struct Node {
    int beg = 0, cnt = 0;   // point range (leaf order)
    int nch = 0, child0 = 0;
    int axis = -1;          // offset into axes / Dp, internal nodes only
    float lo = 0, hi = 0;   // this node's slab along its PARENT's axis
};

struct PAT {
    int N, D, Dp, nc, leaf;
    std::vector<float> base;   // N x Dp, leaf order
    std::vector<int> perm;
    std::vector<Node> nodes;
    std::vector<float> axes;
    int depth = 0;

    void build(const float* X, int N_, int D_, int nc_, int leaf_) {
        N = N_; D = D_; Dp = (D + 7) / 8 * 8; nc = nc_; leaf = leaf_;
        std::vector<float> Xp((size_t)N * Dp, 0.f);
        for (int i = 0; i < N; ++i) std::memcpy(&Xp[(size_t)i * Dp], &X[(size_t)i * D], D * sizeof(float));
        perm.resize(N);
        for (int i = 0; i < N; ++i) perm[i] = i;
        nodes.reserve(2 * (size_t)N / leaf + 64);
        nodes.push_back(Node{0, N});
        std::vector<std::pair<float, int>> pr;
        std::vector<float> mu(Dp), v(Dp), w(Dp);
        std::mt19937 rng(1);
        struct Item { int node, d; };
        std::vector<Item> stack{{0, 0}};
        while (!stack.empty()) {
            Item it = stack.back();
            stack.pop_back();
            depth = std::max(depth, it.d);
            int beg = nodes[it.node].beg, cnt = nodes[it.node].cnt;
            if (cnt <= leaf) continue;
            // local principal axis: power iteration on a sample of <= 4096 points
            int S = std::min(cnt, 4096);
            std::vector<int> smp(S);
            for (int s = 0; s < S; ++s) smp[s] = perm[beg + (cnt == S ? s : (int)(rng() % cnt))];
            std::fill(mu.begin(), mu.end(), 0.f);
            for (int s : smp) for (int d = 0; d < D; ++d) mu[d] += Xp[(size_t)s * Dp + d];
            for (int d = 0; d < D; ++d) mu[d] /= S;
            std::fill(v.begin(), v.end(), 0.f);
            for (int d = 0; d < D; ++d) v[d] = (float)((rng() % 2001) / 1000.0 - 1.0);
            for (int iter = 0; iter < 25; ++iter) {
                std::fill(w.begin(), w.end(), 0.f);
                for (int s : smp) {
                    const float* x = &Xp[(size_t)s * Dp];
                    float p = 0;
                    for (int d = 0; d < D; ++d) p += (x[d] - mu[d]) * v[d];
                    for (int d = 0; d < D; ++d) w[d] += p * (x[d] - mu[d]);
                }
                double nn = 0;
                for (int d = 0; d < D; ++d) nn += (double)w[d] * w[d];
                nn = std::sqrt(nn) + 1e-30;
                for (int d = 0; d < D; ++d) v[d] = (float)(w[d] / nn);
            }
            int ax = (int)(axes.size() / Dp);
            axes.insert(axes.end(), v.begin(), v.end());
            pr.resize(cnt);
            for (int i = 0; i < cnt; ++i) pr[i] = {dot(&Xp[(size_t)perm[beg + i] * Dp], v.data(), Dp), perm[beg + i]};
            std::sort(pr.begin(), pr.end());
            for (int i = 0; i < cnt; ++i) perm[beg + i] = pr[i].second;
            int nch = std::min(nc, (cnt + leaf - 1) / leaf);
            nch = std::max(nch, 2);
            int c0 = (int)nodes.size();
            nodes[it.node].axis = ax;
            nodes[it.node].nch = nch;
            nodes[it.node].child0 = c0;
            for (int j = 0; j < nch; ++j) {
                int a = (int)((long long)cnt * j / nch), b = (int)((long long)cnt * (j + 1) / nch);
                Node ch;
                ch.beg = beg + a;
                ch.cnt = b - a;
                ch.lo = pr[a].first;
                ch.hi = pr[b - 1].first;
                nodes.push_back(ch);
            }
            for (int j = nch - 1; j >= 0; --j) stack.push_back({c0 + j, it.d + 1});
        }
        base.assign((size_t)(N + 1) * Dp, 0.f);
        for (int i = 0; i < N; ++i) std::memcpy(&base[(size_t)i * Dp], &Xp[(size_t)perm[i] * Dp], Dp * sizeof(float));
    }
};

struct TopK {
    int k;
    std::vector<float> d;
    std::vector<int> id;
    float worst;
    void reset(int k_) { k = k_; d.assign(k, std::numeric_limits<float>::infinity()); id.assign(k, -1); worst = d[k - 1]; }
    void push(float v, int i) {
        int j = k - 1;
        while (j > 0 && d[j - 1] > v) { d[j] = d[j - 1]; id[j] = id[j - 1]; --j; }
        d[j] = v; id[j] = i; worst = d[k - 1];
    }
};

struct Searcher {
    const PAT& t;
    TopK top;
    std::vector<float> qbuf;   // projected queries, one per depth
    long long ops = 0;
    const float* q0 = nullptr;
    explicit Searcher(const PAT& t_) : t(t_) { qbuf.assign((size_t)(t.depth + 2) * t.Dp, 0.f); }

    void leaf(const Node& nd) {
        const int Dp = t.Dp;
        for (int i = 0; i < nd.cnt; ++i) {
            const float* x = &t.base[(size_t)(nd.beg + i) * Dp];
            const float lim = top.worst;
            __m256 s = _mm256_setzero_ps();
            int d = 0;
            float acc = 0;
            bool out = false;
            for (; d < Dp; d += 8) {
                __m256 df = _mm256_sub_ps(_mm256_loadu_ps(x + d), _mm256_loadu_ps(q0 + d));
                s = _mm256_fmadd_ps(df, df, s);
                if ((d & 15) == 8 && d + 8 < Dp) {
                    acc = hsum(s);
                    if (acc > lim) { out = true; d += 8; break; }
                }
            }
            ops += d;
            if (out) continue;
            acc = hsum(s);
            if (acc < lim) top.push(acc, t.perm[nd.beg + i]);
        }
    }

    void rec(int ni, const float* q, float lb2, int depth) {
        const Node& nd = t.nodes[ni];
        if (nd.nch == 0) { leaf(nd); return; }
        const int Dp = t.Dp;
        const float* a = &t.axes[(size_t)nd.axis * Dp];
        float p = dot(q, a, Dp);
        ops += Dp;
        float lbc[64];
        float dl[64];
        int ord[64];
        int n = nd.nch;
        for (int j = 0; j < n; ++j) {
            const Node& c = t.nodes[nd.child0 + j];
            float g = p < c.lo ? c.lo - p : (p > c.hi ? c.hi - p : 0.f);
            dl[j] = g;
            lbc[j] = lb2 + g * g;
            ord[j] = j;
        }
        for (int i = 1; i < n; ++i) {
            int v = ord[i], j = i;
            while (j > 0 && lbc[ord[j - 1]] > lbc[v]) { ord[j] = ord[j - 1]; --j; }
            ord[j] = v;
        }
        float* qn = &qbuf[(size_t)(depth + 1) * Dp];
        for (int u = 0; u < n; ++u) {
            int j = ord[u];
            if (lbc[j] > top.worst * (1 + 1e-5f)) break;
            if (dl[j] == 0.f) { rec(nd.child0 + j, q, lb2, depth + 1); continue; }
            __m256 g = _mm256_set1_ps(dl[j]);
            for (int d = 0; d < Dp; d += 8)
                _mm256_storeu_ps(qn + d, _mm256_fmadd_ps(g, _mm256_loadu_ps(a + d), _mm256_loadu_ps(q + d)));
            ops += Dp;
            rec(nd.child0 + j, qn, lbc[j], depth + 1);
        }
    }

    void knn(const float* q, int k) {
        top.reset(k);
        q0 = q;
        rec(0, q, 0.f, 0);
    }
};

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: pat_bench <bin_dir> <name> [nc] [leaf] [threads] [reps]\n"); return 1; }
    std::string dir = argv[1], name = argv[2];
    int nc = argc > 3 ? std::atoi(argv[3]) : 16;
    int leaf = argc > 4 ? std::atoi(argv[4]) : 64;
    int threads = argc > 5 ? std::atoi(argv[5]) : 0;
    int reps = argc > 6 ? std::atoi(argv[6]) : 3;
    if (threads <= 0) threads = omp_get_max_threads();
    if (nc > 64) nc = 64;
    int N, D, nq;
    { std::ifstream f(dir + "/" + name + ".txt"); f >> N >> D >> nq; }
    const int k = getenv("K") ? std::atoi(getenv("K")) : 10;
    auto X = read_vec<float>(dir + "/" + name + "_base.f32", (size_t)N * D);
    const std::string qn = getenv("QNAME") ? getenv("QNAME") : name;   // queries from another set
    if (qn != name) { int a, b; std::ifstream f(dir + "/" + qn + ".txt"); f >> a >> b >> nq; }
    auto Q0 = read_vec<float>(dir + "/" + qn + "_query.f32", (size_t)nq * D);
    auto GD = read_vec<float>(dir + "/" + qn + "_gt.f32", (size_t)nq * 10);
    if (getenv("NQ")) nq = std::min(nq, std::atoi(getenv("NQ")));

    auto t0 = Clock::now();
    PAT t;
    t.build(X.data(), N, D, nc, leaf);
    double build = secs(t0, Clock::now());
    X.clear(); X.shrink_to_fit();
    print_mem("after_build_data_freed");
    const int Dp = t.Dp;
    std::vector<float> Q((size_t)nq * Dp, 0.f);
    for (int i = 0; i < nq; ++i) std::memcpy(&Q[(size_t)i * Dp], &Q0[(size_t)i * D], D * sizeof(float));

    std::vector<float> res((size_t)nq * k);
    auto recall = [&]() {
        double r = 0;
        for (int i = 0; i < nq; ++i) {
            float g = GD[(size_t)i * 10 + std::min(k, 10) - 1];
            int ok = 0;
            for (int j = 0; j < k; ++j) ok += std::sqrt(res[(size_t)i * k + j]) <= g * (1 + 1e-4f) + 1e-5f;
            r += ok / (double)k;
        }
        return r / nq;
    };
    double best1 = 1e18, bestP = 1e18, r1 = 0, rP = 0, work = 0;
    for (int rep = 0; rep < reps; ++rep) {
        Searcher s(t);
        long long ops = 0;
        t0 = Clock::now();
        for (int i = 0; i < nq; ++i) {
            s.knn(&Q[(size_t)i * Dp], k);
            std::copy(s.top.d.begin(), s.top.d.end(), &res[(size_t)i * k]);
        }
        best1 = std::min(best1, secs(t0, Clock::now()) / nq * 1000);
        ops = s.ops;
        work = (double)ops / nq / D;
        r1 = recall();
    }
    for (int rep = 0; rep < reps; ++rep) {
        std::fill(res.begin(), res.end(), 0.f);
        t0 = Clock::now();
#pragma omp parallel num_threads(threads)
        {
            Searcher s(t);
#pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < nq; ++i) {
                s.knn(&Q[(size_t)i * Dp], k);
                std::copy(s.top.d.begin(), s.top.d.end(), &res[(size_t)i * k]);
            }
        }
        bestP = std::min(bestP, secs(t0, Clock::now()) / nq * 1000);
        rP = recall();
    }
    std::printf("RESULT %s method=PAT nc=%d leaf=%d nodes=%zu depth=%d build=%.2fs k=%d nq=%d threads=1 ms=%.4f recall=%.4f "
                "workpct=%.3f | threads=%d ms=%.4f recall=%.4f\n",
                name.c_str(), nc, leaf, t.nodes.size(), t.depth, build, k, nq, best1, r1, 100.0 * work / N, threads, bestP, rP);
    return 0;
}
