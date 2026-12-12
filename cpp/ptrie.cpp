// PCA trie for exact k-NN (C++17, AVX2, OpenMP).
//
// Data: PCA-rotated vectors (all components kept, so Euclidean distances are unchanged),
// written by export_bin.py. Level l of the trie splits a node on PCA component l into
// `b` equal-count children (node-local quantiles). Each node stores the true min/max of
// its objects on the first M components (a box); the squared distance from the query to
// the box is a lower bound of the squared distance to every object below the node.
// Leaves hold <= L objects, stored contiguously in leaf order. Leaf objects are checked
// with a cascade of partial sums over prefix stages (8, 16, 32, ..., D) with early abandon.
// All bounds are lower bounds, so search is exact.
//
// Usage: ptrie <bin_dir> <name> [b=16] [L=256] [threads=0(all)]
// Reports: build time, single-thread latency (queries one by one), multi-thread
// throughput (queries in parallel), work in full-distance equivalents, recall.
// Also runs a single-thread AVX2 brute-force scan as a sanity baseline.

#include <immintrin.h>
#include <omp.h>
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;
static void print_mem(const char* tag) {
    PROCESS_MEMORY_COUNTERS pmc;
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    std::printf("MEM %s working_set_MB=%.1f peak_MB=%.1f\n", tag, pmc.WorkingSetSize / 1048576.0, pmc.PeakWorkingSetSize / 1048576.0);
}

static bool g_tail = false;   // tail-norm (Cauchy-Schwarz) term in the batch lower bounds (env TAIL=0 disables)
static bool g_nobox = false;  // ablation: ignore the trie's box bounds (env NOBOX=1)

static double secs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

// sum of squared differences over n floats (AVX2 + FMA)
static inline float ssd(const float* a, const float* b, int n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc0 = _mm256_fmadd_ps(d, d, acc0);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc0), hi = _mm256_extractf128_ps(acc0, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    float s = _mm_cvtss_f32(lo);
    for (; i < n; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

// squared distance from q to the box [lo, hi] over M dims (M multiple of 8)
static inline float box_lb2(const float* lo, const float* hi, const float* q, int M) {
    __m256 acc = _mm256_setzero_ps(), zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= M; i += 8) {
        __m256 vq = _mm256_loadu_ps(q + i);
        __m256 g = _mm256_max_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(lo + i), vq),
                                               _mm256_sub_ps(vq, _mm256_loadu_ps(hi + i))), zero);
        acc = _mm256_fmadd_ps(g, g, acc);
    }
    __m128 l = _mm256_castps256_ps128(acc), h = _mm256_extractf128_ps(acc, 1);
    l = _mm_add_ps(l, h);
    l = _mm_hadd_ps(l, l);
    l = _mm_hadd_ps(l, l);
    float r = _mm_cvtss_f32(l);
    for (; i < M; ++i) {   // M not a multiple of 8 (ablation): scalar tail, never read past the box
        float g = std::max(std::max(lo[i] - q[i], q[i] - hi[i]), 0.f);
        r += g * g;
    }
    return r;
}

struct Trie {
    int N = 0, D = 0, Dp = 0, M = 16, H = 16, b = 16, L = 256;
    std::vector<float> base;          // (N+4) x Dp, leaf order, zero padded (Dp = D rounded up to 8)
    std::vector<float> xn;            // squared norms of base rows
    std::vector<int> bst;             // batch stages over padded dims (16, 32, 64, ..., Dp)
    std::vector<float> xns;           // (N+4) x |bst| prefix squared norms
    std::vector<int> leaves;          // leaf node ids
    std::vector<float> llo, lhi;      // leaf boxes, contiguous (nleaves x M)
    std::vector<float> head;          // N x H, leaf order (first H dims, contiguous)
    std::vector<float> headT;         // same values, per leaf dimension-major: [m][j] (PDX-style)
    std::vector<uint8_t> codeT;       // 8-bit scalar codes of the head, same layout as headT
    std::vector<float> qa, qs;        // per head dim: cell origin and width (cell c = [qa + c*qs, qa + (c+1)*qs])
    std::vector<int> perm;            // position -> original id
    std::vector<float> lo, hi;        // nodes x M
    std::vector<int> cbeg, ccnt;      // children: first child id, count (0 => leaf)
    std::vector<int> lbeg, lcnt;      // leaf object range (positions)
    std::vector<int> stages;          // prefix boundaries for the leaf cascade
    std::vector<float> xtl;           // N x |stages|: tail norm |x[st:]| after each stage
    int hstage = 0;                   // index of stage H in stages

    int new_node() {
        cbeg.push_back(0); ccnt.push_back(0); lbeg.push_back(0); lcnt.push_back(0);
        lo.resize(lo.size() + M); hi.resize(hi.size() + M);
        return (int)cbeg.size() - 1;
    }

    void build(const float* X, int n, int d, int branching, int leaf) {
        N = n; D = d; Dp = (d + 7) / 8 * 8; b = branching; L = leaf;
        std::vector<int> idx(N);
        std::iota(idx.begin(), idx.end(), 0);
        std::vector<std::pair<float, int>> tmp;
        int root = new_node();
        // explicit stack: (node, begin, end, level)
        struct Job { int node, beg, end, level; };
        std::vector<Job> stack{{root, 0, N, 0}};
        while (!stack.empty()) {
            Job j = stack.back(); stack.pop_back();
            float* nlo = &lo[(size_t)j.node * M];
            float* nhi = &hi[(size_t)j.node * M];
            for (int m = 0; m < M; ++m) { nlo[m] = std::numeric_limits<float>::infinity(); nhi[m] = -nlo[m]; }
            for (int p = j.beg; p < j.end; ++p) {
                const float* x = X + (size_t)idx[p] * D;
                for (int m = 0; m < M; ++m) { nlo[m] = std::min(nlo[m], x[m]); nhi[m] = std::max(nhi[m], x[m]); }
            }
            int cnt = j.end - j.beg;
            if (cnt <= L || j.level >= D) { lbeg[j.node] = j.beg; lcnt[j.node] = cnt; continue; }
            tmp.resize(cnt);
            for (int p = 0; p < cnt; ++p) tmp[p] = {X[(size_t)idx[j.beg + p] * D + j.level], idx[j.beg + p]};
            std::sort(tmp.begin(), tmp.end());
            for (int p = 0; p < cnt; ++p) idx[j.beg + p] = tmp[p].second;
            // fanout capped so leaves stay near L (otherwise e.g. 488 points -> 16 leaves of 30 at N = 2M)
            int nb = std::max(2, std::min(b, (cnt + L - 1) / L));
            int first = -1;
            std::vector<int> kid(nb);
            for (int c = 0; c < nb; ++c) { kid[c] = new_node(); if (c == 0) first = kid[c]; }
            cbeg[j.node] = first; ccnt[j.node] = nb;
            for (int c = 0; c < nb; ++c) {
                int s = j.beg + (int)((long long)cnt * c / nb), e = j.beg + (int)((long long)cnt * (c + 1) / nb);
                stack.push_back({kid[c], s, e, j.level + 1});
            }
            // re-fetch pointers are not needed (lo/hi of this node already written)
        }
        perm = idx;
        base.assign((size_t)(N + 4) * Dp, 0.f);
        xn.assign(N + 4, 0.f);
        head.resize((size_t)N * H);
        for (int p = 0; p < N; ++p) {
            const float* x = X + (size_t)perm[p] * D;
            std::copy(x, x + D, &base[(size_t)p * Dp]);
            double nn = 0;
            for (int m = 0; m < D; ++m) nn += (double)x[m] * x[m];
            xn[p] = (float)nn;
            std::copy(x, x + H, &head[(size_t)p * H]);
        }
        headT.resize((size_t)N * H);
        for (size_t nd = 0; nd < cbeg.size(); ++nd) {
            if (ccnt[nd]) continue;
            int pb = lbeg[nd], cnt = lcnt[nd];
            float* T = &headT[(size_t)pb * H];
            for (int j = 0; j < cnt; ++j)
                for (int m = 0; m < H; ++m) T[(size_t)m * cnt + j] = head[(size_t)(pb + j) * H + m];
        }
        // 8-bit codes: 255 equal cells over the global range of each head dim (root box).
        // Cells are widened by a small margin in the search so float rounding never breaks the bound.
        qa.resize(H); qs.resize(H);
        for (int m = 0; m < H; ++m) {
            qa[m] = lo[m];
            qs[m] = std::max((hi[m] - lo[m]) / 255.0f, 1e-12f);
        }
        codeT.resize((size_t)N * H);
        for (size_t nd = 0; nd < cbeg.size(); ++nd) {
            if (ccnt[nd]) continue;
            int pb = lbeg[nd], cnt = lcnt[nd];
            const float* T = &headT[(size_t)pb * H];
            uint8_t* C = &codeT[(size_t)pb * H];
            for (int m = 0; m < H; ++m)
                for (int j = 0; j < cnt; ++j) {
                    float c = std::floor((T[(size_t)m * cnt + j] - qa[m]) / qs[m]);
                    C[(size_t)m * cnt + j] = (uint8_t)std::min(254.0f, std::max(0.0f, c));
                }
        }
        for (size_t nd = 0; nd < cbeg.size(); ++nd) {
            if (ccnt[nd]) continue;
            leaves.push_back((int)nd);
            llo.insert(llo.end(), &lo[nd * M], &lo[nd * M] + M);
            lhi.insert(lhi.end(), &hi[nd * M], &hi[nd * M] + M);
        }
        bst.clear();
        int s0 = getenv("BST0") ? atoi(getenv("BST0")) : 32;
        int sg = getenv("BSTG") ? atoi(getenv("BSTG")) : 2;
        for (int s = s0; s < Dp; s *= sg) bst.push_back(s);
        bst.push_back(Dp);
        xns.assign((size_t)(N + 4) * bst.size(), 0.f);
        for (int p = 0; p < N; ++p) {
            const float* x = &base[(size_t)p * Dp];
            double acc = 0; int m = 0;
            for (size_t si = 0; si < bst.size(); ++si) {
                for (; m < bst[si]; ++m) acc += (double)x[m] * x[m];
                xns[(size_t)p * bst.size() + si] = (float)acc;
            }
        }
        stages.clear();
        for (int s = 8; s < D; s *= 2) stages.push_back(s);
        stages.push_back(D);
        const int nst = (int)stages.size();
        xtl.assign((size_t)N * nst, 0.f);
        for (int p = 0; p < N; ++p) {
            const float* x = &base[(size_t)p * Dp];
            double tot = 0;
            for (int m = 0; m < D; ++m) tot += (double)x[m] * x[m];
            double acc = 0; int m = 0;
            for (int si = 0; si < nst; ++si) {
                for (; m < stages[si]; ++m) acc += (double)x[m] * x[m];
                xtl[(size_t)p * nst + si] = (float)std::sqrt(std::max(0.0, tot - acc));
            }
        }
        hstage = (int)(std::find(stages.begin(), stages.end(), H) - stages.begin());
    }
};

struct TopK {
    int k;
    std::vector<float> d;
    std::vector<int> id;
    float worst;
    void reset(int kk) { k = kk; d.assign(k, std::numeric_limits<float>::infinity()); id.assign(k, -1); worst = d[0]; }
    void push(float dist, int i) {   // only called when dist < worst
        int w = 0;
        for (int j = 1; j < k; ++j) if (d[j] > d[w]) w = j;
        d[w] = dist; id[w] = i;
        worst = d[0];
        for (int j = 1; j < k; ++j) worst = std::max(worst, d[j]);
    }
};

struct Scratch {
    std::vector<std::pair<float, int>> heap;
    std::vector<float> acc;
    std::vector<float> qtl;   // query tail norms per stage
    TopK top;
};

static bool g_tail1 = false;
// Rigorous floating-point margins (env STRICT=0 restores the relative slack 1+1e-5).
// gamma_n = n u / (1 - n u), u = 2^-24 (float32 unit roundoff).
static bool g_strict = true;
static float g_rho = 1.0f;    // single-query: prune partial sum S if S > dk * g_rho
static float g_boxs = 1.0f;   // single-query: box bound scaled by (1-gamma_M)/(1+gamma_D)
static float g_boxb = 1.0f;   // batch: box bound scaled by (1-gamma_M)
static inline double gamma_n(int n) { const double u = std::ldexp(1.0, -24); return n * u / (1.0 - n * u); }   // tail-norm term in the single-query cascade (env TAIL=0 disables)

static inline float tail2(const Trie& t, const Scratch& s, int p, int si) {
    float g = t.xtl[(size_t)p * t.stages.size() + si] - s.qtl[si];
    return g * g;
}

// continue a candidate row-wise from `done` dims through the stages, with early abandon
static inline bool finish_row(const Trie& t, const float* q, int p, float acc, int done, float dk,
                              long long& ops, float& out, const Scratch* sc = nullptr) {
    const float* row = &t.base[(size_t)p * t.Dp];
    const int nst = (int)t.stages.size();
    for (int si = 0; si < nst; ++si) {
        int st = t.stages[si];
        if (st <= done) continue;
        acc += ssd(row + done, q + done, st - done);
        ops += st - done;
        done = st;
        if (acc > dk) return false;
        if (sc && si < nst - 1 && acc + tail2(t, *sc, p, si) > dk) return false;
    }
    out = acc;
    return true;
}

// exact k-NN; returns work in coordinate operations.
// vertical = true: first H dims of a leaf are scanned dimension-major (8 objects per SIMD op)
static long long knn(const Trie& t, const float* q, int k, Scratch& s, bool vertical = false, bool quant = false) {
    const int M = t.M, H = t.H, D = t.D;
    long long ops = 0;
    s.top.reset(k);
    const Scratch* sc = nullptr;
    if (g_tail1 && vertical && !quant) {
        const int nst = (int)t.stages.size();
        s.qtl.resize(nst);
        double tot = 0;
        for (int m = 0; m < D; ++m) tot += (double)q[m] * q[m];
        double acc = 0; int m = 0;
        for (int si = 0; si < nst; ++si) {
            for (; m < t.stages[si]; ++m) acc += (double)q[m] * q[m];
            s.qtl[si] = (float)std::sqrt(std::max(0.0, tot - acc));
        }
        sc = &s;
    }
    auto& heap = s.heap;
    heap.clear();
    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; };
    heap.push_back({0.f, 0});
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), cmp);
        auto [lb2, node] = heap.back();
        heap.pop_back();
        float dk2 = s.top.worst;
        if (lb2 > dk2) break;   // lb2 already scaled by g_boxs
        int nc = t.ccnt[node];
        if (nc) {
            int c0 = t.cbeg[node];
            for (int c = c0; c < c0 + nc; ++c) {
                float l = g_nobox ? 0.f : std::max(g_boxs * box_lb2(&t.lo[(size_t)c * M], &t.hi[(size_t)c * M], q, M), lb2);
                if (l <= dk2) { heap.push_back({l, c}); std::push_heap(heap.begin(), heap.end(), cmp); }
            }
            ops += (long long)nc * M;
            continue;
        }
        int pb = t.lbeg[node], pe = pb + t.lcnt[node];
        if (quant) {
            // lower bound from 8-bit cells: gap to [lo_c - e, lo_c + width + e] per head dim
            int cnt = pe - pb;
            const uint8_t* C = &t.codeT[(size_t)pb * H];
            if ((int)s.acc.size() < cnt + 8) s.acc.resize(cnt + 8);
            float* acc = s.acc.data();
            int j = 0;
            const __m256 zero = _mm256_setzero_ps();
            for (; j + 8 <= cnt; j += 8) {
                __m256 a = _mm256_setzero_ps();
                for (int m = 0; m < H; ++m) {
                    const float e = t.qs[m] * 1e-3f;
                    __m128i c8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(C + (size_t)m * cnt + j));
                    __m256 cf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c8));
                    __m256 lo = _mm256_fmadd_ps(cf, _mm256_set1_ps(t.qs[m]), _mm256_set1_ps(t.qa[m] - e));
                    __m256 hi = _mm256_add_ps(lo, _mm256_set1_ps(t.qs[m] + 2 * e));
                    __m256 vq = _mm256_set1_ps(q[m]);
                    __m256 g = _mm256_max_ps(_mm256_max_ps(_mm256_sub_ps(lo, vq), _mm256_sub_ps(vq, hi)), zero);
                    a = _mm256_fmadd_ps(g, g, a);
                }
                _mm256_storeu_ps(acc + j, a);
            }
            for (; j < cnt; ++j) {
                float a = 0;
                for (int m = 0; m < H; ++m) {
                    const float e = t.qs[m] * 1e-3f;
                    float lo = t.qa[m] - e + C[(size_t)m * cnt + j] * t.qs[m], hi = lo + t.qs[m] + 2 * e;
                    float g = std::max(std::max(lo - q[m], q[m] - hi), 0.0f);
                    a += g * g;
                }
                acc[j] = a;
            }
            ops += (long long)cnt * H;
            for (j = 0; j < cnt; ++j) {
                float dk = s.top.worst, out;
                if (acc[j] > dk) continue;
                if (finish_row(t, q, pb + j, 0.0f, 0, dk, ops, out)) s.top.push(out, t.perm[pb + j]);
            }
            continue;
        }
        if (vertical) {
            int cnt = pe - pb;
            const float* T = &t.headT[(size_t)pb * H];
            if ((int)s.acc.size() < cnt + 8) s.acc.resize(cnt + 8);
            float* acc = s.acc.data();
            int j = 0;
            for (; j + 8 <= cnt; j += 8) {
                __m256 a = _mm256_setzero_ps();
                for (int m = 0; m < H; ++m) {
                    __m256 d = _mm256_sub_ps(_mm256_loadu_ps(T + (size_t)m * cnt + j), _mm256_set1_ps(q[m]));
                    a = _mm256_fmadd_ps(d, d, a);
                }
                _mm256_storeu_ps(acc + j, a);
            }
            for (; j < cnt; ++j) {
                float a = 0;
                for (int m = 0; m < H; ++m) { float d = T[(size_t)m * cnt + j] - q[m]; a += d * d; }
                acc[j] = a;
            }
            ops += (long long)cnt * H;
            for (j = 0; j < cnt; ++j) {
                float dk = s.top.worst * g_rho, out;
                if (acc[j] > dk) continue;
                if (sc && acc[j] + tail2(t, s, pb + j, t.hstage) > dk) continue;
                if (finish_row(t, q, pb + j, acc[j], H, dk, ops, out, sc)) s.top.push(out, t.perm[pb + j]);
            }
            continue;
        }
        for (int p = pb; p < pe; ++p) {
            float dk = s.top.worst * g_rho;
            const float* hrow = &t.head[(size_t)p * H];
            float acc = ssd(hrow, q, 8);
            int done = 8;
            ops += 8;
            if (acc > dk) continue;
            acc += ssd(hrow + 8, q + 8, H - 8);
            ops += H - 8;
            done = H;
            if (acc > dk) continue;
            const float* row = &t.base[(size_t)p * t.Dp];
            bool alive = true;
            for (int st : t.stages) {
                if (st <= done) continue;
                acc += ssd(row + done, q + done, st - done);
                ops += st - done;
                done = st;
                if (acc > dk) { alive = false; break; }
            }
            if (alive) s.top.push(acc, t.perm[p]);
        }
    }
    return ops;
}

// ---------------------------------------------------------------------------------------------
// Batched exact k-NN (leaf sharing). A leaf is read once per round and processed for every
// query that needs it, with a register-tiled dot-product kernel (4 objects x 2 queries),
// d = |x|^2 + |q|^2 - 2 x.q, like the BLAS path of FAISS.
// Rounds: each query first visits its lowest-bound leaf, then its remaining candidate leaves
// (box lower bound <= current k-th distance) in bound order, in growing chunks (4, 16, 64, ...).
// ---------------------------------------------------------------------------------------------

// dot products of 4 consecutive rows (stride Dp) with 2 queries; out[0..3] = qa, out[4..7] = qb
static inline void dot4x2(const float* x, size_t Dp, const float* qa, const float* qb, int n, float* out) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    const float *x0 = x, *x1 = x + Dp, *x2 = x + 2 * Dp, *x3 = x + 3 * Dp;
    for (int i = 0; i < n; i += 8) {
        __m256 va = _mm256_loadu_ps(qa + i), vb = _mm256_loadu_ps(qb + i);
        __m256 v0 = _mm256_loadu_ps(x0 + i), v1 = _mm256_loadu_ps(x1 + i);
        __m256 v2 = _mm256_loadu_ps(x2 + i), v3 = _mm256_loadu_ps(x3 + i);
        a0 = _mm256_fmadd_ps(v0, va, a0); a1 = _mm256_fmadd_ps(v1, va, a1);
        a2 = _mm256_fmadd_ps(v2, va, a2); a3 = _mm256_fmadd_ps(v3, va, a3);
        b0 = _mm256_fmadd_ps(v0, vb, b0); b1 = _mm256_fmadd_ps(v1, vb, b1);
        b2 = _mm256_fmadd_ps(v2, vb, b2); b3 = _mm256_fmadd_ps(v3, vb, b3);
    }
    __m256 h01 = _mm256_hadd_ps(a0, a1), h23 = _mm256_hadd_ps(a2, a3);
    __m256 h45 = _mm256_hadd_ps(b0, b1), h67 = _mm256_hadd_ps(b2, b3);
    __m256 h0123 = _mm256_hadd_ps(h01, h23), h4567 = _mm256_hadd_ps(h45, h67);
    __m256 lo = _mm256_permute2f128_ps(h0123, h4567, 0x20), hi = _mm256_permute2f128_ps(h0123, h4567, 0x31);
    _mm256_storeu_ps(out, _mm256_add_ps(lo, hi));
}

static inline __m256 reduce8(__m256 a0, __m256 a1, __m256 a2, __m256 a3,
                             __m256 b0, __m256 b1, __m256 b2, __m256 b3) {
    __m256 h0123 = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
    __m256 h4567 = _mm256_hadd_ps(_mm256_hadd_ps(b0, b1), _mm256_hadd_ps(b2, b3));
    return _mm256_add_ps(_mm256_permute2f128_ps(h0123, h4567, 0x20), _mm256_permute2f128_ps(h0123, h4567, 0x31));
}


// 4 rows x 2 queries through the stages; after each stage the exact prefix distance
// (a lower bound) is checked against each query's k-th distance; the tile stops when all
// 8 pairs are pruned. Returns full squared distances in out (+inf where pruned); dims used in *work.
template <bool TAIL>
static inline void tile4x2(const float* x, size_t Dp, const float* qa, const float* qb,
                           const int* st, int ns, const float* xs, const float* qsa, const float* qsb,
                           __m256 wv, float* out, long long* work, const float* cst) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    const float *x0 = x, *x1 = x + Dp, *x2 = x + 2 * Dp, *x3 = x + 3 * Dp;
    int i = 0;
    for (int s = 0; s < ns; ++s) {
        for (; i < st[s]; i += 8) {
            __m256 va = _mm256_loadu_ps(qa + i), vb = _mm256_loadu_ps(qb + i);
            __m256 v0 = _mm256_loadu_ps(x0 + i), v1 = _mm256_loadu_ps(x1 + i);
            __m256 v2 = _mm256_loadu_ps(x2 + i), v3 = _mm256_loadu_ps(x3 + i);
            a0 = _mm256_fmadd_ps(v0, va, a0); a1 = _mm256_fmadd_ps(v1, va, a1);
            a2 = _mm256_fmadd_ps(v2, va, a2); a3 = _mm256_fmadd_ps(v3, va, a3);
            b0 = _mm256_fmadd_ps(v0, vb, b0); b1 = _mm256_fmadd_ps(v1, vb, b1);
            b2 = _mm256_fmadd_ps(v2, vb, b2); b3 = _mm256_fmadd_ps(v3, vb, b3);
        }
        __m256 dot = reduce8(a0, a1, a2, a3, b0, b1, b2, b3);
        // prefix norms: rows (stride ns) for lanes 0..3 and 4..7, query prefix norms
        __m256 xv = _mm256_setr_ps(xs[s], xs[ns + s], xs[2 * ns + s], xs[3 * ns + s],
                                   xs[s], xs[ns + s], xs[2 * ns + s], xs[3 * ns + s]);
        __m256 qv = _mm256_setr_ps(qsa[s], qsa[s], qsa[s], qsa[s], qsb[s], qsb[s], qsb[s], qsb[s]);
        __m256 d = _mm256_fnmadd_ps(_mm256_set1_ps(2.0f), dot, _mm256_add_ps(xv, qv));
        // rounding error bound |d - S_m| <= cst[s] * (|x_m|^2 + |q_m|^2), cst = 2 gamma_{m+4} (0 if not strict)
        __m256 err = _mm256_mul_ps(_mm256_set1_ps(cst[s]), _mm256_add_ps(xv, qv));
        __m256 lbv = _mm256_sub_ps(d, err);
        if (TAIL && s < ns - 1) {
            // Cauchy-Schwarz tail term: |x_tail - q_tail|^2 >= (|x_tail| - |q_tail|)^2
            const int l = ns - 1;
            __m256 xt = _mm256_sub_ps(_mm256_setr_ps(xs[l], xs[ns + l], xs[2 * ns + l], xs[3 * ns + l],
                                                     xs[l], xs[ns + l], xs[2 * ns + l], xs[3 * ns + l]), xv);
            __m256 qt = _mm256_sub_ps(_mm256_setr_ps(qsa[l], qsa[l], qsa[l], qsa[l], qsb[l], qsb[l], qsb[l], qsb[l]), qv);
            const __m256 z = _mm256_setzero_ps();
            __m256 g = _mm256_sub_ps(_mm256_sqrt_ps(_mm256_max_ps(xt, z)), _mm256_sqrt_ps(_mm256_max_ps(qt, z)));
            lbv = _mm256_fmadd_ps(g, g, lbv);
        }
        int alive = _mm256_movemask_ps(_mm256_cmp_ps(lbv, wv, _CMP_LE_OQ));
        if (!alive) { *work += i; _mm256_storeu_ps(out, _mm256_set1_ps(std::numeric_limits<float>::infinity())); return; }
        if (s == ns - 1) {
            *work += i;
            __m256 inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
            // survivors are reported with an upper bound of their true distance, so that the
            // k-th smallest key is an upper bound of the true k-th distance (rigorous threshold)
            __m256 ub = _mm256_add_ps(d, err);
            _mm256_storeu_ps(out, _mm256_blendv_ps(inf, ub, _mm256_cmp_ps(lbv, wv, _CMP_LE_OQ)));
            return;
        }
    }
}

struct Batch {   // per-query top-k state for a whole batch (positions, not original ids)
    int nq = 0, k = 10;
    std::vector<float> d, worst;
    std::vector<int> id;
    std::vector<char> dirty;
    void init(int n, int kk) {
        nq = n; k = kk;
        d.assign((size_t)n * k, std::numeric_limits<float>::infinity());
        id.assign((size_t)n * k, -1);
        worst.assign(n, std::numeric_limits<float>::infinity());
        dirty.assign(n, 0);
    }
    void push(int q, float dist, int p) {   // dist < worst[q]
        float* D = &d[(size_t)q * k];
        int* I = &id[(size_t)q * k];
        int w = 0;
        for (int j = 1; j < k; ++j) if (D[j] > D[w]) w = j;
        D[w] = dist; I[w] = p;
        float m = D[0];
        for (int j = 1; j < k; ++j) m = std::max(m, D[j]);
        worst[q] = m;
        dirty[q] = 1;
    }
};

struct BatchStats { double pairs = 0; int rounds = 0; };

static void batch_knn(const Trie& t, const float* Qp, int nq, int k, int threads,
                      std::vector<float>& outD, std::vector<int>& outI, BatchStats& st) {
    const int M = t.M, Dp = t.Dp, nl = (int)t.leaves.size();
    const float slack = g_strict ? 1.0f : 1.0f + 1e-5f;
    const int nsb = (int)t.bst.size();
    std::vector<float> cst(nsb, 0.f);
    if (g_strict) for (int si = 0; si < nsb; ++si) cst[si] = (float)(2.0 * gamma_n(t.bst[si] + 4)) * 1.0001f;
    std::vector<float> qn(nq), qns((size_t)nq * nsb), lb((size_t)nq * nl);
    std::vector<std::vector<int>> cand(nq);   // remaining candidate leaves, sorted by bound
    std::vector<int> pos(nq, 0);
    Batch g;
    g.init(nq, k);
    std::vector<Batch> loc(threads);
    std::vector<int> pairsQ, cnt(nl + 1), start(nl + 1);
    std::vector<std::pair<int, int>> pr;      // (leaf, query) pairs of a round

#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
    for (int i = 0; i < nq; ++i) {
        const float* q = Qp + (size_t)i * Dp;
        double nn = 0;
        for (int m = 0; m < Dp; ++m) nn += (double)q[m] * q[m];
        qn[i] = (float)nn;
        {
            double acc = 0; int m = 0;
            for (int si = 0; si < nsb; ++si) {
                for (; m < t.bst[si]; ++m) acc += (double)q[m] * q[m];
                qns[(size_t)i * nsb + si] = (float)acc;
            }
        }
        float* L = &lb[(size_t)i * nl];
        int best = 0;
        for (int l = 0; l < nl; ++l) {
            L[l] = g_nobox ? 0.f : g_boxb * box_lb2(&t.llo[(size_t)l * M], &t.lhi[(size_t)l * M], q, M);
            if (L[l] < L[best]) best = l;
        }
        cand[i].assign(1, best);
    }

    int cap = 1;
    for (int round = 0;; ++round) {
        // collect this round's (leaf, query) pairs
        pr.clear();
        for (int i = 0; i < nq; ++i) {
            const float* L = &lb[(size_t)i * nl];
            int taken = 0;
            while (pos[i] < (int)cand[i].size() && taken < cap) {
                int l = cand[i][pos[i]];
                if (L[l] > g.worst[i] * slack) { pos[i] = (int)cand[i].size(); break; }
                pr.push_back({l, i});
                ++pos[i]; ++taken;
            }
        }
        if (pr.empty()) break;
        st.rounds++;
        // group by leaf (counting sort)
        std::fill(cnt.begin(), cnt.end(), 0);
        for (auto& x : pr) cnt[x.first + 1]++;
        for (int l = 0; l < nl; ++l) cnt[l + 1] += cnt[l];
        start = cnt;
        pairsQ.resize(pr.size());
        for (auto& x : pr) pairsQ[start[x.first]++] = x.second;
        std::vector<int> active;
        for (int l = 0; l < nl; ++l) if (cnt[l + 1] > cnt[l]) active.push_back(l);

        double pairs = 0;
#pragma omp parallel num_threads(threads) reduction(+ : pairs)
        {
            Batch& B = loc[omp_get_thread_num()];
            B = g;
            std::fill(B.dirty.begin(), B.dirty.end(), 0);
            std::vector<int> qs;
            alignas(32) float dots[8];
#pragma omp for schedule(dynamic, 1)
            for (int a = 0; a < (int)active.size(); ++a) {
                int l = active[a], node = t.leaves[l];
                int pb = t.lbeg[node], n = t.lcnt[node];
                qs.clear();
                for (int c = cnt[l]; c < cnt[l + 1]; ++c) {
                    int i = pairsQ[c];
                    if (lb[(size_t)i * nl + l] <= B.worst[i] * slack) qs.push_back(i);
                }
                if (qs.empty()) continue;
                const int ns = (int)t.bst.size();
                const float slackv = slack;
                for (size_t u = 0; u < qs.size(); u += 2) {
                    int ia = qs[u], ib = u + 1 < qs.size() ? qs[u + 1] : ia;
                    const float* qa = Qp + (size_t)ia * Dp;
                    const float* qb = Qp + (size_t)ib * Dp;
                    const float* qsa = &qns[(size_t)ia * ns];
                    const float* qsb = &qns[(size_t)ib * ns];
                    long long wk = 0;
                    for (int j = 0; j < n; j += 4) {
                        int p = pb + j;
                        float wa = B.worst[ia] * slackv, wb = ib != ia ? B.worst[ib] * slackv : -1.0f;
                        __m256 wv = _mm256_setr_ps(wa, wa, wa, wa, wb, wb, wb, wb);
                        if (g_tail)
                            tile4x2<true>(&t.base[(size_t)p * Dp], Dp, qa, qb, t.bst.data(), ns, &t.xns[(size_t)p * ns],
                                          qsa, qsb, wv, dots, &wk, cst.data());
                        else
                            tile4x2<false>(&t.base[(size_t)p * Dp], Dp, qa, qb, t.bst.data(), ns, &t.xns[(size_t)p * ns],
                                           qsa, qsb, wv, dots, &wk, cst.data());
                        int lim = std::min(4, n - j);
                        for (int r = 0; r < lim; ++r)
                            if (dots[r] < B.worst[ia]) B.push(ia, dots[r], p + r);
                        if (ib != ia)
                            for (int r = 0; r < lim; ++r)
                                if (dots[4 + r] < B.worst[ib]) B.push(ib, dots[4 + r], p + r);
                    }
                    pairs += (double)wk * (ib != ia ? 2 : 1) * 4 / Dp;
                }
            }
        }
        st.pairs += pairs;
        // merge thread-local results into the global state
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < nq; ++i) {
            for (int th = 0; th < threads; ++th) {
                const Batch& B = loc[th];
                if (!B.dirty[i]) continue;
                for (int j = 0; j < k; ++j) {
                    int p = B.id[(size_t)i * k + j];
                    float dd = B.d[(size_t)i * k + j];
                    if (p < 0 || dd >= g.worst[i]) continue;
                    bool dup = false;
                    for (int u = 0; u < k; ++u) dup |= g.id[(size_t)i * k + u] == p;
                    if (!dup) g.push(i, dd, p);
                }
            }
        }
        // after the first round, build each query's sorted candidate list
        if (round == 0) {
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
            for (int i = 0; i < nq; ++i) {
                const float* L = &lb[(size_t)i * nl];
                int first = cand[i][0];
                float w = g.worst[i] * slack;
                std::vector<int>& c = cand[i];
                c.clear();
                for (int l = 0; l < nl; ++l) if (l != first && L[l] <= w) c.push_back(l);
                std::sort(c.begin(), c.end(), [L](int x, int y) { return L[x] < L[y]; });
                pos[i] = 0;
            }
            cap = 4;
        } else {
            cap *= 4;
        }
    }
    // exact distances of the final k, original ids
    outD.assign((size_t)nq * k, 0.f);
    outI.assign((size_t)nq * k, -1);
#pragma omp parallel for num_threads(threads)
    for (int i = 0; i < nq; ++i)
        for (int j = 0; j < k; ++j) {
            int p = g.id[(size_t)i * k + j];
            if (p < 0) { outD[(size_t)i * k + j] = std::numeric_limits<float>::infinity(); continue; }
            outD[(size_t)i * k + j] = ssd(&t.base[(size_t)p * Dp], Qp + (size_t)i * Dp, t.D);
            outI[(size_t)i * k + j] = t.perm[p];
        }
}

static std::vector<float> read_f32(const std::string& path, size_t count) {
    std::vector<float> v(count);
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    f.read(reinterpret_cast<char*>(v.data()), count * sizeof(float));
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: ptrie <bin_dir> <name> [b] [L] [threads]\n"); return 1; }
    std::string dir = argv[1], name = argv[2];
    int b = argc > 3 ? std::atoi(argv[3]) : 16;
    int L = argc > 4 ? std::atoi(argv[4]) : 256;
    int threads = argc > 5 ? std::atoi(argv[5]) : 0;
    int mode = argc > 6 ? std::atoi(argv[6]) : 1;  // 0 row, 1 vertical float, 2 vertical 8-bit codes
    bool vertical = mode >= 1, quant = mode == 2;
    if (threads <= 0) threads = omp_get_max_threads();
    int N, D, nq;
    { std::ifstream f(dir + "/" + name + ".txt"); f >> N >> D >> nq; }
    const int k = getenv("K") ? atoi(getenv("K")) : 10;
    auto X = read_f32(dir + "/" + name + "_base.f32", (size_t)N * D);
    auto Q0 = read_f32(dir + "/" + name + "_query.f32", (size_t)nq * D);
    auto GD = read_f32(dir + "/" + name + (k > 10 ? "_gt100.f32" : "_gt.f32"), (size_t)nq * (k > 10 ? 100 : 10));
    if (k != 10 && k != 100) {   // keep the first k columns of the top-10 or top-100 ground truth
        int w = k > 10 ? 100 : 10;
        std::vector<float> g((size_t)nq * k);
        for (int i = 0; i < nq; ++i) for (int j = 0; j < k; ++j) g[(size_t)i * k + j] = GD[(size_t)i * w + j];
        GD.swap(g);
    }

    auto t0 = Clock::now();
    Trie t;
    if (getenv("BOXM")) t.M = atoi(getenv("BOXM"));
    if (getenv("NOBOX")) g_nobox = atoi(getenv("NOBOX")) != 0;
    if (getenv("TAIL")) { g_tail = atoi(getenv("TAIL")) != 0; g_tail1 = g_tail; }
    if (getenv("STRICT")) g_strict = atoi(getenv("STRICT")) != 0;
    t.build(X.data(), N, D, b, L);
    double build = secs(t0, Clock::now());
    if (g_strict) {
        const double gM = gamma_n(t.M + 3), gD = gamma_n(t.Dp + 16);
        g_boxb = (float)((1.0 - gM) * (1.0 - 1e-6));
        g_boxs = (float)((1.0 - gM) / (1.0 + gD) * (1.0 - 1e-6));
        g_rho = (float)((1.0 + gD) / (1.0 - gD) * (1.0 + 1e-6));
    }
    std::printf("STRICT %d rho=%.7f boxs=%.7f boxb=%.7f\n", (int)g_strict, g_rho, g_boxs, g_boxb);
    const int Dp = t.Dp;
    std::vector<float> Q((size_t)nq * Dp, 0.f);
    for (int i = 0; i < nq; ++i) std::copy(&Q0[(size_t)i * D], &Q0[(size_t)i * D] + D, &Q[(size_t)i * Dp]);
    X.clear(); X.shrink_to_fit();
    print_mem("after_build_data_freed");

    std::vector<float> res((size_t)nq * k);
    std::vector<long long> ops(nq);
    auto recall_of = [&](void) {
        double r = 0;
        for (int i = 0; i < nq; ++i) {
            float g10 = GD[(size_t)i * k + k - 1];
            int ok = 0;
            for (int j = 0; j < k; ++j) ok += std::sqrt(res[(size_t)i * k + j]) <= g10 * (1 + 1e-4f) + 1e-5f;
            r += ok / (double)k;
        }
        return r / nq;
    };
    const char* skip = getenv("SKIP") ? getenv("SKIP") : "";   // 's' single-query modes, 'f' brute force, 'b' batch
    const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 3;
    const int B = getenv("B") ? std::max(1, atoi(getenv("B"))) : nq;
    struct Stat { double mn = 1e18, sum = 0, sq = 0; int n = 0;
        void add(double v) { mn = std::min(mn, v); sum += v; sq += v * v; ++n; }
        double mean() const { return n ? sum / n : 0; }
        double sd() const { return n > 1 ? std::sqrt(std::max(0.0, (sq - sum * sum / n) / (n - 1))) : 0; } };

    std::printf("%s N=%d D=%d nq=%d k=%d b=%d L=%d M=%d nodes=%zu leaves=%zu threads=%d tail=%d nobox=%d B=%d build=%.2fs\n",
                name.c_str(), N, D, nq, k, b, L, t.M, t.cbeg.size(), t.leaves.size(), threads, (int)g_tail, (int)g_nobox, B, build);

    if (getenv("SELF")) {
        // exact kNN graph: every base point is a query (k+1 neighbours, the point itself included);
        // queries are taken in leaf order, in chunks of B (default 16384), all threads.
        const int kk = k + 1;
        const int nself = getenv("SELFN") ? std::min(N, atoi(getenv("SELFN"))) : N;
        const int Bs = getenv("B") ? B : 16384;
        std::vector<float> outD((size_t)nself * kk), cd;
        std::vector<int> ci;
        BatchStats bs;
        int thr_list[2] = {threads, 1};
        int nv = getenv("SELF1") ? 2 : 1;   // SELF1=1 also times one thread
        for (int v = 0; v < nv; ++v) {
            t0 = Clock::now();
            for (int c = 0; c < nself; c += Bs) {
                int nb = std::min(Bs, nself - c);
                batch_knn(t, &t.base[(size_t)c * Dp], nb, kk, thr_list[v], cd, ci, bs);
                std::copy(cd.begin(), cd.end(), &outD[(size_t)c * kk]);
            }
            double el = secs(t0, Clock::now());
            // verify 1000 random points against brute force (exact k+1 nearest, self included)
            std::mt19937 rng(7);
            int nv2 = std::min(nself, 1000);
            std::vector<int> pick(nv2);
            for (auto& p : pick) p = (int)(rng() % nself);
            double rec = 0;
#pragma omp parallel for num_threads(threads) reduction(+ : rec) schedule(dynamic, 4)
            for (int u = 0; u < nv2; ++u) {
                int p = pick[u];
                TopK tk;
                tk.reset(kk);
                const float* q = &t.base[(size_t)p * Dp];
                for (int r = 0; r < N; ++r) {
                    float d = ssd(&t.base[(size_t)r * Dp], q, D);
                    if (d < tk.worst) tk.push(d, r);
                }
                float g = std::sqrt(tk.worst);
                int ok = 0;
                for (int j = 0; j < kk; ++j) ok += std::sqrt(outD[(size_t)p * kk + j]) <= g * (1 + 1e-4f) + 1e-5f;
                rec += ok / (double)kk;
            }
            std::printf("RESULT %s mode=allknn threads=%d n=%d k=%d B=%d seconds=%.2f ms_per_point=%.5f recall=%.4f work=%.0f workpct=%.3f\n",
                        name.c_str(), thr_list[v], nself, k, Bs, el, el / nself * 1000, rec / nv2,
                        bs.pairs / nself, 100.0 * bs.pairs / nself / N);
            bs = BatchStats();
        }
        return 0;
    }
    if (!strchr(skip, 's')) {
        Scratch s1;
        s1.heap.reserve(1 << 16);
        Stat st1, stP;
        double rec1 = 0, recP = 0;
        for (int rep = 0; rep < reps; ++rep) {
            t0 = Clock::now();
            for (int i = 0; i < nq; ++i) {
                ops[i] = knn(t, &Q[(size_t)i * Dp], k, s1, vertical, quant);
                std::copy(s1.top.d.begin(), s1.top.d.end(), &res[(size_t)i * k]);
            }
            st1.add(secs(t0, Clock::now()) / nq * 1000);
            rec1 = recall_of();
        }
        double work = 0;
        for (auto o : ops) work += (double)o / D;
        work /= nq;
        for (int rep = 0; rep < reps; ++rep) {
            std::fill(res.begin(), res.end(), 0.f);
            t0 = Clock::now();
#pragma omp parallel num_threads(threads)
            {
                Scratch s;
                s.heap.reserve(1 << 16);
#pragma omp for schedule(dynamic, 4)
                for (int i = 0; i < nq; ++i) {
                    knn(t, &Q[(size_t)i * Dp], k, s, vertical, quant);
                    std::copy(s.top.d.begin(), s.top.d.end(), &res[(size_t)i * k]);
                }
            }
            stP.add(secs(t0, Clock::now()) / nq * 1000);
            recP = recall_of();
        }
        std::printf("RESULT %s mode=single threads=1 min=%.4f mean=%.4f sd=%.4f recall=%.4f work=%.0f workpct=%.3f\n",
                    name.c_str(), st1.mn, st1.mean(), st1.sd(), rec1, work, 100.0 * work / N);
        std::printf("RESULT %s mode=single threads=%d min=%.4f mean=%.4f sd=%.4f recall=%.4f\n",
                    name.c_str(), threads, stP.mn, stP.mean(), stP.sd(), recP);
    }
    if (!strchr(skip, 'f')) {
        t0 = Clock::now();
        TopK top;
        int nbf = std::min(nq, 100);
        for (int i = 0; i < nbf; ++i) {
            top.reset(k);
            const float* q = &Q[(size_t)i * Dp];
            for (int p = 0; p < N; ++p) {
                float d = ssd(&t.base[(size_t)p * Dp], q, D);
                if (d < top.worst) top.push(d, p);
            }
        }
        std::printf("RESULT %s mode=bruteforce threads=1 min=%.4f\n", name.c_str(), secs(t0, Clock::now()) / nbf * 1000);
    }
    if (!strchr(skip, 'b')) {
        std::vector<float> cd;
        std::vector<int> ci;
        int thr_list[2] = {1, threads};
        for (int v = 0; v < 2; ++v) {
            Stat st;
            BatchStats tot;
            double rec = 0;
            for (int rep = 0; rep < reps; ++rep) {
                BatchStats bs;
                t0 = Clock::now();
                for (int c = 0; c < nq; c += B) {
                    int nb = std::min(B, nq - c);
                    batch_knn(t, &Q[(size_t)c * Dp], nb, k, thr_list[v], cd, ci, bs);
                    std::copy(cd.begin(), cd.end(), &res[(size_t)c * k]);
                }
                st.add(secs(t0, Clock::now()) / nq * 1000);
                rec = recall_of();
                tot = bs;
            }
            std::printf("RESULT %s mode=batch threads=%d min=%.4f mean=%.4f sd=%.4f recall=%.4f work=%.0f workpct=%.3f rounds=%d\n",
                        name.c_str(), thr_list[v], st.mn, st.mean(), st.sd(), rec, tot.pairs / nq, 100.0 * tot.pairs / nq / N, tot.rounds);
        }
    }
    return 0;
}
