// Supernodal multifrontal Cholesky (see supernodal.hpp).
#include "supernodal.hpp"

#include <Eigen/OrderingMethods>

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <atomic>
#include <functional>
#include <numeric>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace femn {

int num_threads();
int SupernodalLLT::threads() const { return threads_ > 0 ? threads_ : num_threads(); }

struct SupernodalLLT::Sym {
    int n = 0, ns = 0;
    std::vector<int> perm, iperm;          // new -> old, old -> new
    std::vector<int> first;                // ns + 1
    std::vector<int> parent;               // supernode parent or -1
    std::vector<std::vector<int>> children;
    std::vector<int> roots;
    std::vector<int64_t> rptr;             // struct of each supernode (new indices, sorted, own columns first)
    std::vector<int> rows;
    std::vector<int64_t> lptr;             // offsets of the dense blocks
    std::vector<int64_t> mptr;             // positions in the parent's front of rows[k..m)
    std::vector<int> relmap;
    std::vector<int64_t> aptr, apos, asrc; // assembly of A: front position (r + m c) <- A value index
    std::vector<double> work, swork;       // subtree flops (factorisation), subtree block sizes (solves)
    std::vector<int64_t> fptr;             // solve workspace offsets (sum of front sizes)
    std::vector<int> outer, inner;         // pattern of A
    std::vector<int> snof;                 // supernode of each (new) column
    std::vector<long long> pathcost;       // rank-1 update path cost from each (new) column (column lengths summed)
    long long lflops = 0;                  // sum of squared column lengths
    mutable std::atomic<bool> prefer_ldl{false};  // an indefinite matrix of this pattern was met
    int m(int s) const { return static_cast<int>(rptr[s + 1] - rptr[s]); }
    int k(int s) const { return first[s + 1] - first[s]; }
};

namespace {

// etree of the lower-triangular pattern (lower CSC: column j holds rows i >= j); Liu's algorithm on rows
std::vector<int> etree_lower(int n, const std::vector<int>& lp, const std::vector<int>& li) {
    // transpose: for each row i, the columns j < i with L(i, j) != 0
    std::vector<int> cnt(n + 1, 0);
    for (int j = 0; j < n; ++j)
        for (int p = lp[j]; p < lp[j + 1]; ++p)
            if (li[p] > j) cnt[li[p] + 1]++;
    for (int i = 0; i < n; ++i) cnt[i + 1] += cnt[i];
    std::vector<int> rj(cnt[n]), fill(cnt.begin(), cnt.end() - 1);
    for (int j = 0; j < n; ++j)
        for (int p = lp[j]; p < lp[j + 1]; ++p)
            if (li[p] > j) rj[fill[li[p]]++] = j;
    std::vector<int> parent(n, -1), anc(n, -1);
    for (int k = 0; k < n; ++k) {
        for (int p = cnt[k]; p < cnt[k + 1]; ++p) {
            int i = rj[p];
            while (i != -1 && i < k) {
                const int next = anc[i];
                anc[i] = k;
                if (next == -1) parent[i] = k;
                i = next;
            }
        }
    }
    return parent;
}

std::vector<int> postorder(const std::vector<int>& parent) {
    const int n = static_cast<int>(parent.size());
    std::vector<int> head(n, -1), next(n, -1), post;
    post.reserve(n);
    for (int j = n - 1; j >= 0; --j)
        if (parent[j] != -1) {
            next[j] = head[parent[j]];
            head[parent[j]] = j;
        }
    std::vector<int> stack;
    for (int j = 0; j < n; ++j) {
        if (parent[j] != -1) continue;
        stack.push_back(j);
        while (!stack.empty()) {
            const int p = stack.back();
            const int i = head[p];
            if (i == -1) {
                stack.pop_back();
                post.push_back(p);
            } else {
                head[p] = next[i];
                stack.push_back(i);
            }
        }
    }
    return post;
}

// lower pattern of P A P^T (column-major) for new <- old map iperm
void lower_pattern(const SupernodalLLT::SpMat& A, const std::vector<int>& iperm, std::vector<int>& lp,
                   std::vector<int>& li) {
    const int n = static_cast<int>(A.rows());
    lp.assign(n + 1, 0);
    for (int j = 0; j < n; ++j)
        for (SupernodalLLT::SpMat::InnerIterator it(A, j); it; ++it) {
            const int ni = iperm[it.row()], nj = iperm[j];
            if (ni >= nj) lp[nj + 1]++;
        }
    for (int j = 0; j < n; ++j) lp[j + 1] += lp[j];
    li.resize(lp[n]);
    std::vector<int> fill(lp.begin(), lp.end() - 1);
    for (int j = 0; j < n; ++j)
        for (SupernodalLLT::SpMat::InnerIterator it(A, j); it; ++it) {
            const int ni = iperm[it.row()], nj = iperm[j];
            if (ni >= nj) li[fill[nj]++] = ni;
        }
}

inline double trap(double k, double m) { return k * m - k * (k - 1.0) / 2.0; }

// Nested dissection of the graph G (symmetric pattern, self loops ignored): BFS level structures from a
// pseudo-peripheral node, the most balanced small level as the separator (thinned), parts ordered
// recursively, separators last; parts of at most `leaf` nodes ordered by AMD.
std::vector<int> nested_dissection(const SupernodalLLT::SpMat& G, int leaf = 96) {
    const int nb = static_cast<int>(G.rows());
    std::vector<int> xadj(nb + 1, 0), adj;
    for (int j = 0; j < nb; ++j) {
        for (SupernodalLLT::SpMat::InnerIterator it(G, j); it; ++it)
            if (it.row() != j) adj.push_back(static_cast<int>(it.row()));
        xadj[j + 1] = static_cast<int>(adj.size());
    }
    std::vector<int> part(nb, 0), level(nb, -1), order;
    order.reserve(nb);
    int next_id = 1;
    std::vector<int> queue;
    auto bfs = [&](int root, int id, std::vector<int>& visited) {  // levels within part id
        visited.clear();
        visited.push_back(root);
        level[root] = 0;
        for (size_t h = 0; h < visited.size(); ++h) {
            const int v = visited[h];
            for (int p = xadj[v]; p < xadj[v + 1]; ++p) {
                const int w = adj[p];
                if (part[w] == id && level[w] < 0) {
                    level[w] = level[v] + 1;
                    visited.push_back(w);
                }
            }
        }
    };
    auto amd_part = [&](const std::vector<int>& nodes) {
        const int m = static_cast<int>(nodes.size());
        if (m <= 2) {
            order.insert(order.end(), nodes.begin(), nodes.end());
            return;
        }
        std::vector<int> loc(0);
        std::vector<Eigen::Triplet<double>> tr;
        // local numbering through `level` as scratch (reset afterwards)
        for (int i = 0; i < m; ++i) level[nodes[i]] = i;
        const int id = part[nodes[0]];
        for (int i = 0; i < m; ++i) {
            const int v = nodes[i];
            tr.emplace_back(i, i, 1.0);
            for (int p = xadj[v]; p < xadj[v + 1]; ++p)
                if (part[adj[p]] == id) tr.emplace_back(level[adj[p]], i, 1.0);
        }
        for (int i = 0; i < m; ++i) level[nodes[i]] = -1;
        SupernodalLLT::SpMat S(m, m);
        S.setFromTriplets(tr.begin(), tr.end());
        Eigen::AMDOrdering<int> amd;
        Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> Pinv;
        amd(S, Pinv);
        for (int i = 0; i < m; ++i) order.push_back(nodes[Pinv.indices()[i]]);
    };
    std::function<void(std::vector<int>&)> dissect = [&](std::vector<int>& nodes) {
        const int id = part[nodes[0]];
        if (static_cast<int>(nodes.size()) <= leaf) {
            amd_part(nodes);
            return;
        }
        std::vector<int> vis;
        bfs(nodes[0], id, vis);
        if (vis.size() < nodes.size()) {  // disconnected: each component on its own
            std::vector<int> comp = vis;
            for (int v : vis) level[v] = -1;
            const int cid = next_id++;
            for (int v : comp) part[v] = cid;
            std::vector<int> rest;
            for (int v : nodes)
                if (part[v] == id) rest.push_back(v);
            dissect(comp);
            dissect(rest);
            return;
        }
        // pseudo-peripheral root: repeated BFS from the farthest node
        int root = vis.back(), height = level[vis.back()];
        for (int rep = 0; rep < 3; ++rep) {
            for (int v : vis) level[v] = -1;
            bfs(root, id, vis);
            const int hnew = level[vis.back()];
            if (rep > 0 && hnew <= height) break;
            height = hnew;
            root = vis.back();
        }
        for (int v : vis) level[v] = -1;
        bfs(root, id, vis);
        height = level[vis.back()];
        if (height < 2) {
            for (int v : vis) level[v] = -1;
            amd_part(nodes);
            return;
        }
        std::vector<int> cnt(height + 1, 0);
        for (int v : vis) cnt[level[v]]++;
        const double total = static_cast<double>(vis.size());
        int best = -1;
        double best_score = 1e300, cum = 0.0;
        for (int l = 0; l <= height; ++l) {
            const double below = cum;
            cum += cnt[l];
            const double above = total - cum;
            if (l == 0 || l == height) continue;
            const double imb = std::abs(below - above) / total;
            if (imb > 0.4) continue;
            const double score = cnt[l] * (1.0 + 2.0 * imb);
            if (score < best_score) {
                best_score = score;
                best = l;
            }
        }
        if (best < 0) best = height / 2;
        const int ida = next_id++, idb = next_id++, ids = next_id++;
        std::vector<int> a, b, sep;
        for (int v : vis) {
            if (level[v] < best) {
                part[v] = ida;
                a.push_back(v);
            } else if (level[v] > best) {
                part[v] = idb;
                b.push_back(v);
            } else {
                part[v] = ids;
                sep.push_back(v);
            }
        }
        for (int v : vis) level[v] = -1;
        // thin the separator: a vertex without a neighbour in b joins a
        std::vector<int> sep2;
        for (int v : sep) {
            bool touches_b = false;
            for (int p = xadj[v]; p < xadj[v + 1] && !touches_b; ++p) touches_b = part[adj[p]] == idb;
            if (touches_b) {
                sep2.push_back(v);
            } else {
                part[v] = ida;
                a.push_back(v);
            }
        }
        if (!a.empty()) dissect(a);
        if (!b.empty()) dissect(b);
        order.insert(order.end(), sep2.begin(), sep2.end());
        for (int v : sep2) part[v] = -1;  // eliminated
    };
    std::vector<int> all(nb);
    std::iota(all.begin(), all.end(), 0);
    if (nb > 0) dissect(all);
    return order;
}

}  // namespace

bool SupernodalLLT::same_pattern(const SpMat& A) const {
    if (!sym_ || A.rows() != n || A.nonZeros() != static_cast<long>(sym_->inner.size())) return false;
    if (!A.isCompressed()) return false;
    return std::equal(sym_->outer.begin(), sym_->outer.end(), A.outerIndexPtr()) &&
           std::equal(sym_->inner.begin(), sym_->inner.end(), A.innerIndexPtr());
}

void SupernodalLLT::analyze(const SpMat& Ain, int block) {
    SpMat A = Ain;
    A.makeCompressed();
    auto S = std::make_shared<Sym>();
    n = static_cast<int>(A.rows());
    S->n = n;
    if (block < 1 || n % block != 0) block = 1;
    // ---- ordering on the node graph: nested dissection (AMD inside small parts), or AMD
    const int nb = n / block;
    std::vector<int> perm0(n);
    {
        std::vector<Eigen::Triplet<double>> tr;
        tr.reserve(A.nonZeros() / (block * block) + nb);
        for (int j = 0; j < n; ++j)
            for (SpMat::InnerIterator it(A, j); it; ++it) tr.emplace_back(it.row() / block, j / block, 1.0);
        SpMat G(nb, nb);
        G.setFromTriplets(tr.begin(), tr.end());
        std::vector<int> order;  // elimination order of the nodes
        if (ordering_ == Ordering::NestedDissection) {
            order = nested_dissection(G);
        } else {
            Eigen::AMDOrdering<int> amd;
            Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> Pinv;
            amd(G, Pinv);
            order.assign(Pinv.indices().data(), Pinv.indices().data() + nb);
        }
        for (int q = 0; q < nb; ++q)
            for (int c = 0; c < block; ++c) perm0[block * q + c] = block * order[q] + c;
    }
    std::vector<int> iperm0(n);
    for (int i = 0; i < n; ++i) iperm0[perm0[i]] = i;
    // ---- etree, postorder
    std::vector<int> lp, li;
    lower_pattern(A, iperm0, lp, li);
    std::vector<int> par0 = etree_lower(n, lp, li);
    std::vector<int> post = postorder(par0);
    std::vector<int> ipost(n);
    for (int k = 0; k < n; ++k) ipost[post[k]] = k;
    S->perm.resize(n);
    S->iperm.resize(n);
    for (int k = 0; k < n; ++k) S->perm[k] = perm0[post[k]];
    for (int k = 0; k < n; ++k) S->iperm[S->perm[k]] = k;
    std::vector<int> parent(n, -1);
    for (int k = 0; k < n; ++k) parent[k] = par0[post[k]] == -1 ? -1 : ipost[par0[post[k]]];
    lower_pattern(A, S->iperm, lp, li);
    // ---- column counts (structure merging, children before parents)
    std::vector<int> colcount(n), nchild(n, 0);
    std::vector<std::vector<int>> chl(n);
    for (int j = 0; j < n; ++j)
        if (parent[j] != -1) {
            nchild[parent[j]]++;
            chl[parent[j]].push_back(j);
        }
    {
        std::vector<std::vector<int>> st(n);
        std::vector<int> mark(n, -1);
        for (int j = 0; j < n; ++j) {
            std::vector<int>& s = st[j];
            mark[j] = j;
            s.push_back(j);
            for (int p = lp[j]; p < lp[j + 1]; ++p)
                if (mark[li[p]] != j) {
                    mark[li[p]] = j;
                    s.push_back(li[p]);
                }
            for (int c : chl[j]) {
                for (int r : st[c])
                    if (r != c && mark[r] != j) {
                        mark[r] = j;
                        s.push_back(r);
                    }
                std::vector<int>().swap(st[c]);
            }
            colcount[j] = static_cast<int>(s.size());
        }
    }
    // ---- fundamental supernodes
    std::vector<int> fs{0};
    for (int j = 1; j < n; ++j)
        if (!(parent[j - 1] == j && nchild[j] == 1 && colcount[j - 1] == colcount[j] + 1)) fs.push_back(j);
    fs.push_back(n);
    int nfs = static_cast<int>(fs.size()) - 1;
    std::vector<int> sn_of(n);
    for (int s = 0; s < nfs; ++s)
        for (int j = fs[s]; j < fs[s + 1]; ++j) sn_of[j] = s;
    // ---- relaxed amalgamation (CHOLMOD defaults): merge s into its parent when it is the adjacent one
    std::vector<double> kk(nfs), mm(nfs), zz(nfs, 0.0);
    std::vector<int> spar(nfs, -1), start(nfs);
    for (int s = 0; s < nfs; ++s) {
        kk[s] = fs[s + 1] - fs[s];
        mm[s] = colcount[fs[s]];
        start[s] = fs[s];
        const int pl = parent[fs[s + 1] - 1];
        spar[s] = pl == -1 ? -1 : sn_of[pl];
    }
    std::vector<char> merged(nfs, 0);
    for (int s = 0; s + 1 < nfs; ++s) {
        if (spar[s] != s + 1) continue;
        const int p = s + 1;
        const double k = kk[s] + kk[p], m = kk[s] + mm[p];
        const double T = trap(k, m);
        const double z = zz[s] + zz[p] + (T - trap(kk[s], mm[s]) - trap(kk[p], mm[p]));
        const double zr = z / T;
        const bool merge = k <= 4 || (k <= 16 && zr < 0.8) || (k <= 48 && zr < 0.1) || zr < 0.05;
        if (!merge) continue;
        merged[s] = 1;
        kk[p] = k;
        mm[p] = m;
        zz[p] = z;
        start[p] = start[s];
    }
    S->first.clear();
    for (int s = 0; s < nfs; ++s)
        if (!merged[s]) S->first.push_back(start[s]);
    S->first.push_back(n);
    const int ns = static_cast<int>(S->first.size()) - 1;
    S->ns = ns;
    for (int s = 0; s < ns; ++s)
        for (int j = S->first[s]; j < S->first[s + 1]; ++j) sn_of[j] = s;
    S->parent.assign(ns, -1);
    S->children.assign(ns, {});
    for (int s = 0; s < ns; ++s) {
        const int pl = parent[S->first[s + 1] - 1];
        S->parent[s] = pl == -1 ? -1 : sn_of[pl];
        if (S->parent[s] == -1)
            S->roots.push_back(s);
        else
            S->children[S->parent[s]].push_back(s);
    }
    // ---- supernode structures
    S->rptr.assign(ns + 1, 0);
    {
        std::vector<int> mark(n, -1), buf;
        std::vector<std::vector<int>> st(ns);
        for (int s = 0; s < ns; ++s) {
            buf.clear();
            for (int j = S->first[s]; j < S->first[s + 1]; ++j) {
                if (mark[j] != s) {
                    mark[j] = s;
                    buf.push_back(j);
                }
                for (int p = lp[j]; p < lp[j + 1]; ++p)
                    if (mark[li[p]] != s) {
                        mark[li[p]] = s;
                        buf.push_back(li[p]);
                    }
            }
            for (int c : S->children[s])
                for (int r : st[c])
                    if (r >= S->first[s] && mark[r] != s) {
                        mark[r] = s;
                        buf.push_back(r);
                    }
            std::sort(buf.begin(), buf.end());
            st[s] = buf;
        }
        for (int s = 0; s < ns; ++s) S->rptr[s + 1] = S->rptr[s] + static_cast<int64_t>(st[s].size());
        S->rows.resize(S->rptr[ns]);
        for (int s = 0; s < ns; ++s) std::copy(st[s].begin(), st[s].end(), S->rows.begin() + S->rptr[s]);
    }
    // ---- relative maps, dense block offsets, A assembly map, work
    std::vector<int> pos(n, -1);
    S->mptr.assign(ns + 1, 0);
    for (int s = 0; s < ns; ++s) S->mptr[s + 1] = S->mptr[s] + (S->m(s) - S->k(s));
    S->relmap.resize(S->mptr[ns]);
    S->lptr.assign(ns + 1, 0);
    nnzL_ = 0;
    flops_ = 0.0;
    for (int s = 0; s < ns; ++s) {
        const double m = S->m(s), k = S->k(s);
        S->lptr[s + 1] = S->lptr[s] + static_cast<int64_t>(m * k);
        nnzL_ += static_cast<long long>(trap(k, m));
        flops_ += k * k * k / 3.0 + (m - k) * k * k + (m - k) * (m - k) * k;
    }
    for (int p = 0; p < ns; ++p) {
        for (int64_t q = S->rptr[p]; q < S->rptr[p + 1]; ++q) pos[S->rows[q]] = static_cast<int>(q - S->rptr[p]);
        for (int c : S->children[p]) {
            const int kc = S->k(c), mc = S->m(c);
            for (int q = kc; q < mc; ++q) S->relmap[S->mptr[c] + q - kc] = pos[S->rows[S->rptr[c] + q]];
        }
    }
    // A entries (lower, new order) per supernode
    {
        std::vector<int64_t> cnt(ns + 1, 0);
        for (int j = 0; j < n; ++j)
            for (int64_t p = A.outerIndexPtr()[j]; p < A.outerIndexPtr()[j + 1]; ++p) {
                const int ni = S->iperm[A.innerIndexPtr()[p]], nj = S->iperm[j];
                if (ni >= nj) cnt[sn_of[nj] + 1]++;
            }
        for (int s = 0; s < ns; ++s) cnt[s + 1] += cnt[s];
        S->aptr = cnt;
        S->apos.resize(cnt[ns]);
        S->asrc.resize(cnt[ns]);
        std::vector<int64_t> fill(cnt.begin(), cnt.end() - 1);
        // positions need the struct position of the row in its supernode: per supernode lookups
        std::vector<std::vector<std::pair<int, int64_t>>> ent(ns);  // (packed row/col, source)
        for (int j = 0; j < n; ++j)
            for (int64_t p = A.outerIndexPtr()[j]; p < A.outerIndexPtr()[j + 1]; ++p) {
                const int ni = S->iperm[A.innerIndexPtr()[p]], nj = S->iperm[j];
                if (ni < nj) continue;
                const int s = sn_of[nj];
                const int64_t q = fill[s]++;
                S->asrc[q] = p;
                S->apos[q] = static_cast<int64_t>(ni) * n + nj;  // temporary (row, col)
            }
        for (int s = 0; s < ns; ++s) {
            const int m = S->m(s);
            for (int64_t q = S->rptr[s]; q < S->rptr[s + 1]; ++q) pos[S->rows[q]] = static_cast<int>(q - S->rptr[s]);
            for (int64_t q = S->aptr[s]; q < S->aptr[s + 1]; ++q) {
                const int ni = static_cast<int>(S->apos[q] / n), nj = static_cast<int>(S->apos[q] % n);
                S->apos[q] = pos[ni] + static_cast<int64_t>(m) * (nj - S->first[s]);
            }
        }
    }
    S->work.assign(ns, 0.0);
    S->fptr.assign(ns + 1, 0);
    for (int s2 = 0; s2 < ns; ++s2) S->fptr[s2 + 1] = S->fptr[s2] + S->m(s2);
    S->swork.assign(ns, 0.0);
    for (int s = 0; s < ns; ++s) {  // children precede parents
        const double m = S->m(s), k = S->k(s);
        S->work[s] += k * k * k / 3.0 + (m - k) * k * k + (m - k) * (m - k) * k + m * m;
        S->swork[s] += m * k;
        if (S->parent[s] != -1) {
            S->work[S->parent[s]] += S->work[s];
            S->swork[S->parent[s]] += S->swork[s];
        }
    }
    S->outer.assign(A.outerIndexPtr(), A.outerIndexPtr() + n + 1);
    S->inner.assign(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros());
    S->snof = sn_of;
    S->pathcost.assign(n, 0);
    S->lflops = 0;
    for (int j = n - 1; j >= 0; --j) {      // the path of column j continues at j + 1 inside a supernode, else at its first row below
        const int s = sn_of[j], c = j - S->first[s], m = S->m(s), k = S->k(s);
        const long long len = m - c;
        int nxt = c + 1 < k ? j + 1 : (m > k ? S->rows[S->rptr[s] + k] : -1);
        S->pathcost[j] = len + (nxt >= 0 ? S->pathcost[nxt] : 0);
        S->lflops += len * len;
    }
    ns_ = ns;
    sym_ = S;
    L_.clear();
}

namespace {

// Partial LDL^T of the front F (m x m, lower part, column-major) on its first k columns, without
// pivoting (as SuperLU with diag_pivot_thresh = 0 in the reference): F11 = L11 D L11^T (unit L11, D on
// the diagonal), L21 below, the trailing m - k block updated (lower part). False on a zero pivot.
bool ldlt_partial(Eigen::MatrixXd& F, int m, int k) {
    const int nb = 48;
    std::vector<double> d(k);
    for (int j0 = 0; j0 < k; j0 += nb) {
        const int jb = std::min(nb, k - j0);
        for (int j = j0; j < j0 + jb; ++j) {  // panel j0 .. j0 + jb (all rows below)
            const double dj = F(j, j);
            if (dj == 0.0 || !std::isfinite(dj)) return false;
            d[j] = dj;
            double* v = F.data() + static_cast<int64_t>(m) * j;
            for (int c = j + 1; c < j0 + jb; ++c) {
                const double f = v[c] / dj;
                double* Fc = F.data() + static_cast<int64_t>(m) * c;
                for (int r = c; r < m; ++r) Fc[r] -= v[r] * f;
            }
            for (int r = j + 1; r < m; ++r) v[r] /= dj;
        }
        const int r0 = j0 + jb;
        if (r0 < m) {  // trailing update F22 -= L21 D L21^T (lower part)
            auto L21 = F.block(r0, j0, m - r0, jb);
            Eigen::MatrixXd W = L21 * Eigen::Map<const Eigen::VectorXd>(d.data() + j0, jb).asDiagonal();
            F.block(r0, r0, m - r0, m - r0).triangularView<Eigen::Lower>() -= W * L21.transpose();
        }
    }
    return true;
}

}  // namespace

bool SupernodalLLT::factorize(const SpMat& Ain) {
    if (!same_pattern(Ain)) analyze(Ain);
    const Sym& S = *sym_;
    if (!S.prefer_ldl.load() && factorize_numeric(Ain, false)) {
        ldl_ = false;
        return true;
    }
    S.prefer_ldl.store(true);  // this pattern gave an indefinite matrix: LDL^T from now on
    ldl_ = true;
    return factorize_numeric(Ain, true);
}

bool SupernodalLLT::factorize_numeric(const SpMat& Ain, bool ldl) {
    const Sym& S = *sym_;
    const double* Ax = Ain.valuePtr();
    L_.assign(S.lptr[S.ns], 0.0);
    std::vector<Eigen::MatrixXd> upd(S.ns);
    std::atomic<bool> ok{true};
    const double cutoff = 2e5;
    std::function<void(int)> factor = [&](int s) {
        for (int c : S.children[s]) {
#pragma omp task firstprivate(c) shared(factor) if (S.work[c] > cutoff)
            factor(c);
        }
#pragma omp taskwait
        if (!ok.load()) return;
        const int m = S.m(s), k = S.k(s);
        Eigen::MatrixXd F = Eigen::MatrixXd::Zero(m, m);
        double* Fd = F.data();
        for (int64_t q = S.aptr[s]; q < S.aptr[s + 1]; ++q) Fd[S.apos[q]] += Ax[S.asrc[q]];
        for (int c : S.children[s]) {
            const Eigen::MatrixXd& U = upd[c];
            const int mu = static_cast<int>(U.rows());
            const int* rel = S.relmap.data() + S.mptr[c];
            for (int jj = 0; jj < mu; ++jj) {
                double* Fc = Fd + static_cast<int64_t>(m) * rel[jj];
                const double* Uc = U.data() + static_cast<int64_t>(mu) * jj;
                for (int ii = jj; ii < mu; ++ii) Fc[rel[ii]] += Uc[ii];
            }
            Eigen::MatrixXd().swap(upd[c]);
        }
        if (ldl) {
            if (!ldlt_partial(F, m, k)) {
                ok.store(false);
                return;
            }
            if (m > k) upd[s] = F.bottomRightCorner(m - k, m - k);
        } else {
        auto F11 = F.topLeftCorner(k, k);
        if (Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(F11) >= 0) {
            ok.store(false);
            return;
        }
        if (m > k) {
            auto F21 = F.bottomLeftCorner(m - k, k);
            F.topLeftCorner(k, k).triangularView<Eigen::Lower>().transpose().solveInPlace<Eigen::OnTheRight>(F21);
            upd[s] = F.bottomRightCorner(m - k, m - k);
            upd[s].selfadjointView<Eigen::Lower>().rankUpdate(F21, -1.0);
        }
        }
        double* Ls = L_.data() + S.lptr[s];
        for (int c = 0; c < k; ++c) std::copy(Fd + static_cast<int64_t>(m) * c, Fd + static_cast<int64_t>(m) * (c + 1),
                                              Ls + static_cast<int64_t>(m) * c);
    };
#pragma omp parallel if (threads() > 1) num_threads(threads())
#pragma omp single
    {
        for (int r : S.roots) {
#pragma omp task firstprivate(r) shared(factor)
            factor(r);
        }
#pragma omp taskwait
    }
    return ok.load();
}

long long SupernodalLLT::pathcost(int i) const { return sym_->pathcost[sym_->iperm[i]]; }
long long SupernodalLLT::lflops() const { return sym_->lflops; }

bool SupernodalLLT::update_rank1(int nnz, const int* idx, const double* val, int sigma) {
    if (ldl_ || nnz <= 0) return !ldl_;
    const Sym& S = *sym_;
    if (static_cast<int>(work_.size()) != n) work_.assign(n, 0.0);
    double* W = work_.data();
    int j = n;
    for (int q = 0; q < nnz; ++q) {
        const int ni = S.iperm[idx[q]];
        W[ni] += val[q];
        j = std::min(j, ni);
    }
    bool ok = true;
    std::vector<double>& wl = wloc_;
    while (j >= 0 && j < n) {
        const int s = S.snof[j], c0 = j - S.first[s], m = S.m(s), k = S.k(s);
        const int* rw = S.rows.data() + S.rptr[s];
        double* Lb = L_.data() + S.lptr[s];
        if (static_cast<int>(wl.size()) < m) wl.resize(m);
        for (int p = c0; p < m; ++p) { wl[p] = W[rw[p]]; W[rw[p]] = 0.0; }
        for (int c = c0; c < k; ++c) {     // Gill, Golub, Murray, Saunders 1974 (method C1), one column of L
            double* col = Lb + static_cast<int64_t>(m) * c;
            const double Ljj = col[c], xj = wl[c];
            if (xj == 0.0) continue;
            const double r2 = Ljj * Ljj + sigma * xj * xj;
            if (!(r2 > 0.0)) { ok = false; break; }
            const double r = std::sqrt(r2), cs = r / Ljj, sn = xj / Ljj;
            col[c] = r;
            for (int p = c + 1; p < m; ++p) {
                col[p] = (col[p] + sigma * sn * wl[p]) / cs;
                wl[p] = cs * wl[p] - sn * col[p];
            }
        }
        if (!ok || m == k) break;
        for (int p = k; p < m; ++p) W[rw[p]] = wl[p];
        j = rw[k];
    }
    if (!ok) std::fill(work_.begin(), work_.end(), 0.0);
    return ok;
}

void SupernodalLLT::solve_inplace(double* X, int nrhs) const { solve_part(X, nrhs, 0); }

void SupernodalLLT::solve_part(double* X, int nrhs, int part) const {
    // part 0: X <- A^-1 X; 1: X <- L^-1 P X (result in the factor's order); 2: X (factor's order) <- P^T L^-T X
    // multifrontal triangular solves: forward bottom-up (each front gathers its children's updates),
    // backward top-down; one workspace (sum of front sizes x nrhs), no allocation inside the tree
    const Sym& S = *sym_;
    using Mat = Eigen::MatrixXd;
    using Blk = Eigen::Map<Mat, 0, Eigen::OuterStride<>>;
    const int r = nrhs;
    std::vector<double> Yv(static_cast<size_t>(n) * r), Wv(static_cast<size_t>(S.fptr[S.ns]) * r);
    double* Y = Yv.data();
    double* W = Wv.data();
    for (int c = 0; c < r; ++c)
        for (int i = 0; i < n; ++i) Y[static_cast<int64_t>(n) * c + i] = part == 2 ? X[static_cast<int64_t>(n) * c + i] : X[static_cast<int64_t>(n) * c + S.perm[i]];
    const double cutoff = 1.5e5;
    std::function<void(int)> fwd = [&](int s) {
        for (int c : S.children[s]) {
#pragma omp task firstprivate(c) shared(fwd) if (S.swork[c] > cutoff)
            fwd(c);
        }
#pragma omp taskwait
        const int m = S.m(s), k = S.k(s), f0 = S.first[s];
        Eigen::Map<Mat> f(W + S.fptr[s] * r, m, r);  // front block, column-major m x r
        Blk Yk(Y + f0, k, r, Eigen::OuterStride<>(n));
        f.topRows(k) = Yk;
        f.bottomRows(m - k).setZero();
        for (int c : S.children[s]) {
            const int mc = S.m(c), kc = S.k(c);
            const double* fc = W + S.fptr[c] * r;
            const int* rel = S.relmap.data() + S.mptr[c];
            for (int q = 0; q < r; ++q) {
                double* fq = f.data() + static_cast<int64_t>(m) * q;
                const double* uq = fc + static_cast<int64_t>(mc) * q + kc;
                for (int ii = 0; ii < mc - kc; ++ii) fq[rel[ii]] += uq[ii];
            }
        }
        Eigen::Map<const Mat> Lb(L_.data() + S.lptr[s], m, k);
        if (ldl_)
            Lb.topRows(k).triangularView<Eigen::UnitLower>().solveInPlace(f.topRows(k));
        else
            Lb.topRows(k).triangularView<Eigen::Lower>().solveInPlace(f.topRows(k));
        if (m > k) f.bottomRows(m - k).noalias() -= Lb.bottomRows(m - k) * f.topRows(k);
        if (ldl_)
            for (int j = 0; j < k; ++j) f.row(j) /= Lb(j, j);
        Yk = f.topRows(k);
    };
    std::function<void(int)> bwd = [&](int s) {
        const int m = S.m(s), k = S.k(s), f0 = S.first[s];
        Eigen::Map<const Mat> Lb(L_.data() + S.lptr[s], m, k);
        Eigen::Map<Mat> f(W + S.fptr[s] * r, m, r);
        Blk Yk(Y + f0, k, r, Eigen::OuterStride<>(n));
        f.topRows(k) = Yk;
        if (m > k) {
            const int* rw = S.rows.data() + S.rptr[s] + k;
            for (int q = 0; q < r; ++q) {
                double* fq = f.data() + static_cast<int64_t>(m) * q + k;
                const double* yq = Y + static_cast<int64_t>(n) * q;
                for (int ii = 0; ii < m - k; ++ii) fq[ii] = yq[rw[ii]];
            }
            f.topRows(k).noalias() -= Lb.bottomRows(m - k).transpose() * f.bottomRows(m - k);
        }
        if (ldl_)
            Lb.topRows(k).transpose().triangularView<Eigen::UnitUpper>().solveInPlace(f.topRows(k));
        else
            Lb.topRows(k).transpose().triangularView<Eigen::Upper>().solveInPlace(f.topRows(k));
        Yk = f.topRows(k);
        for (int c : S.children[s]) {
#pragma omp task firstprivate(c) shared(bwd) if (S.swork[c] > cutoff)
            bwd(c);
        }
#pragma omp taskwait
    };
    const bool par = threads() > 1 && static_cast<double>(S.swork.empty() ? 0.0 : nnzL_) * r > 2e6;
#pragma omp parallel if (par) num_threads(threads())
#pragma omp single
    {
        if (part != 2) {
            for (int rt : S.roots) {
#pragma omp task firstprivate(rt) shared(fwd)
                fwd(rt);
            }
#pragma omp taskwait
        }
        if (part != 1) {
            for (int rt : S.roots) {
#pragma omp task firstprivate(rt) shared(bwd)
                bwd(rt);
            }
#pragma omp taskwait
        }
    }
    for (int c = 0; c < r; ++c)
        for (int i = 0; i < n; ++i) {
            if (part == 1) X[static_cast<int64_t>(n) * c + i] = Y[static_cast<int64_t>(n) * c + i];
            else X[static_cast<int64_t>(n) * c + S.perm[i]] = Y[static_cast<int64_t>(n) * c + i];
        }
}

}  // namespace femn
