// zh_phase_cancel_c11.cpp — Boolean ZH / Z/8Z Phase-Gadget Cancellation Engine (C++20)
// ====================================================================================
// Circuit-native ZH / Z/2^qZ phase-polynomial lifting, sound local SDC+ODC
// phase-gadget annihilation, and gflow / algebraic / DC-aware LUT-6 re-extraction.
//
// Compile:
//   c++ -O3 -std=c++20 -mcpu=native -Wall -Wextra -Werror \
//       tool/src/zh_phase_cancel_c11.cpp -o bin/zh_phase_cancel_c11

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace zh {

static constexpr int MAX_LUT_K = 6;
static constexpr int MAX_WIN_I = 10;
static constexpr int MAX_WIN_N = (1 << MAX_WIN_I); // 1024
static constexpr int MAX_CHUNKS = MAX_WIN_N / 64;  // 16
static constexpr int MAX_TFI_P = 13;               // 2^13 = 8192 exact SDC vectors

struct BasisTT {
    std::array<std::array<uint64_t, MAX_CHUNKS>, MAX_WIN_I> pi{};
    BasisTT() {
        for (int v = 0; v < MAX_WIN_I; ++v) {
            for (int ch = 0; ch < MAX_CHUNKS; ++ch) {
                uint64_t w = 0ULL;
                for (int b = 0; b < 64; ++b) {
                    int row = ch * 64 + b;
                    if ((row >> v) & 1) w |= (1ULL << b);
                }
                pi[v][ch] = w;
            }
        }
    }
};
static const BasisTT G_BASIS;

static inline uint64_t eval_lut_1w(int k, const uint64_t* fi, uint64_t tt) {
    if (k == 0) return (tt & 1ULL) ? ~0ULL : 0ULL;
    if (k == 1) {
        uint64_t f0 = fi[0];
        uint64_t r = 0ULL;
        if (tt & 1ULL) r |= ~f0;
        if (tt & 2ULL) r |= f0;
        return r;
    }
    uint64_t lvl[32];
    int half = 1 << (k - 1);
    uint64_t f0 = fi[0], nf0 = ~f0;
    for (int r = 0; r < half; ++r) {
        uint64_t b0 = ((tt >> (2 * r)) & 1ULL) ? ~0ULL : 0ULL;
        uint64_t b1 = ((tt >> (2 * r + 1)) & 1ULL) ? ~0ULL : 0ULL;
        lvl[r] = (nf0 & b0) | (f0 & b1);
    }
    for (int d = 1; d < k; ++d) {
        uint64_t sel = fi[d], nsel = ~sel;
        half >>= 1;
        for (int r = 0; r < half; ++r) {
            lvl[r] = (nsel & lvl[2 * r]) | (sel & lvl[2 * r + 1]);
        }
    }
    return lvl[0];
}

// ---------------------------------------------------------------------------
// Exact Integer FWHT & Z/2^qZ Phase-Gadget Polynomial Analysis
// ---------------------------------------------------------------------------
static void fwht_i32(int32_t* a, int n) {
    for (int h = 1; h < n; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < n; i += step) {
            int32_t* p = a + i;
            int32_t* q = a + i + h;
            for (int j = 0; j < h; ++j) {
                int32_t u = p[j];
                int32_t v = q[j];
                p[j] = u + v;
                q[j] = u - v;
            }
        }
    }
}

struct PhasePolyStats {
    int nnz_gadgets = 0; // non-empty S != 0 with W_f(S) != 0
    int nnz_all = 1;     // all S (including S=0) with W_f(S) != 0 (for S_walsh_pg)
    int q_level = 0;     // exact Z / 2^q Z precision (0=const, 1=XOR, 2=Z/4Z, 3=Z/8Z)
    double l1_norm = 1.0;
    int max_degree = 0;
    std::array<int32_t, MAX_WIN_N> walsh{};
};

static PhasePolyStats analyze_phase_poly(const uint8_t* tt, int k) {
    PhasePolyStats st;
    int n = 1 << k;
    for (int r = 0; r < n; ++r) st.walsh[r] = tt[r] ? -1 : 1;
    fwht_i32(st.walsh.data(), n);

    int32_t g = n;
    int64_t abs_sum = 0;
    int nz_all = 0;
    for (int s = 0; s < n; ++s) {
        int32_t v = st.walsh[s];
        int32_t av = (v < 0) ? -v : v;
        abs_sum += av;
        if (v != 0) {
            nz_all++;
            if (s > 0) {
                st.nnz_gadgets++;
                int pop = std::popcount(static_cast<unsigned>(s));
                if (pop > st.max_degree) st.max_degree = pop;
                g = std::gcd(g, av);
            }
        }
    }
    st.nnz_all = std::max(1, nz_all);
    st.l1_norm = static_cast<double>(abs_sum) / static_cast<double>(n);
    if (st.nnz_gadgets == 0) {
        st.q_level = 0;
    } else {
        int v2 = std::countr_zero(static_cast<unsigned>(g));
        st.q_level = std::max(1, k + 1 - v2);
    }
    return st;
}

static int gate_phase_gadgets(int k, uint64_t tt, int* out_nz_all = nullptr, double* out_l1 = nullptr) {
    int n = 1 << k;
    int32_t w[64];
    for (int r = 0; r < n; ++r) w[r] = ((tt >> r) & 1ULL) ? -1 : 1;
    fwht_i32(w, n);
    int nz = 0, nz_all = 0;
    int64_t abs_sum = 0;
    for (int s = 0; s < n; ++s) {
        int32_t av = (w[s] < 0) ? -w[s] : w[s];
        abs_sum += av;
        if (w[s] != 0) {
            nz_all++;
            if (s > 0) nz++;
        }
    }
    if (out_nz_all) *out_nz_all = std::max(1, nz_all);
    if (out_l1) *out_l1 = static_cast<double>(abs_sum) / static_cast<double>(n);
    return nz;
}

// ---------------------------------------------------------------------------
// BLIF Circuit Representation with Arrival / Required Timing
// ---------------------------------------------------------------------------
struct LutGate {
    int k = 0;
    std::array<int, MAX_LUT_K> ins{};
    uint64_t tt = 0ULL;
};

struct Netlist {
    std::string model = "top";
    std::vector<std::string> names;
    std::unordered_map<std::string, int> name_to_id;
    std::vector<int> pis;
    std::vector<int> pos;
    std::vector<uint8_t> is_pi;
    std::vector<uint8_t> is_po;
    std::vector<uint8_t> has_lut;
    std::vector<LutGate> gates;
    std::vector<std::vector<int>> fanouts;
    std::vector<int> topo;
    std::vector<int> topo_pos;
    std::vector<int> arr;
    std::vector<int> req;
    int max_lev = 0;
    int new_wire_counter = 0;

    int get_or_add_wire(const std::string& nm) {
        auto it = name_to_id.find(nm);
        if (it != name_to_id.end()) return it->second;
        int id = static_cast<int>(names.size());
        names.push_back(nm);
        name_to_id[nm] = id;
        is_pi.push_back(0);
        is_po.push_back(0);
        has_lut.push_back(0);
        gates.emplace_back();
        return id;
    }

    int make_fresh_wire(const std::string& prefix) {
        while (true) {
            std::string cand = prefix + "_" + std::to_string(new_wire_counter++);
            if (name_to_id.find(cand) == name_to_id.end()) {
                return get_or_add_wire(cand);
            }
        }
    }

    bool read_blif(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string raw = oss.str();

        std::string clean;
        clean.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            if (raw[i] == '\\' && i + 1 < raw.size() &&
                (raw[i + 1] == '\n' || (raw[i + 1] == '\r' && i + 2 < raw.size() && raw[i + 2] == '\n'))) {
                if (raw[i + 1] == '\r') i += 2;
                else i += 1;
                clean.push_back(' ');
            } else {
                clean.push_back(raw[i]);
            }
        }

        int cur_out = -1, cur_k = 0;
        bool cur_inv = false;
        std::istringstream iss(clean);
        std::string line;
        while (std::getline(iss, line)) {
            auto hpos = line.find('#');
            if (hpos != std::string::npos) line.resize(hpos);
            std::istringstream ls(line);
            std::string first;
            if (!(ls >> first)) continue;

            if (first[0] == '.' && cur_out >= 0 && cur_inv) {
                uint64_t mask = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
                gates[cur_out].tt = (~gates[cur_out].tt) & mask;
                cur_inv = false;
            }
            if (first == ".model") {
                ls >> model;
                cur_out = -1;
            } else if (first == ".inputs") {
                std::string tok;
                while (ls >> tok) {
                    int w = get_or_add_wire(tok);
                    if (!is_pi[w]) { is_pi[w] = 1; pis.push_back(w); }
                }
                cur_out = -1;
            } else if (first == ".outputs") {
                std::string tok;
                while (ls >> tok) {
                    int w = get_or_add_wire(tok);
                    if (!is_po[w]) { is_po[w] = 1; pos.push_back(w); }
                }
                cur_out = -1;
            } else if (first == ".names") {
                std::vector<int> toks;
                std::string tok;
                while (ls >> tok) toks.push_back(get_or_add_wire(tok));
                if (!toks.empty() && static_cast<int>(toks.size()) - 1 <= MAX_LUT_K) {
                    cur_out = toks.back();
                    cur_k = static_cast<int>(toks.size()) - 1;
                    cur_inv = false;
                    has_lut[cur_out] = 1;
                    gates[cur_out].k = cur_k;
                    gates[cur_out].tt = 0ULL;
                    for (int j = 0; j < cur_k; ++j) gates[cur_out].ins[j] = toks[j];
                } else {
                    cur_out = -1;
                }
            } else if (first[0] == '.') {
                cur_out = -1;
            } else if (cur_out >= 0) {
                if (cur_k == 0) {
                    if (first[0] == '1') gates[cur_out].tt = 1ULL;
                } else {
                    std::string val;
                    if (ls >> val && (val[0] == '1' || val[0] == '0')) {
                        if (val[0] == '0') cur_inv = true;
                        int rows = 1 << cur_k;
                        for (int m = 0; m < rows; ++m) {
                            bool ok = true;
                            for (int j = 0; j < cur_k; ++j) {
                                if (first[j] == '1' && !((m >> j) & 1)) { ok = false; break; }
                                if (first[j] == '0' &&  ((m >> j) & 1)) { ok = false; break; }
                            }
                            if (ok) gates[cur_out].tt |= (1ULL << m);
                        }
                    }
                }
            }
        }
        if (cur_out >= 0 && cur_inv) {
            uint64_t mask = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
            gates[cur_out].tt = (~gates[cur_out].tt) & mask;
        }
        rebuild_graph();
        return true;
    }

    void rebuild_graph() {
        int nw = static_cast<int>(names.size());
        fanouts.assign(nw, {});
        std::vector<int> indeg(nw, 0);
        for (int u = 0; u < nw; ++u) {
            if (!has_lut[u]) continue;
            for (int j = 0; j < gates[u].k; ++j) {
                int f = gates[u].ins[j];
                fanouts[f].push_back(u);
                if (has_lut[f]) indeg[u]++;
            }
        }
        topo.clear();
        topo_pos.assign(nw, -1);
        std::queue<int> q;
        for (int u = 0; u < nw; ++u) {
            if (has_lut[u] && indeg[u] == 0) q.push(u);
        }
        while (!q.empty()) {
            int u = q.front(); q.pop();
            topo_pos[u] = static_cast<int>(topo.size());
            topo.push_back(u);
            for (int v : fanouts[u]) {
                if (has_lut[v] && --indeg[v] == 0) q.push(v);
            }
        }
        // Compute LUT-6 arrival and required levels (k >= 2 adds +1 level; k <= 1 adds 0)
        arr.assign(nw, 0);
        max_lev = 0;
        for (int u : topo) {
            int ma = 0;
            for (int j = 0; j < gates[u].k; ++j) {
                ma = std::max(ma, arr[gates[u].ins[j]]);
            }
            arr[u] = ma + ((gates[u].k >= 2) ? 1 : 0);
            if (is_po[u] && arr[u] > max_lev) max_lev = arr[u];
        }
        for (int po : pos) if (arr[po] > max_lev) max_lev = arr[po];
        req.assign(nw, max_lev);
        for (int ti = static_cast<int>(topo.size()) - 1; ti >= 0; --ti) {
            int u = topo[ti];
            int d = (gates[u].k >= 2) ? 1 : 0;
            int ru = req[u] - d;
            for (int j = 0; j < gates[u].k; ++j) {
                int f = gates[u].ins[j];
                if (ru < req[f]) req[f] = ru;
            }
        }
    }

    void sweep_dead() {
        int nw = static_cast<int>(names.size());
        std::vector<uint8_t> live(nw, 0);
        std::queue<int> q;
        for (int po : pos) {
            if (!live[po]) { live[po] = 1; q.push(po); }
        }
        while (!q.empty()) {
            int u = q.front(); q.pop();
            if (!has_lut[u]) continue;
            for (int j = 0; j < gates[u].k; ++j) {
                int f = gates[u].ins[j];
                if (!live[f]) { live[f] = 1; q.push(f); }
            }
        }
        for (int u = 0; u < nw; ++u) {
            if (has_lut[u] && !live[u]) has_lut[u] = 0;
        }
        rebuild_graph();
    }

    int count_real_luts() const {
        int c = 0;
        for (int u : topo) {
            if (has_lut[u] && gates[u].k >= 2) c++;
        }
        return c;
    }

    int count_real_edges() const {
        int e = 0;
        for (int u : topo) {
            if (has_lut[u] && gates[u].k >= 2) e += gates[u].k;
        }
        return e;
    }

    bool write_blif(const std::string& path) const {
        std::ofstream ofs(path);
        if (!ofs) return false;
        ofs << ".model " << model << "\n";
        ofs << ".inputs";
        for (int p : pis) ofs << " " << names[p];
        ofs << "\n.outputs";
        for (int p : pos) ofs << " " << names[p];
        ofs << "\n";
        for (int u : topo) {
            if (!has_lut[u]) continue;
            const auto& g = gates[u];
            ofs << ".names";
            for (int j = 0; j < g.k; ++j) ofs << " " << names[g.ins[j]];
            ofs << " " << names[u] << "\n";
            if (g.k == 0) {
                if (g.tt & 1ULL) ofs << "1\n";
            } else {
                int rows = 1 << g.k;
                for (int m = 0; m < rows; ++m) {
                    if ((g.tt >> m) & 1ULL) {
                        for (int j = 0; j < g.k; ++j) ofs << (((m >> j) & 1) ? '1' : '0');
                        ofs << " 1\n";
                    }
                }
            }
        }
        ofs << ".end\n";
        return true;
    }
};

static void trim_lut(int& k, std::array<int, MAX_LUT_K>& ins, uint64_t& tt) {
    for (int i = 0; i < k; ++i) {
        for (int j = i + 1; j < k; ++j) {
            if (ins[i] == ins[j]) {
                uint64_t nt = 0ULL;
                int nk = k - 1, rows = 1 << nk;
                for (int m = 0; m < rows; ++m) {
                    int om = 0, bi = (m >> i) & 1;
                    for (int r = 0, p = 0; r < k; ++r) {
                        int b = (r == j) ? bi : ((m >> (p++)) & 1);
                        if (b) om |= (1 << r);
                    }
                    if ((tt >> om) & 1ULL) nt |= (1ULL << m);
                }
                for (int r = j; r < nk; ++r) ins[r] = ins[r + 1];
                k = nk;
                tt = nt;
                --j;
            }
        }
    }
    for (int j = 0; j < k;) {
        bool dep = false;
        int rows = 1 << k;
        for (int m = 0; m < rows; ++m) {
            if (!(m & (1 << j)) && (((tt >> m) ^ (tt >> (m | (1 << j)))) & 1ULL)) {
                dep = true;
                break;
            }
        }
        if (!dep) {
            uint64_t nt = 0ULL;
            int nk = k - 1, nrows = 1 << nk;
            for (int m = 0; m < nrows; ++m) {
                int om = 0;
                for (int r = 0, p = 0; r < k; ++r) {
                    if (r == j) continue;
                    if ((m >> (p++)) & 1) om |= (1 << r);
                }
                if ((tt >> om) & 1ULL) nt |= (1ULL << m);
            }
            for (int r = j; r < nk; ++r) ins[r] = ins[r + 1];
            k = nk;
            tt = nt;
        } else {
            ++j;
        }
    }
    uint64_t mask = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
    tt &= mask;
}

// ---------------------------------------------------------------------------
// Sound Local TFI-SDC + TFO-ODC Care-Set Extraction
// ---------------------------------------------------------------------------
static void compute_sound_care_sets(
    const Netlist& net,
    const std::vector<int>& w_gates,
    const std::vector<int>& w_pis,
    const std::vector<int>& w_pos,
    const std::vector<std::array<uint8_t, MAX_WIN_N>>& po_tt,
    std::array<uint8_t, MAX_WIN_N>& out_sdc,
    std::vector<std::array<uint8_t, MAX_WIN_N>>& out_care) {

    const int I = static_cast<int>(w_pis.size());
    const int O = static_cast<int>(w_pos.size());
    const int N = 1 << I;

    std::unordered_set<int> W_set(w_gates.begin(), w_gates.end());
    std::unordered_set<int> down_W;
    {
        std::queue<int> q;
        for (int p : w_pos) {
            for (int fo : net.fanouts[p]) {
                if (!W_set.count(fo) && net.has_lut[fo] && !down_W.count(fo)) {
                    down_W.insert(fo);
                    q.push(fo);
                }
            }
        }
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int fo : net.fanouts[u]) {
                if (!W_set.count(fo) && net.has_lut[fo] && !down_W.count(fo)) {
                    down_W.insert(fo);
                    q.push(fo);
                }
            }
        }
    }

    // (1) Exact Sound Local TFI-SDC (up to MAX_TFI_P inputs)
    std::vector<int> cut_E = w_pis;
    std::unordered_set<int> cut_set(cut_E.begin(), cut_E.end());
    std::vector<int> tfi_gates;
    std::unordered_set<int> tfi_set;

    for (int step = 0; step < 16; ++step) {
        int best_u = -1, best_delta = 1000, best_tp = -1;
        for (int u : cut_E) {
            if (!net.has_lut[u] || W_set.count(u) || down_W.count(u) || tfi_set.count(u)) continue;
            const auto& g = net.gates[u];
            bool bad = false;
            int added = 0;
            for (int j = 0; j < g.k; ++j) {
                int f = g.ins[j];
                if (W_set.count(f) || down_W.count(f)) { bad = true; break; }
                if (!cut_set.count(f) && !tfi_set.count(f)) added++;
            }
            if (bad) continue;
            int new_sz = static_cast<int>(cut_E.size()) - 1 + added;
            if (new_sz > MAX_TFI_P) continue;
            int delta = added - 1;
            int tp = net.topo_pos[u];
            if (delta < best_delta || (delta == best_delta && tp > best_tp)) {
                best_delta = delta;
                best_tp = tp;
                best_u = u;
            }
        }
        if (best_u < 0) break;
        cut_set.erase(best_u);
        cut_E.erase(std::remove(cut_E.begin(), cut_E.end(), best_u), cut_E.end());
        tfi_set.insert(best_u);
        tfi_gates.push_back(best_u);
        const auto& g = net.gates[best_u];
        for (int j = 0; j < g.k; ++j) {
            int f = g.ins[j];
            if (!cut_set.count(f) && !tfi_set.count(f)) {
                cut_set.insert(f);
                cut_E.push_back(f);
            }
        }
    }

    if (tfi_gates.empty()) {
        out_sdc.fill(1);
    } else {
        out_sdc.fill(0);
        std::sort(tfi_gates.begin(), tfi_gates.end(), [&](int a, int b) {
            return net.topo_pos[a] < net.topo_pos[b];
        });
        int P = static_cast<int>(cut_E.size());
        int n_rows = 1 << P;
        int n_ch = std::max(1, (n_rows + 63) / 64);

        std::unordered_map<int, int> lmap;
        for (int i = 0; i < P; ++i) lmap[cut_E[i]] = i;
        for (size_t g = 0; g < tfi_gates.size(); ++g) lmap[tfi_gates[g]] = P + static_cast<int>(g);

        int tot_nodes = P + static_cast<int>(tfi_gates.size());
        std::vector<uint64_t> sim(tot_nodes, 0ULL);

        for (int ch = 0; ch < n_ch; ++ch) {
            int base = ch * 64;
            int lim = std::min(64, n_rows - base);
            for (int v = 0; v < P; ++v) {
                uint64_t w = 0ULL;
                for (int b = 0; b < lim; ++b) {
                    if (((base + b) >> v) & 1) w |= (1ULL << b);
                }
                sim[v] = w;
            }
            for (size_t gi = 0; gi < tfi_gates.size(); ++gi) {
                int u = tfi_gates[gi];
                const auto& g = net.gates[u];
                uint64_t fv[MAX_LUT_K];
                for (int j = 0; j < g.k; ++j) fv[j] = sim[lmap[g.ins[j]]];
                sim[P + gi] = eval_lut_1w(g.k, fv, g.tt);
            }
            uint64_t pi_words[MAX_WIN_I];
            for (int i = 0; i < I; ++i) pi_words[i] = sim[lmap[w_pis[i]]];
            for (int b = 0; b < lim; ++b) {
                int x = 0;
                for (int i = 0; i < I; ++i) {
                    if ((pi_words[i] >> b) & 1ULL) x |= (1 << i);
                }
                out_sdc[x] = 1;
            }
        }
    }

    // (2) Exact Sound 1-Hop Local TFO-ODC
    std::unordered_map<int, int> w_local_id;
    for (int i = 0; i < I; ++i) w_local_id[w_pis[i]] = i;
    for (size_t g = 0; g < w_gates.size(); ++g) w_local_id[w_gates[g]] = I + static_cast<int>(g);

    int M = static_cast<int>(w_gates.size());
    int n_ch_w = std::max(1, (N + 63) / 64);
    std::vector<std::array<uint64_t, MAX_CHUNKS>> w_sim(I + M);
    for (int i = 0; i < I; ++i) {
        for (int ch = 0; ch < n_ch_w; ++ch) w_sim[i][ch] = G_BASIS.pi[i][ch];
    }
    for (int g = 0; g < M; ++g) {
        int gw = w_gates[g];
        const auto& gt = net.gates[gw];
        for (int ch = 0; ch < n_ch_w; ++ch) {
            uint64_t fv[MAX_LUT_K];
            for (int j = 0; j < gt.k; ++j) fv[j] = w_sim[w_local_id[gt.ins[j]]][ch];
            w_sim[I + g][ch] = eval_lut_1w(gt.k, fv, gt.tt);
        }
    }

    out_care.assign(O, {});
    for (int j = 0; j < O; ++j) {
        out_care[j] = out_sdc;
        int pw = w_pos[j];
        if (net.is_po[pw]) continue;

        std::vector<int> ext_fos;
        for (int fo : net.fanouts[pw]) {
            if (!W_set.count(fo) && net.has_lut[fo]) ext_fos.push_back(fo);
        }
        if (ext_fos.empty()) { out_care[j].fill(0); continue; }
        if (ext_fos.size() > 4) continue;

        std::vector<int> ext_side;
        std::unordered_map<int, int> ext_side_idx;
        bool too_many_side = false;
        for (int fo : ext_fos) {
            const auto& gt = net.gates[fo];
            for (int pin = 0; pin < gt.k; ++pin) {
                int f = gt.ins[pin];
                if (f == pw || w_local_id.count(f)) continue;
                if (!ext_side_idx.count(f)) {
                    if (ext_side.size() >= 5) { too_many_side = true; break; }
                    ext_side_idx[f] = static_cast<int>(ext_side.size());
                    ext_side.push_back(f);
                }
            }
            if (too_many_side) break;
        }
        if (too_many_side) continue;

        int n_side = static_cast<int>(ext_side.size());
        int n_side_assign = 1 << n_side;

        for (int x = 0; x < N; ++x) {
            if (!out_sdc[x]) continue;
            bool obs = false;
            int ch = x >> 6, bit = x & 63;
            for (int fo : ext_fos) {
                const auto& gt = net.gates[fo];
                int fixed_mask = 0, pw_pins = 0;
                int side_pin_map[MAX_LUT_K];
                for (int pin = 0; pin < gt.k; ++pin) {
                    int f = gt.ins[pin];
                    if (f == pw) {
                        pw_pins |= (1 << pin);
                        side_pin_map[pin] = -2;
                    } else if (w_local_id.count(f)) {
                        int bval = static_cast<int>((w_sim[w_local_id[f]][ch] >> bit) & 1ULL);
                        if (bval) fixed_mask |= (1 << pin);
                        side_pin_map[pin] = -1;
                    } else {
                        side_pin_map[pin] = ext_side_idx[f];
                    }
                }
                int orig_p = po_tt[j][x];
                for (int sa = 0; sa < n_side_assign; ++sa) {
                    int row0 = fixed_mask;
                    for (int pin = 0; pin < gt.k; ++pin) {
                        if (side_pin_map[pin] >= 0 && ((sa >> side_pin_map[pin]) & 1)) {
                            row0 |= (1 << pin);
                        }
                    }
                    int r_orig = orig_p ? (row0 | pw_pins) : row0;
                    int r_flip = orig_p ? row0 : (row0 | pw_pins);
                    if (((gt.tt >> r_orig) & 1ULL) != ((gt.tt >> r_flip) & 1ULL)) {
                        obs = true;
                        break;
                    }
                }
                if (obs) break;
            }
            if (!obs) out_care[j][x] = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// Don't-Care Phase-Gadget Annihilation Optimizer
// ---------------------------------------------------------------------------
static bool fit_affine_on_care(const uint8_t* tt, const uint8_t* care, int I,
                               uint32_t& out_mask, int& out_c0) {
    int N = 1 << I;
    uint32_t basis[MAX_WIN_I + 2];
    std::memset(basis, 0, sizeof(basis));
    int rhs_bit = I + 1;

    for (int x = 0; x < N; ++x) {
        if (!care[x]) continue;
        uint32_t row = (static_cast<uint32_t>(x) << 1) | 1U;
        if (tt[x]) row |= (1U << rhs_bit);
        for (int b = I; b >= 0; --b) {
            if ((row >> b) & 1U) {
                if (basis[b]) row ^= basis[b];
                else { basis[b] = row; row = 0U; break; }
            }
        }
        if (row == (1U << rhs_bit)) return false;
    }
    uint32_t sol = 0U;
    for (int b = 0; b <= I; ++b) {
        if (!basis[b]) continue;
        uint32_t v = (basis[b] >> rhs_bit) & 1U;
        for (int j = 0; j < b; ++j) {
            if (((basis[b] >> j) & 1U) && ((sol >> j) & 1U)) v ^= 1U;
        }
        if (v) sol |= (1U << b);
    }
    out_c0 = static_cast<int>(sol & 1U);
    out_mask = sol >> 1;
    for (int x = 0; x < N; ++x) {
        if (!care[x]) continue;
        int pred = out_c0 ^ (std::popcount(static_cast<unsigned>(x) & out_mask) & 1);
        if (pred != tt[x]) return false;
    }
    return true;
}

static void annihilate_phase_gadgets_dc(
    const uint8_t* orig_tt,
    const uint8_t* care,
    int I,
    std::array<uint8_t, MAX_WIN_N>& best_tt,
    PhasePolyStats& best_st) {

    const int N = 1 << I;
    std::copy(orig_tt, orig_tt + N, best_tt.begin());
    best_st = analyze_phase_poly(best_tt.data(), I);

    std::vector<int> dc_rows;
    dc_rows.reserve(N);
    for (int x = 0; x < N; ++x) {
        if (!care[x]) dc_rows.push_back(x);
    }
    if (dc_rows.empty()) return;

    auto is_better = [](const PhasePolyStats& a, const PhasePolyStats& b) {
        if (a.nnz_gadgets != b.nnz_gadgets) return a.nnz_gadgets < b.nnz_gadgets;
        if (a.q_level != b.q_level) return a.q_level < b.q_level;
        return a.l1_norm + 1e-9 < b.l1_norm;
    };

    auto try_candidate = [&](const std::array<uint8_t, MAX_WIN_N>& cand) {
        PhasePolyStats st = analyze_phase_poly(cand.data(), I);
        if (is_better(st, best_st)) {
            best_tt = cand;
            best_st = st;
        }
    };

    // Pass 1: Constant / Affine exact annihilation (q <= 1, <= 1 gadget)
    {
        uint32_t amask = 0U;
        int ac0 = 0;
        if (fit_affine_on_care(orig_tt, care, I, amask, ac0)) {
            std::array<uint8_t, MAX_WIN_N> cand{};
            for (int x = 0; x < N; ++x) {
                cand[x] = static_cast<uint8_t>(ac0 ^ (std::popcount(static_cast<unsigned>(x) & amask) & 1));
            }
            try_candidate(cand);
            if (best_st.nnz_gadgets <= 1) return;
        }
    }

    // Pass 2: Inessential variable elimination modulo care-set (eliminates 50% of gadgets per variable!)
    std::array<uint8_t, MAX_WIN_N> sym_tt = best_tt;
    std::array<uint8_t, MAX_WIN_N> sym_care{};
    std::copy(care, care + N, sym_care.begin());
    for (int v = 0; v < I; ++v) {
        int bit = 1 << v;
        bool elim = true;
        for (int x = 0; x < N; ++x) {
            if (x & bit) continue;
            if (sym_care[x] && sym_care[x | bit] && sym_tt[x] != sym_tt[x | bit]) {
                elim = false;
                break;
            }
        }
        if (elim) {
            for (int x = 0; x < N; ++x) {
                if (x & bit) continue;
                int x1 = x | bit;
                if (sym_care[x] && !sym_care[x1]) { sym_tt[x1] = sym_tt[x]; sym_care[x1] = 1; }
                else if (!sym_care[x] && sym_care[x1]) { sym_tt[x] = sym_tt[x1]; sym_care[x] = 1; }
                else if (!sym_care[x] && !sym_care[x1]) { sym_tt[x1] = sym_tt[x]; }
            }
        }
    }
    try_candidate(sym_tt);

    // Pass 3: Pairwise XOR-symmetry annihilation (f(x) == f(x ^ e_i ^ e_j) on care)
    for (int i = 0; i < I; ++i) {
        for (int j = i + 1; j < I; ++j) {
            int mask = (1 << i) | (1 << j);
            bool ok = true;
            for (int x = 0; x < N; ++x) {
                int xp = x ^ mask;
                if (xp < x) continue;
                if (sym_care[x] && sym_care[xp] && sym_tt[x] != sym_tt[xp]) { ok = false; break; }
            }
            if (ok) {
                for (int x = 0; x < N; ++x) {
                    int xp = x ^ mask;
                    if (xp < x) continue;
                    if (sym_care[x] && !sym_care[xp]) { sym_tt[xp] = sym_tt[x]; sym_care[xp] = 1; }
                    else if (!sym_care[x] && sym_care[xp]) { sym_tt[x] = sym_tt[xp]; sym_care[x] = 1; }
                    else if (!sym_care[x] && !sym_care[xp]) { sym_tt[xp] = sym_tt[x]; }
                }
            }
        }
    }
    try_candidate(sym_tt);

    // Pass 4: Iterative Hard-Thresholding + Top-K Sparse Walsh Projections
    static const int topk_targets[4] = {4, 8, 16, 32};
    for (int mode = 0; mode < 6; ++mode) {
        std::array<uint8_t, MAX_WIN_N> cur = (mode == 0) ? best_tt : sym_tt;
        if (mode == 2) {
            for (int x : dc_rows) cur[x] = 0;
            try_candidate(cur);
        } else if (mode == 3) {
            for (int x : dc_rows) cur[x] = 1;
            try_candidate(cur);
        }
        double frac = (mode == 0) ? 0.25 : ((mode == 1) ? 0.12 : 0.30);
        int keep_k = (mode >= 2) ? topk_targets[mode - 2] : 0;

        for (int it = 0; it < 10; ++it) {
            int32_t w[MAX_WIN_N];
            for (int r = 0; r < N; ++r) w[r] = cur[r] ? -1 : 1;
            fwht_i32(w, N);

            if (keep_k > 0 && keep_k < N) {
                int32_t mags[MAX_WIN_N];
                for (int s = 0; s < N; ++s) mags[s] = std::abs(w[s]);
                std::nth_element(mags, mags + (N - keep_k), mags + N);
                int32_t thr = mags[N - keep_k];
                for (int s = 0; s < N; ++s) if (std::abs(w[s]) < thr) w[s] = 0;
            } else {
                int32_t max_w = 0;
                for (int s = 0; s < N; ++s) max_w = std::max(max_w, std::abs(w[s]));
                int32_t thr = static_cast<int32_t>(std::round(static_cast<double>(max_w) * frac));
                for (int s = 0; s < N; ++s) if (std::abs(w[s]) < thr) w[s] = 0;
                frac *= 0.82;
            }

            fwht_i32(w, N);
            bool changed = false;
            for (int x : dc_rows) {
                uint8_t nb = (w[x] < 0) ? 1 : 0;
                if (nb != cur[x]) { cur[x] = nb; changed = true; }
            }
            try_candidate(cur);
            if (!changed) break;
        }
    }

    // Pass 5: Fast O(N) incremental single-bit DC flip descent (works for any n_dc <= 1024)
    {
        std::array<uint8_t, MAX_WIN_N> cur = best_tt;
        std::array<int32_t, MAX_WIN_N> w = best_st.walsh;
        int cur_nnz = best_st.nnz_gadgets;
        int64_t cur_l1_int = 0;
        for (int s = 0; s < N; ++s) cur_l1_int += std::abs(w[s]);

        int max_passes = (dc_rows.size() <= 256) ? 3 : 1;
        for (int pass = 0; pass < max_passes; ++pass) {
            bool improved = false;
            for (int x : dc_rows) {
                int32_t delta = cur[x] ? 2 : -2; // flipping 1->0 changes (-1)->(+1), +2; 0->1 changes (+1)->(-1), -2
                int new_nnz = 0;
                int64_t new_l1 = 0;
                for (int s = 0; s < N; ++s) {
                    int32_t sgn = (std::popcount(static_cast<unsigned>(x & s)) & 1) ? -delta : delta;
                    int32_t nv = w[s] + sgn;
                    if (s > 0 && nv != 0) new_nnz++;
                    new_l1 += (nv < 0) ? -nv : nv;
                }
                if (new_nnz < cur_nnz || (new_nnz == cur_nnz && new_l1 < cur_l1_int)) {
                    cur[x] ^= 1;
                    for (int s = 0; s < N; ++s) {
                        int32_t sgn = (std::popcount(static_cast<unsigned>(x & s)) & 1) ? -delta : delta;
                        w[s] += sgn;
                    }
                    cur_nnz = new_nnz;
                    cur_l1_int = new_l1;
                    improved = true;
                }
            }
            if (!improved) break;
        }
        try_candidate(cur);
    }
}

// ---------------------------------------------------------------------------
// Re-Extraction Synthesis Engines (gflow / Phase-Guided / DC-Aware LUT-6)
// ---------------------------------------------------------------------------
struct SynthResult {
    bool valid = false;
    std::string method;
    std::vector<LutGate> gates;
    std::vector<int> po_wires;
    int real_luts = 999;
};

static int count_synth_real_luts(const SynthResult& sr) {
    int c = 0;
    for (const auto& g : sr.gates) if (g.k >= 2) c++;
    return c;
}

static bool verify_synth(const SynthResult& sr, int I, int O,
                         const std::vector<std::array<uint8_t, MAX_WIN_N>>& orig_po,
                         const std::vector<std::array<uint8_t, MAX_WIN_N>>& care) {
    if (!sr.valid || static_cast<int>(sr.po_wires.size()) != O) return false;
    int G = static_cast<int>(sr.gates.size());
    int N = 1 << I;
    int n_ch = std::max(1, (N + 63) / 64);
    std::vector<std::array<uint64_t, MAX_CHUNKS>> sim(I + G);
    for (int i = 0; i < I; ++i) {
        for (int ch = 0; ch < n_ch; ++ch) sim[i][ch] = G_BASIS.pi[i][ch];
    }
    for (int g = 0; g < G; ++g) {
        const auto& gt = sr.gates[g];
        if (gt.k < 0 || gt.k > MAX_LUT_K) return false;
        for (int j = 0; j < gt.k; ++j) {
            if (gt.ins[j] < 0 || gt.ins[j] >= I + g) return false;
        }
        for (int ch = 0; ch < n_ch; ++ch) {
            uint64_t fv[MAX_LUT_K];
            for (int j = 0; j < gt.k; ++j) fv[j] = sim[gt.ins[j]][ch];
            sim[I + g][ch] = eval_lut_1w(gt.k, fv, gt.tt);
        }
    }
    for (int j = 0; j < O; ++j) {
        int pw = sr.po_wires[j];
        if (pw < 0 || pw >= I + G) return false;
        for (int x = 0; x < N; ++x) {
            if (!care[j][x]) continue;
            uint8_t b = static_cast<uint8_t>((sim[pw][x >> 6] >> (x & 63)) & 1ULL);
            if (b != orig_po[j][x]) return false;
        }
    }
    return true;
}

static int emit_xor_tree(uint32_t mask, int I, std::vector<LutGate>& gates,
                         std::unordered_map<uint32_t, int>& parity_cache) {
    auto it = parity_cache.find(mask);
    if (it != parity_cache.end()) return it->second;
    std::vector<int> vars;
    for (int i = 0; i < I; ++i) if ((mask >> i) & 1U) vars.push_back(i);
    if (vars.empty()) {
        LutGate g; g.k = 0; g.tt = 0ULL;
        int id = I + static_cast<int>(gates.size());
        gates.push_back(g);
        return parity_cache[mask] = id;
    }
    if (vars.size() == 1) return parity_cache[mask] = vars[0];
    while (vars.size() > 1) {
        std::vector<int> nxt;
        for (size_t pos = 0; pos < vars.size(); pos += 6) {
            int k = static_cast<int>(std::min<size_t>(6, vars.size() - pos));
            if (k == 1) { nxt.push_back(vars[pos]); continue; }
            LutGate g;
            g.k = k;
            g.tt = 0ULL;
            for (int j = 0; j < k; ++j) g.ins[j] = vars[pos + j];
            int rows = 1 << k;
            for (int m = 0; m < rows; ++m) {
                if (std::popcount(static_cast<unsigned>(m)) & 1) g.tt |= (1ULL << m);
            }
            int id = I + static_cast<int>(gates.size());
            gates.push_back(g);
            nxt.push_back(id);
        }
        vars.swap(nxt);
    }
    return parity_cache[mask] = vars[0];
}

// Re-Extractor 1: Exact ZH Phase-Subspace Linear Compression (gflow Affine Basis + Core LUT)
static SynthResult synth_phase_subspace(
    int I, int O,
    const std::vector<std::array<uint8_t, MAX_WIN_N>>& tts,
    const std::vector<PhasePolyStats>& stats) {

    SynthResult sr;
    sr.method = "zh_phase_subspace";
    const int N = 1 << I;

    uint32_t rref[MAX_WIN_I];
    std::memset(rref, 0, sizeof(rref));
    for (int j = 0; j < O; ++j) {
        for (int s = 1; s < N; ++s) {
            if (stats[j].walsh[s] == 0) continue;
            uint32_t v = static_cast<uint32_t>(s);
            for (int b = I - 1; b >= 0; --b) {
                if ((v >> b) & 1U) {
                    if (rref[b]) v ^= rref[b];
                    else { rref[b] = v; break; }
                }
            }
        }
    }
    for (int b = 0; b < I; ++b) {
        if (!rref[b]) continue;
        for (int h = b + 1; h < I; ++h) {
            if (rref[h] && ((rref[h] >> b) & 1U)) rref[h] ^= rref[b];
        }
    }
    std::vector<uint32_t> basis;
    for (int b = 0; b < I; ++b) if (rref[b]) basis.push_back(rref[b]);
    for (int iter = 0; iter < 3; ++iter) {
        bool chg = false;
        for (size_t a = 0; a < basis.size(); ++a) {
            for (size_t b = 0; b < basis.size(); ++b) {
                if (a == b) continue;
                uint32_t cand = basis[a] ^ basis[b];
                if (std::popcount(cand) < std::popcount(basis[a])) { basis[a] = cand; chg = true; }
            }
        }
        if (!chg) break;
    }

    int r = static_cast<int>(basis.size());
    if (r > MAX_LUT_K) return sr;

    std::unordered_map<uint32_t, int> pcache;
    std::vector<int> basis_wires(r);
    for (int b = 0; b < r; ++b) basis_wires[b] = emit_xor_tree(basis[b], I, sr.gates, pcache);

    sr.po_wires.resize(O);
    for (int j = 0; j < O; ++j) {
        uint64_t core_tt = 0ULL;
        std::array<uint8_t, 64> seen{};
        for (int x = 0; x < N; ++x) {
            int y = 0;
            for (int b = 0; b < r; ++b) {
                if (std::popcount(static_cast<unsigned>(x) & basis[b]) & 1) y |= (1 << b);
            }
            if (!seen[y]) {
                seen[y] = 1;
                if (tts[j][x]) core_tt |= (1ULL << y);
            } else if (static_cast<uint8_t>((core_tt >> y) & 1ULL) != tts[j][x]) {
                return SynthResult{};
            }
        }
        LutGate g;
        g.k = r;
        for (int b = 0; b < r; ++b) g.ins[b] = basis_wires[b];
        g.tt = core_tt;
        trim_lut(g.k, g.ins, g.tt);
        if (g.k == 1 && g.tt == 2ULL) sr.po_wires[j] = g.ins[0];
        else {
            int id = I + static_cast<int>(sr.gates.size());
            sr.gates.push_back(g);
            sr.po_wires[j] = id;
        }
    }
    sr.valid = true;
    sr.real_luts = count_synth_real_luts(sr);
    return sr;
}

// Re-Extractor 2: Exact Non-Disjoint 1-LUT / 2-LUT (DC-aware bipartite!) / 3-LUT Synthesis (O=1)
static SynthResult synth_exact_123_lut(int I, const uint8_t* tt, const uint8_t* care, int max_luts) {
    SynthResult sr;
    const int N = 1 << I;

    // Identify essential variables (respecting care when provided)
    std::vector<int> ess;
    for (int v = 0; v < I; ++v) {
        int bit = 1 << v;
        bool dep = false;
        for (int x = 0; x < N; ++x) {
            if (x & bit) continue;
            if ((!care || (care[x] && care[x | bit])) && tt[x] != tt[x | bit]) {
                dep = true;
                break;
            }
        }
        if (dep) ess.push_back(v);
    }
    int k_ess = static_cast<int>(ess.size());
    int N_e = 1 << k_ess;
    std::vector<uint8_t> ett(N_e, 0), ecare(N_e, 0);
    if (!care) {
        for (int m = 0; m < N_e; ++m) {
            int x = 0;
            for (int j = 0; j < k_ess; ++j) if ((m >> j) & 1) x |= (1 << ess[j]);
            ett[m] = tt[x];
            ecare[m] = 1;
        }
    } else {
        // Project over dropped variables (guaranteed consistent because dropped vars are inessential on care)
        for (int x = 0; x < N; ++x) {
            if (!care[x]) continue;
            int m = 0;
            for (int j = 0; j < k_ess; ++j) if ((x >> ess[j]) & 1) m |= (1 << j);
            if (!ecare[m]) { ecare[m] = 1; ett[m] = tt[x]; }
            else if (ett[m] != tt[x]) {
                // Fallback: keep all I variables if projection conflicted across multi-var drops
                ess.resize(I);
                std::iota(ess.begin(), ess.end(), 0);
                k_ess = I; N_e = N;
                ett.assign(tt, tt + N);
                ecare.assign(care, care + N);
                break;
            }
        }
    }

    if (k_ess <= 6) {
        LutGate g;
        g.k = k_ess;
        g.tt = 0ULL;
        for (int j = 0; j < k_ess; ++j) g.ins[j] = ess[j];
        for (int m = 0; m < N_e; ++m) if (ecare[m] && ett[m]) g.tt |= (1ULL << m);
        trim_lut(g.k, g.ins, g.tt);
        sr.method = "zh_exact_1lut";
        if (g.k == 1 && g.tt == 2ULL) sr.po_wires = {g.ins[0]};
        else { sr.gates.push_back(g); sr.po_wires = {I}; }
        sr.valid = true;
        sr.real_luts = count_synth_real_luts(sr);
        return sr;
    }

    if (max_luts < 2 || k_ess > 10) return sr;

    bool has_dc = false;
    for (int m = 0; m < N_e; ++m) if (!ecare[m]) { has_dc = true; break; }

    int full_mask = (1 << k_ess) - 1;
    int min_b = k_ess - 5;
    int max_b = std::min(6, k_ess - 1);

    // Exhaustive Non-Disjoint 2-LUT Ashenhurst-Curtis (exact bipartite 2-coloring when has_dc!)
    for (int bmask = 1; bmask < full_mask; ++bmask) {
        int nb = std::popcount(static_cast<unsigned>(bmask));
        if (nb < min_b || nb > max_b) continue;
        int f_req = full_mask ^ bmask;
        int nf_req = std::popcount(static_cast<unsigned>(f_req));
        int max_ov = 5 - nf_req;
        if (max_ov < 0) continue;

        for (int smask = bmask; ; smask = (smask - 1) & bmask) {
            int ns = std::popcount(static_cast<unsigned>(smask));
            if (ns <= max_ov) {
                int fmask = f_req | smask;
                int b_only = bmask ^ smask;
                int f_only = f_req;
                int n_bo = std::popcount(static_cast<unsigned>(b_only));
                int n_fo = std::popcount(static_cast<unsigned>(f_only));
                int n_s  = ns;

                int bo_v[6], fo_v[5], s_v[5], b_v[6], f_v[5];
                int ib = 0, ifo = 0, is = 0, ib_all = 0, if_all = 0;
                for (int v = 0; v < k_ess; ++v) {
                    if ((b_only >> v) & 1) bo_v[ib++] = v;
                    if ((f_only >> v) & 1) fo_v[ifo++] = v;
                    if ((smask >> v) & 1)  s_v[is++] = v;
                    if ((bmask >> v) & 1)  b_v[ib_all++] = v;
                    if ((fmask >> v) & 1)  f_v[if_all++] = v;
                }

                bool ok = true;
                uint64_t h_tt = 0ULL, g_tt = 0ULL;
                int rows_s = 1 << n_s;
                int rows_bo = 1 << n_bo;
                int rows_fo = 1 << n_fo;

                for (int sv = 0; sv < rows_s && ok; ++sv) {
                    int base_s = 0;
                    for (int j = 0; j < n_s; ++j) if ((sv >> j) & 1) base_s |= (1 << s_v[j]);

                    if (!has_dc) {
                        uint32_t pat0 = 0xFFFFFFFFU, pat1 = 0xFFFFFFFFU;
                        for (int bv = 0; bv < rows_bo; ++bv) {
                            int base_sb = base_s;
                            for (int j = 0; j < n_bo; ++j) if ((bv >> j) & 1) base_sb |= (1 << bo_v[j]);
                            uint32_t row_pat = 0U;
                            for (int fv = 0; fv < rows_fo; ++fv) {
                                int idx = base_sb;
                                for (int j = 0; j < n_fo; ++j) if ((fv >> j) & 1) idx |= (1 << fo_v[j]);
                                if (ett[idx]) row_pat |= (1U << fv);
                            }
                            int code = 0;
                            if (pat0 == 0xFFFFFFFFU || row_pat == pat0) { pat0 = row_pat; code = 0; }
                            else if (pat1 == 0xFFFFFFFFU || row_pat == pat1) { pat1 = row_pat; code = 1; }
                            else { ok = false; break; }
                            if (code) {
                                int b_idx = 0;
                                for (int j = 0; j < nb; ++j) if ((base_sb >> b_v[j]) & 1) b_idx |= (1 << j);
                                h_tt |= (1ULL << b_idx);
                            }
                        }
                        if (!ok) break;
                        if (pat1 == 0xFFFFFFFFU) pat1 = pat0;
                        for (int fv = 0; fv < rows_fo; ++fv) {
                            int f_assign = base_s;
                            for (int j = 0; j < n_fo; ++j) if ((fv >> j) & 1) f_assign |= (1 << fo_v[j]);
                            int f_idx = 0;
                            for (int j = 0; j < if_all; ++j) if ((f_assign >> f_v[j]) & 1) f_idx |= (1 << j);
                            if ((pat0 >> fv) & 1U) g_tt |= (1ULL << (f_idx << 1));
                            if ((pat1 >> fv) & 1U) g_tt |= (1ULL << ((f_idx << 1) | 1));
                        }
                    } else {
                        // Exact DC-aware bipartite 2-coloring of row conflict graph!
                        uint32_t rval[64], rcare[64];
                        int b_indices[64];
                        for (int bv = 0; bv < rows_bo; ++bv) {
                            int base_sb = base_s;
                            for (int j = 0; j < n_bo; ++j) if ((bv >> j) & 1) base_sb |= (1 << bo_v[j]);
                            uint32_t vp = 0U, cp = 0U;
                            for (int fv = 0; fv < rows_fo; ++fv) {
                                int idx = base_sb;
                                for (int j = 0; j < n_fo; ++j) if ((fv >> j) & 1) idx |= (1 << fo_v[j]);
                                if (ecare[idx]) {
                                    cp |= (1U << fv);
                                    if (ett[idx]) vp |= (1U << fv);
                                }
                            }
                            rval[bv] = vp;
                            rcare[bv] = cp;
                            int b_idx = 0;
                            for (int j = 0; j < nb; ++j) if ((base_sb >> b_v[j]) & 1) b_idx |= (1 << j);
                            b_indices[bv] = b_idx;
                        }
                        int8_t col[64];
                        std::memset(col, -1, static_cast<size_t>(rows_bo));
                        int qbuf[64];
                        for (int st = 0; st < rows_bo && ok; ++st) {
                            if (col[st] >= 0) continue;
                            col[st] = 0;
                            int qh = 0, qt = 0;
                            qbuf[qt++] = st;
                            while (qh < qt && ok) {
                                int u = qbuf[qh++];
                                for (int v = 0; v < rows_bo; ++v) {
                                    if (v == u) continue;
                                    if (((rval[u] ^ rval[v]) & rcare[u] & rcare[v]) != 0U) {
                                        if (col[v] < 0) {
                                            col[v] = static_cast<int8_t>(col[u] ^ 1);
                                            qbuf[qt++] = v;
                                        } else if (col[v] == col[u]) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if (!ok) break;
                        uint32_t pat0 = 0U, pat1 = 0U;
                        for (int bv = 0; bv < rows_bo; ++bv) {
                            if (col[bv] == 0) pat0 |= (rval[bv] & rcare[bv]);
                            else {
                                pat1 |= (rval[bv] & rcare[bv]);
                                h_tt |= (1ULL << b_indices[bv]);
                            }
                        }
                        for (int fv = 0; fv < rows_fo; ++fv) {
                            int f_assign = base_s;
                            for (int j = 0; j < n_fo; ++j) if ((fv >> j) & 1) f_assign |= (1 << fo_v[j]);
                            int f_idx = 0;
                            for (int j = 0; j < if_all; ++j) if ((f_assign >> f_v[j]) & 1) f_idx |= (1 << j);
                            if ((pat0 >> fv) & 1U) g_tt |= (1ULL << (f_idx << 1));
                            if ((pat1 >> fv) & 1U) g_tt |= (1ULL << ((f_idx << 1) | 1));
                        }
                    }
                }
                if (ok) {
                    LutGate gh, gg;
                    gh.k = nb; gh.tt = h_tt;
                    for (int j = 0; j < nb; ++j) gh.ins[j] = ess[b_v[j]];
                    trim_lut(gh.k, gh.ins, gh.tt);
                    gg.k = 1 + if_all; gg.tt = g_tt;
                    gg.ins[0] = I;
                    for (int j = 0; j < if_all; ++j) gg.ins[1 + j] = ess[f_v[j]];
                    trim_lut(gg.k, gg.ins, gg.tt);
                    sr.method = has_dc ? "zh_dc_bipartite_2lut" : "zh_exact_2lut";
                    sr.gates = {gh, gg};
                    sr.po_wires = {I + 1};
                    sr.valid = true;
                    sr.real_luts = count_synth_real_luts(sr);
                    return sr;
                }
            }
            if (smask == 0) break;
        }
    }

    if (max_luts < 3) return sr;

    // Exhaustive Non-Disjoint 3-LUT Decomposition: f(x) = G(H1(B), H2(B), F)
    int min_b3 = std::max(2, k_ess - 4);
    int max_b3 = std::min(6, k_ess - 1);
    for (int bmask = 1; bmask < full_mask; ++bmask) {
        int nb = std::popcount(static_cast<unsigned>(bmask));
        if (nb < min_b3 || nb > max_b3) continue;
        int f_req = full_mask ^ bmask;
        int nf_req = std::popcount(static_cast<unsigned>(f_req));
        int max_ov = 4 - nf_req;
        if (max_ov < 0) continue;

        for (int smask = bmask; ; smask = (smask - 1) & bmask) {
            int ns = std::popcount(static_cast<unsigned>(smask));
            if (ns <= max_ov) {
                int fmask = f_req | smask;
                int b_only = bmask ^ smask;
                int f_only = f_req;
                int n_bo = std::popcount(static_cast<unsigned>(b_only));
                int n_fo = std::popcount(static_cast<unsigned>(f_only));
                int n_s  = ns;

                int bo_v[6], fo_v[4], s_v[4], b_v[6], f_v[4];
                int ib = 0, ifo = 0, is = 0, ib_all = 0, if_all = 0;
                for (int v = 0; v < k_ess; ++v) {
                    if ((b_only >> v) & 1) bo_v[ib++] = v;
                    if ((f_only >> v) & 1) fo_v[ifo++] = v;
                    if ((smask >> v) & 1)  s_v[is++] = v;
                    if ((bmask >> v) & 1)  b_v[ib_all++] = v;
                    if ((fmask >> v) & 1)  f_v[if_all++] = v;
                }

                bool ok = true;
                uint64_t h1_tt = 0ULL, h2_tt = 0ULL, g_tt = 0ULL;
                int rows_s = 1 << n_s;
                int rows_bo = 1 << n_bo;
                int rows_fo = 1 << n_fo;

                for (int sv = 0; sv < rows_s && ok; ++sv) {
                    int base_s = 0;
                    for (int j = 0; j < n_s; ++j) if ((sv >> j) & 1) base_s |= (1 << s_v[j]);
                    uint32_t pats[4], pcare[4];
                    int n_pat = 0;
                    for (int bv = 0; bv < rows_bo; ++bv) {
                        int base_sb = base_s;
                        for (int j = 0; j < n_bo; ++j) if ((bv >> j) & 1) base_sb |= (1 << bo_v[j]);
                        uint32_t row_pat = 0U, row_care = 0U;
                        for (int fv = 0; fv < rows_fo; ++fv) {
                            int idx = base_sb;
                            for (int j = 0; j < n_fo; ++j) if ((fv >> j) & 1) idx |= (1 << fo_v[j]);
                            if (!has_dc || ecare[idx]) {
                                row_care |= (1U << fv);
                                if (ett[idx]) row_pat |= (1U << fv);
                            }
                        }
                        int code = -1;
                        for (int c = 0; c < n_pat; ++c) {
                            if (((pats[c] ^ row_pat) & pcare[c] & row_care) == 0U) {
                                code = c;
                                pats[c] |= (row_pat & row_care);
                                pcare[c] |= row_care;
                                break;
                            }
                        }
                        if (code < 0) {
                            if (n_pat >= 4) { ok = false; break; }
                            code = n_pat;
                            pats[n_pat] = row_pat;
                            pcare[n_pat] = row_care;
                            n_pat++;
                        }
                        int b_idx = 0;
                        for (int j = 0; j < nb; ++j) if ((base_sb >> b_v[j]) & 1) b_idx |= (1 << j);
                        if (code & 1) h1_tt |= (1ULL << b_idx);
                        if (code & 2) h2_tt |= (1ULL << b_idx);
                    }
                    if (!ok) break;
                    while (n_pat < 4) { pats[n_pat] = pats[0]; n_pat++; }
                    for (int fv = 0; fv < rows_fo; ++fv) {
                        int f_assign = base_s;
                        for (int j = 0; j < n_fo; ++j) if ((fv >> j) & 1) f_assign |= (1 << fo_v[j]);
                        int f_idx = 0;
                        for (int j = 0; j < if_all; ++j) if ((f_assign >> f_v[j]) & 1) f_idx |= (1 << j);
                        for (int code = 0; code < 4; ++code) {
                            if ((pats[code] >> fv) & 1U) {
                                g_tt |= (1ULL << ((f_idx << 2) | code));
                            }
                        }
                    }
                }
                if (ok) {
                    LutGate gh1, gh2, gg;
                    gh1.k = nb; gh1.tt = h1_tt;
                    gh2.k = nb; gh2.tt = h2_tt;
                    for (int j = 0; j < nb; ++j) { gh1.ins[j] = ess[b_v[j]]; gh2.ins[j] = ess[b_v[j]]; }
                    trim_lut(gh1.k, gh1.ins, gh1.tt);
                    trim_lut(gh2.k, gh2.ins, gh2.tt);
                    gg.k = 2 + if_all; gg.tt = g_tt;
                    gg.ins[0] = I;
                    gg.ins[1] = I + 1;
                    for (int j = 0; j < if_all; ++j) gg.ins[2 + j] = ess[f_v[j]];
                    trim_lut(gg.k, gg.ins, gg.tt);
                    sr.method = has_dc ? "zh_dc_3lut" : "zh_exact_3lut";
                    sr.gates = {gh1, gh2, gg};
                    sr.po_wires = {I + 2};
                    sr.valid = true;
                    sr.real_luts = count_synth_real_luts(sr);
                    return sr;
                }
            }
            if (smask == 0) break;
        }
    }
    return sr;
}

// Re-Extractor 3: ZH Phase-Gadget Parity Peeling (gflow: peel dominant parity z = XOR(T) into 1 XOR LUT
// + recursively synthesize residual into <= 3 LUTs -> up to 4 LUTs for M=5..6!)
static SynthResult synth_phase_parity_peel(int I, const uint8_t* tt, const uint8_t* care,
                                           const PhasePolyStats& st, int max_luts) {
    SynthResult best;
    if (max_luts < 2 || I <= 6) return best;
    const int N = 1 << I;

    std::vector<std::pair<int32_t, int>> cands;
    for (int s = 1; s < N; ++s) {
        if (st.walsh[s] == 0) continue;
        int pop = std::popcount(static_cast<unsigned>(s));
        if (pop >= 2 && pop <= 6) cands.push_back({std::abs(st.walsh[s]), s});
    }
    std::sort(cands.begin(), cands.end(), [](auto a, auto b) { return a.first > b.first; });
    if (cands.size() > 8) cands.resize(8);

    for (auto [mag, smask] : cands) {
        (void)mag;
        for (int p = 0; p < I; ++p) {
            if (!((smask >> p) & 1)) continue;
            int rest = smask ^ (1 << p);
            std::array<uint8_t, MAX_WIN_N> ntt{}, ncare{};
            for (int xp = 0; xp < N; ++xp) {
                int par_rest = std::popcount(static_cast<unsigned>(xp & rest)) & 1;
                int orig_x = par_rest ? (xp ^ (1 << p)) : xp;
                ntt[xp] = tt[orig_x];
                ncare[xp] = care ? care[orig_x] : 1;
            }
            int sub_cap = std::min(3, max_luts - 1);
            SynthResult sub = synth_exact_123_lut(I, ntt.data(), care ? ncare.data() : nullptr, sub_cap);
            if (sub.valid && sub.real_luts + 1 <= max_luts) {
                LutGate gz;
                gz.k = 0; gz.tt = 0ULL;
                for (int v = 0; v < I; ++v) if ((smask >> v) & 1) gz.ins[gz.k++] = v;
                int rows = 1 << gz.k;
                for (int m = 0; m < rows; ++m) {
                    if (std::popcount(static_cast<unsigned>(m)) & 1) gz.tt |= (1ULL << m);
                }
                SynthResult cand;
                cand.method = "zh_parity_peel";
                cand.gates.push_back(gz);
                auto remap = [&](int w) -> int {
                    if (w == p) return I;
                    if (w >= I) return w + 1;
                    return w;
                };
                for (auto g : sub.gates) {
                    for (int j = 0; j < g.k; ++j) g.ins[j] = remap(g.ins[j]);
                    cand.gates.push_back(g);
                }
                cand.po_wires = {remap(sub.po_wires[0])};
                cand.valid = true;
                cand.real_luts = count_synth_real_luts(cand);
                if (!best.valid || cand.real_luts < best.real_luts) best = std::move(cand);
                break;
            }
        }
    }
    return best;
}

// Re-Extractor 4: Joint O=2 Shared-Bound-Set 3-LUT Synthesis:
// f0(x) = G0(H(B), F), f1(x) = G1(H(B), F) with shared H(B) (|B|<=6, |F|<=5) -> 3 LUTs!
static SynthResult synth_joint_o2_shared_3lut(
    int I,
    const uint8_t* tt0, const uint8_t* tt1,
    const uint8_t* care0, const uint8_t* care1) {

    SynthResult sr;
    if (I < 2 || I > 10) return sr;
    int full_mask = (1 << I) - 1;
    int min_b = std::max(2, I - 5);
    int max_b = std::min(6, I - 1);

    for (int bmask = 1; bmask < full_mask; ++bmask) {
        int nb = std::popcount(static_cast<unsigned>(bmask));
        if (nb < min_b || nb > max_b) continue;
        int f_req = full_mask ^ bmask;
        int nf_req = std::popcount(static_cast<unsigned>(f_req));
        int max_ov = 5 - nf_req;
        if (max_ov < 0) continue;

        for (int smask = bmask; ; smask = (smask - 1) & bmask) {
            int ns = std::popcount(static_cast<unsigned>(smask));
            if (ns <= max_ov) {
                int fmask = f_req | smask;
                int b_only = bmask ^ smask;
                int f_only = f_req;
                int n_bo = std::popcount(static_cast<unsigned>(b_only));
                int n_fo = std::popcount(static_cast<unsigned>(f_only));
                int n_s = ns;

                int bo_v[6], fo_v[5], s_v[5], b_v[6], f_v[5];
                int ib = 0, ifo = 0, is = 0, ib_all = 0, if_all = 0;
                for (int v = 0; v < I; ++v) {
                    if ((b_only >> v) & 1) bo_v[ib++] = v;
                    if ((f_only >> v) & 1) fo_v[ifo++] = v;
                    if ((smask >> v) & 1)  s_v[is++] = v;
                    if ((bmask >> v) & 1)  b_v[ib_all++] = v;
                    if ((fmask >> v) & 1)  f_v[if_all++] = v;
                }

                bool ok = true;
                uint64_t h_tt = 0ULL, g0_tt = 0ULL, g1_tt = 0ULL;
                int rows_s = 1 << n_s;
                int rows_bo = 1 << n_bo;
                int rows_fo = 1 << n_fo;

                for (int sv = 0; sv < rows_s && ok; ++sv) {
                    int base_s = 0;
                    for (int j = 0; j < n_s; ++j) if ((sv >> j) & 1) base_s |= (1 << s_v[j]);

                    uint64_t rval[64], rcare[64];
                    int b_indices[64];
                    for (int bv = 0; bv < rows_bo; ++bv) {
                        int base_sb = base_s;
                        for (int j = 0; j < n_bo; ++j) if ((bv >> j) & 1) base_sb |= (1 << bo_v[j]);
                        uint64_t vp = 0ULL, cp = 0ULL;
                        for (int fv = 0; fv < rows_fo; ++fv) {
                            int idx = base_sb;
                            for (int j = 0; j < n_fo; ++j) if ((fv >> j) & 1) idx |= (1 << fo_v[j]);
                            if (!care0 || care0[idx]) {
                                cp |= (1ULL << fv);
                                if (tt0[idx]) vp |= (1ULL << fv);
                            }
                            if (!care1 || care1[idx]) {
                                cp |= (1ULL << (32 + fv));
                                if (tt1[idx]) vp |= (1ULL << (32 + fv));
                            }
                        }
                        rval[bv] = vp;
                        rcare[bv] = cp;
                        int b_idx = 0;
                        for (int j = 0; j < nb; ++j) if ((base_sb >> b_v[j]) & 1) b_idx |= (1 << j);
                        b_indices[bv] = b_idx;
                    }
                    int8_t col[64];
                    std::memset(col, -1, static_cast<size_t>(rows_bo));
                    int qbuf[64];
                    for (int st = 0; st < rows_bo && ok; ++st) {
                        if (col[st] >= 0) continue;
                        col[st] = 0;
                        int qh = 0, qt = 0;
                        qbuf[qt++] = st;
                        while (qh < qt && ok) {
                            int u = qbuf[qh++];
                            for (int v = 0; v < rows_bo; ++v) {
                                if (v == u) continue;
                                if (((rval[u] ^ rval[v]) & rcare[u] & rcare[v]) != 0ULL) {
                                    if (col[v] < 0) {
                                        col[v] = static_cast<int8_t>(col[u] ^ 1);
                                        qbuf[qt++] = v;
                                    } else if (col[v] == col[u]) {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (!ok) break;
                    uint64_t pat0 = 0ULL, pat1 = 0ULL;
                    for (int bv = 0; bv < rows_bo; ++bv) {
                        if (col[bv] == 0) pat0 |= (rval[bv] & rcare[bv]);
                        else {
                            pat1 |= (rval[bv] & rcare[bv]);
                            h_tt |= (1ULL << b_indices[bv]);
                        }
                    }
                    for (int fv = 0; fv < rows_fo; ++fv) {
                        int f_assign = base_s;
                        for (int j = 0; j < n_fo; ++j) if ((fv >> j) & 1) f_assign |= (1 << fo_v[j]);
                        int f_idx = 0;
                        for (int j = 0; j < if_all; ++j) if ((f_assign >> f_v[j]) & 1) f_idx |= (1 << j);
                        if ((pat0 >> fv) & 1ULL) g0_tt |= (1ULL << (f_idx << 1));
                        if ((pat1 >> fv) & 1ULL) g0_tt |= (1ULL << ((f_idx << 1) | 1));
                        if ((pat0 >> (32 + fv)) & 1ULL) g1_tt |= (1ULL << (f_idx << 1));
                        if ((pat1 >> (32 + fv)) & 1ULL) g1_tt |= (1ULL << ((f_idx << 1) | 1));
                    }
                }
                if (ok) {
                    LutGate gh, gg0, gg1;
                    gh.k = nb; gh.tt = h_tt;
                    for (int j = 0; j < nb; ++j) gh.ins[j] = b_v[j];
                    trim_lut(gh.k, gh.ins, gh.tt);
                    gg0.k = 1 + if_all; gg0.tt = g0_tt; gg0.ins[0] = I;
                    gg1.k = 1 + if_all; gg1.tt = g1_tt; gg1.ins[0] = I;
                    for (int j = 0; j < if_all; ++j) { gg0.ins[1 + j] = f_v[j]; gg1.ins[1 + j] = f_v[j]; }
                    trim_lut(gg0.k, gg0.ins, gg0.tt);
                    trim_lut(gg1.k, gg1.ins, gg1.tt);
                    sr.method = (care0 || care1) ? "zh_joint_o2_dc_3lut" : "zh_joint_o2_3lut";
                    sr.gates = {gh, gg0, gg1};
                    sr.po_wires = {I + 1, I + 2};
                    sr.valid = true;
                    sr.real_luts = count_synth_real_luts(sr);
                    return sr;
                }
            }
            if (smask == 0) break;
        }
    }
    return sr;
}

static SynthResult synth_multi_out(
    int I, int O,
    const std::vector<std::array<uint8_t, MAX_WIN_N>>& tts,
    const std::vector<PhasePolyStats>& stats,
    const std::vector<std::array<uint8_t, MAX_WIN_N>>* care_ptr,
    int max_luts) {

    SynthResult best;
    // (a) Phase subspace joint compression (pure ZH gflow affine basis!)
    {
        SynthResult s = synth_phase_subspace(I, O, tts, stats);
        if (s.valid && s.real_luts <= max_luts) best = std::move(s);
    }
    if (O == 1) {
        const uint8_t* c0 = care_ptr ? (*care_ptr)[0].data() : nullptr;
        int cap = best.valid ? (best.real_luts - 1) : max_luts;
        if (cap >= 1) {
            SynthResult s2 = synth_exact_123_lut(I, tts[0].data(), c0, std::min(3, cap));
            if (s2.valid && (!best.valid || s2.real_luts < best.real_luts)) best = std::move(s2);
        }
        cap = best.valid ? (best.real_luts - 1) : max_luts;
        if (cap >= 2) {
            SynthResult s3 = synth_phase_parity_peel(I, tts[0].data(), c0, stats[0], std::min(4, cap));
            if (s3.valid && (!best.valid || s3.real_luts < best.real_luts)) best = std::move(s3);
        }
        return best;
    }

    // (b) O == 2: Joint shared-H(B) 3-LUT synthesis
    if (O == 2) {
        int cap = best.valid ? (best.real_luts - 1) : max_luts;
        if (cap >= 3) {
            const uint8_t* c0 = care_ptr ? (*care_ptr)[0].data() : nullptr;
            const uint8_t* c1 = care_ptr ? (*care_ptr)[1].data() : nullptr;
            SynthResult sj = synth_joint_o2_shared_3lut(I, tts[0].data(), tts[1].data(), c0, c1);
            if (sj.valid && sj.real_luts <= cap) best = std::move(sj);
        }
    }

    // (c) O >= 2: independent exact synthesis per PO
    {
        SynthResult comb;
        comb.method = care_ptr ? "zh_multi_dc_exact" : "zh_multi_exact";
        comb.po_wires.resize(O);
        bool all_ok = true;
        int rem = best.valid ? (best.real_luts - 1) : max_luts;
        for (int j = 0; j < O; ++j) {
            const uint8_t* cj = care_ptr ? (*care_ptr)[j].data() : nullptr;
            SynthResult sj = synth_exact_123_lut(I, tts[j].data(), cj, std::min(2, rem));
            if (!sj.valid && rem >= 2) {
                sj = synth_phase_parity_peel(I, tts[j].data(), cj, stats[j], std::min(2, rem));
            }
            if (!sj.valid) { all_ok = false; break; }
            int base = I + static_cast<int>(comb.gates.size());
            auto remap = [&](int w) -> int { return (w >= I) ? (base + (w - I)) : w; };
            for (auto g : sj.gates) {
                for (int pin = 0; pin < g.k; ++pin) g.ins[pin] = remap(g.ins[pin]);
                comb.gates.push_back(g);
            }
            comb.po_wires[j] = remap(sj.po_wires[0]);
            rem -= sj.real_luts;
            if (rem < 0) { all_ok = false; break; }
        }
        if (all_ok) {
            comb.valid = true;
            comb.real_luts = count_synth_real_luts(comb);
            if (!best.valid || comb.real_luts < best.real_luts) best = std::move(comb);
        }
    }
    return best;
}

static SynthResult synth_via_abc(
    int I, int O,
    const std::vector<std::array<uint8_t, MAX_WIN_N>>& tts,
    const std::string& abc_bin,
    const std::string& tmp_tag,
    int max_luts) {

    SynthResult sr;
    if (abc_bin.empty() || I > 10) return sr;
    std::string in_p = "/tmp/w4_2_zh_in_" + tmp_tag + ".blif";
    std::string out_p = "/tmp/w4_2_zh_out_" + tmp_tag + ".blif";
    const int N = 1 << I;

    {
        std::ofstream ofs(in_p);
        if (!ofs) return sr;
        ofs << ".model zhwin\n.inputs";
        for (int i = 0; i < I; ++i) ofs << " x" << i;
        ofs << "\n.outputs";
        for (int j = 0; j < O; ++j) ofs << " y" << j;
        ofs << "\n";
        for (int j = 0; j < O; ++j) {
            ofs << ".names";
            for (int i = 0; i < I; ++i) ofs << " x" << i;
            ofs << " y" << j << "\n";
            for (int m = 0; m < N; ++m) {
                if (tts[j][m]) {
                    for (int i = 0; i < I; ++i) ofs << (((m >> i) & 1) ? '1' : '0');
                    ofs << " 1\n";
                }
            }
        }
        ofs << ".end\n";
    }

    std::string cmd = abc_bin + " -q \"read_blif " + in_p +
                      "; strash; dc2; if -K 6 -a; mfs2; write_blif " + out_p + "\" >/dev/null 2>&1";
    int rc = std::system(cmd.c_str());
    std::remove(in_p.c_str());
    if (rc != 0) { std::remove(out_p.c_str()); return sr; }

    Netlist mapped;
    bool ok = mapped.read_blif(out_p);
    std::remove(out_p.c_str());
    if (!ok) return sr;

    int real_c = mapped.count_real_luts();
    if (real_c > max_luts) return sr;

    std::unordered_map<int, int> wmap;
    for (int i = 0; i < I; ++i) {
        auto it = mapped.name_to_id.find("x" + std::to_string(i));
        if (it != mapped.name_to_id.end()) wmap[it->second] = i;
    }
    for (int u : mapped.topo) {
        if (!mapped.has_lut[u]) continue;
        LutGate g = mapped.gates[u];
        for (int j = 0; j < g.k; ++j) {
            auto it = wmap.find(g.ins[j]);
            if (it == wmap.end()) return SynthResult{};
            g.ins[j] = it->second;
        }
        int lid = I + static_cast<int>(sr.gates.size());
        sr.gates.push_back(g);
        wmap[u] = lid;
    }
    sr.po_wires.resize(O);
    for (int j = 0; j < O; ++j) {
        auto it = mapped.name_to_id.find("y" + std::to_string(j));
        if (it == mapped.name_to_id.end() || !wmap.count(it->second)) return SynthResult{};
        sr.po_wires[j] = wmap[it->second];
    }
    sr.method = "zh_abc_remap";
    sr.valid = true;
    sr.real_luts = count_synth_real_luts(sr);
    return sr;
}

static bool check_depth_safe(const Netlist& net, const std::vector<int>& w_pis,
                             const std::vector<int>& w_pos, const SynthResult& sr) {
    int I = static_cast<int>(w_pis.size());
    int G = static_cast<int>(sr.gates.size());
    std::vector<int> larr(I + G, 0);
    for (int i = 0; i < I; ++i) larr[i] = net.arr[w_pis[i]];
    for (int g = 0; g < G; ++g) {
        int ma = 0;
        for (int j = 0; j < sr.gates[g].k; ++j) ma = std::max(ma, larr[sr.gates[g].ins[j]]);
        larr[I + g] = ma + ((sr.gates[g].k >= 2) ? 1 : 0);
    }
    for (size_t j = 0; j < w_pos.size(); ++j) {
        if (larr[sr.po_wires[j]] > net.req[w_pos[j]]) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Heatmap Window Record & Worker Pipeline
// ---------------------------------------------------------------------------
struct HeatmapWin {
    std::string wid;
    double score_combined = 0.0;
    double s_walsh_pg = 0.0;
    double e_cut_64b = 0.0;
    std::vector<int> gates;
    std::vector<int> pis;
    std::vector<int> pos;
};

struct WinOutcome {
    std::string wid;
    int M = 0, I = 0, O = 0;
    int internal_pg = 0;
    int strict_pg = 0;
    int dc_pg = 0;
    double s_walsh_pg_strict = 0.0;
    double s_walsh_pg_dc = 0.0;
    int strict_q = 0;
    int dc_q = 0;
    int n_dc_rows = 0;
    bool used_dc = false;
    bool won = false;
    bool accepted = false;
    int new_M = 0;
    int dLUT = 0;
    std::string method = "none";
    SynthResult best_synth;
    HeatmapWin hwin;
};

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> res;
    std::istringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) res.push_back(tok);
    return res;
}

static std::vector<HeatmapWin> read_heatmap_tsv(const Netlist& net, const std::string& path,
                                                int min_m, int max_m, int max_i, int max_o, int max_wins) {
    std::vector<HeatmapWin> res;
    std::ifstream ifs(path);
    if (!ifs) return res;
    std::string line;
    std::getline(ifs, line);
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string wid, sc_s, pg_s, l1_s, ec_s, g_s, p_s, o_s;
        if (!std::getline(ss, wid, '\t')) continue;
        if (!std::getline(ss, sc_s, '\t')) continue;
        if (!std::getline(ss, pg_s, '\t')) continue;
        if (!std::getline(ss, l1_s, '\t')) continue;
        if (!std::getline(ss, ec_s, '\t')) continue;
        if (!std::getline(ss, g_s, '\t')) continue;
        if (!std::getline(ss, p_s, '\t')) continue;
        if (!std::getline(ss, o_s, '\t')) continue;

        auto g_names = split_csv(g_s);
        auto p_names = split_csv(p_s);
        auto o_names = split_csv(o_s);
        int M = static_cast<int>(g_names.size());
        int I = static_cast<int>(p_names.size());
        int O = static_cast<int>(o_names.size());
        if (M < min_m || M > max_m || I < 2 || I > max_i || O < 1 || O > max_o) continue;

        HeatmapWin hw;
        hw.wid = wid;
        hw.score_combined = std::stod(sc_s);
        hw.s_walsh_pg = std::stod(pg_s);
        hw.e_cut_64b = std::stod(ec_s);
        bool ok = true;
        for (const auto& nm : g_names) {
            auto it = net.name_to_id.find(nm);
            if (it == net.name_to_id.end() || !net.has_lut[it->second]) { ok = false; break; }
            hw.gates.push_back(it->second);
        }
        for (const auto& nm : p_names) {
            auto it = net.name_to_id.find(nm);
            if (it == net.name_to_id.end()) { ok = false; break; }
            hw.pis.push_back(it->second);
        }
        for (const auto& nm : o_names) {
            auto it = net.name_to_id.find(nm);
            if (it == net.name_to_id.end()) { ok = false; break; }
            hw.pos.push_back(it->second);
        }
        if (!ok) continue;
        std::sort(hw.gates.begin(), hw.gates.end(), [&](int a, int b) {
            return net.topo_pos[a] < net.topo_pos[b];
        });
        res.push_back(std::move(hw));
        if (max_wins > 0 && static_cast<int>(res.size()) >= max_wins) break;
    }
    return res;
}

static WinOutcome process_window(const Netlist& net, const HeatmapWin& hw,
                                 bool allow_dc, bool depth_guard,
                                 const std::string& abc_bin, int win_idx) {
    WinOutcome out;
    out.wid = hw.wid;
    out.M = static_cast<int>(hw.gates.size());
    out.I = static_cast<int>(hw.pis.size());
    out.O = static_cast<int>(hw.pos.size());
    out.new_M = out.M;
    out.hwin = hw;

    const int I = out.I, O = out.O, M = out.M;
    const int N = 1 << I;
    const int n_ch = std::max(1, (N + 63) / 64);

    std::unordered_map<int, int> lmap;
    for (int i = 0; i < I; ++i) lmap[hw.pis[i]] = i;
    for (int g = 0; g < M; ++g) lmap[hw.gates[g]] = I + g;

    std::vector<std::array<uint64_t, MAX_CHUNKS>> sim(I + M);
    for (int i = 0; i < I; ++i) {
        for (int ch = 0; ch < n_ch; ++ch) sim[i][ch] = G_BASIS.pi[i][ch];
    }
    int internal_pg = 0;
    double gate_log_pg_sum = 0.0;
    for (int g = 0; g < M; ++g) {
        int gw = hw.gates[g];
        const auto& gt = net.gates[gw];
        int nz_all = 1;
        internal_pg += gate_phase_gadgets(gt.k, gt.tt, &nz_all, nullptr);
        gate_log_pg_sum += std::log2(static_cast<double>(nz_all));
        for (int ch = 0; ch < n_ch; ++ch) {
            uint64_t fv[MAX_LUT_K];
            for (int j = 0; j < gt.k; ++j) fv[j] = sim[lmap[gt.ins[j]]][ch];
            sim[I + g][ch] = eval_lut_1w(gt.k, fv, gt.tt);
        }
    }
    out.internal_pg = internal_pg;

    std::vector<std::array<uint8_t, MAX_WIN_N>> strict_tts(O);
    std::vector<PhasePolyStats> strict_stats(O);
    double po_log_pg_strict = 0.0;
    for (int j = 0; j < O; ++j) {
        int pw = lmap[hw.pos[j]];
        for (int x = 0; x < N; ++x) {
            strict_tts[j][x] = static_cast<uint8_t>((sim[pw][x >> 6] >> (x & 63)) & 1ULL);
        }
        strict_stats[j] = analyze_phase_poly(strict_tts[j].data(), I);
        out.strict_pg += strict_stats[j].nnz_gadgets;
        po_log_pg_strict += std::log2(static_cast<double>(strict_stats[j].nnz_all));
        if (strict_stats[j].q_level > out.strict_q) out.strict_q = strict_stats[j].q_level;
    }
    out.s_walsh_pg_strict = (gate_log_pg_sum - po_log_pg_strict) / static_cast<double>(M);

    std::vector<std::array<uint8_t, MAX_WIN_N>> all_care(O);
    for (int j = 0; j < O; ++j) all_care[j].fill(1);

    std::array<uint8_t, MAX_WIN_N> sdc_mask{};
    std::vector<std::array<uint8_t, MAX_WIN_N>> dc_care;
    std::vector<std::array<uint8_t, MAX_WIN_N>> dc_tts = strict_tts;
    std::vector<PhasePolyStats> dc_stats = strict_stats;
    double po_log_pg_dc = po_log_pg_strict;

    if (allow_dc) {
        compute_sound_care_sets(net, hw.gates, hw.pis, hw.pos, strict_tts, sdc_mask, dc_care);
        int tot_dc = 0;
        po_log_pg_dc = 0.0;
        for (int j = 0; j < O; ++j) {
            int j_dc = 0;
            for (int x = 0; x < N; ++x) if (!dc_care[j][x]) j_dc++;
            tot_dc += j_dc;
            if (j_dc > 0) {
                annihilate_phase_gadgets_dc(strict_tts[j].data(), dc_care[j].data(), I, dc_tts[j], dc_stats[j]);
            }
            out.dc_pg += dc_stats[j].nnz_gadgets;
            po_log_pg_dc += std::log2(static_cast<double>(dc_stats[j].nnz_all));
            if (dc_stats[j].q_level > out.dc_q) out.dc_q = dc_stats[j].q_level;
        }
        out.n_dc_rows = tot_dc;
    } else {
        dc_care = all_care;
        out.dc_pg = out.strict_pg;
        out.dc_q = out.strict_q;
    }
    out.s_walsh_pg_dc = (gate_log_pg_sum - po_log_pg_dc) / static_cast<double>(M);

    int target_max = M - 1;
    SynthResult best;
    bool best_used_dc = false;

    auto accept_cand = [&](SynthResult&& s, bool is_dc,
                           const std::vector<std::array<uint8_t, MAX_WIN_N>>& check_care) {
        if (!s.valid || s.real_luts >= M) return;
        if (best.valid && s.real_luts >= best.real_luts) return;
        if (depth_guard && !check_depth_safe(net, hw.pis, hw.pos, s)) return;
        if (!verify_synth(s, I, O, strict_tts, check_care)) return;
        if (is_dc && s.method.find("_dc") == std::string::npos) s.method += "_dc";
        best = std::move(s);
        best_used_dc = is_dc;
    };

    // (1) Strict direct ZH synthesis
    accept_cand(synth_multi_out(I, O, strict_tts, strict_stats, nullptr, target_max), false, all_care);

    // (2) Sound SDC+ODC phase-annihilated + DC-aware bipartite synthesis
    if (allow_dc && out.n_dc_rows > 0) {
        int cap = best.valid ? (best.real_luts - 1) : target_max;
        if (cap >= 0) {
            // (2a) Try on phase-annihilated TT with explicit sound care mask (bipartite AC + parity peel)
            accept_cand(synth_multi_out(I, O, dc_tts, dc_stats, &dc_care, cap), true, dc_care);
            // (2b) Also try exact synthesis directly on the cleaned dc_tts (sometimes 3-LUT finds cleaner fit)
            cap = best.valid ? (best.real_luts - 1) : target_max;
            if (cap >= 0) {
                accept_cand(synth_multi_out(I, O, dc_tts, dc_stats, nullptr, cap), true, dc_care);
            }
        }
    }

    // (3) Optional ABC LUT-6 re-extraction from cancelled phase polynomial
    if (!abc_bin.empty() && !best.valid) {
        bool strong_cancel = (out.dc_pg < out.strict_pg) || (out.s_walsh_pg_strict > 0.3);
        if (strong_cancel || M >= 4) {
            bool use_dc = (allow_dc && out.dc_pg < out.strict_pg);
            const auto& use_tts = use_dc ? dc_tts : strict_tts;
            const auto& use_care = use_dc ? dc_care : all_care;
            accept_cand(synth_via_abc(I, O, use_tts, abc_bin, std::to_string(win_idx), target_max),
                        use_dc, use_care);
        }
    }

    if (best.valid && best.real_luts < M) {
        out.won = true;
        out.new_M = best.real_luts;
        out.dLUT = M - best.real_luts;
        out.method = best.method;
        out.used_dc = best_used_dc;
        out.best_synth = std::move(best);
    }
    return out;
}

static bool splice_win(Netlist& net, const WinOutcome& wo) {
    const auto& hw = wo.hwin;
    const auto& sr = wo.best_synth;
    int I = wo.I, O = wo.O;

    std::vector<int> local_to_global(I + static_cast<int>(sr.gates.size()), -1);
    for (int i = 0; i < I; ++i) local_to_global[i] = hw.pis[i];
    for (size_t g = 0; g < sr.gates.size(); ++g) {
        local_to_global[I + g] = net.make_fresh_wire("zh");
    }

    for (size_t g = 0; g < sr.gates.size(); ++g) {
        int gw = local_to_global[I + g];
        LutGate ng = sr.gates[g];
        for (int j = 0; j < ng.k; ++j) ng.ins[j] = local_to_global[ng.ins[j]];
        net.has_lut[gw] = 1;
        net.gates[gw] = ng;
    }

    for (int j = 0; j < O; ++j) {
        int old_po = hw.pos[j];
        int new_drv = local_to_global[sr.po_wires[j]];
        if (new_drv == old_po) continue;

        bool drv_is_fresh = (sr.po_wires[j] >= I);
        int drv_uses_as_po = 0;
        for (int j2 = 0; j2 < O; ++j2) if (sr.po_wires[j2] == sr.po_wires[j]) drv_uses_as_po++;
        bool drv_used_internally = false;
        for (size_t g = 0; g < sr.gates.size(); ++g) {
            for (int pin = 0; pin < sr.gates[g].k; ++pin) {
                if (sr.gates[g].ins[pin] == sr.po_wires[j]) drv_used_internally = true;
            }
        }
        if (drv_is_fresh && drv_uses_as_po == 1 && !drv_used_internally) {
            net.gates[old_po] = net.gates[new_drv];
            net.has_lut[old_po] = 1;
            net.has_lut[new_drv] = 0;
        } else {
            net.has_lut[old_po] = 1;
            net.gates[old_po].k = 1;
            net.gates[old_po].ins[0] = new_drv;
            net.gates[old_po].tt = 2ULL;
        }
    }

    std::unordered_set<int> po_set(hw.pos.begin(), hw.pos.end());
    for (int g : hw.gates) {
        if (!po_set.count(g)) net.has_lut[g] = 0;
    }
    return true;
}


static std::vector<HeatmapWin> extract_standalone_windows(
    const Netlist& net, int min_m, int max_m, int max_i, int max_o, int max_wins) {
    struct CandWin {
        double score = 0.0;
        HeatmapWin hw;
    };
    std::vector<CandWin> cands;
    std::unordered_set<uint64_t> seen_hashes;
    int nw = static_cast<int>(net.names.size());
    std::vector<int> mark(nw, 0);
    int cur_mark = 1;

    for (int root : net.topo) {
        if (!net.has_lut[root] || net.gates[root].k < 2) continue;
        cur_mark++;
        std::vector<int> wgates;
        wgates.push_back(root);
        mark[root] = cur_mark;

        while (static_cast<int>(wgates.size()) < max_m) {
            int best_add = -1;
            int best_score = -1000000;
            for (int g : wgates) {
                for (int j = 0; j < net.gates[g].k; ++j) {
                    int fi = net.gates[g].ins[j];
                    if (mark[fi] == cur_mark || !net.has_lut[fi] || net.gates[fi].k < 2) continue;
                    int ext_fo = net.is_po[fi] ? 1 : 0;
                    int int_fo = 0;
                    for (int fo : net.fanouts[fi]) {
                        if (mark[fo] == cur_mark) int_fo++;
                        else ext_fo++;
                    }
                    int n_o = 0;
                    for (int x : wgates) {
                        bool is_o = (net.is_po[x] != 0);
                        if (!is_o) {
                            for (int fo : net.fanouts[x]) {
                                if (mark[fo] != cur_mark && fo != fi) { is_o = true; break; }
                            }
                        }
                        if (is_o) n_o++;
                    }
                    if (ext_fo > 0) n_o++;
                    if (n_o > max_o) continue;

                    std::unordered_set<int> pis_tmp;
                    for (int x : wgates) {
                        for (int p = 0; p < net.gates[x].k; ++p) {
                            int u = net.gates[x].ins[p];
                            if (mark[u] != cur_mark && u != fi) pis_tmp.insert(u);
                        }
                    }
                    for (int p = 0; p < net.gates[fi].k; ++p) {
                        int u = net.gates[fi].ins[p];
                        if (mark[u] != cur_mark && u != fi) pis_tmp.insert(u);
                    }
                    int n_i = static_cast<int>(pis_tmp.size());
                    if (n_i > max_i) continue;

                    bool convex = true;
                    if (ext_fo > 0) {
                        std::queue<std::pair<int, int>> q;
                        for (int fo : net.fanouts[fi]) {
                            if (mark[fo] != cur_mark) q.push({fo, 1});
                        }
                        while (!q.empty() && convex) {
                            auto [u, d] = q.front();
                            q.pop();
                            for (int fo2 : net.fanouts[u]) {
                                if (mark[fo2] == cur_mark) { convex = false; break; }
                                if (d < 3 && net.topo_pos[fo2] < net.topo_pos[root]) {
                                    q.push({fo2, d + 1});
                                }
                            }
                        }
                    }
                    if (!convex) continue;

                    int sc = int_fo * 20 - ext_fo * 15 - n_i * 2 + net.gates[fi].k;
                    if (sc > best_score) {
                        best_score = sc;
                        best_add = fi;
                    }
                }
            }
            if (best_add < 0) break;
            mark[best_add] = cur_mark;
            wgates.push_back(best_add);
        }

        int M = static_cast<int>(wgates.size());
        if (M < min_m) continue;
        std::sort(wgates.begin(), wgates.end(), [&](int a, int b) {
            return net.topo_pos[a] < net.topo_pos[b];
        });

        uint64_t h = 1469598103934665603ULL;
        for (int g : wgates) {
            h ^= static_cast<uint64_t>(g + 1);
            h *= 1099511628211ULL;
        }
        if (!seen_hashes.insert(h).second) continue;

        HeatmapWin hw;
        hw.wid = "sa_" + std::to_string(cands.size());
        hw.gates = wgates;
        std::unordered_set<int> pi_seen;
        int total_in_edges = 0;
        for (int g : wgates) {
            total_in_edges += net.gates[g].k;
            for (int p = 0; p < net.gates[g].k; ++p) {
                int u = net.gates[g].ins[p];
                if (mark[u] != cur_mark && pi_seen.insert(u).second) hw.pis.push_back(u);
            }
            bool is_o = (net.is_po[g] != 0);
            if (!is_o) {
                for (int fo : net.fanouts[g]) {
                    if (mark[fo] != cur_mark) { is_o = true; break; }
                }
            }
            if (is_o) hw.pos.push_back(g);
        }
        int I = static_cast<int>(hw.pis.size());
        int O = static_cast<int>(hw.pos.size());
        if (I < 2 || I > max_i || O < 1 || O > max_o) continue;
        std::sort(hw.pis.begin(), hw.pis.end());

        double dens = static_cast<double>(total_in_edges) / static_cast<double>(std::max(1, I));
        double sc = dens + 0.35 * static_cast<double>(M) - 0.12 * static_cast<double>(I);
        hw.score_combined = sc;
        hw.s_walsh_pg = dens;
        hw.e_cut_64b = static_cast<double>(O);
        cands.push_back({sc, std::move(hw)});
    }

    std::sort(cands.begin(), cands.end(), [](const CandWin& a, const CandWin& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.hw.wid < b.hw.wid;
    });
    std::vector<HeatmapWin> out;
    int lim = (max_wins > 0) ? std::min(max_wins, static_cast<int>(cands.size())) : static_cast<int>(cands.size());
    out.reserve(lim);
    for (int i = 0; i < lim; ++i) out.push_back(std::move(cands[i].hw));
    return out;
}

static bool run_self_tests() {
    auto t0 = std::chrono::steady_clock::now();
    bool all_ok = true;

    // Test 1: Exact Z/2^qZ phase-polynomial precision level q
    {
        std::vector<uint8_t> xor3(8), maj3(8), and3(8);
        for (int m = 0; m < 8; ++m) {
            int a = m & 1, b = (m >> 1) & 1, c = (m >> 2) & 1;
            xor3[m] = static_cast<uint8_t>(a ^ b ^ c);
            maj3[m] = static_cast<uint8_t>((a + b + c) >= 2 ? 1 : 0);
            and3[m] = static_cast<uint8_t>(a & b & c);
        }
        auto a_xor = analyze_phase_poly(xor3.data(), 3);
        auto a_maj = analyze_phase_poly(maj3.data(), 3);
        auto a_and = analyze_phase_poly(and3.data(), 3);
        bool ok = (a_xor.q_level == 1 && a_xor.nnz_gadgets == 1 &&
                   a_maj.q_level == 2 && a_and.q_level == 3);
        std::cout << "[SELF-TEST " << (ok ? "PASS" : "FAIL")
                  << "] fwht_z8z_levels        q(xor3)=" << a_xor.q_level
                  << " q(maj3)=" << a_maj.q_level << " q(and3)=" << a_and.q_level << "\n";
        if (!ok) all_ok = false;
    }

    // Test 2: 4-LUT XOR-heavy 6-PI cone -> compressed to <= 2 LUTs + exact 2^6 truth-table match
    {
        Netlist net;
        net.model = "st_zh_xor";
        int p[6];
        for (int i = 0; i < 6; ++i) {
            p[i] = net.get_or_add_wire("x" + std::to_string(i));
            net.is_pi[p[i]] = 1;
            net.pis.push_back(p[i]);
        }
        int t0w = net.get_or_add_wire("t0");
        int t1w = net.get_or_add_wire("t1");
        int t2w = net.get_or_add_wire("t2");
        int yw  = net.get_or_add_wire("y");
        net.is_po[yw] = 1;
        net.pos.push_back(yw);

        net.has_lut[t0w] = 1; net.gates[t0w] = {2, {p[0], p[1]}, 0x6ULL};
        net.has_lut[t1w] = 1; net.gates[t1w] = {2, {p[2], p[3]}, 0x6ULL};
        net.has_lut[t2w] = 1; net.gates[t2w] = {2, {t0w, t1w},   0x6ULL};
        uint64_t ytt = 0ULL;
        for (int m = 0; m < 8; ++m) {
            int v0 = m & 1, v1 = (m >> 1) & 1, v2 = (m >> 2) & 1;
            if (((v0 & v1) ^ v2) & 1) ytt |= (1ULL << m);
        }
        net.has_lut[yw] = 1; net.gates[yw] = {3, {t2w, p[4], p[5]}, ytt};
        net.rebuild_graph();

        auto eval_all6 = [&](const Netlist& nl) {
            uint64_t out_mask = 0ULL;
            for (int m = 0; m < 64; ++m) {
                std::vector<uint8_t> val(nl.names.size(), 0);
                for (int i = 0; i < 6; ++i) val[p[i]] = static_cast<uint8_t>((m >> i) & 1);
                for (int u : nl.topo) {
                    if (!nl.has_lut[u]) continue;
                    int idx = 0;
                    for (int j = 0; j < nl.gates[u].k; ++j) idx |= (val[nl.gates[u].ins[j]] << j);
                    val[u] = static_cast<uint8_t>((nl.gates[u].tt >> idx) & 1ULL);
                }
                if (val[yw]) out_mask |= (1ULL << m);
            }
            return out_mask;
        };

        uint64_t tt_before = eval_all6(net);
        int luts0 = net.count_real_luts();
        auto wins = extract_standalone_windows(net, 3, 6, 10, 2, 16);
        bool spliced = false;
        for (size_t i = 0; i < wins.size(); ++i) {
            auto wo = process_window(net, wins[i], true, false, "", static_cast<int>(i));
            if (wo.won && splice_win(net, wo)) {
                net.sweep_dead();
                spliced = true;
                break;
            }
        }
        int luts1 = net.count_real_luts();
        uint64_t tt_after = eval_all6(net);
        bool ok = spliced && (luts1 < luts0) && (tt_before == tt_after);
        std::cout << "[SELF-TEST " << (ok ? "PASS" : "FAIL")
                  << "] zh_phase_subspace      luts=" << luts0 << "->" << luts1
                  << " exact_64b=" << (tt_before == tt_after ? "MATCH" : "MISMATCH") << "\n";
        if (!ok) all_ok = false;
    }

    // Test 3: Sound TFI-SDC phase-gadget annihilation
    {
        Netlist net;
        net.model = "st_zh_sdc";
        int a = net.get_or_add_wire("a");
        int b = net.get_or_add_wire("b");
        int c = net.get_or_add_wire("c");
        for (int w : {a, b, c}) { net.is_pi[w] = 1; net.pis.push_back(w); }
        int u0 = net.get_or_add_wire("u0");
        int u1 = net.get_or_add_wire("u1");
        net.has_lut[u0] = 1; net.gates[u0] = {2, {a, b}, 0x8ULL};
        net.has_lut[u1] = 1; net.gates[u1] = {2, {a, b}, 0xEULL};
        int g0 = net.get_or_add_wire("g0");
        int g1 = net.get_or_add_wire("g1");
        int g2 = net.get_or_add_wire("g2");
        net.has_lut[g0] = 1; net.gates[g0] = {2, {u0, u1}, 0x8ULL};
        net.has_lut[g1] = 1; net.gates[g1] = {2, {u0, c},  0x6ULL};
        net.has_lut[g2] = 1; net.gates[g2] = {2, {g0, g1}, 0xEULL};
        net.is_po[g2] = 1;
        net.pos.push_back(g2);
        net.rebuild_graph();

        auto eval_all3 = [&](const Netlist& nl) {
            uint8_t out_mask = 0;
            for (int m = 0; m < 8; ++m) {
                std::vector<uint8_t> val(nl.names.size(), 0);
                val[a] = static_cast<uint8_t>(m & 1);
                val[b] = static_cast<uint8_t>((m >> 1) & 1);
                val[c] = static_cast<uint8_t>((m >> 2) & 1);
                for (int u : nl.topo) {
                    if (!nl.has_lut[u]) continue;
                    int idx = 0;
                    for (int j = 0; j < nl.gates[u].k; ++j) idx |= (val[nl.gates[u].ins[j]] << j);
                    val[u] = static_cast<uint8_t>((nl.gates[u].tt >> idx) & 1ULL);
                }
                if (val[g2]) out_mask |= static_cast<uint8_t>(1 << m);
            }
            return out_mask;
        };

        uint8_t tt0 = eval_all3(net);
        int luts0 = net.count_real_luts();
        HeatmapWin hw;
        hw.wid = "st_sdc";
        hw.gates = {g0, g1, g2};
        hw.pis = {u0, u1, c};
        hw.pos = {g2};
        hw.score_combined = 1.0;
        auto wo = process_window(net, hw, true, false, "", 0);
        bool spliced = wo.won && splice_win(net, wo);
        if (spliced) net.sweep_dead();
        int luts1 = net.count_real_luts();
        uint8_t tt1 = eval_all3(net);
        bool ok = spliced && (luts1 < luts0) && (tt0 == tt1);
        std::cout << "[SELF-TEST " << (ok ? "PASS" : "FAIL")
                  << "] zh_sdc_annihilation    luts=" << luts0 << "->" << luts1
                  << " dc_rows=" << wo.n_dc_rows
                  << " exact_8b=" << (tt0 == tt1 ? "MATCH" : "MISMATCH") << "\n";
        if (!ok) all_ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[ZH_PHASE_CANCEL SELF-TEST] " << (all_ok ? "PASS" : "FAIL")
              << " (" << std::fixed << std::setprecision(2) << ms << " ms)\n";
    return all_ok;
}

} // namespace zh

static std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(static_cast<char>(c)); }
        else if (c >= 32) out.push_back(static_cast<char>(c));
    }
    out.push_back('"');
    return out;
}

static void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " --in <circuit.blif> [--out <path.blif>] [options]\n"
        << "   or: " << prog << " --self-test\n"
        << "Options:\n"
        << "  --in <path.blif>             Input LUT-6 BLIF\n"
        << "  --out <path.blif>            Output optimized BLIF\n"
        << "  --heatmap <path.tsv>         Optional tension_heatmap_c11 TSV (auto-extracts if omitted)\n"
        << "  --report <path.tsv>          Per-window phase-gadget cancellation report TSV\n"
        << "  --json-stats <path.json>     Write structured JSON summary statistics\n"
        << "  --mode size|depth|strict|dc  Optimization mode (default: size)\n"
        << "  --depth-guard                Enforce lev_out <= lev_in on every splice\n"
        << "  --strict                     Disable local SDC+ODC don't-cares\n"
        << "  --abc <path>                 Optional Stock ABC binary for residual LUT-6 re-mapping\n"
        << "  --rounds <R>                 Standalone multi-round passes (default: 1)\n"
        << "  --min-m <M>                  Min gates per window (default: 3)\n"
        << "  --max-m <M>                  Max gates per window (default: 6)\n"
        << "  --max-i <I>                  Max PIs per window (default: 10)\n"
        << "  --max-o <O>                  Max POs per window (default: 2)\n"
        << "  --max-wins <N>               Max top-ranked windows to process (default: 300)\n"
        << "  --threads <T>                Worker threads (default: 1, max: 4)\n"
        << "  --self-test                  Run built-in FWHT/Z8Z/SDC self-tests\n"
        << "  --quiet                      Suppress stderr summary line\n";
}

int main(int argc, char** argv) {
    std::string in_path, hm_path, out_path, rep_path, json_path, abc_bin;
    std::string mode_str = "size";
    bool allow_dc = true;
    bool depth_guard = false;
    bool do_self_test = false;
    bool quiet = false;
    int min_m = 3, max_m = 6, max_i = 10, max_o = 2, max_wins = 300, threads = 1, rounds = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") do_self_test = true;
        else if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--heatmap" && i + 1 < argc) hm_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--report" && i + 1 < argc) rep_path = argv[++i];
        else if (a == "--json-stats" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--abc" && i + 1 < argc) abc_bin = argv[++i];
        else if (a == "--depth-guard") depth_guard = true;
        else if (a == "--strict") allow_dc = false;
        else if (a == "--quiet") quiet = true;
        else if (a == "--mode" && i + 1 < argc) {
            mode_str = argv[++i];
            if (mode_str == "strict") { allow_dc = false; }
            else if (mode_str == "dc" || mode_str == "size" || mode_str == "area") { allow_dc = true; }
            else if (mode_str == "depth") { allow_dc = true; depth_guard = true; }
            else { std::cerr << "Unknown mode: " << mode_str << "\n"; return 1; }
        }
        else if (a == "--rounds" && i + 1 < argc) rounds = std::max(1, std::atoi(argv[++i]));
        else if (a == "--min-m" && i + 1 < argc) min_m = std::atoi(argv[++i]);
        else if (a == "--max-m" && i + 1 < argc) max_m = std::atoi(argv[++i]);
        else if (a == "--max-i" && i + 1 < argc) max_i = std::atoi(argv[++i]);
        else if (a == "--max-o" && i + 1 < argc) max_o = std::atoi(argv[++i]);
        else if (a == "--max-wins" && i + 1 < argc) max_wins = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }

    if (do_self_test) {
        return zh::run_self_tests() ? 0 : 1;
    }
    if (in_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }
    threads = std::clamp(threads, 1, 4);
    max_i = std::clamp(max_i, 2, zh::MAX_WIN_I);
    if (!hm_path.empty()) rounds = 1;

    auto t0 = std::chrono::steady_clock::now();
    zh::Netlist net;
    if (!net.read_blif(in_path)) {
        std::cerr << "ERROR: cannot read BLIF " << in_path << "\n";
        return 1;
    }
    int luts_before = net.count_real_luts();
    int edges_before = net.count_real_edges();
    int lev_before = net.max_lev;

    long long sum_int_pg = 0, sum_str_pg = 0, sum_dc_pg = 0;
    double sum_sw_str = 0.0, sum_sw_dc = 0.0;
    int total_nw = 0, n_z8_strict = 0, n_z8_dc = 0, n_with_dc = 0;
    int n_won_strict = 0, n_won_dc = 0, total_accepted = 0;
    std::vector<zh::WinOutcome> all_outcomes;

    for (int rnd = 0; rnd < rounds; ++rnd) {
        auto hwins = !hm_path.empty()
            ? zh::read_heatmap_tsv(net, hm_path, min_m, max_m, max_i, max_o, max_wins)
            : zh::extract_standalone_windows(net, min_m, max_m, max_i, max_o, max_wins);
        int nw = static_cast<int>(hwins.size());
        if (nw == 0) break;
        std::vector<zh::WinOutcome> outcomes(nw);

        std::atomic<int> next_idx{0};
        auto worker = [&]() {
            while (true) {
                int idx = next_idx.fetch_add(1);
                if (idx >= nw) break;
                outcomes[idx] = zh::process_window(net, hwins[idx], allow_dc, depth_guard, abc_bin, rnd * 100000 + idx);
            }
        };

        if (threads == 1 || nw <= 1) {
            worker();
        } else {
            std::vector<std::thread> pool;
            for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
            for (auto& th : pool) th.join();
        }

        std::vector<int> win_order;
        for (int i = 0; i < nw; ++i) if (outcomes[i].won) win_order.push_back(i);
        std::sort(win_order.begin(), win_order.end(), [&](int a, int b) {
            if (outcomes[a].dLUT != outcomes[b].dLUT) return outcomes[a].dLUT > outcomes[b].dLUT;
            return outcomes[a].hwin.score_combined > outcomes[b].hwin.score_combined;
        });

        std::unordered_set<int> locked_wires;
        int n_accepted = 0;

        for (int idx : win_order) {
            auto& wo = outcomes[idx];
            bool conflict = false;
            for (int g : wo.hwin.gates) if (locked_wires.count(g)) { conflict = true; break; }
            if (!conflict && (wo.used_dc || depth_guard)) {
                for (int p : wo.hwin.pis) if (locked_wires.count(p)) { conflict = true; break; }
                for (int po : wo.hwin.pos) {
                    for (int fo : net.fanouts[po]) {
                        if (locked_wires.count(fo)) { conflict = true; break; }
                    }
                    if (conflict) break;
                }
            }
            if (conflict) continue;

            if (zh::splice_win(net, wo)) {
                wo.accepted = true;
                n_accepted++;
                for (int g : wo.hwin.gates) locked_wires.insert(g);
                for (int p : wo.hwin.pis) locked_wires.insert(p);
                for (int po : wo.hwin.pos) {
                    for (int fo : net.fanouts[po]) locked_wires.insert(fo);
                }
            }
        }

        net.sweep_dead();
        total_nw += nw;
        total_accepted += n_accepted;
        for (const auto& wo : outcomes) {
            sum_int_pg += wo.internal_pg;
            sum_str_pg += wo.strict_pg;
            sum_dc_pg += wo.dc_pg;
            sum_sw_str += wo.s_walsh_pg_strict;
            sum_sw_dc += wo.s_walsh_pg_dc;
            if (wo.strict_q <= 3) n_z8_strict++;
            if (wo.dc_q <= 3) n_z8_dc++;
            if (wo.n_dc_rows > 0) n_with_dc++;
            if (wo.won) {
                if (wo.used_dc) n_won_dc++;
                else n_won_strict++;
            }
        }
        if (!rep_path.empty()) {
            for (auto& wo : outcomes) all_outcomes.push_back(std::move(wo));
        }
        if (n_accepted == 0) break;
    }

    int luts_after = net.count_real_luts();
    int edges_after = net.count_real_edges();
    int lev_after = net.max_lev;

    if (!out_path.empty()) {
        if (!net.write_blif(out_path)) {
            std::cerr << "ERROR: cannot write output BLIF " << out_path << "\n";
            return 1;
        }
    }

    if (!rep_path.empty()) {
        std::ofstream rofs(rep_path);
        rofs << "window_id\tM\tI\tO\tinternal_pg\tstrict_pg\tdc_pg\tS_walsh_pg_strict\tS_walsh_pg_dc\t"
             << "strict_q\tdc_q\tdc_extra_annihilated\tn_dc_rows\tmethod\tnew_M\tdLUT\taccepted\n";
        for (const auto& wo : all_outcomes) {
            rofs << wo.wid << "\t" << wo.M << "\t" << wo.I << "\t" << wo.O << "\t"
                 << wo.internal_pg << "\t" << wo.strict_pg << "\t" << wo.dc_pg << "\t"
                 << std::fixed << std::setprecision(4) << wo.s_walsh_pg_strict << "\t"
                 << wo.s_walsh_pg_dc << "\t"
                 << wo.strict_q << "\t" << wo.dc_q << "\t"
                 << (wo.strict_pg - wo.dc_pg) << "\t" << wo.n_dc_rows << "\t"
                 << wo.method << "\t" << wo.new_M << "\t" << wo.dLUT << "\t"
                 << (wo.accepted ? 1 : 0) << "\n";
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double dc_annih_pct = (sum_str_pg > 0)
        ? 100.0 * (1.0 - static_cast<double>(sum_dc_pg) / static_cast<double>(sum_str_pg))
        : 0.0;
    double mean_sw_str = (total_nw > 0) ? (sum_sw_str / static_cast<double>(total_nw)) : 0.0;
    double mean_sw_dc = (total_nw > 0) ? (sum_sw_dc / static_cast<double>(total_nw)) : 0.0;

    if (!json_path.empty()) {
        std::ofstream jofs(json_path);
        if (jofs) {
            jofs << "{\n"
                 << "  \"in_path\": " << json_escape(in_path) << ",\n"
                 << "  \"out_path\": " << json_escape(out_path) << ",\n"
                 << "  \"mode\": " << json_escape(mode_str) << ",\n"
                 << "  \"allow_dc\": " << (allow_dc ? "true" : "false") << ",\n"
                 << "  \"depth_guard\": " << (depth_guard ? "true" : "false") << ",\n"
                 << "  \"luts_before\": " << luts_before << ",\n"
                 << "  \"luts_after\": " << luts_after << ",\n"
                 << "  \"d_lut\": " << (luts_after - luts_before) << ",\n"
                 << "  \"edges_before\": " << edges_before << ",\n"
                 << "  \"edges_after\": " << edges_after << ",\n"
                 << "  \"d_edge\": " << (edges_after - edges_before) << ",\n"
                 << "  \"lev_before\": " << lev_before << ",\n"
                 << "  \"lev_after\": " << lev_after << ",\n"
                 << "  \"d_lev\": " << (lev_after - lev_before) << ",\n"
                 << "  \"wins_eval\": " << total_nw << ",\n"
                 << "  \"won_strict\": " << n_won_strict << ",\n"
                 << "  \"won_dc\": " << n_won_dc << ",\n"
                 << "  \"accepted\": " << total_accepted << ",\n"
                 << "  \"internal_pg\": " << sum_int_pg << ",\n"
                 << "  \"strict_pg\": " << sum_str_pg << ",\n"
                 << "  \"dc_pg\": " << sum_dc_pg << ",\n"
                 << "  \"dc_annih_pct\": " << std::fixed << std::setprecision(2) << dc_annih_pct << ",\n"
                 << "  \"z8_strict\": " << n_z8_strict << ",\n"
                 << "  \"z8_dc\": " << n_z8_dc << ",\n"
                 << "  \"dc_wins\": " << n_with_dc << ",\n"
                 << "  \"wall_ms\": " << std::setprecision(3) << wall_ms << "\n"
                 << "}\n";
        }
    }

    if (!quiet) {
        std::cerr << "[zh_phase_cancel_c11] in=" << in_path
                  << " luts=" << luts_before << "->" << luts_after
                  << " (dLUT=" << (luts_after - luts_before) << ")"
                  << " edges=" << edges_before << "->" << edges_after
                  << " lev=" << lev_before << "->" << lev_after
                  << " wins_eval=" << total_nw
                  << " won_strict=" << n_won_strict
                  << " won_dc=" << n_won_dc
                  << " accepted=" << total_accepted
                  << " dc_annih_pct=" << std::fixed << std::setprecision(1) << dc_annih_pct << "%"
                  << " mean_SwPG=" << std::setprecision(3) << mean_sw_str << "->" << mean_sw_dc
                  << " wall_ms=" << std::setprecision(1) << wall_ms << "\n";
    }
    return 0;
}
