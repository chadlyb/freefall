/*
 * exp1_potential_forensics.c — Continuous Circuit Potential Forensics & Node-Level AUROC
 * Measures 7 continuous potentials (total & per-LUT) under exact deterministic 2048-bit sim,
 * plus exact node-level AUROC predicting which LUTs get eliminated/rewritten in a cascade step.
 */
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint64_t BASE6[6] = {
    0xAAAAAAAAAAAAAAAAULL, 0xCCCCCCCCCCCCCCCCULL, 0xF0F0F0F0F0F0F0F0ULL,
    0xFF00FF00FF00FF00ULL, 0xFFFF0000FFFF0000ULL, 0xFFFFFFFF00000000ULL
};

typedef struct { char **names; int *buckets, *next, count, cap, n_buck; } StrTab;
static uint64_t fnv1a(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) { h ^= (unsigned char)(*s++); h *= 1099511628211ULL; }
    return h;
}
static void strtab_init(StrTab *t, int cap) {
    t->count = 0; t->cap = cap; t->n_buck = 1; while (t->n_buck < cap * 2) t->n_buck <<= 1;
    t->names = (char **)calloc((size_t)cap, sizeof(char *));
    t->next = (int *)malloc((size_t)cap * sizeof(int));
    t->buckets = (int *)malloc((size_t)t->n_buck * sizeof(int));
    memset(t->buckets, -1, (size_t)t->n_buck * sizeof(int));
}
static void strtab_rehash(StrTab *t, int nb) {
    free(t->buckets); t->n_buck = nb;
    t->buckets = (int *)malloc((size_t)nb * sizeof(int));
    memset(t->buckets, -1, (size_t)nb * sizeof(int));
    int m = nb - 1;
    for (int i = 0; i < t->count; i++) {
        int b = (int)(fnv1a(t->names[i]) & (uint64_t)m);
        t->next[i] = t->buckets[b]; t->buckets[b] = i;
    }
}
static int strtab_find(const StrTab *t, const char *s) {
    int m = t->n_buck - 1, b = (int)(fnv1a(s) & (uint64_t)m);
    for (int i = t->buckets[b]; i >= 0; i = t->next[i]) if (strcmp(t->names[i], s) == 0) return i;
    return -1;
}
static int strtab_intern(StrTab *t, const char *s) {
    int id = strtab_find(t, s);
    if (id >= 0) return id;
    if (t->count >= t->cap) {
        t->cap *= 2;
        t->names = (char **)realloc(t->names, (size_t)t->cap * sizeof(char *));
        t->next = (int *)realloc(t->next, (size_t)t->cap * sizeof(int));
    }
    if (t->count * 2 >= t->n_buck) strtab_rehash(t, t->n_buck * 2);
    int m = t->n_buck - 1, b = (int)(fnv1a(s) & (uint64_t)m);
    id = t->count++; t->names[id] = strdup(s); t->next[id] = t->buckets[b]; t->buckets[b] = id;
    return id;
}

typedef struct {
    StrTab stab;
    int n_pi, n_po, *pis, *pos;
    uint8_t *is_pi, *is_po;
    int cap, *k, *ins;
    uint64_t *tt;
    uint8_t *has_lut;
    int *fo, *arr, *topo, n_topo;
} CNet;

static void cnet_grow(CNet *n, int need) {
    if (need <= n->cap) return;
    int nc = n->cap ? n->cap : 1024; while (nc < need) nc *= 2;
    n->is_pi = (uint8_t *)realloc(n->is_pi, (size_t)nc);
    n->is_po = (uint8_t *)realloc(n->is_po, (size_t)nc);
    n->k = (int *)realloc(n->k, (size_t)nc * sizeof(int));
    n->ins = (int *)realloc(n->ins, (size_t)nc * 6 * sizeof(int));
    n->tt = (uint64_t *)realloc(n->tt, (size_t)nc * sizeof(uint64_t));
    n->has_lut = (uint8_t *)realloc(n->has_lut, (size_t)nc);
    memset(n->is_pi + n->cap, 0, (size_t)(nc - n->cap));
    memset(n->is_po + n->cap, 0, (size_t)(nc - n->cap));
    memset(n->k + n->cap, 0, (size_t)(nc - n->cap) * sizeof(int));
    memset(n->tt + n->cap, 0, (size_t)(nc - n->cap) * sizeof(uint64_t));
    memset(n->has_lut + n->cap, 0, (size_t)(nc - n->cap));
    n->cap = nc;
}
static int cnet_id(CNet *n, const char *s) {
    int id = strtab_intern(&n->stab, s);
    cnet_grow(n, n->stab.count + 16);
    return id;
}

static int cnet_load_blif(CNet *n, const char *path) {
    memset(n, 0, sizeof(*n));
    strtab_init(&n->stab, 4096);
    cnet_grow(n, 4096);
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return -1; }
    size_t lcap = 1 << 20;
    char *line = (char *)malloc(lcap);
    int cur_out = -1, cur_k = 0;
    uint64_t cur_on = 0, cur_off = 0;
    int has_on = 0, has_off = 0;
    int in_exdc = 0;

    while (fgets(line, (int)lcap, f)) {
        size_t len = strlen(line);
        while (len >= 2 && line[len - 1] == '\n' && line[len - 2] == '\\') {
            len -= 2;
            if (!fgets(line + len, (int)(lcap - len), f)) break;
            len = strlen(line);
        }
        char *p = line;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '\0' || *p == '#') continue;
        if (*p == '.') {
            if (cur_out >= 0) {
                uint64_t fm = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
                if (has_on) n->tt[cur_out] = cur_on & fm;
                else if (has_off) n->tt[cur_out] = (~cur_off) & fm;
                else n->tt[cur_out] = 0ULL;
                cur_out = -1;
            }
            if (strncmp(p, ".exdc", 5) == 0) { in_exdc = 1; continue; }
            if (in_exdc) continue;
            if (strncmp(p, ".inputs", 7) == 0) {
                char *tok = strtok(p + 7, " \t\r\n");
                while (tok) {
                    int id = cnet_id(n, tok);
                    if (!n->is_pi[id]) {
                        n->is_pi[id] = 1;
                        n->pis = (int *)realloc(n->pis, (size_t)(n->n_pi + 1) * sizeof(int));
                        n->pis[n->n_pi++] = id;
                    }
                    tok = strtok(NULL, " \t\r\n");
                }
            } else if (strncmp(p, ".outputs", 8) == 0) {
                char *tok = strtok(p + 8, " \t\r\n");
                while (tok) {
                    int id = cnet_id(n, tok);
                    n->is_po[id] = 1;
                    n->pos = (int *)realloc(n->pos, (size_t)(n->n_po + 1) * sizeof(int));
                    n->pos[n->n_po++] = id;
                    tok = strtok(NULL, " \t\r\n");
                }
            } else if (strncmp(p, ".names", 6) == 0) {
                int toks[16], nt = 0;
                char *tok = strtok(p + 6, " \t\r\n");
                while (tok && nt < 16) { toks[nt++] = cnet_id(n, tok); tok = strtok(NULL, " \t\r\n"); }
                if (nt >= 1 && nt - 1 <= 6) {
                    cur_out = toks[nt - 1]; cur_k = nt - 1;
                    n->has_lut[cur_out] = 1; n->k[cur_out] = cur_k;
                    for (int j = 0; j < cur_k; j++) n->ins[cur_out * 6 + j] = toks[j];
                    cur_on = 0; cur_off = 0; has_on = 0; has_off = 0;
                }
            } else if (strncmp(p, ".end", 4) == 0) {
                break;
            }
        } else if (!in_exdc && cur_out >= 0) {
            char *t1 = strtok(p, " \t\r\n");
            char *t2 = strtok(NULL, " \t\r\n");
            if (cur_k == 0) {
                if (t1 && t1[0] == '1') { cur_on = 1ULL; has_on = 1; }
                else if (t1 && t1[0] == '0') { cur_off = 1ULL; has_off = 1; }
            } else if (t1 && t2) {
                uint64_t m = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
                for (int j = 0; j < cur_k; j++) {
                    if (t1[j] == '1') m &= BASE6[j];
                    else if (t1[j] == '0') m &= ~BASE6[j];
                }
                if (t2[0] == '1') { cur_on |= m; has_on = 1; }
                else if (t2[0] == '0') { cur_off |= m; has_off = 1; }
            }
        }
    }
    if (cur_out >= 0) {
        uint64_t fm = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
        if (has_on) n->tt[cur_out] = cur_on & fm;
        else if (has_off) n->tt[cur_out] = (~cur_off) & fm;
        else n->tt[cur_out] = 0ULL;
    }
    free(line); fclose(f);

    int nv = n->stab.count;
    n->fo = (int *)calloc((size_t)nv, sizeof(int));
    n->arr = (int *)calloc((size_t)nv, sizeof(int));
    n->topo = (int *)malloc((size_t)nv * sizeof(int));
    int *indeg = (int *)calloc((size_t)nv, sizeof(int));
    int *q = (int *)malloc((size_t)nv * sizeof(int));
    /* Reachable from POs (live LUTs) */
    uint8_t *live = (uint8_t *)calloc((size_t)nv, 1);
    int qt = 0;
    for (int i = 0; i < n->n_po; i++) {
        int id = n->pos[i];
        if (!live[id]) { live[id] = 1; q[qt++] = id; }
    }
    for (int qh = 0; qh < qt; qh++) {
        int u = q[qh];
        if (n->has_lut[u]) {
            for (int j = 0; j < n->k[u]; j++) {
                int w = n->ins[u * 6 + j];
                if (!live[w]) { live[w] = 1; q[qt++] = w; }
            }
        }
    }
    for (int u = 0; u < nv; u++) {
        if (!live[u]) n->has_lut[u] = 0;
    }
    /* Compute fanout & topological order */
    int *head = (int *)malloc((size_t)nv * sizeof(int));
    memset(head, -1, (size_t)nv * sizeof(int));
    int ecap = nv * 6 + 16, ecnt = 0;
    int *eto = (int *)malloc((size_t)ecap * sizeof(int));
    int *enext = (int *)malloc((size_t)ecap * sizeof(int));
    for (int u = 0; u < nv; u++) {
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            n->fo[w]++;
            if (n->has_lut[w]) {
                indeg[u]++;
                eto[ecnt] = u; enext[ecnt] = head[w]; head[w] = ecnt++;
            }
        }
    }
    int qh = 0; qt = 0;
    for (int u = 0; u < nv; u++) if (n->has_lut[u] && indeg[u] == 0) q[qt++] = u;
    n->n_topo = 0;
    while (qh < qt) {
        int u = q[qh++];
        n->topo[n->n_topo++] = u;
        int ma = 0;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            if (n->arr[w] > ma) ma = n->arr[w];
        }
        /* Match ABC counting: k==0 or buffer k==1? Keep standard LUT level = ma + (k>=2 ? 1 : (k==1 && tt==2 ? 0 : 1)) */
        int is_buf = (n->k[u] == 1 && (n->tt[u] == 2ULL || n->tt[u] == 1ULL));
        n->arr[u] = (n->k[u] == 0) ? 0 : (is_buf ? ma : ma + 1);
        for (int e = head[u]; e >= 0; e = enext[e]) {
            int v = eto[e];
            if (--indeg[v] == 0) q[qt++] = v;
        }
    }
    free(indeg); free(q); free(live); free(head); free(eto); free(enext);
    return 0;
}

static inline uint64_t eval_lut6_w(int k, const uint64_t *iw, uint64_t tt) {
    if (k == 0) return (tt & 1ULL) ? ~0ULL : 0ULL;
    uint64_t r = 0ULL;
    int rows = 1 << k;
    for (int m = 0; m < rows; m++) {
        if (!((tt >> m) & 1ULL)) continue;
        uint64_t c = ~0ULL;
        for (int j = 0; j < k; j++) c &= ((m >> j) & 1) ? iw[j] : ~iw[j];
        r |= c;
    }
    return r;
}

static inline int is_real_lut(const CNet *n, int u) {
    if (!n->has_lut[u]) return 0;
    if (n->k[u] == 0) return 0;
    if (n->k[u] == 1 && n->tt[u] == 2ULL) return 0; /* pure buffer */
    return 1;
}

static inline double bin_ent(double p) {
    if (p <= 1e-12 || p >= 1.0 - 1e-12) return 0.0;
    return -(p * log2(p) + (1.0 - p) * log2(1.0 - p));
}

typedef struct {
    int lut, edge, lev;
    double sum_h, psi_conc, psi_var;
    int low_h;
    double sum_inf, psi_inf;
    int weak_pin;
    double spec_ent, spec_deg;
    double sum_tc, psi_fan;
    int fo1_cnt;
    /* Per-node features indexed by node id */
    double *f_H, *f_Hvar, *f_minInf, *f_sumInf, *f_specEnt, *f_specDeg, *f_TC, *f_fo, *f_k;
} Metrics;

#define NW 32  /* 32 * 64 = 2048 sim vectors */

static void compute_metrics(const CNet *n, Metrics *m, int keep_node_feats) {
    memset(m, 0, sizeof(*m));
    int nv = n->stab.count;
    uint64_t *sim = (uint64_t *)calloc((size_t)nv * NW, sizeof(uint64_t));
    /* Deterministic splitmix64 seeded by PI name hash so two circuits with same PI names get identical PI vectors! */
    for (int i = 0; i < n->n_pi; i++) {
        int id = n->pis[i];
        uint64_t z = fnv1a(n->stab.names[id]) ^ 0x9E3779B97F4A7C15ULL;
        for (int w = 0; w < NW; w++) {
            z += 0x9E3779B97F4A7C15ULL;
            uint64_t x = z;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            sim[(size_t)id * NW + w] = x ^ (x >> 31);
        }
    }
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        int k = n->k[u];
        uint64_t tt = n->tt[u];
        for (int w = 0; w < NW; w++) {
            uint64_t iw[6];
            for (int j = 0; j < k; j++) iw[j] = sim[(size_t)n->ins[u * 6 + j] * NW + w];
            sim[(size_t)u * NW + w] = eval_lut6_w(k, iw, tt);
        }
    }
    double *Hnode = (double *)calloc((size_t)nv, sizeof(double));
    for (int id = 0; id < nv; id++) {
        int ones = 0;
        for (int w = 0; w < NW; w++) ones += __builtin_popcountll(sim[(size_t)id * NW + w]);
        Hnode[id] = bin_ent((double)ones / (double)(NW * 64));
    }
    if (keep_node_feats) {
        m->f_H = (double *)calloc((size_t)nv, sizeof(double));
        m->f_Hvar = (double *)calloc((size_t)nv, sizeof(double));
        m->f_minInf = (double *)calloc((size_t)nv, sizeof(double));
        m->f_sumInf = (double *)calloc((size_t)nv, sizeof(double));
        m->f_specEnt = (double *)calloc((size_t)nv, sizeof(double));
        m->f_specDeg = (double *)calloc((size_t)nv, sizeof(double));
        m->f_TC = (double *)calloc((size_t)nv, sizeof(double));
        m->f_fo = (double *)calloc((size_t)nv, sizeof(double));
        m->f_k = (double *)calloc((size_t)nv, sizeof(double));
    }

    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u)) continue;
        int k = n->k[u];
        m->lut++;
        m->edge += k;
        if (n->arr[u] > m->lev) m->lev = n->arr[u];

        double hu = Hnode[u];
        m->sum_h += hu;
        m->psi_conc += sqrt(hu);
        m->psi_var += hu * (1.0 - hu);
        if (hu < 0.25) m->low_h++;

        /* Care-set pin influences I_j(u) */
        double min_inf = 1.0, sum_inf_u = 0.0;
        for (int j = 0; j < k; j++) {
            int diff = 0;
            for (int w = 0; w < NW; w++) {
                uint64_t iw[6];
                for (int r = 0; r < k; r++) iw[r] = sim[(size_t)n->ins[u * 6 + r] * NW + w];
                iw[j] = ~iw[j];
                uint64_t flipped = eval_lut6_w(k, iw, n->tt[u]);
                diff += __builtin_popcountll(flipped ^ sim[(size_t)u * NW + w]);
            }
            double inf = (double)diff / (double)(NW * 64);
            m->sum_inf += inf;
            m->psi_inf += sqrt(inf);
            sum_inf_u += inf;
            if (inf < min_inf) min_inf = inf;
            if (inf < 0.05) m->weak_pin++;
        }

        /* Exact Walsh-Hadamard transform on 2^k truth table */
        int Nrows = 1 << k;
        double fw[64];
        for (int a = 0; a < Nrows; a++) fw[a] = ((n->tt[u] >> a) & 1ULL) ? -1.0 : 1.0;
        for (int len = 1; len < Nrows; len <<= 1) {
            for (int i = 0; i < Nrows; i += (len << 1)) {
                for (int j = 0; j < len; j++) {
                    double a = fw[i + j], b = fw[i + j + len];
                    fw[i + j] = a + b; fw[i + j + len] = a - b;
                }
            }
        }
        double sent = 0.0, sdeg = 0.0;
        double invN = 1.0 / (double)Nrows;
        for (int a = 0; a < Nrows; a++) {
            double c = fw[a] * invN;
            double p2 = c * c;
            if (p2 > 1e-12) sent -= p2 * log2(p2);
            sdeg += p2 * (double)__builtin_popcount((unsigned)a);
        }
        m->spec_ent += sent;
        m->spec_deg += sdeg;

        /* Local fanin Total Correlation: sum H(v_j) - H(FI(u)) */
        int cnt[64];
        memset(cnt, 0, (size_t)Nrows * sizeof(int));
        for (int w = 0; w < NW; w++) {
            uint64_t iw[6];
            for (int j = 0; j < k; j++) iw[j] = sim[(size_t)n->ins[u * 6 + j] * NW + w];
            for (int b = 0; b < 64; b++) {
                int idx = 0;
                for (int j = 0; j < k; j++) idx |= (int)(((iw[j] >> b) & 1ULL) << j);
                cnt[idx]++;
            }
        }
        double hj = 0.0, sum_in_h = 0.0;
        for (int j = 0; j < k; j++) sum_in_h += Hnode[n->ins[u * 6 + j]];
        for (int a = 0; a < Nrows; a++) {
            if (cnt[a] > 0) {
                double p = (double)cnt[a] / (double)(NW * 64);
                hj -= p * log2(p);
            }
        }
        double tc = sum_in_h - hj;
        if (tc < 0.0) tc = 0.0;
        m->sum_tc += tc;

        int fo_u = n->fo[u] + (n->is_po[u] ? 1 : 0);
        m->psi_fan += sqrt((double)fo_u);
        if (fo_u == 1) m->fo1_cnt++;

        if (keep_node_feats) {
            m->f_H[u] = hu;
            m->f_Hvar[u] = hu * (1.0 - hu);
            m->f_minInf[u] = min_inf;
            m->f_sumInf[u] = sum_inf_u;
            m->f_specEnt[u] = sent;
            m->f_specDeg[u] = sdeg;
            m->f_TC[u] = tc;
            m->f_fo[u] = (double)fo_u;
            m->f_k[u] = (double)k;
        }
    }
    free(sim); free(Hnode);
}

typedef struct { double val; int y; } Pair;
static int cmp_pair(const void *a, const void *b) {
    double da = ((const Pair *)a)->val, db = ((const Pair *)b)->val;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}
static double compute_auroc(const double *vals, const int *ys, int n) {
    Pair *arr = (Pair *)malloc((size_t)n * sizeof(Pair));
    int n_pos = 0, n_neg = 0;
    for (int i = 0; i < n; i++) {
        arr[i].val = vals[i]; arr[i].y = ys[i];
        if (ys[i]) n_pos++; else n_neg++;
    }
    if (n_pos == 0 || n_neg == 0) { free(arr); return 0.5; }
    qsort(arr, (size_t)n, sizeof(Pair), cmp_pair);
    double rank_sum = 0.0;
    for (int i = 0; i < n; ) {
        int j = i + 1;
        while (j < n && arr[j].val == arr[i].val) j++;
        double avg_rank = 0.5 * (double)(i + 1 + j);
        for (int k = i; k < j; k++) if (arr[k].y) rank_sum += avg_rank;
        i = j;
    }
    free(arr);
    return (rank_sum - 0.5 * (double)n_pos * (double)(n_pos + 1)) / ((double)n_pos * (double)n_neg);
}

static void print_row(const char *label, const Metrics *m) {
    double N = m->lut > 0 ? (double)m->lut : 1.0;
    printf("%-24s | %6d %7d %4d %5.3f | %6.4f %6.4f %6.4f %4d | %6.4f %6.4f %5d | %5.3f %5.3f | %5.3f | %5.3f %5.1f%%\n",
           label, m->lut, m->edge, m->lev, (double)m->edge / N,
           m->sum_h / N, m->psi_conc / N, m->psi_var / N, m->low_h,
           m->sum_inf / N, m->psi_inf / N, m->weak_pin,
           m->spec_ent / N, m->spec_deg / N,
           m->sum_tc / N,
           m->psi_fan / N, 100.0 * (double)m->fo1_cnt / N);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --table label1:f1 [label2:f2 ...] | --auroc label before.blif after.blif\n", argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "--table") == 0) {
        printf("%-24s | %6s %7s %4s %5s | %6s %6s %6s %4s | %6s %6s %5s | %5s %5s | %5s | %5s %6s\n",
               "Snapshot", "LUT", "Edge", "Lev", "E/L",
               "H/L", "H^.5/L", "Hvar/L", "LowH",
               "Inf/L", "I^.5/L", "WkPin",
               "SpEnt", "SpDeg", "TC/L", "Fan/L", "fo1%");
        printf("--------------------------------------------------------------------------------------------------------------------------------------------------\n");
        for (int i = 2; i < argc; i++) {
            char *colon = strchr(argv[i], ':');
            if (!colon) continue;
            *colon = '\0';
            const char *lbl = argv[i], *path = colon + 1;
            CNet net;
            if (cnet_load_blif(&net, path) != 0) continue;
            Metrics m;
            compute_metrics(&net, &m, 0);
            print_row(lbl, &m);
            fflush(stdout);
        }
    } else if (strcmp(argv[1], "--auroc") == 0 && argc >= 5) {
        const char *lbl = argv[2], *f_before = argv[3], *f_after = argv[4];
        CNet a, b;
        if (cnet_load_blif(&a, f_before) != 0 || cnet_load_blif(&b, f_after) != 0) return 1;
        Metrics ma;
        compute_metrics(&a, &ma, 1);
        int N = ma.lut;
        double *vH = (double *)malloc((size_t)N * sizeof(double));
        double *vHvar = (double *)malloc((size_t)N * sizeof(double));
        double *vMinInf = (double *)malloc((size_t)N * sizeof(double));
        double *vSumInf = (double *)malloc((size_t)N * sizeof(double));
        double *vSpecE = (double *)malloc((size_t)N * sizeof(double));
        double *vSpecD = (double *)malloc((size_t)N * sizeof(double));
        double *vTC = (double *)malloc((size_t)N * sizeof(double));
        double *vFo = (double *)malloc((size_t)N * sizeof(double));
        double *vK = (double *)malloc((size_t)N * sizeof(double));
        int *ys = (int *)malloc((size_t)N * sizeof(int));
        int idx = 0, n_elim = 0;
        for (int ti = 0; ti < a.n_topo; ti++) {
            int u = a.topo[ti];
            if (!is_real_lut(&a, u)) continue;
            const char *nm = a.stab.names[u];
            int bid = strtab_find(&b.stab, nm);
            int elim = (bid < 0 || !is_real_lut(&b, bid)) ? 1 : 0;
            /* Also check if same name survived with different fanins/TT (rewritten!) */
            if (!elim) {
                if (b.k[bid] != a.k[u] || b.tt[bid] != a.tt[u]) elim = 1;
                else {
                    for (int j = 0; j < a.k[u]; j++) {
                        if (strcmp(a.stab.names[a.ins[u * 6 + j]], b.stab.names[b.ins[bid * 6 + j]]) != 0) {
                            elim = 1; break;
                        }
                    }
                }
            }
            vH[idx] = ma.f_H[u];
            vHvar[idx] = ma.f_Hvar[u];
            vMinInf[idx] = ma.f_minInf[u];
            vSumInf[idx] = ma.f_sumInf[u];
            vSpecE[idx] = ma.f_specEnt[u];
            vSpecD[idx] = ma.f_specDeg[u];
            vTC[idx] = ma.f_TC[u];
            vFo[idx] = ma.f_fo[u];
            vK[idx] = ma.f_k[u];
            ys[idx] = elim;
            if (elim) n_elim++;
            idx++;
        }
        printf("AUROC [%-20s] (changed/elim=%4d / %5d = %4.1f%%): "
               "lowH=%.3f Hvar=%.3f lowMinInf=%.3f lowSumInf=%.3f lowSpE=%.3f lowSpD=%.3f hiTC=%.3f lowFo=%.3f hiK=%.3f\n",
               lbl, n_elim, idx, 100.0 * (double)n_elim / (double)(idx ? idx : 1),
               1.0 - compute_auroc(vH, ys, idx),
               compute_auroc(vHvar, ys, idx),
               1.0 - compute_auroc(vMinInf, ys, idx),
               1.0 - compute_auroc(vSumInf, ys, idx),
               1.0 - compute_auroc(vSpecE, ys, idx),
               1.0 - compute_auroc(vSpecD, ys, idx),
               compute_auroc(vTC, ys, idx),
               1.0 - compute_auroc(vFo, ys, idx),
               compute_auroc(vK, ys, idx));
    }
    return 0;
}
