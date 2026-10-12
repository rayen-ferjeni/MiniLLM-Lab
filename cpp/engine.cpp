#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

struct Config { int vocab, block, n_layer, n_head, n_embd; };

struct Layer {
    float *ln1_w, *ln1_b, *qkv, *proj, *ln2_w, *ln2_b, *ffn0, *ffn2;
};

struct Model {
    Config cfg;
    std::vector<float> data;          // tous les poids dans un seul bloc
    float *tok, *pos, *lnf_w, *lnf_b;
    std::vector<Layer> layers;
};

bool load_model(const char* path, Model& m) {
    FILE* f = fopen(path, "rb");
    if (!f) { printf("Impossible d'ouvrir %s\n", path); return false; }

    int hdr[5];
    if (fread(hdr, sizeof(int), 5, f) != 5) { printf("En-tete illisible\n"); return false; }
    m.cfg = {hdr[0], hdr[1], hdr[2], hdr[3], hdr[4]};

    size_t V = m.cfg.vocab, B = m.cfg.block, L = m.cfg.n_layer, C = m.cfg.n_embd;
    size_t per_layer = 4 * C + 12 * C * C;          // 2 LayerNorm + qkv + proj + ffn
    size_t total = V * C + B * C + L * per_layer + 2 * C;

    m.data.resize(total);
    size_t got = fread(m.data.data(), sizeof(float), total, f);
    bool extra = (fgetc(f) != EOF);                 // il ne doit rien rester dans le fichier
    fclose(f);
    if (got != total || extra) {
        printf("Taille inattendue: lu %zu floats sur %zu attendus (octets en trop: %d)\n", got, total, (int)extra);
        return false;
    }

    float* p = m.data.data();
    auto take = [&](size_t n) { float* r = p; p += n; return r; };

    m.tok = take(V * C);
    m.pos = take(B * C);
    m.layers.resize(L);
    for (auto& l : m.layers) {
        l.ln1_w = take(C);         l.ln1_b = take(C);
        l.qkv   = take(3 * C * C); l.proj  = take(C * C);
        l.ln2_w = take(C);         l.ln2_b = take(C);
        l.ffn0  = take(4 * C * C); l.ffn2  = take(4 * C * C);
    }
    m.lnf_w = take(C);
    m.lnf_b = take(C);
    return true;
}

// ---------- les briques ----------

// LayerNorm d'un vecteur de taille C (variance "biaisée", eps = 1e-5, comme PyTorch)
void layernorm(float* out, const float* x, const float* w, const float* b, int C) {
    float mean = 0.f;
    for (int i = 0; i < C; i++) mean += x[i];
    mean /= C;
    float var = 0.f;
    for (int i = 0; i < C; i++) { float d = x[i] - mean; var += d * d; }
    var /= C;
    float inv = 1.0f / std::sqrt(var + 1e-5f);
    for (int i = 0; i < C; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

// out[T x O] = x[T x I] * W^T, avec W de forme [O x I] (comme nn.Linear sans biais)
void linear(float* out, const float* x, const float* W, int T, int I, int O) {
    for (int t = 0; t < T; t++) {
        const float* xr = x + (size_t)t * I;
        for (int o = 0; o < O; o++) {
            const float* wr = W + (size_t)o * I;
            float s = 0.f;
            for (int i = 0; i < I; i++) s += xr[i] * wr[i];
            out[(size_t)t * O + o] = s;
        }
    }
}

// GELU exacte (celle de nn.GELU() par defaut, pas l'approximation tanh)
inline float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678f)); }

// ---------- le modele ----------
// Calcule les logits du DERNIER token de la sequence (on traite tout le prompt, sans cache)
std::vector<float> forward_last_logits(const Model& m, const std::vector<int>& ids) {
    const int C = m.cfg.n_embd, H = m.cfg.n_head, hd = C / H;
    const int V = m.cfg.vocab, T = (int)ids.size();

    std::vector<float> x(T * C), h(T * C), qkv(T * 3 * C), att(T * C), tmp(T * C), ff(T * 4 * C), w(T);

    // embedding = token + position
    for (int t = 0; t < T; t++)
        for (int c = 0; c < C; c++)
            x[t * C + c] = m.tok[(size_t)ids[t] * C + c] + m.pos[(size_t)t * C + c];

    for (const Layer& l : m.layers) {
        // ---- attention ----
        for (int t = 0; t < T; t++) layernorm(&h[t * C], &x[t * C], l.ln1_w, l.ln1_b, C);
        linear(qkv.data(), h.data(), l.qkv, T, C, 3 * C);   // par token: [Q (C) | K (C) | V (C)]

        for (int hh = 0; hh < H; hh++) {
            for (int t = 0; t < T; t++) {
                const float* q = &qkv[t * 3 * C + hh * hd];
                float maxv = -1e30f;
                for (int s = 0; s <= t; s++) {               // causal: seulement s <= t
                    const float* k = &qkv[s * 3 * C + C + hh * hd];
                    float dot = 0.f;
                    for (int d = 0; d < hd; d++) dot += q[d] * k[d];
                    w[s] = dot / std::sqrt((float)hd);
                    maxv = std::max(maxv, w[s]);
                }
                float sum = 0.f;                              // softmax stable
                for (int s = 0; s <= t; s++) { w[s] = std::exp(w[s] - maxv); sum += w[s]; }
                for (int d = 0; d < hd; d++) {
                    float acc = 0.f;
                    for (int s = 0; s <= t; s++) acc += w[s] * qkv[s * 3 * C + 2 * C + hh * hd + d];
                    att[t * C + hh * hd + d] = acc / sum;
                }
            }
        }
        linear(tmp.data(), att.data(), l.proj, T, C, C);
        for (int i = 0; i < T * C; i++) x[i] += tmp[i];       // residuel

        // ---- FFN ----
        for (int t = 0; t < T; t++) layernorm(&h[t * C], &x[t * C], l.ln2_w, l.ln2_b, C);
        linear(ff.data(), h.data(), l.ffn0, T, C, 4 * C);
        for (int i = 0; i < T * 4 * C; i++) ff[i] = gelu(ff[i]);
        linear(tmp.data(), ff.data(), l.ffn2, T, 4 * C, C);
        for (int i = 0; i < T * C; i++) x[i] += tmp[i];       // residuel
    }

    // ---- sortie: LayerNorm finale + lm_head (= la matrice tok, "weight tying") ----
    std::vector<float> xf(C), logits(V);
    layernorm(xf.data(), &x[(size_t)(T - 1) * C], m.lnf_w, m.lnf_b, C);
    for (int v = 0; v < V; v++) {
        float s = 0.f;
        const float* row = m.tok + (size_t)v * C;
        for (int c = 0; c < C; c++) s += xf[c] * row[c];
        logits[v] = s;
    }
    return logits;
}

bool load_reference(const char* path, int V, std::vector<int>& ids, std::vector<float>& logits) {
    FILE* f = fopen(path, "rb");
    if (!f) { printf("Impossible d'ouvrir %s\n", path); return false; }
    int n = 0;
    if (fread(&n, sizeof(int), 1, f) != 1 || n <= 0 || n > 4096) { printf("reference illisible\n"); return false; }
    ids.resize(n);
    logits.resize(V);
    bool ok = fread(ids.data(), sizeof(int), n, f) == (size_t)n &&
              fread(logits.data(), sizeof(float), V, f) == (size_t)V;
    fclose(f);
    if (!ok) printf("reference: taille inattendue\n");
    return ok;
}

int argmax(const std::vector<float>& v) {
    return (int)(std::max_element(v.begin(), v.end()) - v.begin());
}

int main(int argc, char** argv) {
    const char* model_path = argc > 1 ? argv[1] : "checkpoints/model_dense.bin";
    const char* ref_path   = argc > 2 ? argv[2] : "checkpoints/reference.bin";

    Model m;
    if (!load_model(model_path, m)) return 1;
    printf("vocab=%d block=%d layers=%d heads=%d embd=%d | floats lus: %zu\n",
           m.cfg.vocab, m.cfg.block, m.cfg.n_layer, m.cfg.n_head, m.cfg.n_embd, m.data.size());

    std::vector<int> ids;
    std::vector<float> ref;
    if (!load_reference(ref_path, m.cfg.vocab, ids, ref)) return 1;
    printf("prompt: %zu tokens\n", ids.size());

    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> out = forward_last_logits(m, ids);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    float maxdiff = 0.f;
    for (size_t i = 0; i < out.size(); i++) maxdiff = std::max(maxdiff, std::fabs(out[i] - ref[i]));

    printf("\nlogits C++    [0..4]: "); for (int i = 0; i < 5; i++) printf("%.5f ", out[i]); printf("\n");
    printf("logits PyTorch[0..4]: "); for (int i = 0; i < 5; i++) printf("%.5f ", ref[i]); printf("\n");
    printf("difference max      : %.2e\n", maxdiff);
    printf("token predit C++    : %d | PyTorch: %d\n", argmax(out), argmax(ref));
    printf("temps (prompt entier): %.2f ms\n", ms);
    printf(maxdiff < 1e-3f && argmax(out) == argmax(ref) ? "\nOK: le moteur C++ est fidele a PyTorch\n"
                                                         : "\nERREUR: les resultats ne correspondent pas\n");
    return 0;
}