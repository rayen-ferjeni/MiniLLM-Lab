#include <cstdio>
#include <cstdlib>
#include <vector>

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

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "checkpoints/model_dense.bin";
    Model m;
    if (!load_model(path, m)) return 1;

    printf("vocab=%d block=%d layers=%d heads=%d embd=%d\n",
           m.cfg.vocab, m.cfg.block, m.cfg.n_layer, m.cfg.n_head, m.cfg.n_embd);
    printf("floats lus: %zu\n", m.data.size());
    printf("tok[0][0..4]: "); for (int i = 0; i < 5; i++) printf("%.6f ", m.tok[i]); printf("\n");
    printf("ln_f.w[0..4]: "); for (int i = 0; i < 5; i++) printf("%.6f ", m.lnf_w[i]); printf("\n");
    return 0;
}