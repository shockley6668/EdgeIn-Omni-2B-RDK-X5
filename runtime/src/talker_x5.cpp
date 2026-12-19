#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

struct QLinear {
    int out_dim = 0, in_dim = 0;
    const int8_t * w = nullptr;   // [out_dim, in_dim], in_dim multiple of 16
    const float  * s = nullptr;   // [out_dim]
    const float  * b = nullptr;   // [out_dim] or nullptr
};

static inline void quantize_row_i8(const float * x, int n, int8_t * q, float & scale) {
    float amax = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = std::fabs(x[i]);
        if (a > amax) amax = a;
    }
    if (amax < 1e-12f) {
        scale = 0.0f;
        std::memset(q, 0, n);
        return;
    }
    scale = amax / 127.0f;
    const float inv = 127.0f / amax;
    for (int i = 0; i < n; i++) {
        int v = (int) std::lrintf(x[i] * inv);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        q[i] = (int8_t) v;
    }
}

static void qgemv(const QLinear & L, const int8_t * qx, float sx, float * y) {
    const int M = L.out_dim, K = L.in_dim;
    if (sx == 0.0f) {
        for (int m = 0; m < M; m++) y[m] = L.b ? L.b[m] : 0.0f;
        return;
    }
    #pragma omp parallel for schedule(static) if(M >= 256)
    for (int m = 0; m < M; m++) {
        const int8_t * row = L.w + (size_t) m * K;
        int32_t acc = 0;
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t vacc0 = vdupq_n_s32(0), vacc1 = vdupq_n_s32(0);
        int k = 0;
        for (; k + 32 <= K; k += 32) {
            vacc0 = vdotq_s32(vacc0, vld1q_s8(row + k),      vld1q_s8(qx + k));
            vacc1 = vdotq_s32(vacc1, vld1q_s8(row + k + 16), vld1q_s8(qx + k + 16));
        }
        acc = vaddvq_s32(vaddq_s32(vacc0, vacc1));
        for (; k < K; k++) acc += (int32_t) row[k] * (int32_t) qx[k];
#else
        for (int k = 0; k < K; k++) acc += (int32_t) row[k] * (int32_t) qx[k];
#endif
        y[m] = (float) acc * (L.s[m] * sx) + (L.b ? L.b[m] : 0.0f);
    }
}

static void rms_norm(const float * x, const float * w, int n, float eps, float * out) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / (float) n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void rope_inplace(float * x, int n_heads, int head_dim, int pos, const float * inv_freq) {
    const int half = head_dim / 2;
    float cos_t[64], sin_t[64];
    for (int i = 0; i < half; i++) {
        float ang = (float) pos * inv_freq[i];
        cos_t[i] = std::cos(ang);
        sin_t[i] = std::sin(ang);
    }
    for (int h = 0; h < n_heads; h++) {
        float * v = x + h * head_dim;
        for (int i = 0; i < half; i++) {
            float a = v[i], b = v[i + half];
            v[i]        = a * cos_t[i] - b * sin_t[i];
            v[i + half] = b * cos_t[i] + a * sin_t[i];
        }
    }
}

struct Qwen3Layer {
    const float * in_norm = nullptr;
    const float * post_norm = nullptr;
    const float * q_norm = nullptr;
    const float * k_norm = nullptr;
    QLinear q, k, v, o, gate, up, down;
};

struct Qwen3Stack {
    int n_layers = 0, hidden = 1024, ffn = 3072, n_heads = 16, n_kv = 8, head_dim = 128;
    float eps = 1e-6f;
    const float * inv_freq = nullptr;
    const float * final_norm = nullptr;
    std::vector<Qwen3Layer> layers;
    std::vector<float> k_cache, v_cache; // [n_layers, max_seq, n_kv * head_dim]
    int max_seq = 0, cur_pos = 0;

    void alloc_cache(int cap) {
        max_seq = cap;
        cur_pos = 0;
        k_cache.assign((size_t) n_layers * cap * n_kv * head_dim, 0.0f);
        v_cache.assign((size_t) n_layers * cap * n_kv * head_dim, 0.0f);
    }
    void reset() { cur_pos = 0; }

    // Run 1 token step at cur_pos, writing post-final_norm hidden into out_h (size 1024)
    void step_one(const float * in_emb, float * out_h) {
        float h[1024], xn[1024], qbuf[2048], kbuf[1024], vbuf[1024], attn_out[2048], proj[1024];
        std::vector<float> gbuf(ffn), ubuf(ffn);
        int8_t qx[3072];
        float sx = 0.0f;
        std::memcpy(h, in_emb, sizeof(float) * hidden);
        const int kv_dim = n_kv * head_dim;
        const int group = n_heads / n_kv;
        const float scale = 1.0f / std::sqrt((float) head_dim);

        for (int l = 0; l < n_layers; l++) {
            const auto & L = layers[l];
            rms_norm(h, L.in_norm, hidden, eps, xn);
            quantize_row_i8(xn, hidden, qx, sx);
            qgemv(L.q, qx, sx, qbuf);
            qgemv(L.k, qx, sx, kbuf);
            qgemv(L.v, qx, sx, vbuf);

            for (int hd = 0; hd < n_heads; hd++)
                rms_norm(qbuf + hd * head_dim, L.q_norm, head_dim, eps, qbuf + hd * head_dim);
            for (int hd = 0; hd < n_kv; hd++)
                rms_norm(kbuf + hd * head_dim, L.k_norm, head_dim, eps, kbuf + hd * head_dim);

            rope_inplace(qbuf, n_heads, head_dim, cur_pos, inv_freq);
            rope_inplace(kbuf, n_kv,    head_dim, cur_pos, inv_freq);

            float * kc_base = k_cache.data() + ((size_t) l * max_seq) * kv_dim;
            float * vc_base = v_cache.data() + ((size_t) l * max_seq) * kv_dim;
            std::memcpy(kc_base + (size_t) cur_pos * kv_dim, kbuf, sizeof(float) * kv_dim);
            std::memcpy(vc_base + (size_t) cur_pos * kv_dim, vbuf, sizeof(float) * kv_dim);

            const int T = cur_pos + 1;
            #pragma omp parallel for schedule(static) if(T >= 32)
            for (int hd = 0; hd < n_heads; hd++) {
                const int kvh = hd / group;
                const float * qv = qbuf + hd * head_dim;
                float scores[2048];
                float smax = -1e30f;
                for (int t = 0; t < T; t++) {
                    const float * kv = kc_base + (size_t) t * kv_dim + kvh * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; d++) dot += qv[d] * kv[d];
                    scores[t] = dot * scale;
                    if (scores[t] > smax) smax = scores[t];
                }
                float ssum = 0.0f;
                for (int t = 0; t < T; t++) {
                    scores[t] = std::exp(scores[t] - smax);
                    ssum += scores[t];
                }
                float inv_s = 1.0f / ssum;
                float * ov = attn_out + hd * head_dim;
                std::memset(ov, 0, sizeof(float) * head_dim);
                for (int t = 0; t < T; t++) {
                    const float w = scores[t] * inv_s;
                    const float * vv = vc_base + (size_t) t * kv_dim + kvh * head_dim;
                    for (int d = 0; d < head_dim; d++) ov[d] += w * vv[d];
                }
            }

            quantize_row_i8(attn_out, n_heads * head_dim, qx, sx);
            qgemv(L.o, qx, sx, proj);
            for (int i = 0; i < hidden; i++) h[i] += proj[i];

            rms_norm(h, L.post_norm, hidden, eps, xn);
            quantize_row_i8(xn, hidden, qx, sx);
            qgemv(L.gate, qx, sx, gbuf.data());
            qgemv(L.up,   qx, sx, ubuf.data());
            for (int i = 0; i < ffn; i++) {
                float g = gbuf[i];
                gbuf[i] = (g / (1.0f + std::exp(-g))) * ubuf[i];
            }
            quantize_row_i8(gbuf.data(), ffn, qx, sx);
            qgemv(L.down, qx, sx, proj);
            for (int i = 0; i < hidden; i++) h[i] += proj[i];
        }
        rms_norm(h, final_norm, hidden, eps, out_h);
        cur_pos++;
    }
};

struct TalkerEngine {
    std::vector<uint8_t> blob;
    Qwen3Stack main_bb, res_bb;
    QLinear text_proj, q0_head, eos_head, read_head;
    QLinear res_heads[15];
    const float * code_emb[16]; // [2048, 1024]
    const float * prefix;       // [9, 1024]
    const float * tts_eos;      // [1024]
    const float * tts_pad;      // [1024]
    const float * codec_bos;    // [1024]
};

static int sample_topk(const float * logits, int V, int top_k, float temp, std::mt19937 & rng) {
    if (temp <= 0.0f || top_k == 1) {
        return (int) (std::max_element(logits, logits + V) - logits);
    }
    std::vector<std::pair<float, int>> items(V);
    for (int i = 0; i < V; i++) items[i] = { logits[i] / temp, i };
    int k = (top_k > 0 && top_k < V) ? top_k : V;
    std::partial_sort(items.begin(), items.begin() + k, items.end(),
                      [](const auto & a, const auto & b) { return a.first > b.first; });
    float m = items[0].first, sum = 0.0f;
    std::vector<float> probs(k);
    for (int i = 0; i < k; i++) { probs[i] = std::exp(items[i].first - m); sum += probs[i]; }
    std::uniform_real_distribution<float> dist(0.0f, sum);
    float r = dist(rng), acc = 0.0f;
    for (int i = 0; i < k; i++) {
        acc += probs[i];
        if (r <= acc) return items[i].second;
    }
    return items[k - 1].second;
}

extern "C" {

TalkerEngine * talker_load(const char * bin_path) {
    FILE * f = std::fopen(bin_path, "rb");
    if (!f) return nullptr;
    std::fseek(f, 0, SEEK_END);
    size_t sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    auto * E = new TalkerEngine();
    E->blob.resize(sz);
    if (std::fread(E->blob.data(), 1, sz, f) != sz) { std::fclose(f); delete E; return nullptr; }
    std::fclose(f);

    const uint8_t * ptr = E->blob.data();
    auto take = [&](size_t bytes) -> const void * {
        size_t aligned = (bytes + 63) & ~size_t(63);
        const void * r = ptr;
        ptr += aligned;
        return r;
    };
    auto take_f = [&](size_t count) -> const float * { return (const float *) take(count * sizeof(float)); };
    auto take_q = [&](int out_d, int in_d, bool has_b) -> QLinear {
        QLinear L; L.out_dim = out_d; L.in_dim = in_d;
        L.w = (const int8_t *) take((size_t) out_d * in_d);
        L.s = take_f(out_d);
        L.b = has_b ? take_f(out_d) : nullptr;
        return L;
    };

    uint32_t magic = *(const uint32_t *) take(64);
    if (magic != 0x544C4B38) { delete E; return nullptr; }

    E->prefix    = take_f(9 * 1024);
    E->tts_eos   = take_f(1024);
    E->tts_pad   = take_f(1024);
    E->codec_bos = take_f(1024);
    for (int i = 0; i < 16; i++) E->code_emb[i] = take_f(2048 * 1024);

    E->text_proj = take_q(1024, 6144, true);
    E->q0_head   = take_q(2048, 1024, false);
    E->eos_head  = take_q(1,    1024, false);
    E->read_head = take_q(1,    1024, true);

    auto load_stack = [&](Qwen3Stack & S, int nl, int ffn, int cap) {
        S.n_layers = nl; S.ffn = ffn;
        S.inv_freq = take_f(64);
        S.final_norm = take_f(1024);
        S.layers.resize(nl);
        for (int l = 0; l < nl; l++) {
            auto & L = S.layers[l];
            L.in_norm   = take_f(1024);
            L.post_norm = take_f(1024);
            L.q_norm    = take_f(128);
            L.k_norm    = take_f(128);
            L.q    = take_q(2048, 1024, false);
            L.k    = take_q(1024, 1024, false);
            L.v    = take_q(1024, 1024, false);
            L.o    = take_q(1024, 2048, false);
            L.gate = take_q(ffn,  1024, false);
            L.up   = take_q(ffn,  1024, false);
            L.down = take_q(1024, ffn,  false);
        }
        S.alloc_cache(cap);
    };
    load_stack(E->main_bb, 12, 3072, 1600);
    load_stack(E->res_bb,   2, 1664, 16);
    for (int i = 0; i < 15; i++) E->res_heads[i] = take_q(2048, 1024, false);
    return E;
}

void talker_free(TalkerEngine * E) { delete E; }

// Generate up to max_frames x 16 RVQ codes from [n_tokens, 6144] Thinker features. Returns actual frame count.
int talker_generate(TalkerEngine * E, const float * feats, int n_tokens, int max_frames,
                    float temp, int top_k, float rep_pen, int seed, int32_t * out_codes) {
    E->main_bb.reset();
    std::mt19937 rng((uint32_t) seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    // Pre-project all token features [n_tokens, 6144] -> [n_tokens, 1024]
    std::vector<float> tproj((size_t) n_tokens * 1024);
    int8_t qx6[6144]; float sx = 0.0f;
    for (int t = 0; t < n_tokens; t++) {
        quantize_row_i8(feats + (size_t) t * 6144, 6144, qx6, sx);
        qgemv(E->text_proj, qx6, sx, tproj.data() + (size_t) t * 1024);
    }

    int read_idx = 0;
    bool read_next = true, text_end_consumed = false;
    std::vector<uint8_t> seen(2048, 0);
    int32_t prev_codes[16] = {0};
    float hidden[1024], inp[1024];

    // Prefill 9 prefix embeddings on first frame
    for (int p = 0; p < 9; p++) {
        E->main_bb.step_one(E->prefix + p * 1024, hidden);
    }

    static const int G_START[5] = {1, 2, 4, 7, 11};
    static const int G_END[5]   = {2, 4, 7, 11, 16};
    static const float R_TEMP[5] = {0.3f, 0.3f, 0.3f, 0.2f, 0.2f};

    int frames = 0;
    while (frames < max_frames) {
        const float * txt = nullptr;
        if (text_end_consumed || !read_next) {
            txt = E->tts_pad;
        } else if (read_idx < n_tokens) {
            txt = tproj.data() + (size_t) read_idx * 1024;
            read_idx++;
        } else {
            text_end_consumed = true;
            txt = E->tts_eos;
        }

        if (frames == 0) {
            for (int i = 0; i < 1024; i++) inp[i] = E->codec_bos[i] + txt[i];
        } else {
            std::memcpy(inp, txt, sizeof(float) * 1024);
            for (int g = 0; g < 16; g++) {
                const float * ce = E->code_emb[g] + (size_t) prev_codes[g] * 1024;
                for (int i = 0; i < 1024; i++) inp[i] += ce[i];
            }
        }
        E->main_bb.step_one(inp, hidden);

        int8_t qh[1024];
        quantize_row_i8(hidden, 1024, qh, sx);
        float read_logit = 0.0f;
        qgemv(E->read_head, qh, sx, &read_logit);
        float read_prob = 1.0f / (1.0f + std::exp(-read_logit));
        read_next = (temp <= 0.0f) ? (read_logit > 0.0f) : (u01(rng) < read_prob);

        float logits[2049];
        qgemv(E->q0_head,  qh, sx, logits);
        qgemv(E->eos_head, qh, sx, logits + 2048);
        if (rep_pen != 1.0f) {
            for (int c = 0; c < 2048; c++) {
                if (seen[c]) logits[c] = (logits[c] < 0.0f) ? (logits[c] * rep_pen) : (logits[c] / rep_pen);
            }
        }
        if (!text_end_consumed) logits[2048] = -1e30f;

        int q0 = sample_topk(logits, 2049, top_k, temp, rng);
        if (q0 == 2048) break;
        seen[q0] = 1;
        prev_codes[0] = q0;

        // Residual predictor for codebooks 1..15
        E->res_bb.reset();
        float r_hidden[1024];
        E->res_bb.step_one(hidden, r_hidden);
        E->res_bb.step_one(E->code_emb[0] + (size_t) q0 * 1024, r_hidden);
        for (int g = 0; g < 5; g++) {
            quantize_row_i8(r_hidden, 1024, qh, sx);
            float r_logits[2048];
            for (int c = G_START[g]; c < G_END[g]; c++) {
                qgemv(E->res_heads[c - 1], qh, sx, r_logits);
                float rt = (temp <= 0.0f) ? 0.0f : R_TEMP[g];
                prev_codes[c] = sample_topk(r_logits, 2048, 50, rt, rng);
            }
            if (g < 4) {
                float step_emb[1024] = {0};
                for (int c = G_START[g]; c < G_END[g]; c++) {
                    const float * ce = E->code_emb[c] + (size_t) prev_codes[c] * 1024;
                    for (int i = 0; i < 1024; i++) step_emb[i] += ce[i];
                }
                E->res_bb.step_one(step_emb, r_hidden);
            }
        }

        std::memcpy(out_codes + (size_t) frames * 16, prev_codes, sizeof(int32_t) * 16);
        frames++;
    }
    return frames;
}


struct TalkerStream {
    TalkerEngine * E;
    int max_frames;
    float temp;
    int top_k;
    float rep_pen;
    std::mt19937 rng;
    std::uniform_real_distribution<float> u01;
    std::vector<float> tproj;
    int n_tokens = 0;
    int read_idx = 0;
    bool read_next = true;
    bool text_end_consumed = false;
    bool finished = false;
    std::vector<uint8_t> seen;
    int32_t prev_codes[16] = {0};
    int frames = 0;
    TalkerStream(TalkerEngine * e, int mf, float t, int tk, float rp, int seed)
        : E(e), max_frames(mf), temp(t), top_k(tk), rep_pen(rp), rng((uint32_t)seed), u01(0.0f, 1.0f), seen(2048, 0) {
        E->main_bb.reset();
        float hidden[1024];
        for (int p = 0; p < 9; p++) {
            E->main_bb.step_one(E->prefix + p * 1024, hidden);
        }
    }
};

void * talker_stream_begin(TalkerEngine * E, int max_frames, float temp, int top_k, float rep_pen, int seed) {
    return new TalkerStream(E, max_frames, temp, top_k, rep_pen, seed);
}

void talker_stream_push(void * handle, const float * feat_6144) {
    auto * S = reinterpret_cast<TalkerStream *>(handle);
    int8_t qx6[6144]; float sx = 0.0f;
    quantize_row_i8(feat_6144, 6144, qx6, sx);
    size_t old_sz = S->tproj.size();
    S->tproj.resize(old_sz + 1024);
    qgemv(S->E->text_proj, qx6, sx, S->tproj.data() + old_sz);
    S->n_tokens++;
}

// Returns: 1 = emitted 1 frame into out_code16, 0 = EOS/finished, -1 = need more text tokens
int talker_stream_step(void * handle, int text_done, int32_t * out_code16) {
    auto * S = reinterpret_cast<TalkerStream *>(handle);
    auto * E = S->E;
    if (S->finished || S->frames >= S->max_frames) return 0;

    const float * txt = nullptr;
    if (S->text_end_consumed || !S->read_next) {
        txt = E->tts_pad;
    } else if (S->read_idx < S->n_tokens) {
        txt = S->tproj.data() + (size_t)S->read_idx * 1024;
        S->read_idx++;
    } else if (text_done) {
        S->text_end_consumed = true;
        txt = E->tts_eos;
    } else {
        return -1; // wait for more Thinker tokens
    }

    float hidden[1024], inp[1024];
    if (S->frames == 0) {
        for (int i = 0; i < 1024; i++) inp[i] = E->codec_bos[i] + txt[i];
    } else {
        std::memcpy(inp, txt, sizeof(float) * 1024);
        for (int g = 0; g < 16; g++) {
            const float * ce = E->code_emb[g] + (size_t)S->prev_codes[g] * 1024;
            for (int i = 0; i < 1024; i++) inp[i] += ce[i];
        }
    }
    E->main_bb.step_one(inp, hidden);

    int8_t qh[1024]; float sx = 0.0f;
    quantize_row_i8(hidden, 1024, qh, sx);
    float read_logit = 0.0f;
    qgemv(E->read_head, qh, sx, &read_logit);
    float read_prob = 1.0f / (1.0f + std::exp(-read_logit));
    S->read_next = (S->temp <= 0.0f) ? (read_logit > 0.0f) : (S->u01(S->rng) < read_prob);

    float logits[2049];
    qgemv(E->q0_head,  qh, sx, logits);
    qgemv(E->eos_head, qh, sx, logits + 2048);
    if (S->rep_pen != 1.0f) {
        for (int c = 0; c < 2048; c++) {
            if (S->seen[c]) logits[c] = (logits[c] < 0.0f) ? (logits[c] * S->rep_pen) : (logits[c] / S->rep_pen);
        }
    }
    if (!S->text_end_consumed) logits[2048] = -1e30f;

    int q0 = sample_topk(logits, 2049, S->top_k, S->temp, S->rng);
    if (q0 == 2048) { S->finished = true; return 0; }
    S->seen[q0] = 1;
    S->prev_codes[0] = q0;

    static const int G_START[5] = {1, 2, 4, 7, 11};
    static const int G_END[5]   = {2, 4, 7, 11, 16};
    static const float R_TEMP[5] = {0.3f, 0.3f, 0.3f, 0.2f, 0.2f};

    E->res_bb.reset();
    float r_hidden[1024];
    E->res_bb.step_one(hidden, r_hidden);
    E->res_bb.step_one(E->code_emb[0] + (size_t)q0 * 1024, r_hidden);
    for (int g = 0; g < 5; g++) {
        quantize_row_i8(r_hidden, 1024, qh, sx);
        float r_logits[2048];
        for (int c = G_START[g]; c < G_END[g]; c++) {
            qgemv(E->res_heads[c - 1], qh, sx, r_logits);
            float rt = (S->temp <= 0.0f) ? 0.0f : R_TEMP[g];
            S->prev_codes[c] = sample_topk(r_logits, 2048, 50, rt, S->rng);
        }
        if (g < 4) {
            float step_emb[1024] = {0};
            for (int c = G_START[g]; c < G_END[g]; c++) {
                const float * ce = E->code_emb[c] + (size_t)S->prev_codes[c] * 1024;
                for (int i = 0; i < 1024; i++) step_emb[i] += ce[i];
            }
            E->res_bb.step_one(step_emb, r_hidden);
        }
    }
    std::memcpy(out_code16, S->prev_codes, sizeof(int32_t) * 16);
    S->frames++;
    return 1;
}

void talker_stream_free(void * handle) { delete reinterpret_cast<TalkerStream *>(handle); }

} // extern "C"
