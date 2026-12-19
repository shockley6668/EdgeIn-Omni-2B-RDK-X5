#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct TapState {
    bool active = false;
    int n_embd = 2048;
    std::vector<float> h0, h16, h24;
    bool got0 = false, got16 = false, got24 = false;
};

static bool eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (TapState *) user_data;
    if (!st->active) return true;
    const char * nm = ggml_get_name(t);
    if (!nm) return true;
    bool match = (std::strcmp(nm, "model.input_embed") == 0 ||
                  std::strcmp(nm, "l_out-15") == 0 ||
                  std::strcmp(nm, "result_norm") == 0);
    if (ask) return match;
    if (!match) return true;
    const int64_t ne0 = t->ne[0], ne1 = t->ne[1];
    if (ne0 != st->n_embd || ne1 < 1) return true;
    std::vector<float> tmp(ne0);
    const size_t offset = (size_t)(ne1 - 1) * ne0 * sizeof(float);
    ggml_backend_tensor_get(t, tmp.data(), offset, ne0 * sizeof(float));
    if (std::strcmp(nm, "model.input_embed") == 0) { st->h0 = std::move(tmp); st->got0 = true; }
    else if (std::strcmp(nm, "l_out-15") == 0)     { st->h16 = std::move(tmp); st->got16 = true; }
    else if (std::strcmp(nm, "result_norm") == 0)  { st->h24 = std::move(tmp); st->got24 = true; }
    return true;
}

static void rms_norm_append(const std::vector<float> & v, std::vector<float> & dst) {
    double ss = 0.0;
    for (float x : v) ss += (double)x * (double)x;
    float inv = (float)(1.0 / std::sqrt(ss / (double)v.size() + 1e-6));
    for (float x : v) dst.push_back(x * inv);
}

static std::vector<float> read_floats(const char * path) {
    FILE * f = std::fopen(path, "rb");
    if (!f) { return {}; }
    std::fseek(f, 0, SEEK_END);
    size_t sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<float> v(sz / sizeof(float));
    if (sz > 0 && std::fread(v.data(), 1, sz, f) != sz) { std::fclose(f); return {}; }
    std::fclose(f);
    return v;
}

static std::string read_text_file(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static bool is_all_space(const std::string & s) {
    if (s.empty()) return true;
    for (unsigned char c : s) {
        if (!std::isspace(c)) return false;
    }
    return true;
}

static std::vector<llama_token> tokenize_str(const llama_vocab * vocab, const std::string & s) {
    if (s.empty()) return {};
    std::vector<llama_token> toks(s.size() + 16);
    int n = llama_tokenize(vocab, s.c_str(), (int)s.size(), toks.data(), (int)toks.size(), false, true);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(vocab, s.c_str(), (int)s.size(), toks.data(), (int)toks.size(), false, true);
    }
    toks.resize(n);
    return toks;
}

static bool decode_tokens_seq(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos & cur_pos, bool want_last_logit) {
    for (size_t off = 0; off < toks.size(); off += 256) {
        int chunk = (int)std::min<size_t>(256, toks.size() - off);
        llama_batch b = llama_batch_init(chunk, 0, 1);
        b.n_tokens = chunk;
        for (int i = 0; i < chunk; i++) {
            b.token[i] = toks[off + i];
            b.pos[i] = cur_pos++;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (want_last_logit && (off + i + 1 == toks.size())) ? 1 : 0;
        }
        if (llama_decode(ctx, b) != 0) { llama_batch_free(b); return false; }
        llama_batch_free(b);
    }
    return true;
}

static bool decode_embds_seq(llama_context * ctx, int n_embd, const std::vector<float> & emb, llama_pos & cur_pos, bool want_last_logit) {
    int n_tok = (int)(emb.size() / n_embd);
    for (int off = 0; off < n_tok; off += 128) {
        int chunk = std::min(128, n_tok - off);
        llama_batch b = llama_batch_init(chunk, n_embd, 1);
        llama_pos * orig_pos = b.pos;
        std::vector<llama_pos> mrope_pos((size_t)chunk * 4, 0);
        b.n_tokens = chunk;
        std::memcpy(b.embd, emb.data() + (size_t)off * n_embd, (size_t)chunk * n_embd * sizeof(float));
        for (int i = 0; i < chunk; i++) {
            llama_pos p0 = cur_pos++;
            mrope_pos[i]             = p0;
            mrope_pos[chunk + i]     = p0;
            mrope_pos[2 * chunk + i] = p0;
            mrope_pos[3 * chunk + i] = 0;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (want_last_logit && (off + i + 1 == n_tok)) ? 1 : 0;
        }
        b.pos = mrope_pos.data();
        int rc = llama_decode(ctx, b);
        b.pos = orig_pos;
        llama_batch_free(b);
        if (rc != 0) return false;
    }
    return true;
}

struct RunResult {
    double prefill_ms = 0.0;
    double gen_ms = 0.0;
    int n_gen = 0;
    int n_prefill = 0;
};

static RunResult run_one(
    llama_context * ctx,
    const llama_vocab * vocab,
    int n_embd,
    TapState & tap,
    const std::string & pre_text,
    const std::string & post_text,
    const std::string & embd_path,
    const std::string & feat_out,
    const std::string & text_out,
    int n_predict,
    float temp,
    bool stream_stdout,
    bool stream_feats_protocol,
    const std::vector<uint8_t> * sys_state,
    llama_pos sys_pos
) {
    const double t_start = ggml_time_ms();
    llama_memory_clear(llama_get_memory(ctx), true);
    tap.active = false;

    llama_pos cur_pos = 0;
    bool used_sys = false;
    if (sys_state && !sys_state->empty()) {
        size_t loaded = llama_state_seq_set_data(ctx, sys_state->data(), sys_state->size(), 0);
        if (loaded > 0) {
            cur_pos = sys_pos;
            used_sys = true;
        }
    }
    const llama_pos start_pos = cur_pos;

    auto pre_toks = used_sys ? std::vector<llama_token>{} : tokenize_str(vocab, pre_text);
    auto post_toks = post_text.empty() ? std::vector<llama_token>{} : tokenize_str(vocab, post_text);
    std::vector<float> media_emb = embd_path.empty() ? std::vector<float>{} : read_floats(embd_path.c_str());
    bool has_embd = !media_emb.empty();

    if (!pre_toks.empty()) decode_tokens_seq(ctx, pre_toks, cur_pos, !has_embd && post_toks.empty());
    if (has_embd) decode_embds_seq(ctx, n_embd, media_emb, cur_pos, post_toks.empty());
    if (!post_toks.empty()) decode_tokens_seq(ctx, post_toks, cur_pos, true);
    const double t_prefill = ggml_time_ms();

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    if (temp <= 0.0f) llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(50));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(42));
    }

    const bool want_feat = !feat_out.empty();
    FILE * feat_fp = nullptr;
    if (want_feat && stream_feats_protocol) {
        feat_fp = std::fopen(feat_out.c_str(), "wb");
    }

    bool has_text = false, in_think = false;
    std::vector<float> all_feats, pending_space_feats;
    std::string reply_str;
    int n_gen = 0;
    int n_feat_rows = 0;

    for (int step = 0; step < n_predict; step++) {
        llama_token id = llama_sampler_sample(smpl, ctx, -1);
        llama_sampler_accept(smpl, id);
        if (llama_vocab_is_eog(vocab, id) || id == 248046 || id == 248044) break;

        char piece[256];
        int np = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
        std::string sp = (np > 0) ? std::string(piece, np) : "";
        bool is_ctrl = llama_vocab_is_control(vocab, id) || id >= 248044;
        if (sp == "<think>") { in_think = true; is_ctrl = true; }
        if (sp == "</think>") { in_think = false; is_ctrl = true; }

        bool space = is_all_space(sp);
        bool keep = !is_ctrl && !in_think && (!space || has_text);

        tap.active = (want_feat && keep);
        tap.got0 = tap.got16 = tap.got24 = false;
        llama_batch b = llama_batch_init(1, 0, 1);
        b.n_tokens = 1;
        b.token[0] = id;
        b.pos[0] = cur_pos++;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = 1;
        if (llama_decode(ctx, b) != 0) { llama_batch_free(b); break; }
        llama_batch_free(b);

        if (keep) {
            reply_str.append(sp);
            if (stream_stdout) {
                std::fwrite(sp.data(), 1, sp.size(), stdout);
                std::fflush(stdout);
            }
            if (want_feat && tap.got0 && tap.got16 && tap.got24) {
                std::vector<float> row;
                row.reserve(n_embd * 3);
                rms_norm_append(tap.h0,  row);
                rms_norm_append(tap.h16, row);
                rms_norm_append(tap.h24, row);
                if (space) {
                    pending_space_feats.insert(pending_space_feats.end(), row.begin(), row.end());
                } else {
                    if (feat_fp) {
                        if (!pending_space_feats.empty()) {
                            std::fwrite(pending_space_feats.data(), sizeof(float), pending_space_feats.size(), feat_fp);
                            n_feat_rows += (int)(pending_space_feats.size() / (n_embd * 3));
                            pending_space_feats.clear();
                        }
                        std::fwrite(row.data(), sizeof(float), row.size(), feat_fp);
                        std::fflush(feat_fp);
                        n_feat_rows += 1;
                        std::fprintf(stdout, "TOK %d\n", n_feat_rows);
                        std::fflush(stdout);
                    } else {
                        if (!pending_space_feats.empty()) {
                            all_feats.insert(all_feats.end(), pending_space_feats.begin(), pending_space_feats.end());
                            pending_space_feats.clear();
                        }
                        all_feats.insert(all_feats.end(), row.begin(), row.end());
                    }
                    has_text = true;
                }
            } else if (!space) {
                has_text = true;
            }
        }
        n_gen++;
    }
    const double t_end = ggml_time_ms();
    if (feat_fp) {
        std::fclose(feat_fp);
    } else if (want_feat) {
        FILE * f = std::fopen(feat_out.c_str(), "wb");
        if (f) { std::fwrite(all_feats.data(), sizeof(float), all_feats.size(), f); std::fclose(f); }
    }
    if (!text_out.empty()) {
        FILE * f = std::fopen(text_out.c_str(), "wb");
        if (f) { std::fwrite(reply_str.data(), 1, reply_str.size(), f); std::fclose(f); }
    }
    llama_sampler_free(smpl);
    RunResult rr;
    rr.prefill_ms = t_prefill - t_start;
    rr.gen_ms = t_end - t_prefill;
    rr.n_gen = n_gen;
    rr.n_prefill = (int)(cur_pos - start_pos - n_gen);
    return rr;
}

int main(int argc, char ** argv) {
    std::string model_path, pre_text, post_text, embd_path, feat_out, text_out;
    int n_predict = 160, n_threads = 8, n_ctx = 4096;
    float temp = 0.0f;
    bool server_mode = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) std::exit(1); return argv[++i]; };
        if (a == "-m") model_path = next();
        else if (a == "--pre") pre_text = next();
        else if (a == "--post") post_text = next();
        else if (a == "--embd") embd_path = next();
        else if (a == "--feat-out") feat_out = next();
        else if (a == "--text-out") text_out = next();
        else if (a == "-n") n_predict = std::atoi(next());
        else if (a == "-t") n_threads = std::atoi(next());
        else if (a == "-c") n_ctx = std::atoi(next());
        else if (a == "--temp") temp = (float) std::atof(next());
        else if (a == "--server") server_mode = true;
    }
    if (model_path.empty()) return 1;

    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);

    llama_backend_init();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), llama_model_default_params());
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd = llama_model_n_embd(model);

    TapState tap;
    tap.n_embd = n_embd;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = server_mode ? 256 : 1024;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.cb_eval = eval_cb;
    cparams.cb_eval_user_data = &tap;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) return 1;

    if (server_mode) {
        std::vector<uint8_t> sys_state;
        llama_pos sys_pos = 0;

        std::fprintf(stdout, "READY\n");
        std::fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            if (line.rfind("INIT_SYS ", 0) == 0) {
                std::string sys_path = line.substr(9);
                std::string sys_txt = read_text_file(sys_path);
                const double t0 = ggml_time_ms();
                llama_memory_clear(llama_get_memory(ctx), true);
                tap.active = false;
                sys_pos = 0;
                auto toks = tokenize_str(vocab, sys_txt);
                decode_tokens_seq(ctx, toks, sys_pos, false);
                size_t sz = llama_state_seq_get_size(ctx, 0);
                sys_state.resize(sz);
                size_t got = llama_state_seq_get_data(ctx, sys_state.data(), sz, 0);
                sys_state.resize(got);
                const double t1 = ggml_time_ms();
                std::fprintf(stdout, "SYS_OK %d %.1f %.1f\n", (int)sys_pos, t1 - t0, got / 1024.0);
                std::fflush(stdout);
            } else if (line.rfind("RUN ", 0) == 0 || line.rfind("STREAM ", 0) == 0) {
                bool is_stream = (line.rfind("STREAM ", 0) == 0);
                std::string dir = line.substr(is_stream ? 7 : 4);
                std::string pre = read_text_file(dir + "/pre.txt");
                std::string post = read_text_file(dir + "/post.txt");
                std::string emb = dir + "/embd.f32";
                FILE * ef = std::fopen(emb.c_str(), "rb");
                if (ef) std::fclose(ef); else emb.clear();
                bool use_sys = false;
                if (!sys_state.empty()) {
                    FILE * sf = std::fopen((dir + "/use_sys").c_str(), "rb");
                    if (sf) { std::fclose(sf); use_sys = true; }
                }
                int req_n = n_predict;
                float req_t = temp;
                std::string pstr = read_text_file(dir + "/params.txt");
                if (!pstr.empty()) {
                    std::istringstream iss(pstr);
                    iss >> req_n >> req_t;
                }
                auto rr = run_one(ctx, vocab, n_embd, tap, pre, post, emb,
                                  dir + "/feats.f32", dir + "/reply.txt",
                                  req_n, req_t, false, is_stream,
                                  use_sys ? &sys_state : nullptr, sys_pos);
                std::fprintf(stdout, "DONE %.1f %.1f %d %d\n", rr.prefill_ms, rr.gen_ms, rr.n_gen, rr.n_prefill);
                std::fflush(stdout);
            }
        }
    } else {
        auto rr = run_one(ctx, vocab, n_embd, tap, pre_text, post_text, embd_path,
                          feat_out, text_out, n_predict, temp, true, false, nullptr, 0);
        std::fprintf(stdout, "\n");
        std::fprintf(stderr, "[prefill: %d pos in %.2f s | gen: %d tok in %.2f s (%.1f tok/s)]\n",
                     rr.n_prefill, rr.prefill_ms / 1000.0,
                     rr.n_gen, rr.gen_ms / 1000.0,
                     rr.n_gen > 0 ? (rr.n_gen * 1000.0 / rr.gen_ms) : 0.0);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
