// src/q4lite/q4_mixers_fn.cu - the production Mixers of strata-q4-lite: GatedDeltaNet (q4_gdn) and QSA attention (q4_attn) layers on the Flash-Next kernels at the q4_lite
// geometry.  The projections are Ling's S_K GEMVs (float activations) / fp32 GEMVs on the GpuModel weights; everything between them is q4_gdn.cu / q4_attn.cu.
//
// Speculative verify (checkpoint / rollback): after checkpoint() the next forward of N <= 16 tokens runs every GDN layer in verify mode (outputs only, the recurrent
// state and the conv history are NOT written; the inputs are kept) and every attention layer with an undo record for the indexer's raw tail.  rollback(pos0, n_keep)
// then commits the first n_keep tokens (n_keep = N accepts the whole window).  A window that is not followed by rollback() is committed in full by the next forward.
#include "q4_attn.hpp"
#include "q4_gdn.hpp"
#include "q4_mixers.hpp"
#include "q4_router.hpp"
#include "q4_kv_elastic.hpp"

#include "ling32_kernels.hpp"
#include "strata/kernels/mrope.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::q4lite {
namespace gprof {   // q4dev: STRATA_Q4_GDN_PROF=1: the parts of gdn() for N > 16 (synchronising), printed at exit
inline bool on() { static const bool b = std::getenv("STRATA_Q4_GDN_PROF") != nullptr; return b; }
struct Acc { double ms[8] = {0}; long n = 0; ~Acc() { if (n) std::fprintf(stderr, "q4dev gdn prof (%ld calls, ms/call): qkv+z %.3f  a+b %.3f  run %.3f  out %.3f\n", n, ms[0] / n, ms[1] / n, ms[2] / n, ms[3] / n); } };
inline Acc& acc() { static Acc a; return a; }
struct T { std::chrono::steady_clock::time_point t; cudaStream_t s; bool on_; T(cudaStream_t st, bool o) : s(st), on_(o) { if (on_) { cudaStreamSynchronize(s); t = std::chrono::steady_clock::now(); } }
    void lap(int k) { if (!on_) return; cudaStreamSynchronize(s); auto n = std::chrono::steady_clock::now(); acc().ms[k] += std::chrono::duration<double, std::milli>(n - t).count(); t = n; } };
}

namespace {

#define MX_CK(x, err) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { (err) = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } } while (0)

class Q4Mixers final : public Mixers {
public:
    ~Q4Mixers() override { destroy(); }

    bool init(const GpuModel& m, const EngineOptions& opt, std::string& err) override {
        destroy();
        m_ = &m;
        const Q4Cfg& c = m.cfg;
        MX_CK(cudaSetDevice(opt.device), err);
        MX_CK(cudaStreamCreate(&own_), err);
        gs_.hk = c.gdn_kheads; gs_.hv = c.gdn_vheads; gs_.S = c.gdn_kdim; gs_.conv_k = c.conv_k;
        as_.nh = c.n_head; as_.nkv = c.n_kv; as_.hd = c.head_dim; as_.n_rot = c.rope_dim;
        as_.ixh = c.ix_heads; as_.ixd = c.ix_dim; as_.ixb = c.ix_group; as_.ix_budget = c.ix_budget;
        maxn_ = std::max(opt.max_tokens, kGdnVerifyMax);
        max_ctx_ = (opt.max_ctx + 3) / 4 * 4;
        D_ = c.D;
        if (!attn_set_kv_format(opt.kv_format)) { err = "unknown --kv format"; return false; }
        if (!attn_global_init(as_, max_ctx_, err)) return false;
        global_ = true;
        const int nl = c.n_layers;
        // the owner's Loop (opt.loop_passes >= 2): the core layers get T - 1 extra state slots, slot = il + pass * n_layers (set_pass picks the pass)
        T_ = std::max(1, opt.loop_passes);
        nl_ = nl;
        pass_ = 0;
        gdn_.assign(nl * T_, {});
        attn_.assign(nl * T_, {});
        pos_.assign(nl * T_, 0);
        // arena
        size_t total = 0;
        auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
        const size_t M = (size_t) maxn_;
        const size_t proj = al(M * c.conv_dim() * 4) + al(M * c.val_dim() * 4) + 2 * al(M * gs_.hv * 4) + al(M * c.val_dim() * 4) + al(M * 2 * c.q_dim() * 4) + 2 * al(M * c.kv_dim() * 4) +
                            al(M * as_.ix_width() * 4) + al(M * c.q_dim() * 4) + al(M * c.val_dim() * 4);
        const size_t gsc = al(gdn_scratch_bytes(gs_, maxn_)), asc = al(attn_scratch_bytes(as_, maxn_, max_ctx_));
        size_t per_gdn = al(gdn_state_bytes(gs_)) + al(gdn_hist_bytes(gs_)) + al((size_t) gs_.hv * 4) + al(gdn_verify_bytes(gs_));
        ke_ = opt.kv_elastic;
        size_t per_attn = al(ke_ ? attn_state_bytes_ext(as_, max_ctx_) : attn_state_bytes(as_, max_ctx_)) + al((size_t) (2 * as_.hd + 2 * as_.ixd) * 4) + al(attn_verify_bytes(as_));
        // q4dev layer split: state for this stage's layers only (the others stay empty: every loop below skips a layer without state)
        lb_ = opt.layer_begin;
        le_ = opt.layer_end < 0 ? nl : opt.layer_end;
        auto mine = [&](int il) { return il >= lb_ && il < le_; };
        int n_g = 0, n_a = 0;
        for (int il = 0; il < nl; ++il) if (mine(il)) (c.is_full[il] ? n_a : n_g)++;
        int x_g = 0, x_a = 0;   // the Loop's extra slots
        for (int p = 1; p < T_; ++p)
            for (int il = opt.loop_core_start; il < opt.loop_core_end; ++il) (c.is_full[il] ? x_a : x_g)++;
        // q4dev batch slots: contexts 1..C-1 carry only state (no verify buffers, the weights / gammas are shared) and their own decode position record
        C_ = std::max(1, opt.contexts);
        cx_.clear();
        cur_ = 0;
        if (C_ > 1 && (T_ > 1 || !ke_ || static_cast<int>(opt.kv_ctx.size()) < C_ - 1)) { err = "batch contexts need the elastic KV (one KvElastic per extra context) and no Loop"; return false; }
        const size_t per_ctx = al(attn_decode_dev_bytes()) + (al(gdn_state_bytes(gs_)) + al(gdn_hist_bytes(gs_))) * n_g + al(ke_ ? attn_state_bytes_ext(as_, max_ctx_) : 0) * n_a;
        total = proj + gsc + asc + al(attn_decode_dev_bytes()) + al(attn_win_dev_bytes(as_)) + per_gdn * (n_g + x_g) + per_attn * (n_a + x_a) + per_ctx * (C_ - 1);
        MX_CK(cudaMalloc(&arena_, total), err);
        arena_bytes_ = total;
        uint8_t* p = (uint8_t*) arena_;
        auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return (void*) r; };
        pj_qkv_ = (float*) take((size_t) maxn_ * c.conv_dim() * 4);
        pj_z_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
        pj_a_ = (float*) take((size_t) maxn_ * gs_.hv * 4);
        pj_b_ = (float*) take((size_t) maxn_ * gs_.hv * 4);
        pj_y_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
        pj_q_ = (float*) take((size_t) maxn_ * 2 * c.q_dim() * 4);
        pj_k_ = (float*) take((size_t) maxn_ * c.kv_dim() * 4);
        pj_v_ = (float*) take((size_t) maxn_ * c.kv_dim() * 4);
        pj_ix_ = (float*) take((size_t) maxn_ * as_.ix_width() * 4);
        pj_o_ = (float*) take((size_t) maxn_ * c.q_dim() * 4);
        pj_r_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
        gdn_assign_scratch(take(gsc));
        if (!attn_scratch_assign(as_, maxn_, max_ctx_, take(asc), asc_)) { err = "attn scratch"; return false; }
        if (!attn_decode_dev_assign(take(attn_decode_dev_bytes()), dec_)) { err = "attn decode buffers"; return false; }
        if (!attn_win_dev_assign(as_, take(attn_win_dev_bytes(as_)), win_)) { err = "attn window buffers"; return false; }
        int n_attn_seen = 0, np = 0;
        if (ke_) {   // Q4-ELASTIC: 2 virtual pools (K, V) per attention layer, the first kv_init_cells mapped now
            KvPoolSpec sp[4];
            np = attn_kv_pool_specs(as_, max_ctx_, sp);
            std::vector<KvElastic::Pool> pools;
            for (int a = 0; a < n_a + x_a; ++a)   // the Loop's extra attention slots are elastic too
                for (int j = 0; j < np; ++j) pools.push_back({sp[j].per_cell, sp[j].full});
            if (!ke_->init(pools, std::min(opt.kv_init_cells, max_ctx_), err)) return false;
        }
        for (int il = 0; il < nl; ++il) {
            if (!mine(il)) continue;
            if (!c.is_full[il]) {
                G& g = gdn_[il];
                g.st.S = (float*) take(gdn_state_bytes(gs_));
                g.st.hist = (float*) take(gdn_hist_bytes(gs_));
                float* ssm_a = (float*) take((size_t) gs_.hv * 4);
                const GdnLayer& L = m.layers[il].gdn;
                gdn_ssm_a_from_alog(L.A_log, ssm_a, gs_.hv, 0);
                g.w = GdnWeights{L.conv, ssm_a, L.dt_bias, L.norm};
                if (!gdn_verify_assign(gs_, take(gdn_verify_bytes(gs_)), g.vb)) { err = "gdn verify"; return false; }
            } else {
                A& a = attn_[il];
                if (ke_) {
                    uint8_t* pl[4];
                    for (int j = 0; j < np; ++j) pl[j] = ke_->pool(n_attn_seen * np + j);
                    if (!attn_state_assign_ext(as_, max_ctx_, take(attn_state_bytes_ext(as_, max_ctx_)), pl, np, a.st)) { err = "attn state"; return false; }
                    ++n_attn_seen;
                } else if (!attn_state_assign(as_, max_ctx_, take(attn_state_bytes(as_, max_ctx_)), a.st)) { err = "attn state"; return false; }
                float* gam = (float*) take((size_t) (2 * as_.hd + 2 * as_.ixd) * 4);
                const AttnLayer& L = m.layers[il].attn;
                attn_gamma_1pw(L.q_norm, gam, as_.hd, 0);
                attn_gamma_1pw(L.k_norm, gam + as_.hd, as_.hd, 0);
                attn_gamma_1pw(L.ix_q_ln, gam + 2 * as_.hd, as_.ixd, 0);
                attn_gamma_1pw(L.ix_k_ln, gam + 2 * as_.hd + as_.ixd, as_.ixd, 0);
                a.w = AttnWeights{gam, gam + as_.hd, gam + 2 * as_.hd, gam + 2 * as_.hd + as_.ixd};
                if (!attn_verify_assign(as_, take(attn_verify_bytes(as_)), a.vb)) { err = "attn verify"; return false; }
            }
        }
        for (int p = 1; p < T_; ++p)
            for (int il = opt.loop_core_start; il < opt.loop_core_end; ++il) {
                const int sl = il + p * nl;
                if (!c.is_full[il]) {
                    G& g = gdn_[sl];
                    g.st.S = (float*) take(gdn_state_bytes(gs_));
                    g.st.hist = (float*) take(gdn_hist_bytes(gs_));
                    g.w = gdn_[il].w;
                    if (!gdn_verify_assign(gs_, take(gdn_verify_bytes(gs_)), g.vb)) { err = "gdn verify"; return false; }
                } else {
                    A& a = attn_[sl];
                    if (ke_) {
                        uint8_t* pl[4];
                        for (int j = 0; j < np; ++j) pl[j] = ke_->pool(n_attn_seen * np + j);
                        if (!attn_state_assign_ext(as_, max_ctx_, take(attn_state_bytes_ext(as_, max_ctx_)), pl, np, a.st)) { err = "attn state"; return false; }
                        ++n_attn_seen;
                    } else if (!attn_state_assign(as_, max_ctx_, take(attn_state_bytes(as_, max_ctx_)), a.st)) { err = "attn state"; return false; }
                    a.w = attn_[il].w;
                    if (!attn_verify_assign(as_, take(attn_verify_bytes(as_)), a.vb)) { err = "attn verify"; return false; }
                }
            }
        cx_.resize(static_cast<size_t>(C_));
        for (int cc = 1; cc < C_; ++cc) {
            Ctx& X = cx_[static_cast<size_t>(cc)];
            X.gdn.assign(nl, {});
            X.attn.assign(nl, {});
            X.pos.assign(nl, 0);
            X.ke = opt.kv_ctx[static_cast<size_t>(cc - 1)];
            if (!attn_decode_dev_assign(take(attn_decode_dev_bytes()), X.dec)) { err = "attn decode buffers (context)"; return false; }
            KvPoolSpec sp[4];
            const int npc = attn_kv_pool_specs(as_, max_ctx_, sp);
            std::vector<KvElastic::Pool> pools;
            for (int a = 0; a < n_a; ++a)
                for (int j = 0; j < npc; ++j) pools.push_back({sp[j].per_cell, sp[j].full});
            if (!X.ke->init(pools, std::min(opt.kv_init_cells, max_ctx_), err)) return false;
            int seen = 0;
            for (int il = 0; il < nl; ++il) {
                if (!mine(il)) continue;
                if (!c.is_full[il]) {
                    G& g = X.gdn[static_cast<size_t>(il)];
                    g.st.S = (float*) take(gdn_state_bytes(gs_));
                    g.st.hist = (float*) take(gdn_hist_bytes(gs_));
                    g.w = gdn_[il].w;
                } else {
                    A& a = X.attn[static_cast<size_t>(il)];
                    uint8_t* pl[4];
                    for (int j = 0; j < npc; ++j) pl[j] = X.ke->pool(seen * npc + j);
                    if (!attn_state_assign_ext(as_, max_ctx_, take(attn_state_bytes_ext(as_, max_ctx_)), pl, npc, a.st)) { err = "attn state (context)"; return false; }
                    ++seen;
                    a.w = attn_[il].w;
                }
            }
        }
        MX_CK(cudaDeviceSynchronize(), err);
        // warm-up of the graph-capturable decode kernels (lazy attributes / statics must not first run inside a stream capture)
        {
            int first = -1;
            for (int il = lb_; il < le_ && first < 0; ++il) if (c.is_full[il]) first = il;
            if (first >= 0) {
                cudaMemset(pj_q_, 0, (size_t) 2 * c.q_dim() * 4); cudaMemset(pj_k_, 0, (size_t) c.kv_dim() * 4); cudaMemset(pj_v_, 0, (size_t) c.kv_dim() * 4);
                cudaMemset(pj_ix_, 0, (size_t) as_.ix_width() * 4);
                attn_decode_set_pos(as_, dec_, 0, own_);
                if (!attn_decode_dev(as_, attn_[first].w, attn_[first].st, asc_, dec_, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, own_, err)) {
                    std::fprintf(stderr, "q4lite: graph-capturable attention decode unavailable (%s): attention layers stay eager\n", err.c_str());
                    err.clear();
                    cudaGetLastError();
                    dec_ok_ = false;
                } else {
                    MX_CK(cudaDeviceSynchronize(), err);
                }
                // the window kernels (n = 2..4), eagerly once: verify + commit of one GDN and one attention layer
                int gfirst = -1;
                for (int il = lb_; il < le_ && gfirst < 0; ++il) if (!c.is_full[il]) gfirst = il;
                const int32_t one = 1;
                cudaMemcpy(gsc_.keep, &one, 4, cudaMemcpyHostToDevice);
                cudaMemset(pj_qkv_, 0, (size_t) 4 * c.conv_dim() * 4); cudaMemset(pj_z_, 0, (size_t) 4 * c.val_dim() * 4);
                cudaMemset(pj_a_, 0, (size_t) 4 * gs_.hv * 4); cudaMemset(pj_b_, 0, (size_t) 4 * gs_.hv * 4);
                for (int n = 2; n <= 4 && win_ok_; ++n) {
                    std::string e2;
                    attn_win_set_pos(as_, win_, 8, n, own_);
                    bool ok = attn_window_dev(as_, attn_[first].w, attn_[first].st, asc_, win_, attn_[first].vb, n, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, own_, e2);
                    if (ok && gfirst >= 0) {
                        G& g = gdn_[gfirst];
                        ok = gdn_verify(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, n, pj_y_, own_, e2) &&
                             gdn_commit_dev(gs_, g.w, g.st, gsc_, g.vb, n, gsc_.keep, own_, e2);
                    }
                    if (ok) ok = attn_window_commit_dev(as_, attn_[first].w, attn_[first].st, win_, attn_[first].vb, n, gsc_.keep, own_, e2);
                    cudaDeviceSynchronize();
                    if (!ok || cudaGetLastError() != cudaSuccess) {
                        std::fprintf(stderr, "q4lite: graph-capturable verify windows unavailable (%s)\n", e2.c_str());
                        win_ok_ = false;
                    }
                }
            }
        }
        reset();
        for (int cc = 1; cc < C_; ++cc) {
            if (!set_ctx(cc, err)) return false;
            reset();
        }
        if (!set_ctx(0, err)) return false;
        MX_CK(cudaDeviceSynchronize(), err);
        return true;
    }

    int lb_ = 0, le_ = 0;   // q4dev: this stage's layers
    bool dec_ok_ = true;   // the device-position decode attention passed its warm-up
    bool win_ok_ = true;   // the window kernels (n = 2..4) passed their warm-up
    void destroy() override {
        cx_.clear();
        cur_ = 0;
        C_ = 1;
        if (arena_) { cudaDeviceSynchronize(); cudaFree(arena_); arena_ = nullptr; }
        if (own_) { cudaStreamDestroy(own_); own_ = nullptr; }
        if (global_) { attn_global_release(); global_ = false; }
    }

    void reset() override {
        if (!m_) return;
        for (size_t il = 0; il < gdn_.size(); ++il) {
            if (gdn_[il].st.S) { gdn_state_reset(gs_, gdn_[il].st, 0); gdn_[il].pending = false; gdn_[il].vb.n = 0; }
            if (attn_state_present(attn_[il].st)) { attn_state_reset(as_, attn_[il].st, 0); attn_[il].vb.n = 0; }
            pos_[il] = 0;
        }
        cudaDeviceSynchronize();
        verify_mode_ = false;
        if (ke_) ke_->shrink_to_initial();   // a new context: the KV chunks above the first cells go back to the experts
    }

    bool gdn(int il, const float* x, const float* xr, int N, int pos0, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        il += pass_ * nl_;   // the state slot of the current Loop pass (pass 0: the layer itself)
        G& g = gdn_[il];
        if (!g.st.S) { err = "gdn: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
        if (g.pending) {   // an earlier window that was not rolled back: all of it was accepted
            if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, g.vb.n, s, err)) return false;
            pos_[il] += pending_n_[il];
            g.pending = false;
        }
        // (no position check for GDN layers: graph decode replays them without the host)
        if (N < 1 || N > maxn_) { err = "gdn: N out of range"; return false; }
        const GdnLayer& W = m_->layers[il % nl_].gdn;
        const Q4Cfg& c = m_->cfg;
        gprof::T gt(s, gprof::on() && N > 16);
        if (gprof::on() && N > 16) ++gprof::acc().n;
        gemv_dense(W.qkv, xr, N, pj_qkv_, c.conv_dim(), s);
        gemv_dense(W.z, xr, N, pj_z_, c.val_dim(), s);
        gt.lap(0);
        if (N <= 4) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, N, pj_a_, pj_b_, s);
        else {
            L::gemv_f32(W.a, gs_.hv, D_, x, N, pj_a_, s);
            L::gemv_f32(W.b, gs_.hv, D_, x, N, pj_b_, s);
        }
        gt.lap(1);
        if (verify_mode_ && N <= kGdnVerifyMax) {
            if (!gdn_verify(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, N, pj_y_, s, err)) return false;
            g.pending = true;
            pending_n_[il] = N;
        } else {
            if (verify_mode_) { err = "gdn: a verify window holds at most 16 tokens"; return false; }
            if (!gdn_run(gs_, g.w, g.st, gsc_, pj_qkv_, pj_z_, pj_a_, pj_b_, N, pj_y_, s, err)) return false;
            pos_[il] = pos0 + N;
        }
        gt.lap(2);
        L::fwht128(pj_y_, pj_r_, N, c.val_dim(), s);   // out_proj is stored in the FWHT-128 domain on K
        gemv_dense(W.out, pj_r_, N, y, D_, s);
        gt.lap(3);
        return true;
    }

    bool attn(int il, const float* x, const float* xr, int N, int pos0, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        il += pass_ * nl_;
        A& a = attn_[il];
        if (!attn_state_present(a.st)) { err = "attn: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        if (a.pending) { a.pending = false; pos_[il] += pending_n_[il]; }   // previous window accepted in full
        if (pos0 != pos_[il]) { err = "attn: position " + std::to_string(pos0) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[il]) + " (after graph decode steps call set_decode_pos for each token)"; return false; }
        if (N < 1 || N > maxn_) { err = "attn: N out of range"; return false; }
        const AttnLayer& W = m_->layers[il % nl_].attn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.q, xr, N, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, xr, N, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, xr, N, pj_v_, c.kv_dim(), s);
        gemv_dense(W.ix_qk, xr, N, pj_ix_, as_.ix_width(), s);
        const bool vm = verify_mode_ && N <= kAttnVerifyMax;
        if (verify_mode_ && !vm) { err = "attn: a verify window holds at most 16 tokens"; return false; }
        if (!attn_run(as_, a.w, a.st, asc_, pj_q_, pj_k_, pj_v_, pj_ix_, N, pos0, pj_o_, s, err, opt_, vm ? &a.vb : nullptr)) return false;
        if (vm) { a.pending = true; pending_n_[il] = N; } else pos_[il] = pos0 + N;
        L::fwht128(pj_o_, pj_r_, N, c.q_dim(), s);
        gemv_dense(W.o, pj_r_, N, y, D_, s);
        return true;
    }

    bool decode_graph_ok() const override { return m_ != nullptr && !verify_mode_ && dec_ok_; }

    // the position of the next decode token goes to the device (one 1-thread kernel); the host trackers move to the position after it
    bool set_decode_pos(int pos, cudaStream_t s, std::string& err) override {
        if (!m_ || pos < 0 || pos >= max_ctx_) { err = "set_decode_pos: position out of range (max_ctx " + std::to_string(max_ctx_) + ")"; return false; }
        attn_decode_set_pos(as_, dec_, pos, s);
        for (size_t il = 0; il < pos_.size(); ++il) pos_[il] = pos + 1;
        return true;
    }

    // attn() for N = 1 at the device position: capturable (see q4_attn.hpp), the host position argument is gone
    bool attn_decode(int il, const float* x, const float* xr, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        A& a = attn_[il];
        if (!attn_state_present(a.st)) { err = "attn_decode: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        const AttnLayer& W = m_->layers[il % nl_].attn;
        const Q4Cfg& c = m_->cfg;
        (void) x;
        gemv_dense(W.q, xr, 1, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, xr, 1, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, xr, 1, pj_v_, c.kv_dim(), s);
        gemv_dense(W.ix_qk, xr, 1, pj_ix_, as_.ix_width(), s);
        if (!attn_decode_dev(as_, a.w, a.st, asc_, dec_, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, s, err)) return false;
        L::fwht128(pj_o_, pj_r_, 1, c.q_dim(), s);
        gemv_dense(W.o, pj_r_, 1, y, D_, s);
        return true;
    }

    void set_pass(int p) override { pass_ = p; }

    // ---- graph-capturable speculative windows (see q4_mixers.hpp)
    bool window_graph_ok(int n) const override { return m_ != nullptr && win_ok_ && n >= 1 && n <= kGdnVerifyMax; }

    bool set_window_pos(int pos, int n, cudaStream_t s, std::string& err) override {
        if (!m_ || n < 1 || n > kGdnVerifyMax || pos < 0 || pos + n > max_ctx_) { err = "set_window_pos: out of range"; return false; }
        attn_win_set_pos(as_, win_, pos, n, s);
        return true;
    }

    bool gdn_window(int il, const float* x, const float* xr, int n, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        G& g = gdn_[il];
        if (!g.st.S) { err = "gdn_window: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.qkv, xr, n, pj_qkv_, c.conv_dim(), s);
        gemv_dense(W.z, xr, n, pj_z_, c.val_dim(), s);
        if (n <= 4) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, n, pj_a_, pj_b_, s);
        else { L::gemv_f32(W.a, gs_.hv, D_, x, n, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, n, pj_b_, s); }
        if (!gdn_verify(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, n, pj_y_, s, err)) return false;
        L::fwht128(pj_y_, pj_r_, n, c.val_dim(), s);
        gemv_dense(W.out, pj_r_, n, y, D_, s);
        return true;
    }

    bool attn_window(int il, const float* x, const float* xr, int n, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        A& a = attn_[il];
        if (!attn_state_present(a.st)) { err = "attn_window: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        (void) x;
        gemv_dense(W.q, xr, n, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, xr, n, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, xr, n, pj_v_, c.kv_dim(), s);
        gemv_dense(W.ix_qk, xr, n, pj_ix_, as_.ix_width(), s);
        if (!attn_window_dev(as_, a.w, a.st, asc_, win_, a.vb, n, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, s, err)) return false;
        L::fwht128(pj_o_, pj_r_, n, c.q_dim(), s);
        gemv_dense(W.o, pj_r_, n, y, D_, s);
        return true;
    }

    bool commit_window(int n, const int32_t* keep_dev, cudaStream_t s, std::string& err) override {
        for (size_t il = 0; il < gdn_.size(); ++il) {
            if (gdn_[il].st.S) { if (!gdn_commit_dev(gs_, gdn_[il].w, gdn_[il].st, gsc_, gdn_[il].vb, n, keep_dev, s, err)) return false; }
            else if (attn_state_present(attn_[il].st)) { if (!attn_window_commit_dev(as_, attn_[il].w, attn_[il].st, win_, attn_[il].vb, n, keep_dev, s, err)) return false; }
        }
        return true;
    }

    void window_committed(int pos0, int n_keep) override {
        for (size_t il = 0; il < pos_.size(); ++il) { pos_[il] = pos0 + n_keep; gdn_[il].pending = false; attn_[il].pending = false; }
    }

    void sync_gdn_pos(int pos) override {
        for (size_t il = 0; il < gdn_.size(); ++il)
            if (gdn_[il].st.S) { pos_[il] = pos; gdn_[il].pending = false; }
    }

    void checkpoint() override { verify_mode_ = true; }

    bool rollback(int pos0, int n_keep, std::string& err) override {
        cudaDeviceSynchronize();   // the engine's stream is not ours: order the commit after its work (rollback has no stream argument)
        for (size_t il = 0; il < gdn_.size(); ++il) {
            G& g = gdn_[il];
            if (g.pending) {
                if (n_keep > g.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, n_keep, own_, err)) return false;
                g.pending = false;
                pos_[il] = pos0 + n_keep;
            }
            A& a = attn_[il];
            if (a.pending) {
                if (n_keep > a.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!attn_rollback(as_, a.w, a.st, asc_, a.vb, n_keep, own_, err, opt_)) return false;
                a.pending = false;
                pos_[il] = pos0 + n_keep;
            }
        }
        cudaDeviceSynchronize();
        verify_mode_ = false;
        return true;
    }

    size_t state_bytes() const override { return arena_bytes_; }
    size_t snap_bytes(int pos, bool full) const override {
        size_t b = 0;
        for (int il = 0; il < nl_; ++il) {
            if (gdn_[il].st.S) { if (!full) b += gdn_state_bytes(gs_) + gdn_hist_bytes(gs_); }   // full = the KV of a parked conversation: no recurrent state
            else if (attn_state_present(attn_[il].st)) b += attn_blob_bytes(as_, attn_[il].st, pos, full);
        }
        return b;
    }
    bool snap_io(int pos, bool full, uint8_t* host, bool save, cudaStream_t s, std::string& err) override {
        size_t off = 0;
        for (int il = 0; il < nl_; ++il) {
            if (gdn_[il].st.S) {
                if (full) continue;
                const size_t a = gdn_state_bytes(gs_), h = gdn_hist_bytes(gs_);
                cudaError_t e1 = save ? cudaMemcpyAsync(host + off, gdn_[il].st.S, a, cudaMemcpyDeviceToHost, s) : cudaMemcpyAsync(gdn_[il].st.S, host + off, a, cudaMemcpyHostToDevice, s);
                cudaError_t e2 = save ? cudaMemcpyAsync(host + off + a, gdn_[il].st.hist, h, cudaMemcpyDeviceToHost, s) : cudaMemcpyAsync(gdn_[il].st.hist, host + off + a, h, cudaMemcpyHostToDevice, s);
                if (e1 != cudaSuccess || e2 != cudaSuccess) { (void) cudaGetLastError(); err = std::string("snapshot copy (gdn): ") + cudaGetErrorString(e1 != cudaSuccess ? e1 : e2); return false; }
                off += a + h;
            } else if (attn_state_present(attn_[il].st)) {
                std::string why;
                if (!attn_blob_io(as_, attn_[il].st, pos, full, host + off, save, s, &why)) { err = "snapshot copy (attention, layer " + std::to_string(il) + "): " + why; return false; }
                off += attn_blob_bytes(as_, attn_[il].st, pos, full);
            }
        }
        if (!save && !full) {
            for (size_t il = 0; il < gdn_.size(); ++il) { gdn_[il].pending = false; gdn_[il].vb.n = 0; attn_[il].pending = false; attn_[il].vb.n = 0; }
            for (size_t il = 0; il < pos_.size(); ++il) pos_[il] = pos;
            verify_mode_ = false;
        }
        return true;
    }
    bool ensure_ctx(int cells, std::string& err) override { return !ke_ || ke_->ensure(cells, err); }

    // ---- q4dev batch slots (q4_mixers.hpp).  The active context lives in the members (gdn_, attn_, pos_, dec_, ke_); cx_[c] holds every other one
    // (cx_[cur_] is empty while cur_ is active).  set_ctx swaps vectors / small structs only.
    int n_ctx() const override { return C_; }
    bool set_ctx(int c, std::string& err) override {
        if (c < 0 || c >= C_) { err = "set_ctx: no context " + std::to_string(c); return false; }
        if (c == cur_) return true;
        if (verify_mode_) { err = "set_ctx: a speculative window is open"; return false; }
        for (size_t il = 0; il < gdn_.size(); ++il)
            if (gdn_[il].pending || attn_[il].pending) { err = "set_ctx: a speculative window is pending"; return false; }
        swap_in(cur_);   // the active one back into its storage
        swap_in(c);      // c into the members
        cur_ = c;
        return true;
    }
    bool ctx_copy(int src, int dst, int pos, cudaStream_t s, std::string& err) override {
        if (src < 0 || src >= C_ || dst < 0 || dst >= C_ || src == dst) { err = "ctx_copy: bad contexts"; return false; }
        if (pos < 0 || pos > max_ctx_) { err = "ctx_copy: bad position"; return false; }
        if (!ke_at(dst) || !ke_at(dst)->ensure(pos + 1, err)) { if (err.empty()) err = "ctx_copy: no elastic KV"; return false; }
        for (int il = 0; il < nl_; ++il) {
            G& a = g_at(src, il);
            G& b = g_at(dst, il);
            if (a.st.S) {
                if (a.pending) { err = "ctx_copy: a speculative window is pending"; return false; }
                MX_CK(cudaMemcpyAsync(b.st.S, a.st.S, gdn_state_bytes(gs_), cudaMemcpyDeviceToDevice, s), err);
                MX_CK(cudaMemcpyAsync(b.st.hist, a.st.hist, gdn_hist_bytes(gs_), cudaMemcpyDeviceToDevice, s), err);
                b.pending = false;
                b.vb.n = 0;
            } else if (attn_state_present(a_at(src, il).st)) {
                A& x = a_at(src, il);
                A& y = a_at(dst, il);
                if (x.pending) { err = "ctx_copy: a speculative window is pending"; return false; }
                std::string why;
                if (!attn_state_copy(as_, x.st, y.st, pos, s, &why)) { err = "ctx_copy (attention, layer " + std::to_string(il) + "): " + why; return false; }
                y.pending = false;
                y.vb.n = 0;
            }
        }
        std::vector<int>& pv = pos_at(dst);
        for (int& p : pv) p = pos;
        return true;
    }
    bool ensure_ctx_of(int c, int cells, std::string& err) override {
        if (c < 0 || c >= C_) { err = "ensure_ctx_of: bad context"; return false; }
        KvElastic* k = ke_at(c);
        return !k || k->ensure(cells, err);
    }
    bool set_rows_pos(int B, const int* ctx, const int* pos, cudaStream_t s, std::string& err) override {
        if (!m_ || !dec_ok_) { err = "rows: the device-position attention decode is unavailable"; return false; }
        for (int r = 0; r < B; ++r) {
            const int c = ctx[r];
            if (c < 0 || c >= C_ || pos[r] < 0 || pos[r] >= max_ctx_) { err = "rows: bad context / position"; return false; }
            for (int q = 0; q < r; ++q) if (ctx[q] == c) { err = "rows: a context twice in one step"; return false; }
            attn_decode_set_pos(as_, dec_at(c), pos[r], s);
            for (int& p : pos_at(c)) p = pos[r] + 1;
        }
        return true;
    }
    void set_rows_tables(int B, const int32_t* const* tabs) override { row_tabs_.assign(tabs, tabs + B); }
    bool gdn_rows(int il, const float* x, const float* xr, int B, const int* ctx, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        if (verify_mode_) { err = "gdn_rows: a verify window is open"; return false; }
        if (B < 1 || B > maxn_) { err = "gdn_rows: B out of range"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.qkv, xr, B, pj_qkv_, c.conv_dim(), s);
        gemv_dense(W.z, xr, B, pj_z_, c.val_dim(), s);
        if (B <= 4) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, B, pj_a_, pj_b_, s);
        else { L::gemv_f32(W.a, gs_.hv, D_, x, B, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, B, pj_b_, s); }
        for (int r = 0; r < B; ++r) {
            G& g = g_at(ctx[r], il);
            if (!g.st.S) { err = "gdn_rows: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
            if (g.pending) {   // context 0: a window that was not rolled back was accepted in full
                if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, g.vb.n, s, err)) return false;
                g.pending = false;
            }
            const size_t ru = static_cast<size_t>(r);
            if (!gdn_run(gs_, g.w, g.st, gsc_, pj_qkv_ + ru * c.conv_dim(), pj_z_ + ru * c.val_dim(), pj_a_ + ru * gs_.hv, pj_b_ + ru * gs_.hv, 1, pj_y_ + ru * c.val_dim(), s, err))
                return false;
        }
        L::fwht128(pj_y_, pj_r_, B, c.val_dim(), s);
        gemv_dense(W.out, pj_r_, B, y, D_, s);
        return true;
    }
    bool attn_rows(int il, const float* x, const float* xr, int B, const int* ctx, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        (void) x;
        if (verify_mode_) { err = "attn_rows: a verify window is open"; return false; }
        if (B < 1 || B > maxn_) { err = "attn_rows: B out of range"; return false; }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.q, xr, B, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, xr, B, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, xr, B, pj_v_, c.kv_dim(), s);
        gemv_dense(W.ix_qk, xr, B, pj_ix_, as_.ix_width(), s);
        const int32_t* tab0 = strata::kernels::mrope_table();
        for (int r = 0; r < B; ++r) {
            if (r < static_cast<int>(row_tabs_.size()) && row_tabs_[static_cast<size_t>(r)]) strata::kernels::mrope_table_set(row_tabs_[static_cast<size_t>(r)]);
            A& a = a_at(ctx[r], il);
            if (!attn_state_present(a.st)) { err = "attn_rows: layer " + std::to_string(il) + " is not an attention layer"; return false; }
            a.pending = false;
            const size_t ru = static_cast<size_t>(r);
            if (!attn_decode_dev(as_, a.w, a.st, asc_, dec_at(ctx[r]), pj_q_ + ru * 2 * c.q_dim(), pj_k_ + ru * c.kv_dim(), pj_v_ + ru * c.kv_dim(), pj_ix_ + ru * as_.ix_width(),
                                 pj_o_ + ru * c.q_dim(), s, err)) {
                strata::kernels::mrope_table_set(tab0);
                return false;
            }
        }
        strata::kernels::mrope_table_set(tab0);
        L::fwht128(pj_o_, pj_r_, B, c.q_dim(), s);
        gemv_dense(W.o, pj_r_, B, y, D_, s);
        return true;
    }

private:
    struct G { GdnWeights w; GdnState st; GdnVerifyBuf vb; bool pending = false; };
    struct A { AttnWeights w; AttnState st; AttnVerifyBuf vb; bool pending = false; };
    struct Ctx { std::vector<G> gdn; std::vector<A> attn; std::vector<int> pos; AttnDecodeDev dec; KvElastic* ke = nullptr; };
    std::vector<Ctx> cx_;
    int cur_ = 0, C_ = 1;
    std::vector<const int32_t*> row_tabs_;
    void swap_in(int c) {
        Ctx& X = cx_[static_cast<size_t>(c)];
        std::swap(gdn_, X.gdn);
        std::swap(attn_, X.attn);
        std::swap(pos_, X.pos);
        std::swap(dec_, X.dec);
        std::swap(ke_, X.ke);
    }
    G& g_at(int c, int il) { return c == cur_ ? gdn_[static_cast<size_t>(il)] : cx_[static_cast<size_t>(c)].gdn[static_cast<size_t>(il)]; }
    A& a_at(int c, int il) { return c == cur_ ? attn_[static_cast<size_t>(il)] : cx_[static_cast<size_t>(c)].attn[static_cast<size_t>(il)]; }
    std::vector<int>& pos_at(int c) { return c == cur_ ? pos_ : cx_[static_cast<size_t>(c)].pos; }
    const AttnDecodeDev& dec_at(int c) const { return c == cur_ ? dec_ : cx_[static_cast<size_t>(c)].dec; }
    KvElastic* ke_at(int c) const { return c == cur_ ? ke_ : cx_[static_cast<size_t>(c)].ke; }

    // a non-null stream for the commit / rollback kernels (the native indexer refuses the default stream); synchronised by rollback() itself
    cudaStream_t rb_stream() {
        if (!rb_stream_) cudaStreamCreateWithFlags(&rb_stream_, cudaStreamNonBlocking);
        return rb_stream_;
    }
    cudaStream_t rb_stream_ = nullptr;

    void gdn_assign_scratch(void* base) { gdn_scratch_assign(gs_, maxn_, base, gsc_); }

    const GpuModel* m_ = nullptr;
    GdnShape gs_;
    AttnShape as_;
    AttnOptions opt_;
    GdnScratch gsc_;
    AttnScratch asc_;
    AttnDecodeDev dec_;
    AttnWinDev win_;
    std::vector<G> gdn_;
    std::vector<A> attn_;
    std::vector<int> pos_;
    int pending_n_[160] = {};
    int pass_ = 0, T_ = 1, nl_ = 40;
    int maxn_ = 0, max_ctx_ = 0, D_ = 0;
    bool verify_mode_ = false, global_ = false;
    cudaStream_t own_ = nullptr;   // the native Flash-Next kernels refuse the legacy default stream: warm-up and rollback use this one
    KvElastic* ke_ = nullptr;
    void* arena_ = nullptr;
    size_t arena_bytes_ = 0;
    float *pj_qkv_ = nullptr, *pj_z_ = nullptr, *pj_a_ = nullptr, *pj_b_ = nullptr, *pj_y_ = nullptr, *pj_q_ = nullptr, *pj_k_ = nullptr, *pj_v_ = nullptr, *pj_ix_ = nullptr,
          *pj_o_ = nullptr, *pj_r_ = nullptr;
};

}  // namespace

std::unique_ptr<Mixers> make_mixers() { return std::unique_ptr<Mixers>(new Q4Mixers()); }

}  // namespace strata::q4lite
