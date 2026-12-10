// src/q4lite/q4_model.cu - see q4_model.hpp
#include "q4_model.hpp"
#include "q4_tier.hpp"
#include "q4_prefill.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>

namespace strata::q4lite {

namespace {
constexpr size_t kAlign = 256;
constexpr size_t kStage = 64ull << 20;
inline size_t align_up(size_t n, size_t a = kAlign) { return (n + a - 1) / a * a; }
std::string cuda_err(cudaError_t e, const std::string& what) { return what + ": " + cudaGetErrorString(e); }
}  // namespace

struct LoaderImpl {
    GpuModel& m;
    const Q4File& f;
    const LoadOptions& opt;
    std::string& err;
    bool dry = true;
    size_t cursor = 0;
    size_t side_cursor = 0;    // q4dev: offsets in m.side_ (the packable S8_K originals)
    bool side_on = !std::getenv("STRATA_Q4_PACK_KEEP_ORIG");
    uint8_t* stage = nullptr;
    uint64_t verify_fail = 0;

    LoaderImpl(GpuModel& mm, const Q4File& ff, const LoadOptions& o, std::string& e) : m(mm), f(ff), opt(o), err(e) {}

    size_t slot(size_t bytes) { const size_t at = cursor; cursor += align_up(bytes); return at; }
    const uint8_t* dev(size_t at) const { return dry ? nullptr : m.arena_ + at; }

    bool put_bytes(size_t at, const void* host, size_t n) {
        if (dry) return true;
        cudaError_t e = cudaMemcpy(m.arena_ + at, host, n, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D"); return false; }
        return true;
    }

    bool upload_raw(const TensorInfo& t, int section, size_t at, uint8_t* base_ptr = nullptr) {
        if (dry) return true;
        uint8_t* const B = base_ptr ? base_ptr : m.arena_;
        const uint64_t base = f.section_offset(section) + t.off;
        for (uint64_t done = 0; done < t.bytes; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, t.bytes - done));
            if (!f.reader().read_at(base + done, stage, n, err)) return false;
            cudaError_t e = cudaMemcpy(B + at + done, stage, n, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D"); return false; }
            if (opt.verify_upload) {
                std::vector<uint8_t> back(n);
                cudaMemcpy(back.data(), B + at + done, n, cudaMemcpyDeviceToHost);
                if (std::memcmp(back.data(), stage, n) != 0) ++verify_fail;
            }
        }
        return true;
    }

    const TensorInfo* find(const std::string& name, int section = 1) {
        const TensorInfo* t = section == 1 ? f.man().find(name) : f.man().find2(name);
        if (!t) err = "the file has no tensor " + name;
        return t;
    }

    bool shape_is(const TensorInfo& t, std::initializer_list<int64_t> want) {
        bool ok = t.shape.size() == want.size();
        size_t i = 0;
        for (auto w : want) ok = ok && i < t.shape.size() && t.shape[i++] == w;
        if (!ok) {
            std::string a, b;
            for (auto d : t.shape) a += std::to_string(d) + " ";
            for (auto d : want) b += std::to_string(d) + " ";
            err = "tensor " + t.name + " has shape [ " + a + "], expected [ " + b + "]";
        }
        return ok;
    }

    // S_K matrix [rows, cols]
    bool mat(const std::string& name, int rows, int cols, DevMat& out) {
        const TensorInfo* t = find(name);
        if (!t || !shape_is(*t, {rows, cols})) return false;
        if (!ling32::fmt_is_sk(t->fmt)) { err = "tensor " + name + " is not an S_K matrix (" + t->fmt_str + ")"; return false; }
        if (cols % 256) { err = "tensor " + name + ": cols not a multiple of 256"; return false; }
        const int code = ling32::fmt_sk_code(t->fmt);
        if (t->bytes != static_cast<uint64_t>(rows) * (cols / 256) * sk_bytes(code)) { err = "tensor " + name + ": byte count"; return false; }
        // q4dev: the matrices build_packed_s8 packs (S8_K, cols % 64 == 0; not the embedding, not the shared expert's gate / up) go to the side block
        const bool side = side_on && code == 8 && cols % 64 == 0 && &out != &m.embed && name.find("shared_expert.gate_proj") == std::string::npos &&
                          name.find("shared_expert.up_proj") == std::string::npos;
        if (side) {
            const size_t at = side_cursor;
            side_cursor += align_up(t->bytes);
            if (!upload_raw(*t, 1, at, m.side_)) return false;
            out.p = dry ? nullptr : m.side_ + at;
        } else {
            const size_t at = slot(t->bytes);
            if (!upload_raw(*t, 1, at)) return false;
            out.p = dev(at);
        }
        out.code = code;
        out.rows = rows;
        out.cols = cols;
        m.trunk_bytes += t->bytes;
        return true;
    }

    // float32 vector / matrix on the device (F32 as is; BF16 / F16 / S_K widened on the host).  shape (optional): checked when non-empty.
    bool f32(const std::string& name, int64_t numel, const float*& out) {
        const TensorInfo* t = find(name);
        if (!t) return false;
        if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
        const size_t at = slot(static_cast<size_t>(numel) * 4);
        if (!dry) {
            std::vector<float> v;
            if (!f.read_float(*t, 1, v, err) || !put_bytes(at, v.data(), v.size() * 4)) return false;
        }
        out = reinterpret_cast<const float*>(dev(at));
        m.trunk_bytes += static_cast<uint64_t>(numel) * 4;
        return true;
    }

    bool hc(const std::string& p, HcWeights& h, bool inject) {
        const Q4Cfg& c = m.cfg;
        const int hd = c.hcD();
        if (!f32(p + ".hc_norm.weight", hd, h.norm) || !mat(p + ".input_mix_weight_down.weight", c.hc_rank, hd, h.down) ||
            !mat(p + ".input_mix_weight_up.weight", hd, c.hc_rank, h.up))
            return false;
        if (inject && !mat(p + ".block_inject_weight.weight", c.hc, hd, h.inject)) return false;
        return true;
    }

    bool trunk() {
        const Q4Cfg& c = m.cfg;
        const int D = c.D;
        const std::string lm = "model.language_model.";
        const int lb = opt.layer_begin, le = opt.layer_end < 0 ? c.n_layers : opt.layer_end;
        m.layer_begin = lb;
        m.layer_end = le;
        if (opt.load_head && !mat("lm_head.weight", c.V, D, m.head)) return false;
        if (!opt.load_embed) {
            // a stage without the embedding
        } else if (opt.embed_on_host) {
            const TensorInfo* t = find(lm + "embed_tokens.weight");
            if (!t) return false;
            if (!dry) {
                void* hp = nullptr;
                cudaError_t e = cudaMallocHost(&hp, static_cast<size_t>(t->bytes));
                if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (embed_tokens)"); return false; }
                m.h_embed_buf_ = static_cast<uint8_t*>(hp);
                if (!f.read_tensor(*t, 1, hp, err)) return false;
                m.h_embed = m.h_embed_buf_;
            }
            m.embed.code = 8; m.embed.rows = c.V; m.embed.cols = D;
        } else if (!mat(lm + "embed_tokens.weight", c.V, D, m.embed)) {
            return false;
        }
        if (opt.load_embed && m.embed.code != 8) { err = "embed_tokens is not S8_K"; return false; }
        if (opt.load_head && !hc(lm + "hyper_connection_mixer", m.mixer, false)) return false;
        m.layers.assign(c.n_layers, Layer{});
        for (int il = 0; il < c.n_layers; ++il) {
            Layer& L = m.layers[il];
            const std::string p = lm + "layers." + std::to_string(il);
            L.is_full = c.is_full[il] != 0;
            if (il < lb || il >= le) continue;   // another stage's layer
            if (!hc(p + ".attn_hyper_connection", L.hc_attn, true) || !hc(p + ".mlp_hyper_connection", L.hc_mlp, true)) return false;
            if (L.is_full) {
                AttnLayer& a = L.attn;
                const std::string pa = p + ".self_attn";
                if (!mat(pa + ".q_proj.weight", c.n_head * 2 * c.head_dim, D, a.q) || !mat(pa + ".k_proj.weight", c.kv_dim(), D, a.k) || !mat(pa + ".v_proj.weight", c.kv_dim(), D, a.v) ||
                    !mat(pa + ".o_proj.weight", D, c.q_dim(), a.o) || !f32(pa + ".q_norm.weight", c.head_dim, a.q_norm) || !f32(pa + ".k_norm.weight", c.head_dim, a.k_norm) ||
                    !mat(pa + ".indexer.index_qk_proj.weight", (c.ix_heads + c.ix_kv_heads) * c.ix_dim, D, a.ix_qk) ||
                    !f32(pa + ".indexer.q_layernorm.weight", c.ix_dim, a.ix_q_ln) || !f32(pa + ".indexer.k_layernorm.weight", c.ix_dim, a.ix_k_ln))
                    return false;
            } else {
                GdnLayer& g = L.gdn;
                const std::string pa = p + ".linear_attn";
                if (!mat(pa + ".in_proj_qkv.weight", c.conv_dim(), D, g.qkv) || !mat(pa + ".in_proj_z.weight", c.val_dim(), D, g.z) || !mat(pa + ".out_proj.weight", D, c.val_dim(), g.out) ||
                    !f32(pa + ".in_proj_a.weight", int64_t(c.gdn_vheads) * D, g.a) || !f32(pa + ".in_proj_b.weight", int64_t(c.gdn_vheads) * D, g.b) ||
                    !f32(pa + ".conv1d.weight", int64_t(c.conv_dim()) * c.conv_k, g.conv) || !f32(pa + ".A_log", c.gdn_vheads, g.A_log) ||
                    !f32(pa + ".dt_bias", c.gdn_vheads, g.dt_bias) || !f32(pa + ".norm.weight", c.gdn_vdim, g.norm))
                    return false;
            }
            MoeLayer& e = L.moe;
            const std::string pm = p + ".mlp";
            if (!f32(pm + ".gate.weight", int64_t(c.n_exp) * D, e.gate) || !mat(pm + ".shared_expert.gate_proj.weight", c.I_shared, D, e.sh_gate) ||
                !mat(pm + ".shared_expert.up_proj.weight", c.I_shared, D, e.sh_up) || !mat(pm + ".shared_expert.down_proj.weight", D, c.I_shared, e.sh_down) ||
                !f32(pm + ".shared_expert_gate.weight", D, e.sh_gate_w))
                return false;
            if (c.has_ple(il)) {
                PleLayer& pl = L.ple;
                const std::string pp = p + ".ple";
                pl.present = true;
                if (!f32(pp + ".conv1d.weight", int64_t(c.hcD()) * c.ple_conv_k, pl.conv) || !mat(pp + ".key_proj.weight", c.hcD(), c.ple_dim, pl.key) ||
                    !mat(pp + ".value_proj.weight", D, c.ple_dim, pl.value) || !f32(pp + ".norm_key.weight", c.hcD(), pl.norm_key) ||
                    !f32(pp + ".norm_query.weight", c.hcD(), pl.norm_query) || !f32(pp + ".norm_conv.weight", c.hcD(), pl.norm_conv))
                    return false;
            }
        }
        return true;
    }

    // Section 4 -> one device block (chunked reads through the staging buffer)
    bool experts() {
        const uint64_t total = f.section_bytes(4), base = f.section_offset(4);
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&m.sec4_), static_cast<size_t>(total));
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (experts, " + std::to_string(total >> 20) + " MiB)"); return false; }
        for (uint64_t done = 0; done < total; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, total - done));
            if (!f.reader().read_at(base + done, stage, n, err)) return false;
            e = cudaMemcpy(m.sec4_ + done, stage, n, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (experts)"); return false; }
        }
        m.d_sec4 = m.sec4_;
        m.expert_bytes = total;
        return true;
    }
};

bool GpuModel::load(const Q4File& f, const LoadOptions& opt, std::string& err) {
    release();
    const auto t0 = std::chrono::steady_clock::now();
    cfg = f.cfg();
    if (cudaSetDevice(opt.device) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
    device_ = opt.device;
    LoaderImpl L(*this, f, opt, err);
    // pass 1: size
    L.dry = true;
    if (!L.trunk()) return false;
    arena_size_ = align_up(L.cursor);
    side_size_ = align_up(L.side_cursor);
    trunk_bytes = 0;
    layers.clear();
    size_t freeb = 0, totalb = 0;
    freeb = static_cast<size_t>(q4_free_device_bytes(device_, nullptr)); (void)totalb;
    const uint64_t need = arena_size_ + side_size_ + (opt.load_experts ? f.section_bytes(4) : 0) + opt.reserve_bytes;
    if (need > freeb) {
        err = "not enough device memory: need " + std::to_string(need >> 20) + " MiB (trunk " + std::to_string(arena_size_ >> 20) + " + experts " +
              std::to_string((opt.load_experts ? f.section_bytes(4) : 0) >> 20) + " + reserve), free " + std::to_string(freeb >> 20) + " MiB";
        return false;
    }
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&arena_), arena_size_);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (trunk arena)"); return false; }
    if (side_size_) {
        e = cudaMalloc(reinterpret_cast<void**>(&side_), side_size_);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (packable S8_K originals)"); return false; }
    }
    void* st = nullptr;
    e = cudaMallocHost(&st, kStage);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (stage)"); return false; }
    L.stage = static_cast<uint8_t*>(st);
    L.dry = false;
    L.cursor = 0;
    L.side_cursor = 0;
    if (!L.trunk()) { cudaFreeHost(st); return false; }
    if (L.verify_fail) { err = std::to_string(L.verify_fail) + " tensor chunks differ after upload"; cudaFreeHost(st); return false; }

    if (opt.load_experts) {
        std::string d_err;
        if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; cudaFreeHost(st); return false; }
        if (!L.experts()) { cudaFreeHost(st); return false; }
        const size_t n = static_cast<size_t>(cfg.n_layers) * cfg.n_exp;
        experts.resize(n);
        std::vector<const uint8_t*> slabs(n);
        for (int il = 0; il < cfg.n_layers; ++il)
            for (int eid = 0; eid < cfg.n_exp; ++eid) {
                const auto& en = f.expert(il, eid);
                ExpertDesc d;
                d.off = en.body_offset;
                d.gu_code = en.gu_code_id;
                d.dn_code = en.dn_code_id;
                d.dn_off = static_cast<int>(en.dn_offset);
                d.body_bytes = static_cast<int>(en.body_bytes);
                const size_t k = static_cast<size_t>(il) * cfg.n_exp + eid;
                experts[k] = d;
                slabs[k] = sec4_ + d.off;
                min_code = std::min({min_code, d.gu_code, d.dn_code});
                has_code[d.gu_code & 15] = has_code[d.dn_code & 15] = true;
            }
        e = cudaMalloc(reinterpret_cast<void**>(&d_experts), n * sizeof(ExpertDesc));
        if (e == cudaSuccess) e = cudaMemcpy(d_experts, experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&slab_tab_), n * sizeof(void*));
        if (e == cudaSuccess) e = cudaMemcpy(slab_tab_, slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); cudaFreeHost(st); return false; }
        d_slab_ptrs = slab_tab_;
    }
    cudaFreeHost(st);
    cudaDeviceSynchronize();
    load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

uint64_t GpuModel::packed_need() {
    std::vector<DevMat*> mats;
    auto add = [&](DevMat& m) { if (m.p && m.code == 8 && m.cols % 64 == 0 && !m.qp) mats.push_back(&m); };
    add(head);
    add(mixer.down); add(mixer.up);
    for (Layer& L : layers) {
        add(L.hc_attn.down); add(L.hc_attn.up); add(L.hc_attn.inject);
        add(L.hc_mlp.down); add(L.hc_mlp.up); add(L.hc_mlp.inject);
        add(L.gdn.out); add(L.gdn.qkv); add(L.gdn.z);   // q4dev: qkv / z are S8_K in our conversions (S6_K in the published Ultra: not packed)
        add(L.attn.q); add(L.attn.k); add(L.attn.v); add(L.attn.o); add(L.attn.ix_qk);
        add(L.moe.sh_down);
        add(L.ple.key); add(L.ple.value);
    }
    uint64_t need = 0;
    for (DevMat* m : mats) need += static_cast<uint64_t>(m->rows) * m->cols + static_cast<uint64_t>(m->rows) * (m->cols / 64) * 4;
    return need;
}

bool GpuModel::build_packed_s8(uint64_t keep_free, std::string& err) {
    std::vector<DevMat*> mats;
    auto add = [&](DevMat& m) { if (m.p && m.code == 8 && m.cols % 64 == 0) mats.push_back(&m); };
    add(head);
    add(mixer.down); add(mixer.up);
    for (Layer& L : layers) {
        add(L.hc_attn.down); add(L.hc_attn.up); add(L.hc_attn.inject);
        add(L.hc_mlp.down); add(L.hc_mlp.up); add(L.hc_mlp.inject);
        add(L.gdn.out); add(L.gdn.qkv); add(L.gdn.z);   // q4dev: qkv / z are S8_K in our conversions (S6_K in the published Ultra: not packed)
        add(L.attn.q); add(L.attn.k); add(L.attn.v); add(L.attn.o); add(L.attn.ix_qk);
        add(L.moe.sh_down);
        add(L.ple.key); add(L.ple.value);
    }
    uint64_t need = 0;
    for (DevMat* m : mats) need += static_cast<uint64_t>(m->rows) * m->cols + static_cast<uint64_t>(m->rows) * (m->cols / 64) * 4;
    size_t freeb = 0, totalb = 0;
    freeb = static_cast<size_t>(q4_free_device_bytes(device_, nullptr)); (void)totalb;
    if (need + keep_free > freeb) return true;   // not enough room: the plain S8_K GEMV stays
    for (DevMat* m : mats) {
        const size_t qb = static_cast<size_t>(m->rows) * m->cols, eb = static_cast<size_t>(m->rows) * (m->cols / 64) * 4;
        void* buf = nullptr;
        cudaError_t e = cudaMalloc(&buf, qb + eb);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (packed S8_K)"); return false; }
        packed_bufs_.push_back(buf);
        int8_t* q = static_cast<int8_t*>(buf);
        float* ep = reinterpret_cast<float*>(static_cast<uint8_t*>(buf) + qb);
        ling32::gpu::repack_s8(m->p, m->rows, m->cols, q, ep, 0);
        m->qp = q;
        m->ep = ep;
        packed_bytes += qb + eb;
    }
    cudaDeviceSynchronize();
    if (side_) {   // q4dev: every matrix of the side block has its packed copy now: the originals go (each p in the block -> nullptr)
        const uint8_t* lo = side_;
        const uint8_t* hi = side_ + side_size_;
        auto in_side = [&](const DevMat& d) { return d.p && d.p >= lo && d.p < hi; };
        bool all = true;
        auto chk = [&](DevMat& d) { if (in_side(d) && !(d.qp && d.ep)) { all = false; std::fprintf(stderr, "q4dev: side matrix without a packed copy: %dx%d code %d\n", d.rows, d.cols, d.code); } };
        chk(head); chk(mixer.down); chk(mixer.up);
        for (Layer& L : layers) {
            chk(L.hc_attn.down); chk(L.hc_attn.up); chk(L.hc_attn.inject); chk(L.hc_mlp.down); chk(L.hc_mlp.up); chk(L.hc_mlp.inject);
            chk(L.gdn.qkv); chk(L.gdn.z); chk(L.gdn.out); chk(L.attn.q); chk(L.attn.k); chk(L.attn.v); chk(L.attn.o); chk(L.attn.ix_qk);
            chk(L.moe.sh_gate); chk(L.moe.sh_up); chk(L.moe.sh_down); chk(L.ple.key); chk(L.ple.value);
        }
        chk(embed);
        if (all) {
            auto drop = [&](DevMat& d) { if (in_side(d)) d.p = nullptr; };
            drop(head); drop(mixer.down); drop(mixer.up);
            for (Layer& L : layers) {
                drop(L.hc_attn.down); drop(L.hc_attn.up); drop(L.hc_attn.inject); drop(L.hc_mlp.down); drop(L.hc_mlp.up); drop(L.hc_mlp.inject);
                drop(L.gdn.out); drop(L.gdn.qkv); drop(L.gdn.z); drop(L.attn.q); drop(L.attn.k); drop(L.attn.v); drop(L.attn.o); drop(L.attn.ix_qk); drop(L.moe.sh_down); drop(L.ple.key); drop(L.ple.value);
            }
            cudaFree(side_);
            side_ = nullptr;
            orig_freed = side_size_;
        } else {
            std::fprintf(stderr, "q4dev: a matrix of the side block has no packed copy: the S8_K originals stay\n");
        }
    }
    return true;
}

void GpuModel::release() {
    for (void* p : packed_bufs_) cudaFree(p);
    packed_bufs_.clear();
    packed_bytes = 0;
    if (arena_) cudaFree(arena_);
    if (side_) cudaFree(side_);
    side_ = nullptr;
    side_size_ = 0;
    orig_freed = 0;
    if (sec4_) cudaFree(sec4_);
    if (d_experts) cudaFree(d_experts);
    if (slab_tab_) cudaFree(const_cast<uint8_t**>(slab_tab_));
    if (h_embed_buf_) cudaFreeHost(h_embed_buf_);
    if (h_sec4_) cudaFreeHost(h_sec4_);
    h_sec4_ = nullptr;
    expert_vram_bytes = expert_host_bytes = 0;
    experts_vram = experts_host = 0;
    expert_in_vram.clear();
    arena_ = sec4_ = nullptr;
    d_experts = nullptr;
    slab_tab_ = nullptr;
    h_embed_buf_ = nullptr;
    h_embed = nullptr;
    d_sec4 = nullptr;
    d_slab_ptrs = nullptr;
    layers.clear();
    experts.clear();
}

std::string GpuModel::report() const {
    char b[256];
    std::snprintf(b, sizeof b, "q4lite: trunk %.2f GiB, experts %.2f GiB, %zu layers, load %.1f s", trunk_bytes / 1073741824.0, expert_bytes / 1073741824.0, layers.size(), load_seconds);
    return b;
}

// q4dev: timing of the decode GEMVs on the loaded weights.  One pass = every dense matrix of the model once, in layer order (as a decode step reads them: the L2 holds
// none of them between two uses), timed with events over `reps` passes; per N = 1..4 rows, for the S_K kernel (gemv_sk) and, where a packed copy exists, gemv_s8_split.
// Also checks the packed outputs against gemv_sk (bit-identical or max relative difference).
void GpuModel::gemv_bench(int reps) {
    struct M { DevMat* m; const char* kind; };
    std::vector<M> mats;
    auto add = [&](DevMat& m, const char* k) { if (m.p) mats.push_back({&m, k}); };
    for (Layer& L : layers) {
        add(L.hc_attn.down, "hc"); add(L.hc_attn.up, "hc"); add(L.hc_attn.inject, "hc");
        add(L.gdn.qkv, "gdn_qkv_z (S6)"); add(L.gdn.z, "gdn_qkv_z (S6)"); add(L.gdn.out, "gdn_out");
        add(L.attn.q, "attn_qkvo_ix"); add(L.attn.k, "attn_qkvo_ix"); add(L.attn.v, "attn_qkvo_ix"); add(L.attn.ix_qk, "attn_qkvo_ix"); add(L.attn.o, "attn_qkvo_ix");
        add(L.hc_mlp.down, "hc"); add(L.hc_mlp.up, "hc"); add(L.hc_mlp.inject, "hc");
        add(L.moe.sh_down, "shared_down");
        add(L.ple.key, "ple"); add(L.ple.value, "ple");
    }
    add(mixer.down, "hc"); add(mixer.up, "hc");
    add(head, "head");
    int maxr = 0, maxk = 0;
    for (const M& x : mats) { maxr = std::max(maxr, x.m->rows); maxk = std::max(maxk, x.m->cols); }
    float *x = nullptr, *o1 = nullptr, *o2 = nullptr;
    cudaMalloc(&x, sizeof(float) * 4 * maxk);
    cudaMalloc(&o1, sizeof(float) * 4 * maxr);
    cudaMalloc(&o2, sizeof(float) * 4 * maxr);
    std::vector<float> hx(static_cast<size_t>(4) * maxk);
    uint32_t r = 12345;
    for (float& v : hx) { r = r * 1664525u + 1013904223u; v = (static_cast<int>(r >> 9) % 2001 - 1000) / 1000.0f; }
    cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<std::string> kinds;
    for (const M& m : mats) if (std::find(kinds.begin(), kinds.end(), m.kind) == kinds.end()) kinds.push_back(m.kind);
    double bytes = 0;
    for (const M& m : mats) bytes += static_cast<double>(m.m->rows) * (m.m->cols / 256) * (m.m->code == 8 ? 272 : m.m->code == 6 ? 208 : 144);
    std::printf("gemv bench (device %d): %zu matrices, %.0f MB of S_K weights per pass, %d passes\n", device_, mats.size(), bytes / 1e6, reps);
    auto mbytes = [](const DevMat& m) { return static_cast<double>(m.rows) * (m.cols / 256) * (m.code == 8 ? 272 : m.code == 6 ? 208 : 144); };
    // q4dev: each pass is captured as one CUDA graph (as in decode); mode 0: gemv_sk, 1: packed split kernel where present (else gemv_sk), 2: packed v2 (rows kernel),
    // 3: gemv_sk_rows on the S_K originals (else gemv_sk), 4: gemv_dense (what decode runs, STRATA_Q4_GEMV_V2)
    auto time_pass = [&](const std::string& kind, int N, int mode) -> double {
        auto pass = [&]() {
            for (const M& m : mats) {
                if (!kind.empty() && kind != m.kind) continue;
                if (mode == 3) { if (!gpu::gemv_sk_rows(m.m->p, m.m->code, m.m->rows, m.m->cols, x, N, o1, m.m->rows, s)) ling32::gpu::gemv_sk(m.m->p, m.m->code, m.m->rows, m.m->cols, x, false, N, o1, m.m->rows, false, s); continue; }
                if (mode == 4) { gemv_dense(*m.m, x, N, o1, m.m->rows, s); continue; }
                if (mode == 2 && m.m->qp && gpu::gemv_s8_rows(m.m->qp, m.m->ep, m.m->rows, m.m->cols, x, N, o1, m.m->rows, s)) continue;
                if (mode >= 1 && m.m->qp) gpu::gemv_s8_split(m.m->qp, m.m->ep, m.m->rows, m.m->cols, x, N, o1, m.m->rows, s);
                else ling32::gpu::gemv_sk(m.m->p, m.m->code, m.m->rows, m.m->cols, x, false, N, o1, m.m->rows, false, s);
            }
        };
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        pass();
        cudaStreamEndCapture(s, &g);
        cudaGraphInstantiate(&ge, g, 0);
        cudaGraphLaunch(ge, s);
        cudaEventRecord(e0, s);
        for (int i = 0; i < reps; ++i) cudaGraphLaunch(ge, s);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        return ms / reps;
    };
    std::printf("  %-16s %s\n", "kind", "MB    shapes (rows x K x count)");
    for (const std::string& kind : kinds) {
        double kb = 0;
        std::vector<std::pair<std::string, int>> sh;
        for (const M& m : mats) {
            if (kind != m.kind) continue;
            kb += mbytes(*m.m);
            const std::string d = std::to_string(m.m->rows) + "x" + std::to_string(m.m->cols) + (m.m->qp ? "" : " (no packed)");
            auto it = std::find_if(sh.begin(), sh.end(), [&](const auto& p) { return p.first == d; });
            if (it == sh.end()) sh.push_back({d, 1}); else ++it->second;
        }
        std::printf("  %-16s %6.1f", kind.c_str(), kb / 1e6);
        for (const auto& p : sh) std::printf("  %s x%d", p.first.c_str(), p.second);
        std::printf("\n");
    }
    std::printf("  %-16s %s\n", "kind", "ms per pass (GB/s of the S_K bytes) for N = 1..4: sk / sk rows / packed split / packed v2 / gemv_dense");
    for (int k = -1; k < static_cast<int>(kinds.size()); ++k) {
        const std::string kind = k < 0 ? "" : kinds[static_cast<size_t>(k)];
        double kb = 0;
        for (const M& m : mats) if (k < 0 || kind == m.kind) kb += mbytes(*m.m);
        std::printf("  %-16s", k < 0 ? "ALL" : kind.c_str());
        for (int N = 1; N <= 4; ++N) {
            const double a0 = time_pass(kind, N, 0), a3 = time_pass(kind, N, 3), a1 = time_pass(kind, N, 1), a2 = time_pass(kind, N, 2), a4 = time_pass(kind, N, 4);
            std::printf("  N%d %.3f/%.3f/%.3f/%.3f/%.3f (%.0f/%.0f/%.0f/%.0f/%.0f)", N, a0, a3, a1, a2, a4, kb / a0 / 1e6, kb / a3 / 1e6, kb / a1 / 1e6, kb / a2 / 1e6, kb / a4 / 1e6);
        }
        std::printf("\n");
    }
    {   // v2 vs the split kernel
        double worst2 = 0;
        int n2 = 0;
        for (const M& m : mats) {
            if (!m.m->qp) continue;
            for (int N = 1; N <= 4; ++N) {
                gpu::gemv_s8_split(m.m->qp, m.m->ep, m.m->rows, m.m->cols, x, N, o1, m.m->rows, s);
                if (!gpu::gemv_s8_rows(m.m->qp, m.m->ep, m.m->rows, m.m->cols, x, N, o2, m.m->rows, s)) continue;
                std::vector<float> a(static_cast<size_t>(N) * m.m->rows), b(a.size());
                cudaMemcpyAsync(a.data(), o1, a.size() * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(b.data(), o2, b.size() * 4, cudaMemcpyDeviceToHost, s);
                cudaStreamSynchronize(s);
                double mx = 0, mref = 1e-30;
                for (size_t i = 0; i < a.size(); ++i) { mx = std::max(mx, static_cast<double>(std::fabs(a[i] - b[i]))); mref = std::max(mref, static_cast<double>(std::fabs(a[i]))); }
                worst2 = std::max(worst2, mx / mref);
                ++n2;
            }
        }
        std::printf("  v2 vs split: %d (matrix, N) cases, worst max|diff| / max|out| %.3g\n", n2, worst2);
    }
    {   // gemv_sk_rows vs gemv_sk: must be bit-identical
        int cases = 0, same3 = 0;
        for (const M& m : mats)
            for (int N = 1; N <= 4; ++N) {
                ling32::gpu::gemv_sk(m.m->p, m.m->code, m.m->rows, m.m->cols, x, false, N, o1, m.m->rows, false, s);
                if (!gpu::gemv_sk_rows(m.m->p, m.m->code, m.m->rows, m.m->cols, x, N, o2, m.m->rows, s)) continue;
                std::vector<float> a(static_cast<size_t>(N) * m.m->rows), b(a.size());
                cudaMemcpyAsync(a.data(), o1, a.size() * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(b.data(), o2, b.size() * 4, cudaMemcpyDeviceToHost, s);
                cudaStreamSynchronize(s);
                ++cases;
                if (std::memcmp(a.data(), b.data(), a.size() * 4) == 0) ++same3;
            }
        std::printf("  sk rows vs gemv_sk: %d (matrix, N) cases, %d bit-identical\n", cases, same3);
    }
    // packed vs plain outputs
    int same = 0, packed = 0;
    double worst = 0;
    for (const M& m : mats) {
        if (!m.m->qp) continue;
        ++packed;
        bool all = true;
        for (int N = 1; N <= 4; ++N) {
            ling32::gpu::gemv_sk(m.m->p, m.m->code, m.m->rows, m.m->cols, x, false, N, o1, m.m->rows, false, s);
            gpu::gemv_s8_split(m.m->qp, m.m->ep, m.m->rows, m.m->cols, x, N, o2, m.m->rows, s);
            std::vector<float> a(static_cast<size_t>(N) * m.m->rows), b(a.size());
            cudaMemcpyAsync(a.data(), o1, a.size() * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(b.data(), o2, b.size() * 4, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            double mx = 0, mref = 1e-30;
            for (size_t i = 0; i < a.size(); ++i) { mx = std::max(mx, static_cast<double>(std::fabs(a[i] - b[i]))); mref = std::max(mref, static_cast<double>(std::fabs(a[i]))); }
            if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) all = false;
            worst = std::max(worst, mx / mref);
        }
        same += all ? 1 : 0;
    }
    std::printf("  packed copies: %d matrices, %d bit-identical to gemv_sk at N = 1..4, worst max|diff| / max|out| %.3g\n", packed, same, worst);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(s);
    cudaFree(x); cudaFree(o1); cudaFree(o2);
}

}  // namespace strata::q4lite

namespace strata::q4lite {
void GpuModel::dense_bench(int N, int reps) {
    struct M { DevMat* m; const char* kind; };
    std::vector<M> mats;
    auto add = [&](DevMat& m, const char* k) { if (m.p) mats.push_back({&m, k}); };
    for (Layer& L : layers) {
        add(L.hc_attn.down, "hc_down"); add(L.hc_attn.up, "hc_up"); add(L.hc_attn.inject, "hc_inject");
        add(L.hc_mlp.down, "hc_down"); add(L.hc_mlp.up, "hc_up"); add(L.hc_mlp.inject, "hc_inject");
        add(L.gdn.qkv, "gdn_qkv"); add(L.gdn.z, "gdn_z"); add(L.gdn.out, "gdn_out");
        add(L.attn.q, "attn_q"); add(L.attn.k, "attn_k"); add(L.attn.v, "attn_v"); add(L.attn.ix_qk, "attn_ix"); add(L.attn.o, "attn_o");
        add(L.moe.sh_gate, "sh_gate"); add(L.moe.sh_up, "sh_up"); add(L.moe.sh_down, "sh_down");
        add(L.ple.key, "ple_key"); add(L.ple.value, "ple_value");
    }
    struct S { const char* kind; DevMat* m; int count; };
    std::vector<S> shapes;
    for (const M& x : mats) {
        auto it = std::find_if(shapes.begin(), shapes.end(), [&](const S& s) { return s.kind == x.kind && s.m->rows == x.m->rows && s.m->cols == x.m->cols && s.m->code == x.m->code && (s.m->qp != nullptr) == (x.m->qp != nullptr); });
        if (it == shapes.end()) shapes.push_back({x.kind, x.m, 1}); else ++it->count;
    }
    int maxr = 0, maxk = 0;
    for (const S& x : shapes) { maxr = std::max(maxr, x.m->rows); maxk = std::max(maxk, x.m->cols); }
    float *x = nullptr, *o1 = nullptr, *o2 = nullptr;
    if (cudaMalloc(&x, sizeof(float) * N * maxk) != cudaSuccess || cudaMalloc(&o1, sizeof(float) * N * maxr) != cudaSuccess || cudaMalloc(&o2, sizeof(float) * N * maxr) != cudaSuccess) {
        std::printf("dense bench: no memory\n");
        return;
    }
    {
        std::vector<float> hx(static_cast<size_t>(N) * maxk);
        uint32_t r = 12345;
        for (float& v : hx) { r = r * 1664525u + 1013904223u; v = (static_cast<int>(r >> 9) % 2001 - 1000) / 1000.0f * ((r & 7) == 0 ? 8.0f : 1.0f); }
        cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    std::vector<int> modes = {0, 8};
    if (const char* e = std::getenv("STRATA_Q4_DENSE_BENCH_MODES")) { modes.clear(); for (const char* p = e; *p;) { modes.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } }
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int saved = gpu::g_dense_tc_mode;
    std::printf("dense bench (device %d): N = %d, ms per call, TFLOPS (2 rows K N / time), weighted total by count; diff = max |mode - mode 0| / max |mode 0|\n", device_, N);
    std::vector<double> total(modes.size(), 0.0);
    for (const S& sh : shapes) {
        const DevMat& m = *sh.m;
        std::printf("  %-10s c%d %5dx%-5d %s x%-3d", sh.kind, m.code, m.rows, m.cols, m.qp ? "P" : "-", sh.count);
        std::vector<float> ref;
        for (size_t mi = 0; mi < modes.size(); ++mi) {
            gpu::g_dense_tc_mode = modes[mi];
            if (!gpu::dense_gemm(m.p, m.code, m.rows, m.cols, m.qp, m.ep, x, N, o1, m.rows, s)) { std::printf("  m%d: no", modes[mi]); continue; }
            cudaEventRecord(e0, s);
            for (int i = 0; i < reps; ++i) gpu::dense_gemm(m.p, m.code, m.rows, m.cols, m.qp, m.ep, x, N, o1, m.rows, s);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            ms /= reps;
            std::vector<float> h(static_cast<size_t>(N) * m.rows);
            cudaMemcpy(h.data(), o1, h.size() * 4, cudaMemcpyDeviceToHost);
            double diff = 0;
            if (mi == 0) ref = h;
            else {
                double mx = 0, mr = 1e-30;
                for (size_t i = 0; i < h.size(); ++i) { mx = std::max(mx, static_cast<double>(std::fabs(h[i] - ref[i]))); mr = std::max(mr, static_cast<double>(std::fabs(ref[i]))); }
                diff = mx / mr;
            }
            total[mi] += ms * sh.count;
            std::printf("  m%d %.3f ms %5.1f TF%s", modes[mi], ms, 2.0 * m.rows * m.cols * N / (ms * 1e9), mi ? (" diff " + std::to_string(diff).substr(0, 9)).c_str() : "");
        }
        std::printf("\n");
    }
    std::printf("  TOTAL per forward:");
    for (size_t mi = 0; mi < modes.size(); ++mi) std::printf("  m%d %.1f ms", modes[mi], total[mi]);
    std::printf("\n");
    gpu::g_dense_tc_mode = saved;
    cudaFree(x); cudaFree(o1); cudaFree(o2);
    cudaStreamDestroy(s);
}
}  // namespace strata::q4lite
