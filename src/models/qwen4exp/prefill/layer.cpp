#include "basalt/kernels/fp8_gemm.hpp"
#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

// hc_read's weights: the norm weights (FP32) and the inject rows (BF16 [HC][D]), 16-byte aligned for its vector reads
static bool hc_read_ok(const core::WeightRef* wn, const core::WeightRef* wi, const std::string& name, std::string& err) {
    if (wi->kind == core::WeightKind::Bf16InF32 && wi->data != nullptr && wi->ne0 == D && wi->ne1 == HC &&
        ((uintptr_t) wi->data & 15) == 0 && ((uintptr_t) wn->data & 15) == 0)
        return true;
    err = "prefill: " + name + " (with its norm) is not a resident, aligned BF16 tensor of the hc inject shape";
    return false;
}

// a QSA layer's attention half reads only the FP16 rows when its five projections all run int8 (qsa.cpp's dense_proj)
static bool qsa_reads_fp16_only(const core::LayerView& v) {
    std::string e;
    for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight", "indexer.k_proj.weight"}) {
        const core::WeightRef* w = need(v, n, e);
        if (w == nullptr || w->i8 == nullptr || w->ne0 != N) return false;
    }
    return true;
}

bool Prefill::Run::Chunk::layer(int64_t l) {
    core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr) owner.on_layer(l, g.n_layers, T, p0);
    core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    const auto* ls = cur_step;
    const int pass = ls ? ls->pass : 0;
    const core::LayerView v(*m.wt, l);
    if (pass == 0 && l == std::max<int64_t>(LB, 1)) {   // the PLE rows, read from layer 1 on
        if (!ple_land()) return false;
        if (ple_wait != nullptr) {   // their upload ran beside the layers before
            if (cudaStreamWaitEvent(m.cs, ple_wait) != cudaSuccess) {
                err = "prefill: the PLE rows' upload wait failed";
                return false;
            }
            ple_wait = nullptr;
        }
    }
    if (pass == 0 && l == 1 && LB == 0 && ple_on) copy_ahead(1);
    // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
    if (pass == 0 && !ple_layer(l)) return false;
    if (loop_on && ls != nullptr && (ls->save_anchor_before || ls->run_workspace_entry || ls->run_cross_pass_mixer)) {
        r_widen(m.Rb, T * D, m.cs);
        if (ls->save_anchor_before)
            cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
        if (ls->run_workspace_entry)
            basalt::kernels::loop_workspace_entry(m.R_anchor, m.R_mprev, m.R, pass - 1, (int) T, m.cs);
        if (ls->run_cross_pass_mixer)
            basalt::kernels::loop_cross_pass_mixer(m.R, m.R_mprev, m.R, pass - 1, ls->core_step, (int) T, m.cs);
        r_narrow(m.Rb, T * D, m.cs);
        normed = false;
    }
    for (int half = 0; half < 2; ++half) {
        // ---- the hyper-connection read of this half
        const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
        const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                          su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
        const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                              *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
        if (!wn || !wd || !wu || !wi) return false;
        if (!hc_read_ok(wn, wi, si, err)) return false;
        // the matrices are the pack's FP8 rows (hc_fp8), its int8 copies (dense_i8) or BF16 (a BF16 tensor, or its 8-bit
        // copy: hc8), whichever the pack holds
        const bool f8 = wd->fp8_scales != nullptr;
        const bool bf = !f8 && wd->i8 == nullptr;
        if (f8 != (wu->fp8_scales != nullptr) || (!f8 && bf != (wu->i8 == nullptr))) {
            err = "prefill: " + v.name(sd.c_str()) + " and " + v.name(su.c_str()) +
                  " are not both FP8 rows (hc_fp8), both int8 copies (dense_i8) or both BF16";
            return false;
        }
        // the hc read (hc_read): the row scales, this half's injection logits, and the normed rows' int8 (FP8) image for
        // the hc down product (BF16 matrices: their BF16 image)
        if (!normed) {
            if (f8)
                hc_read_f8(m.Rb, nullptr, m.inj, (const float*) wn->data, (const uint16_t*) wi->data, EPS, m.grs,
                           (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, D), T, m.cs);
            else if (bf)
                hc_read(m.Rb, nullptr, m.inj, (const float*) wn->data, (const uint16_t*) wi->data, EPS, m.grs, m.xn16,
                        nullptr, nullptr, T, m.cs);
            else
                hc_read(m.Rb, nullptr, m.inj, (const float*) wn->data, (const uint16_t*) wi->data, EPS, m.grs, nullptr,
                        (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, D), T, m.cs);
        }
        normed = false;
        if (f8) {
            basalt::kernels::Fp8A8Gemm fg;
            fg.x = (const uint8_t*) m.gemm.i8_plane();
            fg.x_scales = i8::plane_scales(m.gemm.i8_plane(), T, D);
            fg.w = (const uint8_t*) wd->data;
            fg.w_scales = (const uint16_t*) wd->fp8_scales;
            fg.rows = (int) LR;
            fg.k = (int) D;
            fg.tokens = (int) T;
            basalt::kernels::fp8_a8_gemm_f32(fg, m.lo, m.cs);
        } else if (bf) {
            if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err)) return false;
            gr_silu(m.lo, m.lo16, T, m.cs);
            if (wu->kind != core::WeightKind::Bf16InF32 || !wu->data || wu->ne1 != D || wu->ne0 != LR) {
                err = "prefill: " + su + " is not a resident BF16 tensor of the hc shape";
                return false;
            }
        } else {
            const Gemm::I8Out o{wd->i8, wd->i8_scales, LR, m.lo, 0};
            m.gemm.i8_multi(nullptr, 2, T, D, &o, 1);
        }
        // the attention half reads only the BF16 and FP16 images of the mixed rows; the block drafter's taps of layer
        // l - 1 are this layer's block input, so at their layer the fp32 rows too
        int tap = -1;
        for (size_t k = 0; half == 0 && k < owner.df_layers_.size() && owner.df_taps_ != nullptr; ++k) {
            const int prev_df_l = owner.df_layers_[k];
            const int want_pass = (loop_on && prev_df_l >= basalt::kernels::loop_adapter().core_start &&
                                   prev_df_l < basalt::kernels::loop_adapter().core_end - 1)
                                      ? (basalt::kernels::loop_adapter().num_passes - 1) : 0;
            if (prev_df_l + 1 == l && pass == want_pass) tap = (int) k;
        }
        // the FP32 rows: the taps, and the BF16 path's FFN half; the int8 path's FFN half reads mixed_h (m.mixed32())
        float* mixed32 = tap < 0 ? nullptr : m.mixed;
        m.mixed32_ok = mixed32 != nullptr;
        uint16_t* const mixed_bf = (!loop_on && half == 0 && core::is_qsa_layer(g, l) && qsa_reads_fp16_only(v)) ? nullptr : m.mixed_bf;
        if (bf)
            up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, (const uint16_t*) m.Rb, m.grs,
                   (const float*) wn->data, mixed32, mixed_bf, m.mixed_h, T, m.cs);
        else if (f8)
            gr_up_mix_f8(m.lo, (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, LR),
                         (const uint8_t*) wu->data, (const uint16_t*) wu->fp8_scales, m.Rb, m.grs, (const float*) wn->data,
                         mixed32, mixed_bf, m.mixed_h, T, m.cs);
        else
            gr_up_mix_q(m.lo, (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, LR),
                        (const int8_t*) wu->i8, (const float*) wu->i8_scales, m.Rb, m.grs, (const float*) wn->data,
                        mixed32, mixed_bf, m.mixed_h, T, m.cs);
        if (tap >= 0) {   // the chunk's last rows
            const int64_t nt = owner.dflash2_tap_rows(T);
            cudaMemcpy2DAsync(owner.df_taps_ + (size_t) tap * N, (size_t) owner.df_ld_ * sizeof(float),
                              m.mixed + (size_t) (T - nt) * N, (size_t) N * sizeof(float), (size_t) N * sizeof(float),
                              (size_t) nt, cudaMemcpyDeviceToDevice, m.cs);
        }

        if (half == 0 && !core::is_qsa_layer(g, l)) {
            if (!gdn(v)) return false;
        } else if (half == 0) {
            if (!qsa(v)) return false;
        } else {
            if (!moe(l, v)) return false;
        }
        // ---- the hyper-connection write of this half; fused with the next half's read when nothing else touches R
        // in between (not the stage's last half, not before the PLE block of layer 1, not under a control vector)
        const bool has_next = (half == 0) || (sched_k + 1 < sched.size());
        const int64_t nl = half == 0 ? l : (has_next ? sched[sched_k + 1].layer : LE);
        const int next_pass = (half == 0) ? pass : (has_next ? sched[sched_k + 1].pass : 0);
        const bool loop_mat = half == 1 && loop_on && ls != nullptr && ls->materialize_after;
        const bool fuse = has_next && !loop_mat && !(half == 1 && nl == 1 && next_pass == 0 && ple_on) &&
                          !(half == 1 && basalt::kernels::cvec().covers(l));
        if (fuse) {
            const core::LayerView vn(*m.wt, nl);
            const char* pn = half == 0 ? "hc_ffn_" : "hc_attn_";
            const std::string nn = std::string(pn) + "norm.weight", nd = std::string(pn) + "down.weight",
                              ni = std::string(pn) + "inject.weight";
            const core::WeightRef *wnn = need(vn, nn.c_str(), err), *wdn = need(vn, nd.c_str(), err),
                                  *win = need(vn, ni.c_str(), err);
            if (!wnn || !wdn || !win || !hc_read_ok(wnn, win, ni, err)) return false;
            if (wdn->fp8_scales != nullptr)
                hc_read_f8(m.Rb, m.bo, m.inj, (const float*) wnn->data, (const uint16_t*) win->data, EPS, m.grs,
                           (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, D), T, m.cs,
                           m.comb.Dm != nullptr ? &m.comb : nullptr);
            else if (wdn->i8 == nullptr)   // BF16 matrices: the BF16 image of the normed rows
                hc_read(m.Rb, m.bo, m.inj, (const float*) wnn->data, (const uint16_t*) win->data, EPS, m.grs, m.xn16,
                        nullptr, nullptr, T, m.cs, m.comb.Dm != nullptr ? &m.comb : nullptr);
            else
                hc_read(m.Rb, m.bo, m.inj, (const float*) wnn->data, (const uint16_t*) win->data, EPS, m.grs, nullptr,
                        (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, D), T, m.cs,
                        m.comb.Dm != nullptr ? &m.comb : nullptr);
            normed = true;
        } else {
            if (m.comb.Dm != nullptr)
                moe_combine16(m.comb.Dm, m.comb.slot, m.comb.w, m.comb.shared, m.comb.sg, m.bo, T, m.comb.k, m.cs);
            gr_write(m.Rb, m.bo, m.inj, T, m.cs);
        }
        m.comb = HcCombine{};
        const bool do_cvec = half == 1 && basalt::kernels::cvec().covers(l);
        if (do_cvec || loop_mat) {   // --control-vector-scaled / loop checkpoints, over the FP32 rows
            r_widen(m.Rb, T * D, m.cs);
            if (do_cvec) basalt::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
            if (loop_mat) {
                if (ls->save_anchor_after)
                    cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                if (ls->save_mprev_after) {
                    if (pass == 0 && basalt::kernels::loop_adapter().cd_omega != 0.0f)
                        cudaMemcpyAsync(m.R_m0, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                    if (pass == basalt::kernels::loop_adapter().num_passes - 1 &&
                        basalt::kernels::loop_adapter().cd_omega != 0.0f)
                        basalt::kernels::loop_cd_hidden(m.R, m.R_m0, m.R, basalt::kernels::loop_adapter().cd_omega, (int) T, m.cs);
                    cudaMemcpyAsync(m.R_mprev, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                }
            }
            r_narrow(m.Rb, T * D, m.cs);
        }
    }
    // the block drafter's tap of the last layer: the chunk's final hc read over its last rows (the mix entering the
    // final norm), what the drafter's context rows hold at their positions
    if (sched_k + 1 == sched.size() && l + 1 == LE && owner.df_taps_ != nullptr)
        for (size_t k = 0; k < owner.df_layers_.size(); ++k)
            if (owner.df_layers_[k] + 1 == LE) {
                const int64_t nt = owner.dflash2_tap_rows(T);
                const core::WeightRef *hn = m.wt->find("output_hc_norm.weight"), *hd = m.wt->find("output_hc_down.weight"),
                                      *hu = m.wt->find("output_hc_up.weight");
                if (nt > 0 && hn && hd && hu) {
                    const int64_t off = (T - nt) * D;
                    uint16_t* rb = m.Rb + off;
                    const bool f8 = hd->fp8_scales != nullptr;
                    const bool bf = !f8 && hd->i8 == nullptr;
                    // output_hc has no inject matrix; pass m.mixed_bf as a valid device dummy for w_inj (m.inj is dead)
                    if (f8)
                        hc_read_f8(rb, nullptr, m.inj, (const float*) hn->data, m.mixed_bf, EPS, m.grs,
                                   (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, D), nt, m.cs);
                    else if (bf)
                        hc_read(rb, nullptr, m.inj, (const float*) hn->data, m.mixed_bf, EPS, m.grs, m.xn16,
                                nullptr, nullptr, nt, m.cs);
                    else
                        hc_read(rb, nullptr, m.inj, (const float*) hn->data, m.mixed_bf, EPS, m.grs, nullptr,
                                (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, D), nt, m.cs);
                    bool down_ok = true;
                    if (f8) {
                        basalt::kernels::Fp8A8Gemm fg;
                        fg.x = (const uint8_t*) m.gemm.i8_plane();
                        fg.x_scales = i8::plane_scales(m.gemm.i8_plane(), nt, D);
                        fg.w = (const uint8_t*) hd->data;
                        fg.w_scales = (const uint16_t*) hd->fp8_scales;
                        fg.rows = (int) LR;
                        fg.k = (int) D;
                        fg.tokens = (int) nt;
                        basalt::kernels::fp8_a8_gemm_f32(fg, m.lo, m.cs);
                    } else if (bf) {
                        down_ok = bf16_proj(m.gemm, hd, m.xn16, m.lo, nt, "output_hc_down.weight", err);
                        if (down_ok) gr_silu(m.lo, m.lo16, nt, m.cs);
                    } else {
                        const Gemm::I8Out o{hd->i8, hd->i8_scales, LR, m.lo, 0};
                        m.gemm.i8_multi(nullptr, 2, nt, D, &o, 1);
                    }
                    if (down_ok) {
                        float* mx = m.mixed + (T - nt) * N;
                        if (bf)
                            up_mix(m.gemm, (const uint16_t*) hu->data, m.lo16, m.gated, (const uint16_t*) rb, m.grs,
                                   (const float*) hn->data, mx, m.mixed_bf + (T - nt) * N, m.mixed_h + (T - nt) * N, nt, m.cs);
                        else if (f8)
                            gr_up_mix_f8(m.lo, (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, LR),
                                         (const uint8_t*) hu->data, (const uint16_t*) hu->fp8_scales, rb, m.grs,
                                         (const float*) hn->data, mx, m.mixed_bf + (T - nt) * N, m.mixed_h + (T - nt) * N, nt, m.cs);
                        else
                            gr_up_mix_q(m.lo, (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, LR),
                                        (const int8_t*) hu->i8, (const float*) hu->i8_scales, rb, m.grs,
                                        (const float*) hn->data, mx, m.mixed_bf + (T - nt) * N, m.mixed_h + (T - nt) * N, nt, m.cs);
                        cudaMemcpy2DAsync(owner.df_taps_ + (size_t) k * N, (size_t) owner.df_ld_ * sizeof(float), mx,
                                          (size_t) N * sizeof(float), (size_t) N * sizeof(float), (size_t) nt,
                                          cudaMemcpyDeviceToDevice, m.cs);
                    }
                }
                break;
            }
    return true;
}

}  // namespace basalt::prefill
