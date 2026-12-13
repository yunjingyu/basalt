#include "basalt/kernels/mxfp6.hpp"
#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    auto q6 = [](const core::WeightRef* w) { return !w->i8 && w->native_type == 14 && w->native_data; };
    auto tc = [&](const uint16_t* x, int64_t k, const Gemm::Q8Out* out, int n) {
        if (!mmq::built()) return false;
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
        return m.gemm.gdn_q6(*m.mmq_ctx, x, T, k, out, n);
    };
    const Gemm::Q8Out qz[] = {{wqkv->native_data, wqkv->ne1, m.qkv, 0}, {wg->native_data, wg->ne1, m.z, 0}};
    const bool use_mx = kernels::mx6(wqkv->native_type);
    if (use_mx != kernels::mx6(wg->native_type) || (use_mx && (wqkv->ne0 != wg->ne0 || wqkv->native_type != wg->native_type))) {
        err = "MXFP6 GDN requires compatible QKV and gate matrices";
        return false;
    }
    if (use_mx) {
        kernels::mx6_prefill_pair(wqkv->native_type, wqkv->native_data, wg->native_data, m.mixed_h, m.qkv, m.z,
                                  (int)wqkv->ne0, (int)wqkv->ne1, (int)wg->ne1, (int)T,
                                  m.gemm.scratch(), 2 * m.gemm.scratch_elems(), m.cs);
    }
    const bool packed = q6(wqkv) && q6(wg) && wqkv->ne0 == wg->ne0 && tc(m.mixed_h, wqkv->ne0, qz, 2);
    if (!use_mx && !packed && !dense_proj(m.gemm, wqkv->i8 == nullptr, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                    err, i8::Epilogue::StoreBF16))
        return false;
    if (wa->i8 == nullptr && wb->i8 == nullptr && wa->kind == core::WeightKind::Bf16InF32 &&
        wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data) {
        // alpha and beta over the same rows: one launch reads them once
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wa->data, m.ab, wa->ne1 > 0 ? wa->ne1 : 1, 2 * HV},
                                       {(const uint16_t*) wb->data, m.ab + HV, wb->ne1 > 0 ? wb->ne1 : 1, 2 * HV}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wa->ne0);
    } else {
        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    }
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    if (wo->i8 != nullptr) {
        // the norm writes ssm_out's int8 activations into the bound plane
        void* plane = m.gemm.i8_plane();
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, (int8_t*) plane,
                            i8::plane_scales(plane, T, K));
        if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16))
            return false;
    } else if (kernels::mx6(wo->native_type)) {
        // Reuse the 2-byte-per-value norm buffer for K32-major 36-byte blocks.
        if (!m.yn || wo->ne0 != K) {
            err = "MXFP6 GDN output workspace or shape mismatch";
            return false;
        }
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, nullptr, nullptr, m.yn);
        kernels::mx6_prefill_packed(wo->native_type, wo->native_data, m.yn, m.bo, (int)K, (int)wo->ne1, (int)T, m.cs);
    } else {
        // Native weights: feed the norm's FP16 rows to the Q6_K packer or the generic projection.
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, m.yn, nullptr, (int) HV, nullptr, nullptr);
        bf16_to_f16(m.yn, m.yn, T * K, m.cs);
        const Gemm::Q8Out out{wo->native_data, wo->ne1, m.bo, 0};
        if (!(q6(wo) && tc(m.yn, wo->ne0, &out, 1)) &&
            !dense_proj(m.gemm, true, v, m.yn, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16))
            return false;
    }
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill
