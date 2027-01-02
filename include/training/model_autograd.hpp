#pragma once
// Differentiable wrappers for manifold/graph primitives on top of P0-verified Autograd.
// Zero Python in training loop, zero optimizer changes (BLAPO only).
#include "training/autograd.hpp"
#include <array>
#include <chrono>
#include <algorithm>

namespace sxpl {

class ModelAutograd : public Autograd {
public:
    // ---- v0.3 FFE Stage-A: chunk-row view + fused propagation units (all exact-math, warm-start safe) ----
    // Accumulate a contiguous row-block gradient g_rows into parent's full-shape grad buffer at byte_off.
    void acc_at_offset(int parent_idx, size_t byte_off, Tensor g_rows) {
        if (parent_idx < 0 || !enabled) return;
        auto& nd = nodes.at((size_t)parent_idx);
        if (!nd.has_grad) {
            Tensor g = grad_arena->alloc_shape(nd.val.shape, nd.val.dtype);
            b->zero(g);
            nd.grad = g;
            nd.has_grad = true;
        }
        Tensor view((char*)nd.grad.ptr + byte_off, g_rows.dtype, g_rows.shape, false);
        b->add_(view, g_rows);
    }

    // Differentiable contiguous row-slice out = full[row0 : row0+nrows] (full shape [R, ...]).
    Var slice_rows(Var full, int64_t row0, int64_t nrows) {
        int64_t R = full.t.shape[0];
        if (row0 < 0 || nrows <= 0 || row0 + nrows > R) throw std::runtime_error("slice_rows out of range");
        auto shp = full.t.shape; shp[0] = nrows;
        int64_t row_bytes = full.t.nbytes() / R;
        Tensor out = act_arena->alloc_shape(shp, full.t.dtype);
        size_t off = (size_t)row0 * (size_t)row_bytes;
        b->copy_d2d(out.ptr, (const char*)full.t.ptr + off, (size_t)out.nbytes());
        int fi = full.idx;
        return push(out, [this, fi, off](TapeNode& self) {
            if (fi >= 0) acc_at_offset(fi, off, self.grad);
        });
    }

    // Zero-copy row-slice view: out shares storage with full[row0 : row0+nrows] (no allocation).
    Var view_rows(Var full, int64_t row0, int64_t nrows) {
        int64_t R = full.t.shape[0];
        if (row0 < 0 || nrows <= 0 || row0 + nrows > R) throw std::runtime_error("view_rows out of range");
        auto shp = full.t.shape; shp[0] = nrows;
        int64_t row_bytes = full.t.nbytes() / R;
        size_t off = (size_t)row0 * (size_t)row_bytes;
        Tensor out((char*)full.t.ptr + off, full.t.dtype, shp, false);
        int fi = full.idx;
        return push(out, [this, fi, off](TapeNode& self) {
            if (fi >= 0) acc_at_offset(fi, off, self.grad);
        });
    }

    // RPU fused tail: out = h + s * sigmoid(trpre) * (mr + rw * rdn); shapes [M,D] + trpre [M,1].
    Var gate_residual(Var h, Var mr, Var rdn, Var trpre, float s = 0.5f, float rw = 0.5f) {
        if (b->type() != DeviceType::HIP) {
            Var R = add(mr, scale(rdn, rw));
            Var tr = sigmoid(trpre);
            return add(h, scale(mul_rows(R, tr), s));
        }
        int64_t D = h.t.shape.back(), M = h.t.numel() / D;
        Tensor out = act_arena->alloc_shape(h.t.shape, DType::BF16);
        b->gate_residual_fwd(h.t.view({M, D}), mr.t.view({M, D}), rdn.t.view({M, D}), trpre.t.view({M, 1}),
                             out.view({M, D}), s, rw);
        ir_rec("gate_residual", out, (uintptr_t)h.t.ptr, (uintptr_t)mr.t.ptr);
        int hi = h.idx, mi = mr.idx, ri = rdn.idx, ti = trpre.idx;
        Tensor ht = h.t, mt = mr.t, rt = rdn.t, tt = trpre.t;
        return push(out, [this, hi, mi, ri, ti, ht, mt, rt, tt, M, D, s, rw](TapeNode& self) {
            Tensor dmr = grad_arena->alloc_shape({M, D}, DType::BF16);
            Tensor drdn = grad_arena->alloc_shape({M, D}, DType::BF16);
            Tensor dpre = grad_arena->alloc_shape({M, 1}, DType::BF16);
            b->gate_residual_bwd(self.grad.view({M, D}), mt.view({M, D}), rt.view({M, D}), tt.view({M, 1}),
                                 dmr, drdn, dpre, s, rw);
            if (hi >= 0) acc(hi, self.grad.view({M, D}));
            if (mi >= 0) acc(mi, dmr.view(mt.shape));
            if (ri >= 0) acc(ri, drdn.view(rt.shape));
            if (ti >= 0) acc(ti, dpre.view(tt.shape));
        });
    }

    // G2 Delta-Rule fused: out = h_old + sigmoid(pre) * (h_k - h_old)
    Var delta_lerp(Var h_old, Var h_k, Var pre) {
        if (b->type() != DeviceType::HIP) {
            Var beta = sigmoid(pre);
            return add(h_old, mul(beta, sub(h_k, h_old)));
        }
        int64_t D = h_k.t.shape.back(), M = h_k.t.numel() / D;
        Tensor out = act_arena->alloc_shape(h_k.t.shape, DType::BF16);
        b->delta_lerp_fwd(h_old.t.view({M, D}), h_k.t.view({M, D}), pre.t.view({M, D}), out.view({M, D}));
        ir_rec("delta_lerp", out, (uintptr_t)h_old.t.ptr, (uintptr_t)h_k.t.ptr);
        int oi = h_old.idx, ki = h_k.idx, pi = pre.idx;
        Tensor ot = h_old.t, kt = h_k.t, pt = pre.t;
        return push(out, [this, oi, ki, pi, ot, kt, pt, M, D](TapeNode& self) {
            Tensor dho = grad_arena->alloc_shape({M, D}, DType::BF16);
            Tensor dhk = grad_arena->alloc_shape({M, D}, DType::BF16);
            Tensor dpr = grad_arena->alloc_shape({M, D}, DType::BF16);
            b->delta_lerp_bwd(self.grad.view({M, D}), ot.view({M, D}), kt.view({M, D}), pt.view({M, D}),
                              dho, dhk, dpr);
            if (oi >= 0) acc(oi, dho.view(ot.shape));
            if (ki >= 0) acc(ki, dhk.view(kt.shape));
            if (pi >= 0) acc(pi, dpr.view(pt.shape));
        });
    }

    // v0.4 G1 fused curvature add: out[e,d] = x[e,d] + curv[e] * w[d]; curv is a constant Tensor [E] (BF16),
    // w is a BF16-shadow ParamTensor [D,1] whose FP32 gradient accumulates into w->dw_f32. Replaces the
    // [E,1]x[64,1] skinny GEMM + [E,64] add pair with one pass.
    Var curv_add(Var x, Tensor curv_const, ParamTensor* w) {
        int64_t D = x.t.shape.back(), E = x.t.numel() / D;
        Tensor out = act_arena->alloc_shape(x.t.shape, DType::BF16);
        Tensor cv = curv_const.view({E});
        Tensor wv(w->w_bf16, DType::BF16, {D});
        Tensor xv = x.t.view({E, D});
        b->curv_add_fwd(cv, wv, xv, out.view({E, D}));
        ir_rec("curv_add", out, (uintptr_t)x.t.ptr, 0);
        int xi = x.idx;
        float* dw = w->dw_f32;
        Tensor xt = x.t;
        return push(out, [this, xi, xt, cv, dw, E, D](TapeNode& self) {
            if (xi >= 0) acc(xi, self.grad); // d/dx is identity (pass-through, no extra buffer)
            Tensor dwv(dw, DType::F32, {D});
            b->curv_add_bwd(self.grad.view({E, D}), cv, dwv);
        });
    }

    // v0.4 G3 Fast/Slow dual-bank state update (fused). S_old,F_old,h_k,pre: [M,D] BF16.
    // Returns packed Var [2*M, D]: rows [0,M) = S_new, rows [M,2M) = F_new (split with slice_rows).
    // v_split / a_slow / a_fast are F32 ParamTensors [D]; grads accumulate into their dw_f32.
    Var dual_update(Var S_old, Var F_old, Var h_k, Var pre, ParamTensor* v_split, ParamTensor* a_slow, ParamTensor* a_fast) {
        int64_t D = h_k.t.shape.back(), M = h_k.t.numel() / D;
        Tensor out = act_arena->alloc_shape({2 * M, D}, DType::BF16);
        Tensor vs(v_split->w_f32, DType::F32, {D});
        Tensor as_(a_slow->w_f32, DType::F32, {D});
        Tensor af(a_fast->w_f32, DType::F32, {D});
        Tensor outS(out.ptr, DType::BF16, {M, D}, false);
        Tensor outF((char*)out.ptr + (size_t)M * (size_t)D * 2, DType::BF16, {M, D}, false);
        Tensor so = S_old.t.view({M, D}), fo = F_old.t.view({M, D}), kt = h_k.t.view({M, D}), pt = pre.t.view({M, D});
        b->dual_update_fwd(so, fo, kt, pt, vs, as_, af, outS, outF);
        int si = S_old.idx, fi = F_old.idx, ki = h_k.idx, pi = pre.idx;
        Tensor st = S_old.t, ft = F_old.t, ht = h_k.t, ptt = pre.t;
        float* dwv = v_split->dw_f32; float* dwas = a_slow->dw_f32; float* dwaf = a_fast->dw_f32;
        return push(out, [this, si, fi, ki, pi, st, ft, kt, pt, ht, ptt, so, fo, vs, as_, af, dwv, dwas, dwaf, M, D](TapeNode& self) {
            Tensor dS, dF, dhk, dpr;
            if (si >= 0) dS = grad_arena->alloc_shape({M, D}, DType::BF16);
            if (fi >= 0) dF = grad_arena->alloc_shape({M, D}, DType::BF16);
            if (ki >= 0) dhk = grad_arena->alloc_shape({M, D}, DType::BF16);
            if (pi >= 0) dpr = grad_arena->alloc_shape({M, D}, DType::BF16);
            Tensor gS(self.grad.ptr, DType::BF16, {M, D}, false);
            Tensor gF((char*)self.grad.ptr + (size_t)M * (size_t)D * 2, DType::BF16, {M, D}, false);
            Tensor tv(dwv, DType::F32, {D}), tas(dwas, DType::F32, {D}), taf(dwaf, DType::F32, {D});
            // dual_update_bwd writes all five outputs; for constants pass the same scratch buffer (grad ignored).
            Tensor scratch = (si >= 0) ? dS : grad_arena->alloc_shape({M, D}, DType::BF16);
            if (si < 0) dS = scratch; if (fi < 0) dF = scratch; if (ki < 0) dhk = scratch; if (pi < 0) dpr = scratch;
            b->dual_update_bwd(gS, gF, so, fo, kt, pt, vs, as_, af, dS, dF, dhk, dpr, tv, tas, taf);
            if (si >= 0) acc(si, dS.view(st.shape));
            if (fi >= 0) acc(fi, dF.view(ft.shape));
            if (ki >= 0) acc(ki, dhk.view(ht.shape));
            if (pi >= 0) acc(pi, dpr.view(ptt.shape));
        });
    }

    // Packed chain variant of dual_update used by the bank-only tape (B3/B4):
    //  - returns packed [2M,D] (S_new rows then F_new rows);
    //  - if P_old.idx >= 0, dS/dF accumulate into P_old's packed rows (no slice/view nodes -> ~50% less grad arena);
    //  - otherwise S_old/F_old leaves receive dS/dF.
    //  - backward temporaries are drawn from one reusable scratch [4M,D] (nodes run sequentially).
    Var dual_update_chain(Var P_old, Var S_old, Var F_old, Var h_k, Var pre,
                          ParamTensor* v_split, ParamTensor* a_slow, ParamTensor* a_fast) {
        int64_t D = h_k.t.shape.back(), M = h_k.t.numel() / D;
        Tensor out = act_arena->alloc_shape({2 * M, D}, DType::BF16);
        Tensor vs(v_split->w_f32, DType::F32, {D});
        Tensor as_(a_slow->w_f32, DType::F32, {D});
        Tensor af(a_fast->w_f32, DType::F32, {D});
        Tensor outS(out.ptr, DType::BF16, {M, D}, false);
        Tensor outF((char*)out.ptr + (size_t)M * (size_t)D * 2, DType::BF16, {M, D}, false);
        Tensor so, fo;
        if (P_old.idx >= 0) {
            so = Tensor(P_old.t.ptr, DType::BF16, {M, D}, false);
            fo = Tensor((char*)P_old.t.ptr + (size_t)M * (size_t)D * 2, DType::BF16, {M, D}, false);
        } else {
            so = S_old.t.view({M, D}); fo = F_old.t.view({M, D});
        }
        Tensor kt = h_k.t.view({M, D}), pt = pre.t.view({M, D});
        b->dual_update_fwd(so, fo, kt, pt, vs, as_, af, outS, outF);
        int pi_ = P_old.idx, si = S_old.idx, fi = F_old.idx;
        auto s_shape = S_old.t.shape, f_shape = F_old.t.shape;
        float* dwv = v_split->dw_f32; float* dwas = a_slow->dw_f32; float* dwaf = a_fast->dw_f32;
        return push(out, [this, pi_, si, fi, so, fo, kt, pt, vs, as_, af, dwv, dwas, dwaf, M, D, s_shape, f_shape](TapeNode& self) {
            if (!dual_scratch.valid())
                dual_scratch = grad_arena->alloc_shape({4 * M, D}, DType::BF16);
            char* sp = (char*)dual_scratch.ptr;
            size_t half = (size_t)M * (size_t)D * 2;
            Tensor dS(sp, DType::BF16, {M, D}, false);
            Tensor dF(sp + half, DType::BF16, {M, D}, false);
            Tensor dhk(sp + 2 * half, DType::BF16, {M, D}, false);
            Tensor dpr(sp + 3 * half, DType::BF16, {M, D}, false);
            Tensor gS(self.grad.ptr, DType::BF16, {M, D}, false);
            Tensor gF((char*)self.grad.ptr + half, DType::BF16, {M, D}, false);
            Tensor tv(dwv, DType::F32, {D}), tas(dwas, DType::F32, {D}), taf(dwaf, DType::F32, {D});
            b->dual_update_bwd(gS, gF, so, fo, kt, pt, vs, as_, af, dS, dF, dhk, dpr, tv, tas, taf);
            if (pi_ >= 0) {
                acc_at_offset(pi_, 0, dS);
                acc_at_offset(pi_, half, dF);
            } else {
                if (si >= 0) acc(si, dS.view(s_shape));
                if (fi >= 0) acc(fi, dF.view(f_shape));
            }
        });
    }

    Tensor dual_scratch;

    // FCPE sphere projection: x_tilde [..,3] -> x_hat unit-norm on S^2
    Var sphere_proj(Var x_tilde, float eps = 1e-6f) {
        Tensor out = act_arena->alloc_shape(x_tilde.t.shape, DType::BF16);
        b->sphere_project(x_tilde.t, out, eps);
        int xi = x_tilde.idx;
        Tensor xt = x_tilde.t;
        return push(out, [this, xi, xt, eps](TapeNode& self) {
            if (xi >= 0) {
                Tensor dx = grad_arena->alloc_shape(xt.shape, DType::BF16);
                b->sphere_project_bwd(self.grad, xt, dx, eps);
                acc(xi, dx);
            }
        });
    }

    // FCPE anchor soft assignment: S_fold [M, G_anchor] BF16 (2D rows M)
    // anchors_param shape [G_anchor, 3] F32; hard_anchor_out optional I32 tensor (numel M).
    Var anchor_assign(Var x_hat, ParamTensor* anchors_param, float tau, Tensor* hard_anchor_out = nullptr) {
        int64_t M = x_hat.t.numel() / 3;
        int G = (int)anchors_param->shape[0];
        Tensor sf = act_arena->alloc_shape({M, G}, DType::BF16);
        Tensor aF(anchors_param->w_f32, DType::F32, {G, 3});
        b->anchor_soft_assign(x_hat.t.view({M, 3}), aF, sf, tau, hard_anchor_out);
        int xi = x_hat.idx;
        float* da = anchors_param->dw_f32;
        Tensor xht2 = x_hat.t.view({M, 3});
        return push(sf, [this, xi, sf, xht2, aF, da, G, M, tau](TapeNode& self) {
            Tensor danc = grad_arena->alloc_shape({G, 3}, DType::F32);
            b->zero(danc);
            Tensor dx = grad_arena->alloc_shape({M, 3}, DType::BF16);
            b->anchor_soft_assign_bwd(self.grad.view({M, G}), sf, xht2, aF, dx, danc, tau);
            if (xi >= 0) acc(xi, dx); // x_hat view {M,3} shares tape node idx with original x_hat; grad stored under nd.val.shape? nd.val for this node is sf, parents' acc copies into parent's nd.val.shape!
            Tensor dst(da, DType::F32, {G, 3});
            b->add(danc, dst, dst);
        });
    }

    // Gather active/distinct rows: full [B,N,D], idx [B,M] (indices MUST be distinct per batch) -> out [B,M,D]
    Var gather_distinct(Var full, Tensor idx_i32) {
        int64_t B = full.t.shape[0], N = full.t.shape[1], D = full.t.shape[2], M = idx_i32.shape[1];
        Tensor out = act_arena->alloc_shape({B, M, D}, DType::BF16);
        b->gather_nodes(full.t, idx_i32, out);
        int fi = full.idx;
        Tensor it = idx_i32;
        return push(out, [this, fi, B, N, M, D, it](TapeNode& self) {
            if (fi >= 0) {
                Tensor d_full = grad_arena->alloc_shape({B, N, D}, DType::BF16);
                b->zero(d_full);
                b->scatter_set_nodes(d_full, it, self.grad.view({B, M, D}));
                acc(fi, d_full);
            }
        });
    }

    // Scatter-overwrite into copy of full: out = copy(full); out[idx] = vals. idx distinct per batch.
    Var scatter_set_distinct(Var full, Tensor idx_i32, Var vals) {
        int64_t B = full.t.shape[0], N = full.t.shape[1], D = full.t.shape[2], M = idx_i32.shape[1];
        Tensor out = act_arena->alloc_shape({B, N, D}, DType::BF16);
        b->copy_d2d(out.ptr, full.t.ptr, out.nbytes());
        b->scatter_set_nodes(out, idx_i32, vals.t);
        int fi = full.idx, vi = vals.idx;
        Tensor it = idx_i32, vt = vals.t;
        return push(out, [this, fi, vi, N, D, M, B, it, vt](TapeNode& self) {
            Tensor g = self.grad.view({B, N, D});
            if (vi >= 0) {
                Tensor d_vals = grad_arena->alloc_shape({B, M, D}, DType::BF16);
                b->gather_nodes(g, it, d_vals);
                acc(vi, d_vals.view(vt.shape));
            }
            if (fi >= 0) {
                Tensor d_full = grad_arena->alloc_shape({B, N, D}, DType::BF16);
                b->copy_d2d(d_full.ptr, g.ptr, g.nbytes());
                Tensor zeros = grad_arena->alloc_shape({B, M, D}, DType::BF16);
                b->zero(zeros);
                b->scatter_set_nodes(d_full, it, zeros);
                acc(fi, d_full);
            }
        });
    }

    // E2 D-AST: differentiable soft candidate-edge credit path. V(h) is detached; gradient flows
    // exclusively into es/xq (and hence w_es/w_xq) for all S/X candidate edges, including unselected ones.
    Var ast_dast_soft_agg(Var es, Var xq, Var h_all, Tensor act_idx, Tensor cand_s, Tensor cand_x,
                          float tau, Tensor m_soft_out) {
        int ei = es.idx, xi = xq.idx;
        Tensor est = es.t, xqt = xq.t, ht = h_all.t;
        b->ast_dast_soft_agg(est, xqt, ht, act_idx, cand_s, cand_x, tau, m_soft_out);
        return push(m_soft_out, [this, ei, xi, est, xqt, ht, act_idx, cand_s, cand_x, tau](TapeNode& self) {
            Tensor des32 = grad_arena->alloc_shape(est.shape, DType::F32);
            Tensor dxq32 = grad_arena->alloc_shape(xqt.shape, DType::F32);
            b->zero(des32); b->zero(dxq32);
            b->ast_dast_soft_agg_bwd(self.grad, est, xqt, ht, act_idx, cand_s, cand_x, tau, des32, dxq32);
            if (ei >= 0) {
                Tensor des = grad_arena->alloc_shape(est.shape, DType::BF16);
                b->cast_f32_to_bf16(des32, des);
                acc(ei, des);
            }
            if (xi >= 0) {
                Tensor dxq = grad_arena->alloc_shape(xqt.shape, DType::BF16);
                b->cast_f32_to_bf16(dxq32, dxq);
                acc(xi, dxq);
            }
        });
    }

    // AST edge features (continuous): differentiates w.r.t. pos [B,N,3], z [B,N,4], es [B,N,32], xq [B,N,64]
    Var ast_edge_feat_var(Var pos, Var z, Var es, Var xq, Tensor nbr_idx, Tensor act_idx,
                          Tensor rev_off, Tensor rev_edges, int cur_N, int k_g, int k_s) {
        int64_t B = pos.t.shape[0], A = act_idx.shape[1], K = nbr_idx.shape[2];
        Tensor ef = act_arena->alloc_shape({B * A * K, 16}, DType::BF16);
        b->ast_edge_feat(nbr_idx, act_idx, pos.t, z.t, es.t, xq.t, k_g, k_s, ef);
        int pi = pos.idx, zi = z.idx, ei = es.idx, xi = xq.idx;
        Tensor pt = pos.t, zt = z.t, et = es.t, xt = xq.t;
        int A_ = (int)A, K_ = (int)K;
        return push(ef, [this, pi, zi, ei, xi, pt, zt, et, xt, nbr_idx, act_idx, rev_off, rev_edges, cur_N, k_g, k_s, B, A_, K_](TapeNode& self) {
            Tensor dpos32 = grad_arena->alloc_shape({B * cur_N, 3}, DType::F32);
            Tensor dz32 = grad_arena->alloc_shape({B * cur_N, 4}, DType::F32);
            Tensor des32 = grad_arena->alloc_shape({B * cur_N, 32}, DType::F32);
            Tensor dxq32 = grad_arena->alloc_shape({B * cur_N, 64}, DType::F32);
            b->ast_edge_feat_bwd(self.grad.view({B * A_ * K_, 16}),
                                 nbr_idx, act_idx, pt, zt, et, xt, rev_off, rev_edges, cur_N, k_g, k_s,
                                 dpos32, dz32, des32, dxq32);
            auto addf = [this](int pidx, Tensor f32t, Tensor ref_t) {
                if (pidx < 0) return;
                Tensor bft = grad_arena->alloc_shape(ref_t.shape, DType::BF16);
                b->cast_f32_to_bf16(f32t, bft);
                acc(pidx, bft);
            };
            addf(pi, dpos32, pt); addf(zi, dz32, zt); addf(ei, des32, et); addf(xi, dxq32, xt);
        });
    }

    // AST relation-modulated aggregation: h_all [B,N,Ds], w_edge [B*A,K], w_rel [B*A*K,7] -> agg_cat [B*A, 3*Ds]
    Var ast_agg_var(Var h_all, Var w_edge, Var w_rel, ParamTensor* p_drel, Tensor nbr_idx,
                    Tensor rev_off, Tensor rev_edges, int cur_N, int k_g, int k_s) {
        int64_t B = h_all.t.shape[0], Ds = h_all.t.shape[2];
        int64_t A = nbr_idx.shape[1], K = nbr_idx.shape[2], E = B * A * K;
        Tensor drel_bf(p_drel->w_bf16, DType::BF16, {7, Ds});
        Tensor agg = act_arena->alloc_shape({B * A, 3 * Ds}, DType::BF16);
        Tensor we2(w_edge.t.view({B * A, K}));
        b->ast_agg_fwd(h_all.t, nbr_idx, we2, w_rel.t, drel_bf, agg, k_g, k_s);
        int hi = h_all.idx, wi = w_edge.idx, ri = w_rel.idx;
        float* ddrel_master = p_drel->dw_f32;
        Tensor ht = h_all.t, wt = w_rel.t;
        std::vector<int64_t> weshp = w_edge.t.shape, wrshp = w_rel.t.shape, hshp = h_all.t.shape;
        int A_ = (int)A, K_ = (int)K, Ds_ = (int)Ds, E_ = (int)E;
        return push(agg, [this, hi, wi, ri, ht, we2, wt, drel_bf, ddrel_master, nbr_idx, rev_off, rev_edges,
                          cur_N, k_g, k_s, B, A_, Ds_, K_, E_, weshp, wrshp, hshp](TapeNode& self) {
            static bool at_on = (std::getenv("SXPL_AGG_NODE_TIMING") != nullptr);
            static int at_cnt = 0;
            bool at_log = false;
            if (at_on && ++at_cnt <= 6) at_log = (at_cnt >= 3); // log steady-state chunks only
            if (at_on) b->synchronize();
            auto tp = std::chrono::steady_clock::now();
            auto mk = [&](const char* s) {
                if (!at_log) return;
                b->synchronize();
                auto nw = std::chrono::steady_clock::now();
                printf("[AGG-NODE] call=%d stage=%-14s %.3f ms\n", at_cnt, s, std::chrono::duration<double, std::milli>(nw - tp).count());
                fflush(stdout);
                tp = nw;
            };
            Tensor dh_all32 = grad_arena->alloc_shape({(int64_t)B * cur_N, Ds_}, DType::F32);
            Tensor dw_edge = grad_arena->alloc_shape({(int64_t)B * A_, (int64_t)K_}, DType::BF16);
            Tensor dw_rel = grad_arena->alloc_shape({(int64_t)E_, 7}, DType::BF16);
            Tensor dd_rel32 = grad_arena->alloc_shape({7, (int64_t)Ds_}, DType::F32);
            mk("1_alloc");
            b->zero(dd_rel32);
            mk("2_zero");
            b->ast_agg_bwd(self.grad.view({(int64_t)B * A_, 3 * (int64_t)Ds_}), ht, nbr_idx, we2, wt, drel_bf,
                           rev_off, rev_edges, cur_N, k_g, k_s, dh_all32, dw_edge, dw_rel, dd_rel32);
            mk("3_ast_agg_bwd");
            if (hi >= 0) {
                Tensor dh_bf = grad_arena->alloc_shape(hshp, DType::BF16);
                b->cast_f32_to_bf16(dh_all32, dh_bf);
                mk("4_cast_dh");
                acc(hi, dh_bf);
                mk("5_acc_h");
            }
            if (wi >= 0) acc(wi, dw_edge.view(weshp));
            if (ri >= 0) acc(ri, dw_rel.view(wrshp));
            mk("6_acc_wrel");
            Tensor dst(ddrel_master, DType::F32, {7, (int64_t)Ds_});
            b->add(dd_rel32, dst, dst);
            mk("7_add_drel");
        });
    }

    // Hide non-virtual bmm methods to record all batched matmul shapes for Gate B audit
    std::vector<std::array<int64_t, 4>> bmm_log; // {kind(0=nt,1=nn,2=tn), B, M, N_out}
    Var bmm_nt(Var a, Var b_) {
        bmm_log.push_back(std::array<int64_t, 4>{0, a.t.shape[0], a.t.shape[1], b_.t.shape[1]});
        return Autograd::bmm_nt(a, b_);
    }
    Var bmm_nn(Var a, Var b_) {
        bmm_log.push_back(std::array<int64_t, 4>{1, a.t.shape[0], a.t.shape[1], b_.t.shape[2]});
        return Autograd::bmm_nn(a, b_);
    }
    Var bmm_tn(Var a, Var b_) {
        bmm_log.push_back(std::array<int64_t, 4>{2, a.t.shape[0], a.t.shape[2], b_.t.shape[2]});
        return Autograd::bmm_tn(a, b_);
    }

    // Cross-entropy tape root node: computes dlogits in forward into act_arena (stays alive),
    // pushes a scalar node whose closure propagates dlogits into `logits` Var.
    Var ce_push_node(Var logits, Tensor targets_i32, Tensor pred_i32, Tensor loss_sum_f32, float inv_count) {
        int64_t V = logits.t.shape.back(), M = logits.t.numel() / V;
        Tensor dlogits = act_arena->alloc_shape({M, V}, DType::BF16);
        b->ce_loss_and_dlogits(logits.t.view({M, V}), targets_i32, pred_i32, loss_sum_f32, dlogits, inv_count);
        Tensor dummy = act_arena->alloc_shape({1}, DType::BF16);
        b->fill(dummy, 0.0f);
        int li = logits.idx;
        return push(dummy, [this, li, dlogits](TapeNode&) {
            if (li >= 0) acc(li, dlogits);
        });
    }

    // Pairwise consistency MSE over half-split batch (row k pairs with row k + P):
    // x [B, S, D]; idx_pi / idx_pj flattened I32 index lists of selected elements (distinct within each list).
    Var pair_mse_cons(Var x, Tensor idx_pi_i32, Tensor idx_pj_i32, Tensor loss_f32_out, float grad_scale, float mean_scale) {
        int64_t Pn = idx_pi_i32.numel(), D = x.t.shape.back(), B = x.t.shape[0], S = x.t.shape[1];
        Tensor xv = x.t.view({1, B * S, D});
        Tensor a_s = act_arena->alloc_shape({1, Pn, D}, DType::BF16);
        Tensor b_s = act_arena->alloc_shape({1, Pn, D}, DType::BF16);
        Tensor diff = act_arena->alloc_shape({Pn, D}, DType::BF16);
        b->gather_nodes(xv, idx_pi_i32.view({1, Pn}), a_s);
        b->gather_nodes(xv, idx_pj_i32.view({1, Pn}), b_s);
        b->sub(a_s.view({Pn, D}), b_s.view({Pn, D}), diff);
        Tensor sq = act_arena->alloc_shape({Pn, D}, DType::BF16);
        b->mul(diff, diff, sq);
        Tensor rs_row = act_arena->alloc_shape({Pn}, DType::BF16);
        b->sum_cols(sq, rs_row);
        Tensor loss_sum_bf = act_arena->alloc_shape({1}, DType::BF16);
        b->sum_cols(rs_row.view({1, Pn}), loss_sum_bf);
        Tensor ones_f = act_arena->alloc_shape({1}, DType::BF16);
        b->fill(ones_f, mean_scale);
        b->mul(loss_sum_bf, ones_f, loss_sum_bf);
        b->cast_bf16_to_f32(loss_sum_bf, loss_f32_out);

        int xi = x.idx;
        Tensor xt = x.t, pit = idx_pi_i32, pjt = idx_pj_i32;
        return push(x.t, [this, xi, xt, pit, pjt, Pn, D, B, S, grad_scale](TapeNode&) {
            if (xi >= 0) {
                Tensor xv2 = xt.view({1, B * S, D});
                Tensor a = grad_arena->alloc_shape({1, Pn, D}, DType::BF16);
                Tensor bb = grad_arena->alloc_shape({1, Pn, D}, DType::BF16);
                b->gather_nodes(xv2, pit.view({1, Pn}), a);
                b->gather_nodes(xv2, pjt.view({1, Pn}), bb);
                Tensor d = grad_arena->alloc_shape({Pn, D}, DType::BF16);
                b->sub(a.view({Pn, D}), bb.view({Pn, D}), d);
                b->scale(d, grad_scale, d);
                Tensor dn = grad_arena->alloc_shape({Pn, D}, DType::BF16);
                b->scale(d, -1.0f, dn);
                Tensor g_full = grad_arena->alloc_shape({B, S, D}, DType::BF16);
                b->zero(g_full);
                Tensor gf = g_full.view({1, B * S, D});
                b->scatter_set_nodes(gf, pit.view({1, Pn}), d.view({1, Pn, D}));
                b->scatter_set_nodes(gf, pjt.view({1, Pn}), dn.view({1, Pn, D}));
                acc(xi, g_full);
            }
        });
    }

    // E4 CFD: counterfactual dependency margin loss on paired answer positions; returns a differentiable root.
    Var pair_cfd_loss(Var logits_2d, Tensor targets, int P_half, int S, int slot, float margin, float gscale,
                      Tensor loss_f32_out) {
        int li = logits_2d.idx;
        Tensor dlog = grad_arena->alloc_shape(logits_2d.t.shape, DType::BF16);
        b->pair_cfd_loss(logits_2d.t, targets, P_half, S, slot, margin, gscale, loss_f32_out, dlog);
        return push(loss_f32_out.view({1}), [this, li, dlog](TapeNode&) {
            if (li >= 0) acc(li, dlog);
        });
    }

    // R2-CSMPS C: per-pair answer slots; L_cf on answer logits + L_sens on answer-position SLP readout r_t.
    Var pair_cf_sens_loss(Var logits_2d, Var rt_2d, Tensor targets, Tensor pair_slots,
                          int P_half, int S, int V, int Ds, float margin, float delta,
                          float gscale_cf, float gscale_sens, Tensor loss_f32_out) {
        int li = logits_2d.idx, ri = rt_2d.idx;
        Tensor dlog = grad_arena->alloc_shape(logits_2d.t.shape, DType::BF16);
        Tensor dr = grad_arena->alloc_shape(rt_2d.t.shape, DType::BF16);
        b->pair_cf_sens_loss(logits_2d.t, rt_2d.t, targets, pair_slots, P_half, S, V, Ds,
                             margin, delta, gscale_cf, gscale_sens, loss_f32_out, dlog, dr);
        return push(loss_f32_out.view({1}), [this, li, ri, dlog, dr](TapeNode&) {
            if (li >= 0) acc(li, dlog);
            if (ri >= 0) acc(ri, dr);
        });
    }

    // E3 conditional stability: zero gradient while per-batch-row ||H||_2 <= r_max; quadratically penalizes overflow.
    Var stable_overflow(Var x, Tensor loss_f32_out, float r_max, float grad_scale) {
        int xi = x.idx;
        Tensor xt = x.t;
        Tensor fac = act_arena->alloc_shape({xt.shape[0]}, DType::F32);
        b->stable_overflow(xt, loss_f32_out, fac, r_max);
        return push(loss_f32_out.view({1}), [this, xi, xt, fac, grad_scale](TapeNode&) {
            if (xi >= 0) {
                Tensor dH = grad_arena->alloc_shape(xt.shape, DType::BF16);
                b->stable_overflow_bwd(xt, fac, dH, grad_scale);
                acc(xi, dH);
            }
        });
    }

    Var stable_mean_sq(Var x, Tensor loss_f32_out, float grad_scale, float mean_scale) {
        int64_t last_d = x.t.shape.back();
        int64_t rows = x.t.numel() / last_d;
        Tensor xv = x.t.view({rows, last_d});
        Tensor sq = act_arena->alloc_shape({rows, last_d}, DType::BF16);
        b->mul(xv, xv, sq);
        Tensor rs = act_arena->alloc_shape({rows}, DType::BF16);
        b->sum_cols(sq, rs);
        Tensor s2 = act_arena->alloc_shape({1}, DType::BF16);
        b->sum_cols(rs.view({1, rows}), s2);
        Tensor ms = act_arena->alloc_shape({1}, DType::BF16);
        b->fill(ms, mean_scale);
        b->mul(s2, ms, s2);
        b->cast_bf16_to_f32(s2, loss_f32_out);
        int xi = x.idx;
        Tensor xt = x.t;
        return push(x.t, [this, xi, xt, grad_scale](TapeNode&) {
            if (xi >= 0) {
                Tensor g = grad_arena->alloc_shape(xt.shape, DType::BF16);
                b->scale(xt, grad_scale, g);
                acc(xi, g);
            }
        });
    }

    // E1 DAR: differentiable sparse-routing utility/coverage/budget loss on p=softmax(age_s/tau).
    // util is detached (task-trained utility estimates from w_slp_k); gradient flows only into p -> age_s -> AGE params.
    Var dar_route_loss(Var p, Var util, float lam_util, float lam_cov, float lam_budget,
                       float target_p2, Tensor loss_f32_out) {
        int pi = p.idx;
        Tensor pv = p.t, uv = util.t;
        Tensor dp = grad_arena->alloc_shape(pv.shape, DType::BF16);
        b->dar_route_loss(pv, uv, lam_util, lam_cov, lam_budget, target_p2, loss_f32_out, dp);
        return push(loss_f32_out.view({1}), [this, pi, dp](TapeNode&) {
            if (pi >= 0) acc(pi, dp);
        });
    }

    // Override (shadow) linear: identical math to Autograd::linear, uses fast BF16-C wgrad GEMM + FP32 accum
    Var linear(Var x, ParamTensor* w, ParamTensor* bias = nullptr) {
        int64_t M = x.t.numel() / x.t.shape.back();
        int64_t K = x.t.shape.back();
        int64_t N = w->shape[0];
        Tensor xv = x.t.view({M, K});
        auto yshp = x.t.shape; yshp.back() = N;
        Tensor yv = act_arena->alloc_shape(yshp, DType::BF16);
        b->linear_fwd(xv, Tensor(w->w_bf16, DType::BF16, {N, K}), yv);
        if (bias) b->add_bias(yv, Tensor(bias->w_f32, DType::F32, {N}), yv);
        int xi = x.idx;
        float* dw = w->dw_f32;
        float* db = bias ? bias->dw_f32 : nullptr;
        Tensor wbf(w->w_bf16, DType::BF16, {N, K});
        return push(yv, [this, xi, xv, dw, db, wbf, K, N, M](TapeNode& self) {
            Tensor dy = self.grad.view({M, N});
            if (db) {
                Tensor dbv(db, DType::F32, {N});
                b->bias_bwd_accum(dy, dbv);
            }
            if (xi >= 0) {
                Tensor dxv = grad_arena->alloc_shape({M, K}, DType::BF16);
                b->linear_dgrad(dy, wbf, dxv);
                acc(xi, dxv);
            }
            Tensor dwv(dw, DType::F32, {N, K});
            Tensor xvv = xv.view({M, K});
            b->linear_wgrad_accum_fast(dy, xvv, dwv);
        });
    }

    // Diagnostic: per-node synchronized timing for profiling a single tape backward
    void backward_profiled(const std::vector<Var>& roots, const std::vector<Tensor>& grads) {
        std::vector<Tensor> rgs;
        int max_idx = -1;
        for (size_t i = 0; i < roots.size(); ++i) {
            if (roots[i].idx < 0) continue;
            auto& nd = nodes[roots[i].idx];
            Tensor g = grad_arena->alloc_shape(roots[i].t.shape, roots[i].t.dtype);
            if (i < grads.size() && grads[i].valid() && grads[i].numel() == g.numel()) b->copy_d2d(g.ptr, grads[i].ptr, g.nbytes());
            else b->zero(g);
            nd.grad = g; nd.has_grad = true;
            if (roots[i].idx > max_idx) max_idx = roots[i].idx;
        }
        if (max_idx >= (int)nodes.size()) max_idx = (int)nodes.size() - 1;
        std::vector<double> times(nodes.size(), 0.0);
        for (int i = max_idx; i >= 0; --i) {
            auto& n = nodes[i];
            if (n.has_grad && n.bwd) {
                b->synchronize();
                auto t0 = std::chrono::steady_clock::now();
                n.bwd(n);
                b->synchronize();
                times[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        }
        std::vector<std::pair<double, int>> ord;
        for (int i = 0; i <= max_idx; ++i) if (times[i] > 0) ord.push_back({times[i], i});
        std::sort(ord.rbegin(), ord.rend());
        double sum = 0; for (auto& p : ord) sum += p.first;
        printf("[NODE-PROF] node count=%zu sync-sum=%.2f ms; top 20 nodes:\n", ord.size(), sum);
        for (size_t k = 0; k < std::min<size_t>(20, ord.size()); ++k) {
            int i = ord[k].second;
            printf("   node idx=%4d shape=[", i);
            for (size_t d = 0; d < nodes[i].val.shape.size(); ++d) printf("%s%lld", d ? "," : "", (long long)nodes[i].val.shape[d]);
            printf("] dt=%d time=%7.3f ms\n", (int)nodes[i].val.dtype, ord[k].first);
        }
        fflush(stdout);
    }

    // Concat along last dim for up to 4 inputs (backend concat_last max 4)
    Var concat_all(std::vector<Var> xs) {
        return concat(xs);
    }
};

} // namespace sxpl
