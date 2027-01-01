#pragma once
// C++20 native reverse-mode Autograd tape. Zero Python involvement.
// Activation Vars carry BF16 tensors; master weights & gradients stay FP32 in TensorPool (updated by BLAPO).
#include "core/tensor.hpp"
#include "core/backend.hpp"
#include "core/memory.hpp"
#include <vector>
#include <functional>
#include <stdexcept>

namespace sxpl {

struct TapeNode {
    Tensor val;
    Tensor grad;        // allocated lazily on first gradient touch
    bool has_grad = false;
    std::function<void(TapeNode&)> bwd;
    bool needs_backward = true;
};

class Autograd {
public:
    // Minimal runtime IR trace (env SXPL_IR_DUMP=1): op kind + tensor identities for offline fusion analysis.
    struct IrRec { const char* kind; uintptr_t out, a, b; };
    static std::vector<IrRec>& ir_trace() { static thread_local std::vector<IrRec> v; return v; }
    static bool ir_on() { static const bool v = []() { const char* e = std::getenv("SXPL_IR_DUMP"); return e && std::atoi(e) != 0; }(); return v; }
    void ir_rec(const char* k, const Tensor& o, uintptr_t a = 0, uintptr_t b = 0) {
        if (ir_on()) ir_trace().push_back({k, (uintptr_t)o.ptr, a, b});
    }
    Backend* b = nullptr;
    Arena* act_arena = nullptr;
    Arena* grad_arena = nullptr;
    std::vector<TapeNode> nodes;
    bool enabled = true;

    struct NoGrad {
        Autograd* g; bool prev;
        NoGrad(Autograd* g_, bool en = false) : g(g_), prev(g_->enabled) { g->enabled = en; }
        ~NoGrad() { g->enabled = prev; }
    };

    struct Var {
        Tensor t;
        int idx = -1; // node index in tape; -1 if constant / no grad path
        Var() = default;
        Var(Tensor tt, int i = -1) : t(tt), idx(i) {}
        bool valid() const { return t.valid(); }
    };

    void init(Backend* backend, Arena* aa, Arena* ga) {
        b = backend; act_arena = aa; grad_arena = ga; nodes.clear();
    }
    void clear() { nodes.clear(); }

    size_t arena_mark() const { return act_arena->mark(); }
    size_t grad_mark() const { return grad_arena->mark(); }
    void restore(size_t am, size_t gm, size_t node_count) {
        act_arena->restore(am);
        grad_arena->restore(gm);
        nodes.resize(node_count);
    }

    Var constant(Tensor t) { return Var(t, -1); }

    Var alloc_out(const std::vector<int64_t>& shp, DType dt = DType::BF16) {
        return Var(act_arena->alloc_shape(shp, dt), -1);
    }

    Var push(Tensor out_t, std::function<void(TapeNode&)> bwd_fn) {
        if (!enabled || !bwd_fn) return Var(out_t, -1);
        TapeNode n;
        n.val = out_t;
        n.bwd = std::move(bwd_fn);
        int idx = (int)nodes.size();
        nodes.push_back(std::move(n));
        return Var(out_t, idx);
    }

    // Backward closures call acc(idx, grad_tensor) to accumulate into parent Var grads.
    void acc(int parent_idx, Tensor g_in) {
        if (parent_idx < 0 || !enabled) return;
        auto& nd = nodes.at((size_t)parent_idx);
        if (!nd.has_grad) {
            Tensor g = grad_arena->alloc_shape(nd.val.shape, nd.val.dtype);
            b->copy_d2d(g.ptr, g_in.ptr, (size_t)g.nbytes());
            nd.grad = g;
            nd.has_grad = true;
        } else {
            b->add_(nd.grad, g_in);
        }
    }

    void backward_from(Var root, Tensor root_grad) {
        if (root.idx < 0) return;
        auto& nd = nodes[root.idx];
        if (root.t.ptr == root_grad.ptr && root.t.dtype == root_grad.dtype) {
            nd.grad = root_grad;
        } else {
            Tensor rstore = grad_arena->alloc_shape(root.t.shape, root.t.dtype);
            b->copy_d2d(rstore.ptr, root_grad.ptr, (size_t)rstore.nbytes());
            nd.grad = rstore;
        }
        nd.has_grad = true;
        for (int i = root.idx; i >= 0; --i) {
            auto& n = nodes[i];
            if (n.has_grad && n.bwd) n.bwd(n);
        }
    }

    void backward_from_many(const std::vector<Var>& roots, const std::vector<Tensor>& grads) {
        std::vector<int> ridx;
        for (size_t i = 0; i < roots.size(); ++i) {
            if (roots[i].idx < 0) continue;
            auto& nd = nodes[roots[i].idx];
            Tensor g = grad_arena->alloc_shape(roots[i].t.shape, roots[i].t.dtype);
            if (grads[i].valid() && grads[i].numel() == g.numel()) {
                b->copy_d2d(g.ptr, grads[i].ptr, (size_t)g.nbytes());
            } else {
                b->zero(g);
            }
            nd.grad = g;
            nd.has_grad = true;
        }
        int max_idx = -1;
        for (auto r : roots) if (r.idx > max_idx) max_idx = r.idx;
        if (max_idx >= (int)nodes.size()) max_idx = (int)nodes.size() - 1;
        for (int i = max_idx; i >= 0; --i) {
            auto& n = nodes[i];
            if (n.has_grad && n.bwd) n.bwd(n);
        }
    }

    // Run backward over nodes that already carry grads (seeded manually by the caller). No root copy.
    void backward_seeded() {
        for (int i = (int)nodes.size() - 1; i >= 0; --i) {
            auto& n = nodes[(size_t)i];
            if (n.has_grad && n.bwd) n.bwd(n);
        }
    }

    Var leaf(Tensor t) {
        return push(t, [](TapeNode&) {});
    }

    // Backward helper that uses node's own accumulated grad (called inside push lambdas via index capture)
    Tensor& grad_of(int idx) {
        auto& nd = nodes.at((size_t)idx);
        if (!nd.has_grad) throw std::runtime_error("grad_of called on node without gradient");
        return nd.grad;
    }

    // ---------------- Differentiable ops ----------------
    // PyTorch linear: y [M,N] = x [M,K] W[N,K]^T (+ bias [N]); weights from ParamTensor
    Var linear(Var x, ParamTensor* w, ParamTensor* bias = nullptr) {
        int64_t M = x.t.numel() / x.t.shape.back();
        int64_t K = x.t.shape.back();
        int64_t N = w->shape[0];
        Tensor xv = x.t.view({M, K});
        auto yshp_lin2 = x.t.shape; yshp_lin2.back() = N;
        Tensor yv = act_arena->alloc_shape(yshp_lin2, DType::BF16);
        b->linear_fwd(xv, Tensor(w->w_bf16, DType::BF16, {N, K}), yv);
        if (bias) b->add_bias(yv, Tensor(bias->w_f32, DType::F32, {N}), yv);
        int xi = x.idx;
        float* dw = w->dw_f32;
        float* db = bias ? bias->dw_f32 : nullptr;
        Tensor wbf(w->w_bf16, DType::BF16, {N, K});
        Tensor bf = bias ? Tensor(bias->w_f32, DType::F32, {N}) : Tensor();
        (void)bf;
        return push(yv, [this, yv, xi, xv, dw, db, wbf, K, N, M](TapeNode& self) {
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
            b->linear_wgrad_accum(dy, xvv, dwv);
        });
    }

    Var rmsnorm(Var x, ParamTensor* w, float eps = 1e-5f) {
        int64_t M = x.t.numel() / x.t.shape.back();
        int64_t N = x.t.shape.back();
        Tensor xv = x.t.view({M, N});
        Tensor yv = act_arena->alloc_shape(x.t.shape, DType::BF16);
        Tensor rstd = act_arena->alloc_shape({M}, DType::F32);
        Tensor wv(w->w_f32, DType::F32, {N});
        b->rmsnorm(xv, wv, yv, rstd, eps);
        int xi = x.idx;
        float* dw = w->dw_f32;
        return push(yv, [this, yv, xv, rstd, xi, wv, dw, N, M](TapeNode& self) {
            Tensor dy = self.grad.view({M, N});
            Tensor dxv = grad_arena->alloc_shape({M, N}, DType::BF16);
            Tensor dwv(dw, DType::F32, {N});
            b->rmsnorm_bwd(dy, xv.view({M, N}), wv, rstd, dxv, dwv);
            if (xi >= 0) acc(xi, dxv);
        });
    }

    Var rational(Var u, ParamTensor* a_g, ParamTensor* b_g, ParamTensor* gamma, ParamTensor* shift,
                 int G, int C, float den_floor) {
        int64_t M = u.t.numel() / C;
        Tensor uv = u.t.view({M, C});
        Tensor outv = act_arena->alloc_shape(u.t.shape, DType::BF16);
        Tensor ta(a_g->w_f32, DType::F32, {G, 5});
        Tensor tb(b_g->w_f32, DType::F32, {G, 5});
        Tensor tg(gamma->w_f32, DType::F32, {C});
        Tensor ts(shift->w_f32, DType::F32, {C});
        b->rational_fwd(uv, ta, tb, tg, ts, outv, den_floor);
        int ui = u.idx;
        float* da = a_g->dw_f32; float* db_ = b_g->dw_f32;
        float* dg = gamma->dw_f32; float* ds = shift->dw_f32;
        return push(outv, [this, uv, ta, tb, tg, ts, ui, da, db_, dg, ds, G, C, M, den_floor](TapeNode& self) {
            Tensor du = grad_arena->alloc_shape({M, C}, DType::BF16);
            Tensor da_v(da, DType::F32, {G, 5}), db_v(db_, DType::F32, {G, 5});
            Tensor dg_v(dg, DType::F32, {C}), ds_v(ds, DType::F32, {C});
            b->rational_bwd(self.grad.view({M, C}), uv, ta, tb, tg, ts, du, da_v, db_v, dg_v, ds_v, den_floor);
            if (ui >= 0) acc(ui, du);
        });
    }

    Var add(Var a, Var b_) {
        Tensor out = act_arena->alloc_shape(a.t.shape, DType::BF16);
        b->add(a.t, b_.t, out);
        ir_rec("add", out, (uintptr_t)a.t.ptr, (uintptr_t)b_.t.ptr);
        int ai = a.idx, bi = b_.idx;
        return push(out, [this, ai, bi, out](TapeNode& self) {
            if (ai >= 0) acc(ai, self.grad);
            if (bi >= 0) acc(bi, self.grad);
        });
    }

    Var sub(Var a, Var b_) {
        Tensor out = act_arena->alloc_shape(a.t.shape, DType::BF16);
        b->sub(a.t, b_.t, out);
        int ai = a.idx, bi = b_.idx;
        return push(out, [this, ai, bi, out](TapeNode& self) {
            if (ai >= 0) acc(ai, self.grad);
            if (bi >= 0) {
                Tensor neg = grad_arena->alloc_shape(self.grad.shape, DType::BF16);
                b->scale(self.grad, -1.0f, neg);
                acc(bi, neg);
            }
        });
    }

    Var mul(Var a, Var b_) {
        Tensor out = act_arena->alloc_shape(a.t.shape, DType::BF16);
        b->mul(a.t, b_.t, out);
        int ai = a.idx, bi = b_.idx;
        Tensor at = a.t, bt = b_.t;
        return push(out, [this, ai, bi, at, bt](TapeNode& self) {
            if (ai >= 0) {
                Tensor t = grad_arena->alloc_shape(at.shape, DType::BF16);
                b->mul(self.grad, bt, t); acc(ai, t);
            }
            if (bi >= 0) {
                Tensor t = grad_arena->alloc_shape(at.shape, DType::BF16);
                b->mul(self.grad, at, t); acc(bi, t);
            }
        });
    }

    Var reshape(Var v, std::vector<int64_t> shp) {
        return Var(v.t.view(shp), v.idx);
    }

    Var mul_rows(Var a, Var b_vec) { // a [M,N], b_vec [M] or [M,1]
        Tensor at2 = a.t.view({a.t.numel() / b_vec.t.numel(), b_vec.t.numel()});
        // Use generic row-vector broadcast: a shape [M, N], b_vec flattened [M]
        int64_t M = b_vec.t.numel();
        int64_t N = a.t.numel() / M;
        Tensor av = a.t.view({M, N});
        Tensor bv = b_vec.t.view({M});
        Tensor out = act_arena->alloc_shape(a.t.shape, DType::BF16);
        b->mul_rows(av, bv, out.view({M, N}));
        ir_rec("mul_rows", out, (uintptr_t)a.t.ptr, (uintptr_t)b_vec.t.ptr);
        int ai = a.idx, bi = b_vec.idx;
        (void)at2;
        return push(out, [this, ai, bi, av, bv, M, N](TapeNode& self) {
            Tensor gv = self.grad.view({M, N});
            if (ai >= 0) {
                Tensor t = grad_arena->alloc_shape(av.shape, DType::BF16);
                b->mul_rows(gv, bv, t); acc(ai, t);
            }
            if (bi >= 0) {
                Tensor prod = grad_arena->alloc_shape(av.shape, DType::BF16);
                b->mul(gv, av, prod);
                Tensor sb = grad_arena->alloc_shape({M}, DType::BF16);
                b->sum_cols(prod, sb);
                acc(bi, sb.view(b_vec_shape_for_grad(M)));
            }
        });
    }

    static std::vector<int64_t> b_vec_shape_for_grad(int64_t M) { return {M}; }

    Var scale(Var a, float s) {
        Tensor out = act_arena->alloc_shape(a.t.shape, DType::BF16);
        b->scale(a.t, s, out);
        ir_rec("scale", out, (uintptr_t)a.t.ptr, 0);
        int ai = a.idx;
        return push(out, [this, ai, s](TapeNode& self) {
            if (ai >= 0) {
                Tensor t = grad_arena->alloc_shape(self.grad.shape, DType::BF16);
                b->scale(self.grad, s, t); acc(ai, t);
            }
        });
    }

    Var sigmoid(Var x) {
        Tensor y = act_arena->alloc_shape(x.t.shape, DType::BF16);
        b->sigmoid(x.t, y);
        ir_rec("sigmoid", y, (uintptr_t)x.t.ptr, 0);
        int xi = x.idx;
        return push(y, [this, xi](TapeNode& self) {
            if (xi >= 0) {
                Tensor dx = grad_arena->alloc_shape(self.val.shape, DType::BF16);
                b->sigmoid_bwd(self.grad, self.val, dx);
                acc(xi, dx);
            }
        });
    }

    Var silu(Var x) {
        Tensor y = act_arena->alloc_shape(x.t.shape, DType::BF16);
        b->silu(x.t, y);
        int xi = x.idx;
        Tensor xt = x.t;
        return push(y, [this, xi, xt](TapeNode& self) {
            if (xi >= 0) {
                Tensor dx = grad_arena->alloc_shape(self.val.shape, DType::BF16);
                b->silu_bwd(self.grad, xt, dx);
                acc(xi, dx);
            }
        });
    }

    Var softmax_rows(Var x) {
        Tensor y = act_arena->alloc_shape(x.t.shape, DType::BF16);
        b->softmax_rows(x.t, y);
        int xi = x.idx;
        return push(y, [this, xi](TapeNode& self) {
            if (xi >= 0) {
                Tensor dx = grad_arena->alloc_shape(self.val.shape, DType::BF16);
                b->softmax_bwd(self.grad, self.val, dx);
                acc(xi, dx);
            }
        });
    }

    Var concat(std::vector<Var> xs) {
        std::vector<Tensor> ts;
        std::vector<int64_t> out_shp = xs[0].t.shape;
        int64_t sum_last = 0;
        std::vector<int> idxs;
        std::vector<int64_t> last_dims;
        int64_t lead = xs[0].t.numel() / xs[0].t.shape.back();
        for (size_t i = 0; i < xs.size(); ++i) {
            ts.push_back(xs[i].t.view({lead, xs[i].t.shape.back()}));
            sum_last += xs[i].t.shape.back();
            idxs.push_back(xs[i].idx);
            last_dims.push_back(xs[i].t.shape.back());
        }
        out_shp.back() = sum_last;
        Tensor out = act_arena->alloc_shape(out_shp, DType::BF16);
        b->concat_last(ts, out.view({lead, sum_last}));
        Tensor full_out = out;
        return push(out, [this, idxs, last_dims, lead, sum_last](TapeNode& self) {
            Tensor dg = self.grad.view({lead, sum_last});
            int64_t off = 0;
            for (size_t i = 0; i < idxs.size(); ++i) {
                if (idxs[i] >= 0) {
                    Tensor d = grad_arena->alloc_shape({lead, last_dims[i]}, DType::BF16);
                    b->split_rows_copy(dg, sum_last, off, d);
                    acc(idxs[i], d);
                }
                off += last_dims[i];
            }
        });
    }

    Var dwconv_causal(Var x, ParamTensor* kw, ParamTensor* bias, int k_w, int dil) {
        // x [B,T,C], kw [C,k_w], bias [C]
        Tensor out = act_arena->alloc_shape(x.t.shape, DType::BF16);
        Tensor kwt(kw->w_bf16, DType::BF16, {kw->shape[0], kw->shape[1]}); // kw_bf16 refreshed too
        Tensor bt(bias->w_f32, DType::F32, {bias->numel});
        b->dwconv_causal_fwd(x.t, kwt, bt, out, dil);
        int xi = x.idx;
        Tensor xt = x.t;
        float* dkw = kw->dw_f32; float* db = bias->dw_f32;
        int64_t C = kw->shape[0];
        return push(out, [this, xi, xt, kwt, C, k_w, dil, dkw, db](TapeNode& self) {
            Tensor dx = grad_arena->alloc_shape(xt.shape, DType::BF16);
            Tensor dkw_v(dkw, DType::F32, {C, k_w}), db_v(db, DType::F32, {C});
            b->dwconv_causal_bwd(self.grad, xt, kwt, dx, dkw_v, db_v, dil);
            if (xi >= 0) acc(xi, dx);
        });
    }

    Var causal_scan(Var lam, Var u) {
        // lam, u: [B, T, D]
        Tensor m = act_arena->alloc_shape(lam.t.shape, DType::BF16);
        b->causal_scan_fwd(lam.t, u.t, m);
        int li = lam.idx, ui = u.idx;
        Tensor lt = lam.t, ut = u.t;
        return push(m, [this, li, ui, lt, ut](TapeNode& self) {
            Tensor dl = grad_arena->alloc_shape(lt.shape, DType::BF16);
            Tensor du = grad_arena->alloc_shape(ut.shape, DType::BF16);
            b->causal_scan_bwd(self.grad, lt, ut, self.val, dl, du);
            if (li >= 0) acc(li, dl);
            if (ui >= 0) acc(ui, du);
        });
    }

    Var embedding(Tensor ids_i32, ParamTensor* w_emb) {
        int64_t M = ids_i32.numel();
        int64_t V = w_emb->shape[0], D = w_emb->shape[1];
        Tensor out = act_arena->alloc_shape({M, D}, DType::BF16);
        Tensor wb(w_emb->w_bf16, DType::BF16, {V, D});
        b->embedding_fwd(wb, ids_i32, out);
        float* dw = w_emb->dw_f32;
        return push(out, [this, ids_i32, dw, V, D, M](TapeNode& self) {
            Tensor dwv(dw, DType::F32, {V, D});
            b->embedding_bwd_accum(self.grad.view({M, D}), ids_i32, dwv);
        });
    }

    Var bmm_nt(Var a, Var b_) {
        Tensor out = act_arena->alloc_shape({a.t.shape[0], a.t.shape[1], b_.t.shape[1]}, DType::BF16);
        b->bmm_nt(a.t, b_.t, out);
        int ai = a.idx, bi = b_.idx;
        Tensor at = a.t, bt = b_.t;
        return push(out, [this, ai, bi, at, bt](TapeNode& self) {
            if (ai >= 0) {
                Tensor da = grad_arena->alloc_shape(at.shape, DType::BF16);
                b->bmm_nn(self.grad, bt, da); acc(ai, da);
            }
            if (bi >= 0) {
                Tensor db = grad_arena->alloc_shape(bt.shape, DType::BF16);
                b->bmm_tn(self.grad, at, db); acc(bi, db); // db = d_out^T @ a -> [B,N,K]
            }
        });
    }

    Var bmm_nn(Var a, Var b_) {
        Tensor out = act_arena->alloc_shape({a.t.shape[0], a.t.shape[1], b_.t.shape[2]}, DType::BF16);
        b->bmm_nn(a.t, b_.t, out);
        int ai = a.idx, bi = b_.idx;
        Tensor at = a.t, bt = b_.t;
        return push(out, [this, ai, bi, at, bt](TapeNode& self) {
            if (ai >= 0) {
                Tensor da = grad_arena->alloc_shape(at.shape, DType::BF16);
                b->bmm_nt(self.grad, bt, da); acc(ai, da);
            }
            if (bi >= 0) {
                Tensor db = grad_arena->alloc_shape(bt.shape, DType::BF16);
                b->bmm_tn(at, self.grad, db); acc(bi, db);
            }
        });
    }

    Var bmm_tn(Var a, Var b_) { // a [B,K,M], b [B,K,N] -> out [B,M,N] = a^T b
        Tensor out = act_arena->alloc_shape({a.t.shape[0], a.t.shape[2], b_.t.shape[2]}, DType::BF16);
        b->bmm_tn(a.t, b_.t, out);
        int ai = a.idx, bi = b_.idx;
        Tensor at = a.t, bt = b_.t;
        return push(out, [this, ai, bi, at, bt](TapeNode& self) {
            if (ai >= 0) { Tensor da = grad_arena->alloc_shape(at.shape, DType::BF16); b->bmm_nt(bt, self.grad, da); acc(ai, da); }
            if (bi >= 0) { Tensor db = grad_arena->alloc_shape(bt.shape, DType::BF16); b->bmm_nn(at, self.grad, db); acc(bi, db); }
        });
    }

    Var slice_last(Var x, int64_t off, int64_t w) { // slice last dimension [off, off+w), returns own tape node [.., w]
        int64_t C = x.t.shape.back(), M = x.t.numel() / C;
        if (off < 0 || w <= 0 || off + w > C) throw std::runtime_error("slice_last out of range");
        Tensor out = act_arena->alloc_shape({M, w}, DType::BF16);
        b->split_rows_copy(x.t.view({M, C}), C, off, out);
        int xi = x.idx;
        Tensor full_shape_t = out.view(x_shp_sliced(x.t.shape, off, w));
        return push(full_shape_t, [this, xi, C, w, M, off](TapeNode& self) {
            if (xi >= 0) {
                Tensor full = grad_arena->alloc_shape({M, C}, DType::BF16);
                b->zero(full);
                b->scatter_cols(self.grad.view({M, w}), full, C, off);
                acc(xi, full);
            }
        });
    }

    Var recip(Var x) { // 1 / max(x, 1e-4), gradient -y^2 * dy (accumulates into parent)
        Tensor y = act_arena->alloc_shape(x.t.shape, DType::BF16);
        b->reciprocal(x.t, y);
        int xi = x.idx;
        return push(y, [this, xi](TapeNode& self) {
            if (xi >= 0) {
                Tensor t1 = grad_arena->alloc_shape(self.val.shape, DType::BF16);
                Tensor t2 = grad_arena->alloc_shape(self.val.shape, DType::BF16);
                b->mul(self.val, self.val, t1);
                b->mul(self.grad, t1, t2);
                b->scale(t2, -1.0f, t2);
                acc(xi, t2);
            }
        });
    }

    Var mean_seq(Var x) { // x [B, S, D] -> [B, 1, D] mean over S dimension, differentiable via bmm_tn with ones
        int64_t B = x.t.shape[0], S = x.t.shape[1], D = x.t.shape[2];
        Tensor ones = act_arena->alloc_shape({B, S, 1}, DType::BF16);
        b->fill(ones, 1.0f);
        Var v1(ones, -1);
        Var m = bmm_tn(v1, x); // [B, 1, D] sum over S
        return scale(m, 1.0f / (float)S);
    }

private:
    static std::vector<int64_t> x_shp_sliced(const std::vector<int64_t>& s, int64_t off, int64_t w) {
        (void)off; auto r = s; r.back() = w; return r;
    }

public:
};

} // namespace sxpl
