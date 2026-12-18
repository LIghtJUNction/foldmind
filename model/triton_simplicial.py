"""
Fused Triton Kernels for Exact Global Causal 2-Simplicial (Ternary) Attention.

Exact mathematics (identical to `naive_simplicial_attention`, zero approximation):
    s[i, j, k] = sum_d (q[i, d] * a[j, d] * b[k, d]) / sqrt(head_dim)
    P[i, j, k] = exp(s[i, j, k]) / sum_{(j', k') valid} exp(s[i, j', k'])
    o[i, d]    = sum_{(j, k) valid} P[i, j, k] * (u[j, d] * v[k, d])

Key engineering properties:
  - Uses exact factorization `sum_k P[i,j,k]*(u[j]*v[k]) = u[j] * sum_k P[i,j,k]*v[k]`
    inside fused SRAM/register loops (zero [n, n, n] HBM materialization!).
  - Forward kernel:   grid=(B*H, Q), strictly O(1) SRAM, zero atomics.
  - Backward-1 (dq, da, du): grid=(B*H, Q), recomputes tiles on the fly; zero atomics for dq,
    outer-loop-only atomic_add for da/du.
  - Backward-2 (db, dv):     grid=(B*H, K), recomputes tiles on the fly; zero atomics.
  - Handles causal masking, padding masks, and all-masked rows without NaNs.
"""
import math
import os
import torch

# Ensure Triton JIT cache directory is writable (falls back to /tmp in read-only home sandboxes)
if "TRITON_CACHE_DIR" not in os.environ:
    _default_triton = os.path.expanduser("~/.triton")
    try:
        os.makedirs(_default_triton, exist_ok=True)
        _probe = os.path.join(_default_triton, ".write_test")
        with open(_probe, "w") as _f:
            _f.write("ok")
        os.remove(_probe)
    except OSError:
        os.environ["TRITON_CACHE_DIR"] = "/tmp/triton_cache"
        os.makedirs("/tmp/triton_cache", exist_ok=True)

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except Exception:
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _simplicial_fwd_kernel(
        Q_ptr, A_ptr, B_ptr, U_ptr, V_ptr,
        KM_ptr,
        Out_ptr, LSE_ptr,
        stride_q_bh, stride_q_n, stride_q_d,
        stride_k_bh, stride_k_n, stride_k_d,
        stride_km_b, stride_km_n,
        stride_o_bh, stride_o_n, stride_o_d,
        stride_lse_bh, stride_lse_n,
        H, Q_LEN, K_LEN,
        Q_START,
        SCALE,
        HAS_KM: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        bh = tl.program_id(0)
        qi = tl.program_id(1)
        b_idx = bh // H
        q_pos = Q_START + qi
        max_k = tl.minimum(K_LEN, q_pos + 1)

        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM

        q_i = tl.load(Q_ptr + bh * stride_q_bh + qi * stride_q_n + offs_d * stride_q_d, mask=d_mask, other=0.0).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for j in range(0, max_k):
            j_valid = 1
            if HAS_KM:
                j_valid = tl.load(KM_ptr + b_idx * stride_km_b + j * stride_km_n).to(tl.int32)
            if j_valid != 0:
                a_j = tl.load(A_ptr + bh * stride_k_bh + j * stride_k_n + offs_d * stride_k_d, mask=d_mask, other=0.0).to(tl.float32)
                u_j = tl.load(U_ptr + bh * stride_k_bh + j * stride_k_n + offs_d * stride_k_d, mask=d_mask, other=0.0).to(tl.float32)
                qa = q_i * a_j * SCALE  # [BLOCK_D]

                for k0 in range(0, max_k, BLOCK_K):
                    offs_k = k0 + tl.arange(0, BLOCK_K)
                    k_mask = offs_k < max_k
                    if HAS_KM:
                        km_k = tl.load(KM_ptr + b_idx * stride_km_b + offs_k * stride_km_n, mask=k_mask, other=0).to(tl.int32)
                        k_mask = k_mask & (km_k != 0)

                    b_blk = tl.load(
                        B_ptr + bh * stride_k_bh + offs_k[:, None] * stride_k_n + offs_d[None, :] * stride_k_d,
                        mask=k_mask[:, None] & d_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    v_blk = tl.load(
                        V_ptr + bh * stride_k_bh + offs_k[:, None] * stride_k_n + offs_d[None, :] * stride_k_d,
                        mask=k_mask[:, None] & d_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)

                    scores = tl.sum(qa[None, :] * b_blk, axis=1)  # [BLOCK_K]
                    scores = tl.where(k_mask, scores, -float("inf"))

                    tile_max = tl.max(scores, axis=0)
                    m_new = tl.maximum(m_i, tile_max)
                    # Safe against -inf - (-inf) = NaN when all-masked
                    has_new = m_new > -float("inf")
                    safe_m_new = tl.where(has_new, m_new, 0.0)
                    alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m_new), 0.0)
                    p = tl.where(k_mask & has_new, tl.exp(scores - safe_m_new), 0.0)

                    l_i = l_i * alpha + tl.sum(p, axis=0)
                    pv = tl.sum(p[:, None] * v_blk, axis=0)  # [BLOCK_D]
                    acc = acc * alpha + u_j * pv
                    m_i = m_new

        has_valid = l_i > 0.0
        out_i = tl.where(has_valid, acc / tl.where(has_valid, l_i, 1.0), 0.0)
        lse_i = tl.where(has_valid, m_i + tl.log(tl.where(has_valid, l_i, 1.0)), -float("inf"))

        tl.store(Out_ptr + bh * stride_o_bh + qi * stride_o_n + offs_d * stride_o_d, out_i, mask=d_mask)
        tl.store(LSE_ptr + bh * stride_lse_bh + qi * stride_lse_n, lse_i)


    @triton.jit
    def _simplicial_bwd_dq_da_du_kernel(
        Q_ptr, A_ptr, B_ptr, U_ptr, V_ptr,
        dOut_ptr, LSE_ptr, Delta_ptr,
        KM_ptr,
        dQ_ptr, dA_ptr, dU_ptr,
        stride_q_bh, stride_q_n, stride_q_d,
        stride_k_bh, stride_k_n, stride_k_d,
        stride_km_b, stride_km_n,
        stride_lse_bh, stride_lse_n,
        H, Q_LEN, K_LEN,
        Q_START,
        SCALE,
        HAS_KM: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        bh = tl.program_id(0)
        qi = tl.program_id(1)
        b_idx = bh // H
        q_pos = Q_START + qi
        max_k = tl.minimum(K_LEN, q_pos + 1)

        lse_i = tl.load(LSE_ptr + bh * stride_lse_bh + qi * stride_lse_n).to(tl.float32)
        if not (lse_i > -float("inf")):
            return

        delta_i = tl.load(Delta_ptr + bh * stride_lse_bh + qi * stride_lse_n).to(tl.float32)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM

        q_i = tl.load(Q_ptr + bh * stride_q_bh + qi * stride_q_n + offs_d * stride_q_d, mask=d_mask, other=0.0).to(tl.float32)
        do_i = tl.load(dOut_ptr + bh * stride_q_bh + qi * stride_q_n + offs_d * stride_q_d, mask=d_mask, other=0.0).to(tl.float32)
        dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for j in range(0, max_k):
            j_valid = 1
            if HAS_KM:
                j_valid = tl.load(KM_ptr + b_idx * stride_km_b + j * stride_km_n).to(tl.int32)
            if j_valid != 0:
                a_j = tl.load(A_ptr + bh * stride_k_bh + j * stride_k_n + offs_d * stride_k_d, mask=d_mask, other=0.0).to(tl.float32)
                u_j = tl.load(U_ptr + bh * stride_k_bh + j * stride_k_n + offs_d * stride_k_d, mask=d_mask, other=0.0).to(tl.float32)
                qa = q_i * a_j * SCALE
                dou = do_i * u_j

                ds_b_sum = tl.zeros([BLOCK_D], dtype=tl.float32)
                p_v_sum = tl.zeros([BLOCK_D], dtype=tl.float32)

                for k0 in range(0, max_k, BLOCK_K):
                    offs_k = k0 + tl.arange(0, BLOCK_K)
                    k_mask = offs_k < max_k
                    if HAS_KM:
                        km_k = tl.load(KM_ptr + b_idx * stride_km_b + offs_k * stride_km_n, mask=k_mask, other=0).to(tl.int32)
                        k_mask = k_mask & (km_k != 0)

                    b_blk = tl.load(
                        B_ptr + bh * stride_k_bh + offs_k[:, None] * stride_k_n + offs_d[None, :] * stride_k_d,
                        mask=k_mask[:, None] & d_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    v_blk = tl.load(
                        V_ptr + bh * stride_k_bh + offs_k[:, None] * stride_k_n + offs_d[None, :] * stride_k_d,
                        mask=k_mask[:, None] & d_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)

                    scores = tl.sum(qa[None, :] * b_blk, axis=1)
                    p = tl.where(k_mask, tl.exp(scores - lse_i), 0.0)
                    dp = tl.sum(dou[None, :] * v_blk, axis=1)
                    ds = p * (dp - delta_i) * SCALE

                    ds_b_sum += tl.sum(ds[:, None] * b_blk, axis=0)
                    p_v_sum += tl.sum(p[:, None] * v_blk, axis=0)

                dq_acc += a_j * ds_b_sum
                da_j = q_i * ds_b_sum
                du_j = do_i * p_v_sum
                tl.atomic_add(dA_ptr + bh * stride_k_bh + j * stride_k_n + offs_d * stride_k_d, da_j, mask=d_mask)
                tl.atomic_add(dU_ptr + bh * stride_k_bh + j * stride_k_n + offs_d * stride_k_d, du_j, mask=d_mask)

        tl.store(dQ_ptr + bh * stride_q_bh + qi * stride_q_n + offs_d * stride_q_d, dq_acc, mask=d_mask)


    @triton.jit
    def _simplicial_bwd_db_dv_kernel(
        Q_ptr, A_ptr, B_ptr, U_ptr, V_ptr,
        dOut_ptr, LSE_ptr, Delta_ptr,
        KM_ptr,
        dB_ptr, dV_ptr,
        stride_q_bh, stride_q_n, stride_q_d,
        stride_k_bh, stride_k_n, stride_k_d,
        stride_km_b, stride_km_n,
        stride_lse_bh, stride_lse_n,
        H, Q_LEN, K_LEN,
        Q_START,
        SCALE,
        HAS_KM: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        bh = tl.program_id(0)
        k = tl.program_id(1)
        b_idx = bh // H

        if HAS_KM:
            k_valid = tl.load(KM_ptr + b_idx * stride_km_b + k * stride_km_n).to(tl.int32)
            if k_valid == 0:
                return

        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM

        b_k = tl.load(B_ptr + bh * stride_k_bh + k * stride_k_n + offs_d * stride_k_d, mask=d_mask, other=0.0).to(tl.float32)
        v_k = tl.load(V_ptr + bh * stride_k_bh + k * stride_k_n + offs_d * stride_k_d, mask=d_mask, other=0.0).to(tl.float32)

        db_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        # Only query positions qi with (Q_START + qi) >= k can attend to k
        qi_start = tl.maximum(0, k - Q_START)
        for qi in range(qi_start, Q_LEN):
            lse_i = tl.load(LSE_ptr + bh * stride_lse_bh + qi * stride_lse_n).to(tl.float32)
            if lse_i > -float("inf"):
                delta_i = tl.load(Delta_ptr + bh * stride_lse_bh + qi * stride_lse_n).to(tl.float32)
                q_pos = Q_START + qi
                max_j = tl.minimum(K_LEN, q_pos + 1)

                q_i = tl.load(Q_ptr + bh * stride_q_bh + qi * stride_q_n + offs_d * stride_q_d, mask=d_mask, other=0.0).to(tl.float32)
                do_i = tl.load(dOut_ptr + bh * stride_q_bh + qi * stride_q_n + offs_d * stride_q_d, mask=d_mask, other=0.0).to(tl.float32)
                qb = q_i * b_k * SCALE
                dov = do_i * v_k

                ds_a_sum = tl.zeros([BLOCK_D], dtype=tl.float32)
                p_u_sum = tl.zeros([BLOCK_D], dtype=tl.float32)

                for j0 in range(0, max_j, BLOCK_J):
                    offs_j = j0 + tl.arange(0, BLOCK_J)
                    j_mask = offs_j < max_j
                    if HAS_KM:
                        km_j = tl.load(KM_ptr + b_idx * stride_km_b + offs_j * stride_km_n, mask=j_mask, other=0).to(tl.int32)
                        j_mask = j_mask & (km_j != 0)

                    a_blk = tl.load(
                        A_ptr + bh * stride_k_bh + offs_j[:, None] * stride_k_n + offs_d[None, :] * stride_k_d,
                        mask=j_mask[:, None] & d_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    u_blk = tl.load(
                        U_ptr + bh * stride_k_bh + offs_j[:, None] * stride_k_n + offs_d[None, :] * stride_k_d,
                        mask=j_mask[:, None] & d_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)

                    scores = tl.sum(qb[None, :] * a_blk, axis=1)
                    p = tl.where(j_mask, tl.exp(scores - lse_i), 0.0)
                    dp = tl.sum(dov[None, :] * u_blk, axis=1)
                    ds = p * (dp - delta_i) * SCALE

                    ds_a_sum += tl.sum(ds[:, None] * a_blk, axis=0)
                    p_u_sum += tl.sum(p[:, None] * u_blk, axis=0)

                db_acc += q_i * ds_a_sum
                dv_acc += do_i * p_u_sum

        tl.store(dB_ptr + bh * stride_k_bh + k * stride_k_n + offs_d * stride_k_d, db_acc, mask=d_mask)
        tl.store(dV_ptr + bh * stride_k_bh + k * stride_k_n + offs_d * stride_k_d, dv_acc, mask=d_mask)


class _TritonSimplicialAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, a, b, u, v, key_valid_mask, q_start: int):
        B, H, Q_LEN, D = q.shape
        K_LEN = a.shape[2]
        scale = 1.0 / math.sqrt(D)

        q_c = q.contiguous()
        a_c = a.contiguous()
        b_c = b.contiguous()
        u_c = u.contiguous()
        v_c = v.contiguous()

        has_km = key_valid_mask is not None
        km_c = key_valid_mask.to(torch.uint8).contiguous() if has_km else q_c.new_empty((1, 1), dtype=torch.uint8)

        out_fp32 = torch.zeros((B, H, Q_LEN, D), device=q.device, dtype=torch.float32)
        lse = torch.full((B, H, Q_LEN), float("-inf"), device=q.device, dtype=torch.float32)

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_K = 32 if D >= 64 else 64

        grid = (B * H, Q_LEN)
        _simplicial_fwd_kernel[grid](
            q_c, a_c, b_c, u_c, v_c,
            km_c,
            out_fp32, lse,
            q_c.stride(1), q_c.stride(2), q_c.stride(3),
            a_c.stride(1), a_c.stride(2), a_c.stride(3),
            km_c.stride(0), km_c.stride(1),
            out_fp32.stride(1), out_fp32.stride(2), out_fp32.stride(3),
            lse.stride(1), lse.stride(2),
            H, Q_LEN, K_LEN,
            q_start,
            scale,
            HAS_KM=has_km,
            HEAD_DIM=D,
            BLOCK_D=BLOCK_D,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )

        ctx.save_for_backward(q_c, a_c, b_c, u_c, v_c, out_fp32, lse, km_c if has_km else None)
        ctx.q_start = q_start
        ctx.has_km = has_km
        return out_fp32.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        q_c, a_c, b_c, u_c, v_c, out_fp32, lse, km_saved = ctx.saved_tensors
        B, H, Q_LEN, D = q_c.shape
        K_LEN = a_c.shape[2]
        scale = 1.0 / math.sqrt(D)
        has_km = ctx.has_km
        km_c = km_saved if has_km else q_c.new_empty((1, 1), dtype=torch.uint8)

        dout_fp32 = grad_out.float().contiguous()
        delta = (dout_fp32 * out_fp32).sum(dim=-1).contiguous()

        dq = torch.zeros((B, H, Q_LEN, D), device=q_c.device, dtype=torch.float32)
        da = torch.zeros((B, H, K_LEN, D), device=q_c.device, dtype=torch.float32)
        du = torch.zeros((B, H, K_LEN, D), device=q_c.device, dtype=torch.float32)
        db = torch.zeros((B, H, K_LEN, D), device=q_c.device, dtype=torch.float32)
        dv = torch.zeros((B, H, K_LEN, D), device=q_c.device, dtype=torch.float32)

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_K = 32 if D >= 64 else 64

        _simplicial_bwd_dq_da_du_kernel[(B * H, Q_LEN)](
            q_c, a_c, b_c, u_c, v_c,
            dout_fp32, lse, delta,
            km_c,
            dq, da, du,
            q_c.stride(1), q_c.stride(2), q_c.stride(3),
            a_c.stride(1), a_c.stride(2), a_c.stride(3),
            km_c.stride(0), km_c.stride(1),
            lse.stride(1), lse.stride(2),
            H, Q_LEN, K_LEN,
            ctx.q_start,
            scale,
            HAS_KM=has_km,
            HEAD_DIM=D,
            BLOCK_D=BLOCK_D,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )

        _simplicial_bwd_db_dv_kernel[(B * H, K_LEN)](
            q_c, a_c, b_c, u_c, v_c,
            dout_fp32, lse, delta,
            km_c,
            db, dv,
            q_c.stride(1), q_c.stride(2), q_c.stride(3),
            a_c.stride(1), a_c.stride(2), a_c.stride(3),
            km_c.stride(0), km_c.stride(1),
            lse.stride(1), lse.stride(2),
            H, Q_LEN, K_LEN,
            ctx.q_start,
            scale,
            HAS_KM=has_km,
            HEAD_DIM=D,
            BLOCK_D=BLOCK_D,
            BLOCK_J=BLOCK_K,
            num_warps=4,
        )

        return (
            dq.to(q_c.dtype),
            da.to(a_c.dtype),
            db.to(b_c.dtype),
            du.to(u_c.dtype),
            dv.to(v_c.dtype),
            None,
            None,
        )


def can_use_triton_simplicial(q: torch.Tensor) -> bool:
    return (
        TRITON_AVAILABLE
        and q.is_cuda
        and q.shape[-1] <= 128
    )


def triton_simplicial_attention(
    q: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    key_valid_mask: torch.Tensor = None,
    q_start: int = 0,
) -> torch.Tensor:
    return _TritonSimplicialAttentionFn.apply(q, a, b, u, v, key_valid_mask, q_start)
