"""
Exact Tiled Global Causal 2-Simplicial (Ternary) Attention with Online Softmax
and O(n) Activation-Memory Backward Recomputation.

Mathematical definition for query position i (absolute index q_pos = q_start + i)
and ordered evidence pair (j, k) with 0 <= j <= q_pos, 0 <= k <= q_pos:

    s[i, j, k] = sum_d (q[i, d] * a[j, d] * b[k, d]) / sqrt(head_dim)
    P[i, j, k] = exp(s[i, j, k]) / sum_{(j', k') valid} exp(s[i, j', k'])
    o[i, d]    = sum_{(j, k) valid} P[i, j, k] * (u[j, d] * v[k, d])

Key engineering guarantees:
- Joint softmax over all valid ordered pairs (j, k); NEVER factored into two softmaxes.
- Never materializes an [n, n, n] tensor in either forward OR backward.
- Custom torch.autograd.Function saves only O(B * H * n * D) tensors (q, a, b, u, v, out, lse)
  and recomputes score/prob tiles on the fly during backward.
- Handles padding masks and all-masked rows without producing NaNs (returns 0 for all-masked rows).
- Supports both full-sequence prefill/training (Q = K = n, q_start = 0) and single-token
  autoregressive cached decoding (Q = 1, K = past_len + 1, q_start = past_len).
"""
import math
import os
import torch

from model.triton_simplicial import can_use_triton_simplicial, triton_simplicial_attention


def naive_simplicial_attention(
    q: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    key_valid_mask: torch.Tensor = None,
    q_start: int = 0,
) -> torch.Tensor:
    """
    Reference naive exact implementation (materializes [B, H, Q, K, K]) for unit testing
    on small tensors only. Do NOT use in production.
    q: [B, H, Q, D], a/b/u/v: [B, H, K, D], key_valid_mask: [B, K] bool (True = valid, False = pad).
    """
    bsz, n_heads, q_len, head_dim = q.shape
    k_len = a.shape[2]
    scale = 1.0 / math.sqrt(head_dim)

    qf, af, bf, uf, vf = q.float(), a.float(), b.float(), u.float(), v.float()
    # [B, H, Q, K, K]
    scores = torch.einsum("bhid,bhjd,bhkd->bhijk", qf, af, bf) * scale

    q_pos = torch.arange(q_start, q_start + q_len, device=q.device)  # [Q]
    k_pos = torch.arange(k_len, device=q.device)                     # [K]
    # Causal: j <= q_pos and k <= q_pos
    valid_j = k_pos[None, :] <= q_pos[:, None]                       # [Q, K]
    valid = valid_j[:, :, None] & valid_j[:, None, :]                # [Q, K, K]
    valid = valid[None, None, :, :, :]                               # [1, 1, Q, K, K]

    if key_valid_mask is not None:
        km = key_valid_mask.bool()                                   # [B, K]
        pair_km = km[:, None, None, :, None] & km[:, None, None, None, :]  # [B, 1, 1, K, K]
        valid = valid & pair_km

    scores = scores.masked_fill(~valid, float("-inf"))
    scores_flat = scores.reshape(bsz, n_heads, q_len, k_len * k_len)

    row_max = scores_flat.max(dim=-1, keepdim=True).values
    has_valid = torch.isfinite(row_max)
    safe_max = torch.where(has_valid, row_max, torch.zeros_like(row_max))
    exp_s = torch.where(
        torch.isfinite(scores_flat),
        torch.exp(scores_flat - safe_max),
        torch.zeros_like(scores_flat),
    )
    denom = exp_s.sum(dim=-1, keepdim=True)
    probs = torch.where(denom > 0, exp_s / denom.clamp(min=1e-38), torch.zeros_like(exp_s))
    probs = probs.reshape(bsz, n_heads, q_len, k_len, k_len)

    uv = uf[:, :, :, None, :] * vf[:, :, None, :, :]                 # [B, H, K, K, D]
    out = torch.einsum("bhijk,bhjkd->bhid", probs, uv)
    return out.to(q.dtype)


class _TiledSimplicialAttentionFn(torch.autograd.Function):
    """
    Exact blockwise 2-Simplicial Attention with Online Softmax (Forward)
    and Tile Recomputation (Backward).
    Saved tensors: (q, a, b, u, v, out_fp32, lse, key_valid_mask) -> strictly O(B * H * n * D).
    """

    @staticmethod
    def forward(ctx, q, a, b, u, v, key_valid_mask, q_start: int, block_q: int, block_k: int):
        bsz, n_heads, q_len, head_dim = q.shape
        k_len = a.shape[2]
        scale = 1.0 / math.sqrt(head_dim)
        device = q.device

        qf, af, bf, uf, vf = q.float(), a.float(), b.float(), u.float(), v.float()
        km = key_valid_mask.bool() if key_valid_mask is not None else None

        out_fp32 = torch.zeros((bsz, n_heads, q_len, head_dim), device=device, dtype=torch.float32)
        lse = torch.full((bsz, n_heads, q_len), float("-inf"), device=device, dtype=torch.float32)
        pos_all = torch.arange(max(k_len, q_start + q_len), device=device)

        for i0 in range(0, q_len, block_q):
            i1 = min(i0 + block_q, q_len)
            bq = i1 - i0
            q_blk = qf[:, :, i0:i1, :]  # [B, H, bq, D]
            q_pos_start = q_start + i0
            q_pos = pos_all[q_pos_start : q_start + i1]  # [bq]
            max_valid_k = min(k_len, q_start + i1)

            m = torch.full((bsz, n_heads, bq), float("-inf"), device=device, dtype=torch.float32)
            l = torch.zeros((bsz, n_heads, bq), device=device, dtype=torch.float32)
            acc = torch.zeros((bsz, n_heads, bq, head_dim), device=device, dtype=torch.float32)

            for j0 in range(0, max_valid_k, block_k):
                j1 = min(j0 + block_k, max_valid_k)
                bj = j1 - j0
                a_blk = af[:, :, j0:j1, :]
                u_blk = uf[:, :, j0:j1, :]
                j_interior = (km is None) and (j1 - 1 <= q_pos_start)
                if not j_interior:
                    j_pos = pos_all[j0:j1]
                    valid_j = j_pos[None, :] <= q_pos[:, None]  # [bq, bj]
                    if km is not None:
                        valid_j_full = valid_j[None, None, :, :] & km[:, None, None, j0:j1]
                        if not valid_j_full.any():
                            continue
                    else:
                        valid_j_full = valid_j[None, None, :, :]

                # Precompute qa[b, h, i, j, d] = q[b, h, i, d] * a[b, h, j, d] -> [B, H, bq*bj, D]
                qa_flat = (q_blk[:, :, :, None, :] * a_blk[:, :, None, :, :]).reshape(bsz, n_heads, bq * bj, head_dim)

                for k0 in range(0, max_valid_k, block_k):
                    k1 = min(k0 + block_k, max_valid_k)
                    bk = k1 - k0
                    b_blk = bf[:, :, k0:k1, :]
                    v_blk = vf[:, :, k0:k1, :]
                    full_interior = j_interior and (k1 - 1 <= q_pos_start)

                    if not full_interior:
                        k_pos = pos_all[k0:k1]
                        valid_k = k_pos[None, :] <= q_pos[:, None]
                        if km is not None:
                            valid_k_full = valid_k[None, None, :, :] & km[:, None, None, k0:k1]
                            if not valid_k_full.any():
                                continue
                        else:
                            valid_k_full = valid_k[None, None, :, :]
                        if j_interior:
                            valid_tile = valid_k_full[:, :, :, None, :].expand(-1, -1, -1, bj, -1)
                        else:
                            valid_tile = valid_j_full[:, :, :, :, None] & valid_k_full[:, :, :, None, :]
                        if not valid_tile.any():
                            continue

                    # Scores [B, H, bq, bj, bk] via BLAS matmul
                    scores_tile = torch.matmul(qa_flat, b_blk.transpose(-2, -1)).reshape(bsz, n_heads, bq, bj, bk) * scale
                    if not full_interior:
                        scores_tile = scores_tile.masked_fill(~valid_tile, float("-inf"))

                    s_flat = scores_tile.reshape(bsz, n_heads, bq, bj * bk)
                    tile_max = s_flat.max(dim=-1).values  # [B, H, bq]
                    if full_interior:
                        new_m = torch.maximum(m, tile_max)
                        alpha = torch.where(torch.isfinite(m), torch.exp(m - new_m), torch.zeros_like(m))
                        exp_s = torch.exp(s_flat - new_m.unsqueeze(-1))
                    else:
                        has_valid = torch.isfinite(tile_max)
                        new_m = torch.where(has_valid, torch.maximum(m, tile_max), m)
                        alpha = torch.where(torch.isfinite(m), torch.exp(m - new_m), torch.zeros_like(m))
                        safe_new_m = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
                        exp_s = torch.where(
                            torch.isfinite(s_flat),
                            torch.exp(s_flat - safe_new_m.unsqueeze(-1)),
                            torch.zeros_like(s_flat),
                        )

                    uv_flat = (u_blk[:, :, :, None, :] * v_blk[:, :, None, :, :]).reshape(
                        bsz, n_heads, bj * bk, head_dim
                    )
                    acc = acc * alpha.unsqueeze(-1) + torch.matmul(exp_s, uv_flat)
                    l = l * alpha + exp_s.sum(dim=-1)
                    m = new_m

            has_any = l > 0
            out_fp32[:, :, i0:i1, :] = torch.where(
                has_any.unsqueeze(-1),
                acc / l.unsqueeze(-1).clamp(min=1e-38),
                torch.zeros_like(acc),
            )
            lse[:, :, i0:i1] = torch.where(
                has_any,
                m + torch.log(l.clamp(min=1e-38)),
                torch.full_like(m, float("-inf")),
            )

        ctx.save_for_backward(q, a, b, u, v, out_fp32, lse, key_valid_mask if key_valid_mask is not None else torch.tensor([], device=device))
        ctx.has_mask = key_valid_mask is not None
        ctx.q_start = q_start
        ctx.block_q = block_q
        ctx.block_k = block_k
        return out_fp32.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        q, a, b, u, v, out_fp32, lse, mask_saved = ctx.saved_tensors
        km = mask_saved.bool() if ctx.has_mask else None
        q_start = ctx.q_start
        block_q = ctx.block_q
        block_k = ctx.block_k

        bsz, n_heads, q_len, head_dim = q.shape
        k_len = a.shape[2]
        scale = 1.0 / math.sqrt(head_dim)
        device = q.device

        qf, af, bf, uf, vf = q.float(), a.float(), b.float(), u.float(), v.float()
        dof = grad_out.float()

        dq = torch.zeros_like(qf)
        da = torch.zeros_like(af)
        db = torch.zeros_like(bf)
        du = torch.zeros_like(uf)
        dv = torch.zeros_like(vf)

        # FlashAttention-style D_i = sum_d (dO_i * O_i), shape [B, H, Q]
        delta = (dof * out_fp32).sum(dim=-1)
        pos_all = torch.arange(max(k_len, q_start + q_len), device=device)

        for i0 in range(0, q_len, block_q):
            i1 = min(i0 + block_q, q_len)
            bq = i1 - i0
            q_blk = qf[:, :, i0:i1, :]
            do_blk = dof[:, :, i0:i1, :]
            lse_blk = lse[:, :, i0:i1]    # [B, H, bq]
            delta_blk = delta[:, :, i0:i1]  # [B, H, bq]
            q_pos_start = q_start + i0
            q_pos = pos_all[q_pos_start : q_start + i1]
            max_valid_k = min(k_len, q_start + i1)

            lse_finite = torch.isfinite(lse_blk)
            if not lse_finite.any():
                continue
            safe_lse = torch.where(lse_finite, lse_blk, torch.zeros_like(lse_blk))

            for j0 in range(0, max_valid_k, block_k):
                j1 = min(j0 + block_k, max_valid_k)
                bj = j1 - j0
                a_blk = af[:, :, j0:j1, :]
                u_blk = uf[:, :, j0:j1, :]
                j_interior = (km is None) and (j1 - 1 <= q_pos_start)
                if not j_interior:
                    j_pos = pos_all[j0:j1]
                    valid_j = j_pos[None, :] <= q_pos[:, None]
                    if km is not None:
                        valid_j_full = valid_j[None, None, :, :] & km[:, None, None, j0:j1]
                        if not valid_j_full.any():
                            continue
                    else:
                        valid_j_full = valid_j[None, None, :, :]

                qa_flat = (q_blk[:, :, :, None, :] * a_blk[:, :, None, :, :]).reshape(bsz, n_heads, bq * bj, head_dim)

                for k0 in range(0, max_valid_k, block_k):
                    k1 = min(k0 + block_k, max_valid_k)
                    bk = k1 - k0
                    b_blk = bf[:, :, k0:k1, :]
                    v_blk = vf[:, :, k0:k1, :]
                    full_interior = j_interior and (k1 - 1 <= q_pos_start)

                    if not full_interior:
                        k_pos = pos_all[k0:k1]
                        valid_k = k_pos[None, :] <= q_pos[:, None]
                        if km is not None:
                            valid_k_full = valid_k[None, None, :, :] & km[:, None, None, k0:k1]
                            if not valid_k_full.any():
                                continue
                        else:
                            valid_k_full = valid_k[None, None, :, :]
                        if j_interior:
                            valid_tile = valid_k_full[:, :, :, None, :].expand(-1, -1, -1, bj, -1)
                        else:
                            valid_tile = valid_j_full[:, :, :, :, None] & valid_k_full[:, :, :, None, :]
                        if not valid_tile.any():
                            continue

                    # Recompute score tile [B, H, bq, bj, bk]
                    scores_tile = torch.matmul(qa_flat, b_blk.transpose(-2, -1)).reshape(bsz, n_heads, bq, bj, bk) * scale
                    if full_interior:
                        p_tile = torch.exp(scores_tile - safe_lse[:, :, :, None, None])
                    else:
                        scores_tile = scores_tile.masked_fill(~valid_tile, float("-inf"))
                        p_valid = torch.isfinite(scores_tile) & lse_finite[:, :, :, None, None]
                        p_tile = torch.where(
                            p_valid,
                            torch.exp(scores_tile - safe_lse[:, :, :, None, None]),
                            torch.zeros_like(scores_tile),
                        )
                    p_flat = p_tile.reshape(bsz, n_heads, bq, bj * bk)

                    w_jk_d = torch.matmul(p_flat.transpose(-2, -1), do_blk).reshape(
                        bsz, n_heads, bj, bk, head_dim
                    )
                    du[:, :, j0:j1, :] += (w_jk_d * v_blk[:, :, None, :, :]).sum(dim=3)
                    dv[:, :, k0:k1, :] += (w_jk_d * u_blk[:, :, :, None, :]).sum(dim=2)

                    uv_flat = (u_blk[:, :, :, None, :] * v_blk[:, :, None, :, :]).reshape(
                        bsz, n_heads, bj * bk, head_dim
                    )
                    dp_tile = torch.matmul(do_blk, uv_flat.transpose(-2, -1)).reshape(
                        bsz, n_heads, bq, bj, bk
                    )
                    ds_tile = p_tile * (dp_tile - delta_blk[:, :, :, None, None]) * scale

                    ds_b = torch.matmul(
                        ds_tile.reshape(bsz, n_heads, bq * bj, bk), b_blk
                    ).reshape(bsz, n_heads, bq, bj, head_dim)
                    dq[:, :, i0:i1, :] += (ds_b * a_blk[:, :, None, :, :]).sum(dim=3)
                    da[:, :, j0:j1, :] += (ds_b * q_blk[:, :, :, None, :]).sum(dim=2)
                    db[:, :, k0:k1, :] += torch.matmul(
                        ds_tile.reshape(bsz, n_heads, bq * bj, bk).transpose(-2, -1),
                        qa_flat,
                    )

        return (
            dq.to(q.dtype),
            da.to(a.dtype),
            db.to(b.dtype),
            du.to(u.dtype),
            dv.to(v.dtype),
            None,
            None,
            None,
            None,
        )


def tiled_simplicial_attention(
    q: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    key_valid_mask: torch.Tensor = None,
    q_start: int = 0,
    block_q: int = 16,
    block_k: int = 16,
) -> torch.Tensor:
    """
    Public entry point for exact tiled global causal 2-Simplicial Attention.
    Automatically dispatches to fused Triton GPU kernels on CUDA (exact match, 5x-15x faster)
    unless FOLDMIND_DISABLE_TRITON=1 is set; falls back to exact PyTorch tiled implementation on CPU.
    q: [B, H, Q, D], a/b/u/v: [B, H, K, D]
    key_valid_mask: optional [B, K] bool/int tensor (1/True = valid, 0/False = pad).
    """
    if can_use_triton_simplicial(q) and os.environ.get("FOLDMIND_DISABLE_TRITON") != "1":
        return triton_simplicial_attention(q, a, b, u, v, key_valid_mask, int(q_start))
    return _TiledSimplicialAttentionFn.apply(
        q, a, b, u, v, key_valid_mask, int(q_start), int(block_q), int(block_k)
    )
