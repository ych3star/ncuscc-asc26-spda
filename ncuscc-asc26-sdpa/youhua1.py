"""Complete CPU scaled dot-product attention baseline; requires only NumPy."""

import numpy as np

# def onlinesoftmax(x: np.ndarray) -> np.ndarray:
#     row_max = -np.inf
#     denominator = 0.0
#     for xi in x:
#         # 被屏蔽的位置不参与最大值和分母计算
#         if xi == -np.inf:
#             continue
#         if xi > row_max:
#             denominator *= np.exp(row_max - xi)
#             row_max = xi
#         denominator += np.exp(xi - row_max)

#     # 全部位置被屏蔽
#     if denominator == 0.0:
#         return np.zeros_like(x)

#     return np.exp(x - row_max) / denominator



def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    """Return softmax(scale * QK^T + mask) @ V as a float32 NumPy array.

    q: [B, H, Lq, D], k: [B, H, Lk, D], v: [B, H, Lk, Dv], all float32.
    attn_mask broadcasts to [B, H, Lq, Lk]. Boolean True allows attention;
    floating masks add score biases, with -inf blocking an entry.
    is_causal allows key index j <= query index i, also for non-square input.
    scale defaults to 1/sqrt(D). Fully masked rows return exactly zero.
    Inputs are not modified. Intermediates use float64 for numerical stability.
    """
    for name, x in (("q", q), ("k", k), ("v", v)):
        if not isinstance(x, np.ndarray) or x.dtype != np.float32:
            raise TypeError(f"{name} must be a float32 NumPy array")
        if x.ndim != 4 or any(n == 0 for n in x.shape):
            raise ValueError(f"{name} must have four positive dimensions")
        if not np.isfinite(x).all():
            raise ValueError(f"{name} values must be finite")
    if q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
        raise ValueError("batch and head dimensions must match")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Q/K feature dimensions and K/V sequence lengths must match")
    factor = 1.0 / np.sqrt(q.shape[-1]) if scale is None else float(scale)

    if not np.isfinite(factor) or abs(factor) > 10:
        raise ValueError("scale must be finite and within [-10, 10]")
    # A correctness-first baseline uses float64 intermediates. Float32 dot
    # products can lose the difference between large, nearly tied logits even
    # inside the declared input domain. Input and output remain float32.
    scores = np.matmul(q.astype(np.float64), np.swapaxes(k.astype(np.float64), -1, -2)) * factor
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype == np.bool_:
            scores = np.where(np.broadcast_to(mask, scores.shape), scores, -np.inf)
        elif np.issubdtype(mask.dtype, np.floating):
            if np.any(np.isnan(mask) | np.isposinf(mask)):
                raise ValueError("additive masks allow finite values or negative infinity")
            if np.any(np.abs(mask[np.isfinite(mask)]) > 1e4):
                raise ValueError("finite additive mask values must be within [-10000, 10000]")
            # Preserve small differences in large additive offsets. This is
            # especially important for float64 masks near the declared bound.
            scores = scores + np.broadcast_to(mask, scores.shape).astype(np.float64)
        else:
            raise TypeError("mask must be Boolean or floating point")
    if is_causal:
        allowed = np.arange(k.shape[-2])[None, :] <= np.arange(q.shape[-2])[:, None]
        scores = np.where(allowed, scores, -np.inf)
    probabilities = softmax(scores)
    return np.matmul(probabilities, v).astype(np.float32, copy=False)