"""纯 NumPy SDPA 消融阶段 2：减少临时数组 + 调整顺序（延迟归一化：先与 V 相乘再除以分母）。"""

import numpy as np


def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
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

    scores = np.matmul(q.astype(np.float64), np.swapaxes(k.astype(np.float64), -1, -2))
    scores *= factor
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype == np.bool_:
            np.copyto(scores, -np.inf, where=~np.broadcast_to(mask, scores.shape))
        elif np.issubdtype(mask.dtype, np.floating):
            if np.any(np.isnan(mask) | np.isposinf(mask)):
                raise ValueError("additive masks allow finite values or negative infinity")
            if np.any(np.abs(mask[np.isfinite(mask)]) > 1e4):
                raise ValueError("finite additive mask values must be within [-10000, 10000]")
            scores += np.broadcast_to(mask, scores.shape)
        else:
            raise TypeError("mask must be Boolean or floating point")
    if is_causal:
        allowed = np.arange(k.shape[-2])[None, :] <= np.arange(q.shape[-2])[:, None]
        np.copyto(scores, -np.inf, where=~allowed)

    row_max = np.max(scores, axis=-1, keepdims=True)
    safe_max = np.where(np.isfinite(row_max), row_max, 0.0)
    scores -= safe_max
    np.exp(scores, out=scores)
    denominator = np.sum(scores, axis=-1, keepdims=True)
    numerator = np.matmul(scores, v.astype(np.float64))
    np.divide(numerator, denominator, out=numerator, where=denominator != 0)
    return numerator.astype(np.float32, copy=False)
