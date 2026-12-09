"""纯 NumPy SDPA 消融阶段 3：减少临时数组 + 沿查询维度分块计算（未调整归一化顺序）。"""

import numpy as np


def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    querysize = 256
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

    batch, head, querylength, _ = q.shape
    keylength, valuewidth = v.shape[-2:]

    mask = None
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        mask = np.broadcast_to(mask, (batch, head, querylength, keylength))
        if mask.dtype != np.bool_:
            if not np.issubdtype(mask.dtype, np.floating):
                raise TypeError("mask must be Boolean or floating point")
            if np.any(np.isnan(mask) | np.isposinf(mask)):
                raise ValueError("additive masks allow finite values or negative infinity")
            if np.any(np.abs(mask[np.isfinite(mask)]) > 1e4):
                raise ValueError("finite additive mask values must be within [-10000, 10000]")

    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    kt = np.swapaxes(k64, -1, -2)

    output = np.empty((batch, head, querylength, valuewidth), dtype=np.float32)
    key_positions = np.arange(keylength)[None, :] if is_causal else None
    for start in range(0, querylength, querysize):
        end = min(start + querysize, querylength)
        scores = np.matmul(q64[..., start:end, :], kt)
        scores *= factor
        if mask is not None:
            block_mask = mask[..., start:end, :]
            if mask.dtype == np.bool_:
                np.copyto(scores, -np.inf, where=~block_mask)
            else:
                scores += block_mask
        if is_causal:
            query_positions = np.arange(start, end)[:, None]
            allowed = key_positions <= query_positions
            np.copyto(scores, -np.inf, where=~allowed)

        row_max = np.max(scores, axis=-1, keepdims=True)
        safe_max = np.where(np.isfinite(row_max), row_max, 0.0)
        scores -= safe_max
        np.exp(scores, out=scores)
        denominator = np.sum(scores, axis=-1, keepdims=True)
        np.divide(scores, denominator, out=scores, where=denominator != 0)
        output[..., start:end, :] = np.matmul(scores, v64)

    return output
