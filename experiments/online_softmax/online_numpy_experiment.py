"""纯 NumPy 分块在线注意力实验，不修改 baseline.py 或 youhua.py。

评测入口为 sdpa；其他入口用于比较固定分块参数。
中间计算始终使用 float64，输出为 float32。
"""

import numpy as np


def _online(q, k, v, *, attn_mask, is_causal, scale, query_block, key_block):
    for name, x in (("q", q), ("k", k), ("v", v)):
        if not isinstance(x, np.ndarray) or x.dtype != np.float32:
            raise TypeError(f"{name} 必须是 float32 NumPy 数组")
        if x.ndim != 4 or any(n == 0 for n in x.shape):
            raise ValueError(f"{name} 必须具有四个正数维度")
        if not np.isfinite(x).all():
            raise ValueError(f"{name} 必须只包含有限值")
    if q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
        raise ValueError("批次及注意力头维度必须匹配")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Q/K 特征维度、K/V 序列长度必须匹配")
    b, h, lq, d = q.shape
    lk, dv = v.shape[-2:]
    factor = 1 / np.sqrt(d) if scale is None else float(scale)
    if not np.isfinite(factor) or abs(factor) > 10:
        raise ValueError("scale 必须有限且位于 [-10, 10]")
    mask = None
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype != np.bool_:
            if not np.issubdtype(mask.dtype, np.floating):
                raise TypeError("掩码必须为布尔或浮点类型")
            if np.any(np.isnan(mask) | np.isposinf(mask)):
                raise ValueError("加性掩码仅允许有限值及负无穷")
            if np.any(np.abs(mask[np.isfinite(mask)]) > 1e4):
                raise ValueError("有限加性掩码的绝对值不得超过 10000")
        mask = np.broadcast_to(mask, (b, h, lq, lk))

    q64, k64, v64 = q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
    output = np.empty((b, h, lq, dv), dtype=np.float32)
    for qs in range(0, lq, query_block):
        qe = min(qs + query_block, lq)
        shape = (b, h, qe - qs, 1)
        maximum = np.full(shape, -np.inf, dtype=np.float64)
        denominator = np.zeros(shape, dtype=np.float64)
        numerator = np.zeros((b, h, qe - qs, dv), dtype=np.float64)
        for ks in range(0, lk, key_block):
            ke = min(ks + key_block, lk)
            scores = q64[..., qs:qe, :] @ np.swapaxes(k64[..., ks:ke, :], -1, -2)
            scores *= factor
            if mask is not None:
                block_mask = mask[..., qs:qe, ks:ke]
                if mask.dtype == np.bool_:
                    np.copyto(scores, -np.inf, where=~block_mask)
                else:
                    scores += block_mask
            if is_causal:
                allowed = np.arange(ks, ke)[None, :] <= np.arange(qs, qe)[:, None]
                np.copyto(scores, -np.inf, where=~allowed)

            # 合并旧状态与新块的最大值，所有累积量统一到新的指数基准。
            new_maximum = np.maximum(maximum, scores.max(axis=-1, keepdims=True))
            # 整段均被屏蔽时使用 0 作减法基准，避免 -inf - (-inf)。
            safe_maximum = np.where(np.isfinite(new_maximum), new_maximum, 0.0)
            rescale = np.exp(maximum - safe_maximum)
            scores -= safe_maximum
            np.exp(scores, out=scores)
            denominator *= rescale
            denominator += scores.sum(axis=-1, keepdims=True)
            numerator *= rescale
            numerator += scores @ v64[..., ks:ke, :]
            maximum = new_maximum

        # 全屏蔽行的 numerator 与 denominator 都为 0，保留全零输出。
        np.divide(numerator, denominator, out=numerator, where=denominator != 0)
        output[..., qs:qe, :] = numerator
    return output


def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    """默认实验：查询块 256，键块 256。"""
    return _online(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale,
                   query_block=256, key_block=256)


def sdpa_128(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    return _online(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale,
                   query_block=128, key_block=128)


def sdpa_512(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    return _online(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale,
                   query_block=256, key_block=512)


def sdpa_key_only(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    return _online(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale,
                   query_block=q.shape[-2], key_block=256)
