import numpy as np
QUERY_BLOCK_SIZE = 256


def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    for name, x in (("q", q), ("k", k), ("v", v)):
        if not isinstance(x, np.ndarray) or x.dtype != np.float32:
            raise TypeError(f"{name} 必须是 float32 类型的 NumPy 数组")
        if x.ndim != 4 or any(n == 0 for n in x.shape):
            raise ValueError(f"{name} 必须具有四个大小均为正数的维度")
        if not np.isfinite(x).all():
            raise ValueError(f"{name} 中的值必须均为有限值")

    if q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
        raise ValueError("批次维度和注意力头维度必须匹配")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Q/K 的特征维度和 K/V 的序列长度必须分别匹配")

    batch, heads, query_length, width = q.shape
    key_length, value_width = v.shape[-2:]
    factor = 1.0 / np.sqrt(width) if scale is None else float(scale)
    if not np.isfinite(factor) or abs(factor) > 10:
        raise ValueError("scale 必须是有限值，且位于 [-10, 10] 范围内")
    if not isinstance(QUERY_BLOCK_SIZE, int) or QUERY_BLOCK_SIZE <= 0:
        raise ValueError("QUERY_BLOCK_SIZE 必须是正整数")
    mask = None
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype != np.bool_:
            if not np.issubdtype(mask.dtype, np.floating):
                raise TypeError("掩码必须为布尔类型或浮点类型")
            if np.any(np.isnan(mask) | np.isposinf(mask)):
                raise ValueError("加性掩码仅允许有限值或负无穷")
            if np.any(np.abs(mask[np.isfinite(mask)]) > 1e4):
                raise ValueError("加性掩码中的有限值必须位于 [-10000, 10000] 范围内")
        mask = np.broadcast_to(mask, (batch, heads, query_length, key_length))

    # 转换在整个算子调用内完成一次，避免每个块重复转换 K、V。
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    kt = np.swapaxes(k64, -1, -2)
    output = np.empty((batch, heads, query_length, value_width), dtype=np.float32)
    key_positions = np.arange(key_length)[None, :] if is_causal else None

    for start in range(0, query_length, QUERY_BLOCK_SIZE):
        end = min(start + QUERY_BLOCK_SIZE, query_length)

        # 1. 当前查询块与全部键计算分数。
        scores = np.matmul(q64[..., start:end, :], kt)
        scores *= factor

        # 2. 原地应用显式掩码和因果掩码。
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

        # 3. 每个查询行的 Softmax 仍覆盖完整键维度。
        row_max = np.max(scores, axis=-1, keepdims=True)
        safe_max = np.where(np.isfinite(row_max), row_max, 0.0)
        scores -= safe_max
        np.exp(scores, out=scores)
        denominator = np.sum(scores, axis=-1, keepdims=True)

        # 4. 先与 V 相乘，再归一化，最后写入对应输出位置。
        numerator = np.matmul(scores, v64)
        # 全屏蔽行的分母和分子均为零；跳过除法，保留零值。
        np.divide(numerator, denominator, out=numerator, where=denominator != 0)
        output[..., start:end, :] = numerator
        del scores, numerator

    return output
