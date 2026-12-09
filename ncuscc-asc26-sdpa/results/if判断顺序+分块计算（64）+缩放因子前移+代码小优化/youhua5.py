"""Complete CPU scaled dot-product attention baseline; requires only NumPy."""

import numpy as np

def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    """Return softmax(scale * QK^T + mask) @ V as a float32 NumPy array.
    
    q: [B, H, Lq, D], k: [B, H, Lk, D], v: [B, H, Lk, Dv], all float32.
    attn_mask broadcasts to [B, H, Lq, Lk]. Boolean True allows attention;
    floating masks add score biases, with -inf blocking an entry.
    is_causal allows key index j <= query index i, also for non-square input.
    scale defaults to 1/sqrt(D). Fully masked rows return exactly zero.
    Inputs are not modified. Intermediates use float64 for numerical stability.
    """
    querysize = 64

    batch,head,querylength,querywidth = q.shape
    valuelength,valuewidth=v.shape[-2:]
    keylength = valuelength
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
    mask = None
    if attn_mask is not None:
            mask = np.asarray(attn_mask)
            if mask.dtype != np.bool_:
                if not np.issubdtype(mask.dtype, np.floating):
                    raise TypeError("mask must be Boolean or floating point")
                if np.any(np.isnan(mask) | np.isposinf(mask)):
                    raise ValueError("additive masks allow finite values or negative infinity")
                if np.any(np.abs(mask[np.isfinite(mask)]) > 1e4):
                    raise ValueError("finite additive mask values must be within [-10000, 10000]")
                # Preserve small differences in large additive offsets. This is
            mask = np.broadcast_to(mask,(batch,head,querylength,keylength))
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    if(q64.shape[-2] > k64.shape[-2]):
        k64*=factor
    else:
        q64*=factor
    kt = np.swapaxes(k64,-1,-2)
    
    output =  np.empty((batch,head,querylength,valuewidth),dtype=np.float32)
    key_positions = np.arange(keylength)[None,:] if is_causal else None
    for start in range(0,querylength,querysize):
        end = min(start+querysize,querylength)
        # klimit = min(end,keylength) if is_causal else None
        scores = np.matmul(q64[...,start:end,:],kt)
        # scores*=factor

        if mask is not None:
            block_mask = mask[...,start:end,:]
            if mask.dtype == np.bool_:
                np.copyto(scores,-np.inf,where=~block_mask)
            else:
                scores += block_mask
        if is_causal:
            query_positions = np.arange(start,end)[:,None]
            allowed = key_positions <= query_positions
            np.copyto(scores,-np.inf,where=~allowed)

        row_max = np.max(scores,axis = -1,keepdims=True)
        safe_max = np.where(np.isfinite(row_max),row_max,0.0)
        scores-=safe_max
        np.exp(scores,out=scores)
        denominator = np.sum(scores,axis=-1,keepdims=True)
        if(keylength > valuewidth):
        # np.divide(scores,denominator,out=scores,where=denominator !=0)
        # output[...,start:end,:] = np.matmul(scores,v64)
            scores = np.matmul(scores,v64)
            np.divide(scores,denominator,out = scores,where=denominator != 0)
            output[...,start:end,:] = scores
        else:
            np.divide(scores,denominator,out=scores,where=denominator!=0)
            scores = np.matmul(scores,v64)
            output[...,start:end,:]=scores


    return output
    # scores = np.matmul(q.astype(np.float64), np.swapaxes(k.astype(np.float64), -1, -2)) * factor
    # if attn_mask is not None:
    #     mask = np.asarray(attn_mask)
    #     if mask.dtype == np.bool_:
    #         scores = np.where(np.broadcast_to(mask, scores.shape), scores, -np.inf)
    #     elif np.issubdtype(mask.dtype, np.floating):
    #         if np.any(np.isnan(mask) | np.isposinf(mask)):
    #             raise ValueError("additive masks allow finite values or negative infinity")
    #         if np.any(np.abs(mask[np.isfinite(mask)]) > 1e4):
    #             raise ValueError("finite additive mask values must be within [-10000, 10000]")
    #         # Preserve small differences in large additive offsets. This is
    #         # especially important for float64 masks near the declared bound.
    #         scores = scores + np.broadcast_to(mask, scores.shape).astype(np.float64)
    #     else:
    #         raise TypeError("mask must be Boolean or floating point")
    # if is_causal:
    #     allowed = np.arange(k.shape[-2])[None, :] <= np.arange(q.shape[-2])[:, None]
    #     scores = np.where(allowed, scores, -np.inf)
    # row_max = np.max(scores, axis=-1, keepdims=True)
    # safe_max = np.where(np.isfinite(row_max), row_max, 0.0)
    # weights = np.exp(scores - safe_max)
    # denominator = np.sum(weights, axis=-1, keepdims=True)
    # probabilities = np.divide(weights, denominator, out=np.zeros_like(weights), where= denominator != 0)
    # return np.matmul(probabilities, v).astype(np.float32, copy=False)

   
  
