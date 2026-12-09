import numpy as np
from baseline import sdpa

rng = np.random.default_rng(42)
q = rng.normal(size=(1, 4, 256, 64)).astype(np.float32)
k = rng.normal(size=(1, 4, 256, 64)).astype(np.float32)
v = rng.normal(size=(1, 4, 256, 64)).astype(np.float32)
out = sdpa(q, k, v, is_causal=True)
print(out.shape)  # (1, 4, 256, 64)