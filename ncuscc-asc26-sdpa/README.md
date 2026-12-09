# NCUSCC SDPA Baseline

`baseline.py` implements the complete CPU scaled dot-product attention forward operation using NumPy: QK^T, scaling, masking, stable Softmax, and multiplication by V. It has no dependency on other project files.

## Usage

Install NumPy with Python 3.10 or newer:

```bash
python -m pip install numpy
```

Import the function from the directory containing `baseline.py`:

```python
import numpy as np
from baseline import sdpa

rng = np.random.default_rng(42)
q = rng.normal(size=(1, 4, 256, 64)).astype(np.float32)
k = rng.normal(size=(1, 4, 256, 64)).astype(np.float32)
v = rng.normal(size=(1, 4, 256, 64)).astype(np.float32)
out = sdpa(q, k, v, is_causal=True)
print(out.shape)  # (1, 4, 256, 64)
```

Inputs are float32 arrays: Q `[B,H,Lq,D]`, K `[B,H,Lk,D]`, and V `[B,H,Lk,Dv]`. The output is float32 `[B,H,Lq,Dv]`. The baseline uses float64 intermediates. Optional arguments are `attn_mask=None`, `is_causal=False`, and `scale=None` (default `1/sqrt(D)`). Boolean masks use True for allowed entries; floating masks add score biases. Masks broadcast to `[B,H,Lq,Lk]`. Causal masking allows `j <= i`, including non-square inputs. Both masks apply when supplied together. Fully masked query rows produce exactly zero. Inputs are not modified.

For correctness comparisons, use finite Q/K/V values with absolute values at most 10. A supplied scale must be finite with absolute value at most 10. Finite additive mask values must have absolute values at most `1e4`; negative infinity is allowed. Require finite float32 outputs satisfying `abs(actual-reference) <= 1e-4 + 1e-3*abs(reference)`. Check masking, fully masked rows, non-square shapes, non-contiguous arrays, different value widths, and numerical stability before claiming a speedup.

## Timing requirements

1. **Same physical computer.** Run the baseline and optimized implementation on the same physical device. Measuring the baseline on a slower computer and the optimized version on a faster computer is prohibited. Separate computers with identical specifications do not qualify. Use CPU execution for both versions.

2. **Declare the environment.** Record the full CPU model and architecture, physical/logical core counts, RAM, OS, Python and NumPy versions, BLAS implementation/version, available cores, CPU affinity, thread limits, power mode/source, and relevant environment variables (such as `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `OPENBLAS_NUM_THREADS`). For a VM, container, or WSL, also state CPU/RAM allocation. Keep these conditions consistent between implementations; avoid competing workloads and thermal differences.

3. **Compare identical work.** Use the same inputs, shapes, masks, scale, input/output dtypes, and correctness criterion for each pair. Keep an unchanged copy of the baseline for comparison. Do not slow down the baseline, omit required computation, reuse cached answers, or reduce output quality. Report any change in intermediate precision.

4. **Time the complete operator call.** Use a monotonic wall-clock timer such as `time.perf_counter_ns()`. Start immediately before the function call and stop after the output is fully computed. Include allocations, conversions, masking, Softmax, and all other work performed inside the call. Exclude installation, imports, input generation, correctness checks, file I/O, and result printing. This NumPy CPU implementation is synchronous; if another implementation starts asynchronous work, wait for its completion before stopping the timer.

5. **Warm up and repeat.** For each case, run at least two untimed warmup calls per implementation, then at least five measured calls per implementation in the same process. Alternate baseline-first and optimized-first order. Use fresh inputs for each measured pair, with identical inputs within the pair. Apply the same thread and resource limits to both implementations. If compilation is used, report compilation/setup time separately and do not hide data-dependent computation outside the timed call.

6. **Report reproducible results.** Record input shapes, masks, scale, random seeds, warmup/repetition counts, and all raw timings. Report the median latency for each implementation and each case. Speedup is `baseline median / optimized median`; do not report only the fastest run. Check every measured output outside the timing window. Incorrect cases have no valid speedup. Include small and larger cases, masked and unmasked cases, and non-square attention; state exactly which cases were tested. Cross-device observations must be reported separately and cannot support a same-device speedup claim.
