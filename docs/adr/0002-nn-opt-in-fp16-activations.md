---
status: accepted
---

# Opt-in FP16 activation tier in `src/nn/`

Introduce an opt-in FP16 Activation Tier in `src/nn/` where models can keep inter-layer activations in FP16 while retaining FP32 accumulation in GEMM/attention and FP32 math in numerically sensitive reductions (LayerNorm, GroupNorm, softmax).

## Considered Options

- **FP32 activations everywhere (status quo)**: guarantees tight ~1e-5 parity across all models, but doubles activation bandwidth and forces every `gemm_coop` and `attention_coop` dispatch to convert FP32 inputs to FP16 on the fly.
- **Global FP16 activations**: risks regressions in precision-sensitive models sharing `src/nn/` (e.g. depth or feature matching).
- **Opt-in FP16 activation tier per model (chosen)**: preserves FP32 behavior for all existing `src/nn/` consumers while letting SAM 3 run at PyTorch-FP16-equivalent throughput and accuracy.

## Consequences

- Models opting into the FP16 Activation Tier are gated on task-level quality bars (for SAM 3: 100-frame Median IoU >= 0.98 vs guarded FP32 Vulkan, Mean IoU >= 0.93 vs PyTorch FP16 reference, no regression in recall) in addition to `nn_ops_test` FP16 operator tolerances.
