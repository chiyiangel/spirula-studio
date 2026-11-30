---
status: accepted
---

# Tiered Vulkan fast paths alongside the portable baseline

Keep the existing Vulkan 1.2 + `VK_KHR_cooperative_matrix` kernels as the portable Baseline Vulkan Path, and add runtime-probed Tiered Fast Paths for devices that expose larger compute shared memory (`>= 32/48 KiB`) or `VK_NV_cooperative_matrix2`.

## Considered Options

- **Stay strictly inside 16 KiB shared memory + `VK_KHR_cooperative_matrix`**: preserves a single kernel per op, but leaves `attention_coop`'s `P @ V` matmul on scalar FP32 (~5–7 TFLOP/s on RTX 3080) and prevents double-buffered GEMM staging.
- **Replace the baseline with vendor/high-memory shaders**: breaks portability across AMD, Intel, and MoltenVK GPUs.
- **Tiered runtime-probed fast paths (chosen)**: matches the repository's existing macOS Metal fast-path pattern—baseline kernels stay untouched for portability while capable GPUs unlock Tensor Core `P @ V` and higher-throughput GEMM.

## Consequences

- Optional shader modules are compiled and embedded unconditionally, and loaded lazily via `Pipelines::acquire()` only after `Context` probes device capabilities.
- Baseline shaders stay within the 16 KiB Vulkan floor; tiered fast paths target the repository's 32 KiB `shader_limits_test` ceiling first (only introducing tiered limit markers if 48 KiB proves materially faster).
- `nn_ops_test` validates both the Baseline Vulkan Path and any enabled Tiered Fast Path, with environment toggles for A/B benchmarking.
