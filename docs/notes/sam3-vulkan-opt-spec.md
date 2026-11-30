# SAM 3 Vulkan Inference Optimization Spec

## Problem Statement

Native SAM 3 segmentation on Vulkan is currently too slow for large multi-camera datasets and carries a silent checkpoint corruption bug:

- On an RTX 3080 (10 GiB), steady-state Concept Segmentation (PCS) with 6 text phrases on 3840×3840 frames takes ~863 ms/frame in the masking pipeline (~664 ms pure GPU kernels, ~173 ms synchronous CPU preprocessing/dilation/resizing, plus ~26 ms GPU synchronization overhead) — roughly 2.3×–2.7× slower than a PyTorch CUDA FP16 + FlashAttention-2 reference (~374 ms/frame). On a ~5,800-frame capture, this turns a ~36-minute masking pass into ~85–100 minutes.
- GPU tensor cores are severely underutilized: cooperative-matrix GEMM reaches only ~13–20 TFLOP/s (vs ~59.5 TFLOP/s FP16→FP32 peak), cooperative-matrix attention reaches only ~5.5–7.6 TFLOP/s because the second matmul (`P @ V`) falls back to scalar FP32 with uncached global reads, and hundreds of dispatches per frame fall back to a ~3.5 TFLOP/s scalar GEMM kernel.
- Pipeline inefficiencies waste both CPU and GPU cycles: images are downscaled twice on CPU before entering the backbone, per-component distance-transform dilation runs single-threaded on CPU, the Tracker Neck is computed unconditionally during image-only PCS runs, geometry encoding triggers 6 synchronous GPU→CPU stalls per phrase and repeats a 3-layer transformer identically for every text-only phrase, and multi-phrase fusion/decoder passes run serially instead of as a Phrase Batch.
- Multi-chunk FP16 checkpoints silently overwrite live weight chunks in VRAM during convolution weight repacking, degrading mask accuracy unless checkpoints are externally patched.
- Per-kernel GPU profiling drops intermediate command batches whenever submission limits flush before synchronization, making optimization profiling unreliable.

## Solution

Deliver a three-phase, portable optimization of the native Vulkan inference layer and SAM 3 segmentation pipeline that closes the throughput gap to PyTorch CUDA FP16 + FlashAttention-2 (~300–400 ms/frame on RTX 3080) with zero external runtime dependencies and full backward compatibility for existing APIs and GPUs:

- **Phase 1 (Correctness, CPU & Pipeline De-duplication)**: Eliminate VRAM weight overwrites during repacking, lazily compute the Tracker Neck only when Visual Segmentation (PVS) or tracking requires it, remove synchronous stalls and redundant geometry encoding across text-only phrases, eliminate double CPU image resizing while parallelizing exact 2D distance-transform dilation, fix multi-batch GPU profiling, and parallelize checkpoint dequantization.
- **Phase 2 (Operator Fusion, Phrase Batching & Small-M GEMM)**: Fuse box relative-position-bias MLP evaluation into a single GPU kernel, pack multiple PCS phrases into a true Phrase Batch across the fusion encoder and DETR decoder, and add small-M tensor-core GEMM coverage to eliminate scalar fallbacks.
- **Phase 3 (Tiered Fast Path Shaders & FP16 Activation Tier)**: Keep the Baseline Vulkan Path untouched for cross-vendor portability, introduce runtime-probed Tiered Fast Paths for higher-throughput GEMM (vectorized loads, double-buffered staging, minimal barriers) and true two-matmul tensor-core FlashAttention-2 (using `VK_NV_cooperative_matrix2` where available), and add an opt-in FP16 Activation Tier for SAM 3 with a one-flag fallback to FP32.

## User Stories

1. As a 3D reconstruction user running SAM 3 on standard FP16 checkpoints, I want weight repacking to never overwrite loaded model chunks in VRAM, so that unpatched official checkpoints produce accurate masks without silent degradation.
2. As a developer maintaining the SAM loader, I want a synthetic multi-chunk regression test covering repacked weights, so that VRAM slot collisions can never regress silently.
3. As a user running image-mode Concept Segmentation (PCS) without video tracking, I want the encoder to skip computing the Tracker Neck and unused coarsest pyramid levels, so that frame encoding is faster and uses less VRAM.
4. As a user performing Visual Segmentation (PVS) clicks or video tracking after encoding an image, I want the Tracker Neck to materialize transparently on first use without changing any session API calls, so that interactive and tracking workflows keep working identically.
5. As a user prompting SAM 3 with multiple text phrases, I want geometry encoding to avoid synchronous host downloads and run only once per frame for text-only phrases, so that multi-phrase detection runs without GPU pipeline stalls or redundant transformer passes.
6. As a user running SAM 3 on high-resolution images with a maximum processing size cap, I want image preprocessing to resize directly from the source image to the backbone input size in a single pass instead of resizing twice on CPU, so that CPU overhead drops sharply without altering mask output resolution or prompt coordinate mapping.
7. As a user relying on mask boundary expansion (`dilate-ratio`), I want per-component exact 2D Euclidean distance transform dilation to run in parallel across CPU cores, so that mask expansion is dramatically faster while producing bit-exact identical masks.
8. As a user loading quantized or FP16 SAM 3 checkpoints, I want host-side weight dequantization and format conversion to run in parallel across CPU threads, so that cold-start model loading is 3×–5× faster.
9. As a performance engineer profiling Vulkan inference, I want GPU timestamp profiling to preserve measurements across all command-buffer flushes within a run, so that per-kernel profiles reflect 100% of executed GPU work.
10. As a user running multi-phrase Concept Segmentation (PCS), I want the fusion encoder and DETR decoder to execute prompts together as a Phrase Batch bounded by available arena headroom, so that small per-phrase matrices merge into high-utilization GPU dispatches.
11. As a user running SAM 3 detection, I want box relative-position-bias deltas, 2-layer MLP evaluation, and bias combination fused into a single GPU kernel with device-resident coordinate tables, so that hundreds of small scalar dispatches and repeated host uploads per frame are eliminated.
12. As a user running single-phrase detection, text encoding, or instance mask prediction with small token counts, I want small-M matrices to use tensor-core GEMM tiles instead of falling back to scalar FP32 GEMM, so that small projections do not bottleneck inference.
13. As a user on a discrete GPU with larger shared memory, I want a Tiered Fast Path for cooperative-matrix GEMM with vectorized loads, double-buffered staging, and minimal epilogue synchronization, so that ViT and detector linear layers approach hardware tensor-core throughput.
14. As a user on an NVIDIA GPU supporting `VK_NV_cooperative_matrix2`, I want a Tiered Fast Path for cooperative-matrix attention that executes both `Q @ K^T` and `P @ V` on tensor cores with shared-memory `V` staging and in-register online softmax rescaling, so that ViT and fusion attention approach FlashAttention-2 throughput.
15. As a user on AMD, Intel, or macOS MoltenVK GPUs, I want the Baseline Vulkan Path (16 KiB shared-memory floor and `VK_KHR_cooperative_matrix` / FP32 fallback) to remain fully intact and automatically selected when Tiered Fast Path capabilities are absent, so that portability never regresses.
16. As a user running SAM 3 on FP16-capable Vulkan hardware, I want an opt-in FP16 Activation Tier across the ViT backbone, fusion encoder, DETR decoder, and segmentation head (with FP32 accumulation and FP32 norms/softmax/geometry), so that activation bandwidth is halved while mask quality stays equivalent to PyTorch FP16.
17. As a developer debugging numerical differences or benchmarking optimizations, I want environment toggles to disable the FP16 Activation Tier and Tiered Fast Paths independently, so that I can run clean A/B accuracy and latency comparisons on the same binary.
18. As a downstream integrator embedding the SAM library, I want all existing public session and masker signatures and default masking policies to remain backward compatible, so that upstream upgrades require zero breaking API changes.
19. As a developer adding or tuning inference shaders, I want static SPIR-V resource limit checks to cover every baseline and tiered shader module, so that invalid shared-memory or push-constant footprints are caught at build/test time.
20. As a quality gatekeeper, I want every optimization phase verified against automated unit tests and a reproducible 100-frame multi-camera speed and IoU benchmark, so that every committed phase proves measurable speedup with zero quality regression.

## Implementation Decisions

### Architectural & Governance Decisions

- **Tiered Vulkan Fast Paths (ADR 0001)**: Preserve the portable Vulkan 1.2 + 16 KiB shared-memory Baseline Vulkan Path untouched, and add runtime-probed Tiered Fast Paths gated on device capabilities (such as compute shared-memory size `>= 32 KiB` and `VK_NV_cooperative_matrix2`). Optional SPIR-V modules are compiled and embedded unconditionally, then loaded lazily only when capability probes succeed.
- **Opt-In FP16 Activation Tier (ADR 0002)**: Keep FP32 as the default activation precision for the shared neural network layer so other models are unaffected, and allow models such as SAM 3 to opt into FP16 inter-op activations while retaining FP32 accumulation in GEMM/attention and FP32 precision in LayerNorm, GroupNorm, softmax, RoPE, box refinement, and final mask logits. Provide an environment switch (`SS_NN_FP16=0`) to force FP32 for A/B verification.
- **Public API & Policy Compatibility**: Keep the public SAM session and masker interfaces backward compatible. Do not alter default masking policy knobs (such as score threshold, NMS threshold, max image size, or dilation ratio) as part of this work; all speedups must be transparent to callers.
- **Three-Phase Delivery**: Deliver and verify in three sequential, independently committed phases (Phase 1 → Phase 2 → Phase 3) on a dedicated optimization branch, running full tests and 100-frame regression checks at each phase boundary.

### Phase 1: Correctness, CPU & Pipeline De-duplication

- **Repacked Weight Pool Isolation (P0)**: Assign repacked transposed/HWC convolution weights to a dedicated VRAM pool slot rather than reusing sub-indices inside the chunked model-weight slot, eliminating silent overwrites of multi-chunk checkpoints.
- **Lazy Tracker Neck & Unused Pyramid Pruning**: Store the ViT backbone output tensor persistently in the existing backbone-feature pool slot (~20 MiB) and compute the Tracker Neck (~108 MiB) lazily only when a PVS or video tracking entry point reads it. Update feature validity checks accordingly and skip computing the unused coarsest scale (`[3]`) for both Detector Neck and Tracker Neck.
- **Geometry Encoding De-sync & Frame-Level Reuse**: Cache the six small static geometry-encoder weight tensors on the host once at model load time to eliminate all six per-phrase synchronous device downloads. Pre-upload the box relative-position-bias coordinate table to device memory once at model load time. Inside multi-concept execution, compute text-only geometry encoding (`exemplars` empty) once per frame and reuse the resulting device tensor across all text-only phrases in that frame.
- **Masker Single-Pass Resize & Parallel Exact EDT**: When running SAM 3 or SAM 2 directly without an external box detector or subject-only model, bypass the intermediate CPU downscale to `max_size` for RGB input and resize directly from the source image to the backbone input resolution in a single parallel pass, while keeping mask export resolution, dilation coordinate space, and prompt coordinate scaling anchored to `max_size` so output semantics remain identical. Parallelize per-component exact 2D Euclidean distance transform dilation across worker threads and optimize final nearest-neighbor mask upscaling.
- **GPU Profiling Fidelity & Parallel Checkpoint Loading**: Resolve and accumulate Vulkan timestamp queries before resetting query pools on intermediate command-buffer flushes so profiling reports all dispatches in a run. Parallelize host-side checkpoint dequantization (`q4_0`, `q4_1`, `q8_0`) and FP16/FP32 conversion loops across CPU threads.

### Phase 2: Operator Fusion, Phrase Batching & Small-M GEMM

- **Fused Box RPB Evaluation**: Replace the per-layer sequence of delta generation, two small FP32 GEMMs, and bias combination in the DETR decoder with a single fused SAM-specific compute kernel reading device-resident coordinate tables and MLP weights.
- **True Multi-Phrase Tensor Batching (Phrase Batch)**: Extend the fusion encoder (post-layer-0 prefix) and DETR decoder to accept a batch of `B` prompts packed along the row/batch dimension (with batch size dynamically capped by remaining arena headroom, e.g. up to 6–8 phrases or split chunks). Maintain independent per-phrase attention isolation while merging shared linear projections and FFN GEMMs across the batch, keeping per-phrase thresholding, NMS, and output ordering identical.
- **Small-M Tensor Core GEMM Coverage**: Lower the minimum `M` threshold for cooperative-matrix GEMM via a small-M tile variant (covering `M >= 16` or `32`) so single-phrase text projections, text encoding, scoring MLPs, and segmentation mask heads execute on tensor cores instead of falling back to scalar FP32 GEMM.

### Phase 3: Tiered Fast Path Shaders & FP16 Activation Tier

- **Tiered Cooperative-Matrix GEMM**: Retain the 16 KiB Baseline Vulkan Path and add a `<= 32 KiB` shared-memory Tiered Fast Path featuring vectorized `A`-tile loads, double-buffered shared staging to halve K-loop barriers, and subgroup-local epilogue staging that removes redundant workgroup-wide barriers.
- **Tiered Cooperative-Matrix FlashAttention-2**: Add `VK_NV_cooperative_matrix2` capability probing in the Vulkan context and implement a Tiered Fast Path attention kernel that runs both `Q @ K^T` and `P @ V` on tensor cores with shared-memory `V` staging and in-register per-element online softmax rescaling. Target the repository's `32 KiB` static shared-memory ceiling first; only introduce tiered shared-memory limit markers in the shader limits check if `48 KiB` proves materially faster in benchmarks. Optionally follow with a `VK_KHR_cooperative_matrix` shared-memory rescale variant for non-NVIDIA GPUs if warranted.
- **SAM 3 FP16 Activation Integration**: Extend the neural network GEMM, attention, elementwise/norm, and arena tensor paths to support FP16 activation inputs and outputs under an opt-in precision scope, enabling it across SAM 3's ViT backbone, fusion encoder, DETR decoder, and segmentation head while preserving FP32 accumulation and sensitive reductions.
- **Conditional Per-Dispatch Barrier Optimization**: Defer removing per-dispatch global memory barriers in the Vulkan command stream until Phase 2 and Phase 3 are measured; only implement explicit read/write hazard tracking if residual global-barrier overhead exceeds 10 ms/frame.

## Testing Decisions

### What Makes a Good Test Here

- Tests must verify **external behavioral contracts** (mask outputs, numerical accuracy against independent CPU or PyTorch references, VRAM slot integrity, SPIR-V resource ceilings, and end-to-end throughput) rather than asserting internal kernel dispatch orders or private memory layouts.
- Both the **Baseline Vulkan Path** and any enabled **Tiered Fast Path** (as well as FP32 vs FP16 Activation Tier) must be exercised by the same correctness suite so portability and opt-in fast paths cannot silently diverge.

### Testing Seams (Highest Existing Seams Preferred)

We rely exclusively on the repository's **five existing test/benchmark seams** without introducing artificial internal seams:

1. **End-to-End CLI & 100-Frame Quality/Speed Regression Seam (Highest System Seam)**:
   - Uses the standalone `spirula-sam` track workflow over a fixed 100-frame multi-camera 3840×3840 benchmark set (6 text phrases, image mode, NMS off, dilation 0.05, max size 1600).
   - Verifies end-to-end latency, per-frame GPU/CPU breakdown, VRAM footprint, and mask quality bars: **Median IoU >= 0.98** against the guarded FP32 Vulkan baseline and **Mean IoU >= 0.93** against the PyTorch FP16 Batch6 reference, with no increase in missed detections.
   - In Phase 1, additionally verifies that an **unguarded** FP16 checkpoint matches the guarded checkpoint after the P0 repacked-weight fix.
2. **SAM Pipeline Integration Seam**:
   - Uses the existing synthetic-checkpoint SAM pipeline test suite (prior art: synthetic SAM 3 + SAM 2 end-to-end tests covering PCS, PVS, video tracking, and single-vs-batched concept parity).
   - Extended to cover: (a) multi-chunk weight allocation with repacked convolutions to lock down the P0 overwrite fix, (b) PCS-only encoding followed by lazy Tracker Neck materialization on PVS/tracking calls, and (c) bit/tolerance parity between single-phrase execution and Phrase Batch execution.
3. **Mask Dilation Unit Seam**:
   - Uses the existing mask dilation unit test suite (prior art: component extraction and signed distance-transform margin tests).
   - Extended to verify that parallelized multi-component exact 2D EDT produces bit-exact identical output to the single-threaded reference across single-component, multi-component, overlapping-margin, and negative-veto cases.
4. **NN Operator Parity & Microbenchmark Seam**:
   - Uses the existing neural network operator test and `--bench` microbenchmark suite (prior art: scalar CPU reference checks across FP32, cooperative-matrix, wide-addressing, and Metal paths, plus SAM 3 GEMM and attention shape benchmarks).
   - Extended to validate small-M cooperative-matrix GEMM, Tiered Fast Path GEMM and FlashAttention-2 kernels, FP16 Activation Tier input/output tolerances, and Baseline-vs-Tiered toggle parity, while reporting TFLOP/s progress on SAM 3 shapes.
5. **SPIR-V Static Resource Limit Seam**:
   - Uses the existing embedded shader limits test to verify every compiled SPIR-V module stays within shared-memory and push-constant ceilings.

## Out of Scope

- Adding a CUDA, TensorRT, or PyTorch execution backend to the native SAM or neural network layer (the inference layer remains Vulkan-only, with existing macOS Metal interop unchanged).
- Changing default masking policy parameters (such as default NMS threshold, max image size, or prompt phrase lists) or breaking existing public SAM session/masker API signatures.
- Modifying external downstream drivers, server job orchestration, or web/UI default forms outside this repository.
- Replacing exact 2D Euclidean distance transform dilation with approximate morphological dilation.
- Multi-GPU frame sharding or porting additional model families (such as EdgeTAM).
- Unconditional removal of per-dispatch Vulkan memory barriers before post-Phase-3 profiling proves > 10 ms/frame remaining overhead.

## Further Notes

- **Baseline Reference (RTX 3080, 10 GiB, Vulkan 1.4.303, 6 phrases, 3840×3840, image mode)**:
  - Current `Masker::run` steady-state: **~863 ms/frame** (~664 ms pure GPU kernels, ~173 ms CPU resize/EDT/upscale, ~26 ms sync/overhead).
  - Operator microbenchmarks: `gemm_nt_coop` **13.4–20.4 TFLOP/s** (318.5 ms/frame, 48.0% GPU); `flash_attn_coop` **5.45–7.62 TFLOP/s** (230.9 ms/frame, 34.8% GPU); `gemm_nt` scalar fallback (71.9 ms/frame, 10.8% GPU).
- **Phase Milestones (RTX 3080 Steady-State Target)**:
  - Phase 1: **~580–630 ms/frame** + 3×–5× faster cold load + P0 weight-overwrite fix + accurate multi-batch GPU profiling.
  - Phase 2: **~480–540 ms/frame** via fused box RPB, Phrase Batching, and small-M tensor-core GEMM.
  - Phase 3: **~300–400 ms/frame** via Tiered Fast Path GEMM/FA2 shaders and opt-in FP16 Activation Tier (matching PyTorch CUDA FP16 + FlashAttention-2).
- **Related Documents**: Domain vocabulary is maintained in the repository glossary; hardware fast-path and FP16 precision trade-offs are recorded in ADRs 0001 and 0002; subsystem READMEs for the neural network and SAM modules will be updated alongside each phase.
