# Spirula SAM / NN Inference

Domain terms for the native Vulkan inference layer (`src/nn/`) and segmentation pipeline (`src/sam/`).

## Language

### Segmentation Modes & Necks

**Concept Segmentation (PCS)**:
Prompting SAM 3 with text phrases and/or exemplar boxes to detect and segment every matching instance in an image.
_Avoid_: Grounding, text detection, concept mode

**Visual Segmentation (PVS)**:
Prompting SAM 2 or SAM 3 with user clicks or prompt boxes to segment a single target instance.
_Avoid_: Interactive mode, click mode, prompt mode

**Detector Neck**:
The SimpleFPN feature pyramid (`neck.det`) produced from SAM 3's ViT output exclusively for Concept Segmentation (PCS).
_Avoid_: Det FPN, encoder neck

**Tracker Neck**:
The SimpleFPN feature pyramid (`neck.trk`) produced from SAM 3's ViT output exclusively for Visual Segmentation (PVS) and video memory tracking.
_Avoid_: Track FPN, memory neck

**Phrase Batch**:
A group of Concept Segmentation (PCS) prompts packed along the tensor batch/row dimension so the fusion encoder and DETR decoder execute them in shared GPU dispatches rather than serially per phrase.
_Avoid_: Prompt loop, command batching

### Execution Paths & Precision

**Baseline Vulkan Path**:
The portable Vulkan 1.2 + `VK_KHR_cooperative_matrix` kernel path that runs on every supported discrete GPU within conservative shared-memory limits.
_Avoid_: Fallback path, generic path, slow path

**Tiered Fast Path**:
An optional, runtime-probed GPU kernel path enabled when a device exposes stronger hardware capabilities (such as larger compute shared memory or `VK_NV_cooperative_matrix2`), while keeping the Baseline Vulkan Path intact for portability.
_Avoid_: Vendor hack, NVIDIA-only path

**FP16 Activation Tier**:
An opt-in inference precision mode where inter-op activations are stored and consumed in FP16 while critical reductions and accumulations remain FP32, validated against mask-level quality bars rather than FP32 bit-exactness.
_Avoid_: Half mode, low precision, quantized activations
