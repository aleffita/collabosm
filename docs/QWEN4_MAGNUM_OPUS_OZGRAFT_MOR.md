# Qwen4 Magnum Opus: Unified OzGRAFT-MoR, Tri-Pipe Stationary Execution, Gauge-DFlash & Qwenputer-Norma9

> **Historical research record · Gemini, 14–15 December 2026.** Read the [reconciliation with Gwen](GWEN_RUNTIME.md) and [subsequent H32 audit](QWEN4_H32_HANDOFF.md) before interpreting these results. The diagram is a design. The measurements below cover different builds, pack formats and test scopes. The host uses a separate pinned Basalt release. Public receipts omit VM identifiers, private endpoints and account balances.

**Campaign**: Unified OzGRAFT-MoR + Tri-Pipe Stationary + Gauge-DFlash + Qwenputer-Norma9 + 1M KV Pool
**Target Model**: `orcarouter/Qwen4-35B-A3B-abliterated-GGUF` (`Qwen4-35B-A3B-abliterated-Mix-33G.gguf`)
**Engine**: `KurrynDev13/Basalt-Ada` (`b9ea827aa` + rebased async/prefill patches + OzGRAFT-MoR patchset)
**Primary Hardware**: NVIDIA L4 (SM89, 23,034 MiB VRAM, 300 GB/s GDDR6, 58 SMs), portable to A100 (SM80) & G4 / RTX PRO 6000 (SM120)

---

## 1. Executive Summary & Unified Complementary Architecture

The target design combines the following layers in a single inference stack. The earlier Dual-Pipe experiment failed because it was built in isolation without Vision, DFlash2, `orca-expert-profile.bin`, or the 4 async-restore/lone-prefill patches, and contained a `Split<48/49>::apply` indexing bug.

```mermaid
flowchart LR
    X["Input Activations (Q12) + 1M k8v5 KV Pool"] --> IRMS["Fused I-RMSNorm (Q16 LUT + Newton)"]
    IRMS --> Q8["Shared Memory q8_1 Staging (sm.hq)"]
    Q8 --> PIPE_A["Pipe A: SM89 INT8 Tensor Core mma.m16n8k32 (242 TOPS, C4-C32)"]
    Q8 --> PIPE_B["Pipe B: INT32 __dp4a Megakernel kTritPack4[243] + PDL (15.15 TOPS)"]
    Q8 --> PIPE_C["Pipe C: FP32 ALU Ozaki-Mantissa Ternary FMA (30.3 TFLOPS)"]
    PIPE_A --> B4["Birkhoff B4 Q15 Mixer + MoR K_eff(g_i)"]
    PIPE_B --> B4
    PIPE_C --> B4
    B4 --> OUT["Output (float4 LDG/STG.128)"]
    Q8 -.-> DF["Gauge-DFlash / DFlash2 (--spec 8, 2.32x Ternary, 0.0222 ms/step)"]
    PIPE_B -.-> QN["Qwenputer-Norma9 (128-bit Zero-Float Systolic State, 2.06 MB)"]
    X -.-> VIS["--vision dynamic (8+1 Multimodal Tower)"]
    X -.-> ASYNC["Async Disk Restore + Lone Prefill + RAM Reservation"]
```

### How the Complementary Layers Compose
1. **OzGRAFT-MoR Weight Representation**: Ozdemir K3 + Balanced Base-3 Multi-Fiber GRAFT + Birkhoff B4 Q15 doubly-stochastic mixer + MoR dynamic $K_{\text{eff}}(g_i)$.
2. **Zero-Float Integer ABI & Embedded `Qwenputer-Norma9`**: Q12/Q15/Q16/Q24 fixed-point arithmetic, `I-RMSNorm`, Julia incremental norm, and 128-bit systolic integer compute on Gated DeltaNet (`src/collabosm/qwenputer_norma9/`).
3. **Complementary Tri-Pipe Stationary GPU Execution** (proposed concurrent execution):
   - **Pipe A — SM89 INT8 Tensor Cores (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`)**: Stationary `C4`–`C32` batched GEMM (`242 TOPS` peak on L4).
   - **Pipe B — INT32 `__dp4a` Megakernel (`kTritPack4[243]` + PDL)**: Low-batch/residual planes, `K_eff` dynamic refinement, `I-RMSNorm`, and `Qwenputer-Norma9` (`15.15 TOPS`).
   - **Pipe C — FP32 ALU Ozaki-Mantissa Ternary FMA Pipe**: `float4` balanced-trit LUT `{-1.0f, 0.0f, +1.0f}` executing concurrently on idle FP32 units (`30.3 TFLOPS`), plus Birkhoff B4 and router math.
4. **System & Multimodal Stack**: Spliced `--vision dynamic` (8+1 Vision tower), spliced `Gauge-DFlash` / `DFlash2` (`--spec 8`, `2.3–4.0×` decode multiplier), `orca-expert-profile.bin` VRAM hot-expert pinning, and the 4 rebased Basalt-Ada patches (`lone-prefill`, `async-restore`, `async-restore-control-reply`, `async-restore-ram-reservation`) over a `1M k8v5` shared KV pool.

---

## 2. Mathematical Foundations

### 2.1 Ozdemir K3 & Balanced Base-3 Multi-Fiber GRAFT
Standard ternary quantization ($K=1$, e.g., Bonsai2) maps weights $W \in \mathbb{R}^{m \times n}$ to a single ternary fiber $T_0 \in \{-1, 0, +1\}^{m \times n}$ with per-group scale $\alpha_0$ ($\text{SNR} \approx 7.23\text{ dB}$ on `blk.0.ffn_gate_exps.weight`).

**Balanced Base-3 Multi-Fiber GRAFT** generalizes this to $K$ residual ternary fibers $\{T_0, T_1, \dots, T_{K-1}\}$:

$$W \approx \sum_{k=0}^{K-1} \alpha_k \odot T_k, \quad T_k \in \{-1, 0, +1\}^{m \times n}$$

At each fiber stage $k$, residual $R_k = W - \sum_{j=0}^{k-1} \alpha_j \odot T_j$ is projected onto $\{-1, 0, +1\}$ with optimal threshold $\tau_k$:

$$T_k[i] = \begin{cases} +1 & \text{if } R_k[i] > \tau_k \\ -1 & \text{if } R_k[i] < -\tau_k \\ 0 & \text{otherwise} \end{cases}, \quad \alpha_k = \frac{\langle R_k, T_k \rangle}{\|T_k\|_2^2}$$

Empirically verified on `Qwen4-35B-A3B-abliterated-Mix-33G.gguf` ([ozgraft-mor-l4-proof-2026-12-14.json](evidence/ozgraft-mor-l4-proof-2026-12-14.json)):

| Tensor | $K$ | SNR (dB) | Rel. Frobenius Error | Output Cosine Sim | BPW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `blk.0.ffn_gate_exps.weight` (IQ4_XS) | 1 (Bonsai2) | 7.232 | 0.43492 | 0.901695 | 1.710 |
| `blk.0.ffn_gate_exps.weight` (IQ4_XS) | 2 (OzGRAFT) | 13.638 | 0.20802 | 0.978649 | 3.450 |
| `blk.0.ffn_gate_exps.weight` (IQ4_XS) | 3 (OzGRAFT) | 17.929 | 0.12693 | 0.992314 | 5.175 |
| `blk.0.ffn_gate_exps.weight` (IQ4_XS) | 4 (OzGRAFT) | 19.957 | 0.10050 | 0.995268 | 6.900 |
| `blk.0.ffn_gate_shexp.weight` (Q8_0) | 1 (Bonsai2) | 7.299 | 0.43157 | 0.900188 | 1.710 |
| `blk.0.ffn_gate_shexp.weight` (Q8_0) | 2 (OzGRAFT) | 13.822 | 0.20365 | 0.979333 | 3.450 |
| `blk.0.ffn_gate_shexp.weight` (Q8_0) | 3 (OzGRAFT) | 18.212 | 0.12286 | 0.992869 | 5.175 |
| `blk.0.ffn_gate_shexp.weight` (Q8_0) | 4 (OzGRAFT) | 20.288 | 0.09673 | 0.995644 | 6.900 |

### 2.2 Birkhoff B4 Doubly-Stochastic Mixer & MoR Adaptive Depth
- **Birkhoff B4**: Doubly-stochastic mixing operator $B \in \mathcal{B}_4$ in Q15 fixed-point (`int16_t`, $1.0 \equiv 2^{15}$) prevents cross-fiber correlation collapse:
  $$y = \sum_{k=0}^{K-1} \left(\sum_{j=0}^{K-1} B_{k,j} \alpha_j\right) (T_k x)$$
- **MoR Adaptive Fiber Recursion**: Dynamically selects $K_{\text{eff}}(x) \in \{1, 2, 3, 4\}$ per token/expert based on router weight and entropy. At $K_{\text{eff}} = 2.0$, MoE Top-8 (`1024x2048`) achieves **$0.5586\text{ ms}$** on L4 SM89.

### 2.3 Zero-Float Q12/Q15/Q16/Q24 Integer ABI, Gauge-DFlash & Qwenputer-Norma9
- **Zero-Float ABI**: `fp_instructions_in_obj: 0`, `zero_fp_sass: true`. Q12 activations/scales, Q15 Birkhoff mixer, Q16 I-RMSNorm/RoPE, Q24 long-context accumulators.
- **Gauge-DFlash**: `RadixArk/Qwen4-35B-A3B-Dflash2` compressed $753.71\text{ MB} \to 325.14\text{ MB}$ ($2.32\times$), `zero_fp_sass: true`, **$0.0222\text{ ms/step}$** on L4 SM89.
- **Qwenputer-Norma9**: Embedded 128-bit systolic integer state machine (`src/collabosm/qwenputer_norma9/compiler.py`, `kernel.cu`), `zero_fp_sass: true`, **$2.06\text{ MB}$** VRAM overhead, **33,511 tensor write pairs/s** (PyTorch control, carry computed on the host), `bit_exact_128bit_add: true`.

---

## 3. Historical measurements by run

For the final run the table uses aggregate wall throughput. At warm C1, 64 tokens in 0.953 s gave 67.19 tok/s. The request counter reported 74.9 tok/s. The 128K probe failed with a Python exception. Only the 64K hit is recorded in that receipt.

### 3.1 End-to-End Runtime & Benchmark Comparison (NVIDIA L4 SM89)

| Run / Profile | Evidence File | C1 (tok/s) | C4 (agg) | C8 (agg) | C16 (agg) | C32 (agg) | 1M NIAH / Capabilities |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Basalt-Ada (Unified Magnum Opus Final)** | [qwen4-l4-magnum-opus-final-2026-12-15.json](evidence/qwen4-l4-magnum-opus-final-2026-12-15.json) | **67.19** (`30.33` cold) | **63.59** | **76.59** | **75.70** | **88.77** | Gate 0 `0` FP SASS (`sm_89`); `17×23=391` @ `67.1 t/s`; Vision 8+1 PASS; 16-Tool PASS (`1.741s`); NIAH 64K PASS (`22.36s`) |
| **Basalt-Ada (8 slots, DFlash2 + Vision)** | [qwen4-l4-basalt-dec14-2026-12-14.json](evidence/qwen4-l4-basalt-dec14-2026-12-14.json) | **56.58–59.98** | **50.94–53.45** | **57.87** | — | — | Vision 8+1 PASS; DFlash2 54–100% (`dl=2.3–4.0`); 1M async restore `1.089–1.473s` |
| **vLLM HiSparse 1M (Orca W4A16, text-only)** | [qwen4-l4-1m-hisparse-2026-12-09.json](evidence/qwen4-l4-1m-hisparse-2026-12-09.json) | 43.99 | — | — | — | **96.24** | 1,048,550 NIAH PASS (MTP & Vision off) |
| **OzGRAFT-MoR E2E Baseline** | [qwen4-l4-ozgraft-mor-e2e-2026-12-14.json](evidence/qwen4-l4-ozgraft-mor-e2e-2026-12-14.json) | 35.37 | 63.68 | **64.59** | — | — | 9,038 VRAM slots + 1.5M KV pool |
| **OzGRAFT-MoR Scalar Prototype** | [qwen4-l4-magnum-opus-verified-2026-12-14.json](evidence/qwen4-l4-magnum-opus-verified-2026-12-14.json) | 1.24 | — | — | — | — | Sanity `17 × 23 = 391.` PASS; SM89 microbench `87.78 µs` vs `149.57 µs` cuBLAS FP16 |
| **OzGRAFT Megakernel (`kTritPack4` + `__dp4a` + PDL)** | [qwen4-l4-magnum-opus-full-2026-12-14.json](evidence/qwen4-l4-magnum-opus-full-2026-12-14.json) | 17.97 | 30.42 | 37.67 | 40.34 | 41.48 | 64K/262K NIAH PASS; 524K/1M truncated by `max_tokens`; `aime_humaneval: []` |
| **Dual-Pipe Experiment — FAILED / CORRUPTED** | [qwen4-l4-magnum-opus-dualpipe-2026-12-14.json](evidence/qwen4-l4-magnum-opus-dualpipe-2026-12-14.json) | 2.31 | 2.81 | 3.22 | 9.45 | 9.30 | **FAILED (`hit: false`, gibberish)** due to `Split<48/49>::apply` `iqs` bug + RAM spill |

### 3.2 Colab Compute Unit (CU) Ledger
The original report recorded a total of 59.09 CU across the campaign. This is a historical estimate.

---

## 4. Root-Cause Post-Mortem: Why Current Numbers Are Far Below Potential

Audit of [basalt-ada-dualpipe-megakernel-2026-12-14.patch](evidence/basalt-ada-dualpipe-megakernel-2026-12-14.patch) and [basalt-ada-ozgraft-megakernel-2026-12-14.patch](evidence/basalt-ada-ozgraft-megakernel-2026-12-14.patch) identified **7 exact defects** that prevented the stack from reaching its hardware potential:

1. **Fragmented Silos Instead of One Connected Stack**: The OzGRAFT builds dropped `--vision dynamic`, `DFlash2` (`--spec 8`), `orca-expert-profile.bin`, and the 4 rebased Basalt-Ada patches (`lone-prefill`, `async-restore`, `async-restore-control-reply`, `async-restore-ram-reservation`).
2. **`Split<48>::apply` & `Split<49>::apply` `iqs` Bug (`iq_kernels_formats.cuh`)**: Both specializations cast `(void)iqs` and hardcoded `ozgraft_dot_q8_1(..., 0)`, recomputing elements `0..31` four times and dropping elements `32..127` (75% of every 128-element weight block). This directly caused gibberish output (`hit: false`) on .
3. **Wrong MoR Plane-Truncation Heuristic & Unwired Stub**: `ozgraft_dot_q8_1` gated planes on `ds_mag < 1e-4f`, while `dm_vram_pair_launch` in `dec_moe_vram.cu` left `if (ozgraft_mor && router_weights) { /* wired to dm_experts K_eff */ }` as an unimplemented stub.
4. **`native_expert_stride` Short-Circuit & SM90 Syntax Bug (`iq_kernels.cu`)**: `(type == 46 || type == 48 || type == 49) ? 132` overrode `56`/`82`; `L.gu_(type == ...)` and `L.d_(type == ...)` inside `#if BASALT_CUDA_CC >= 90` break Hopper/Blackwell compilation.
5. **`convert.py` vs `model_sections.py` Mismatch & VRAM Overflow**: `convert.py` called undefined `quantize_ozgraft_h128` instead of `quantize_ozgraft_id`; running `--ozgraft --no-vision` without `--sections-from` produced a `33.611 GiB` K3 pack that overflowed L4's 23 GiB VRAM and spilled >15 GiB of experts to host RAM/CPU.
6. **Missing True Tri-Pipe & SM89 Tensor Core `mma.m16n8k32`**: Only 1 of 5 trits (`w5`) used scalar `fmaf`; there was no `mma.sync.aligned.m16n8k32` batched GEMM for `C4`–`C32`, no concurrent `float4` Ozaki ternary FMA pipe, and no persistent warp-specialized continuous-batching megakernel.
7. **Incomplete Evaluation Harness**: `aime_humaneval: []` on , gibberish on , Vision 8+1 untested on OzGRAFT packs, and NIAH/HITN truncated by `max_tokens` at `524K`/`1M`.

---

## 5. L4 SM89 Hardware Roofline & Unified Roadmap to 300+ tok/s `[Planned]`

| L4 SM89 Resource | Peak Spec | Role in Unified Tri-Pipe Architecture |
| :--- | :---: | :--- |
| **GDDR6 Bandwidth** | `300 GB/s` | Memory-bound `C1` ceiling (~`110–140 tok/s` with `3.5 bpw` + `Gauge-DFlash` `dl=3–4`) |
| **INT8 Tensor Cores** | `242 TOPS` | **Pipe A**: Stationary `C4`–`C32` batched GEMM (`mma.sync.aligned.m16n8k32`) |
| **FP32 ALU** | `30.3 TFLOPS` | **Pipe C**: Concurrent `float4` Ozaki-Mantissa ternary FMA + Birkhoff B4/router |
| **INT32 ALU (`__dp4a`)** | `15.15 TOPS` | **Pipe B**: Low-batch/residual planes, `K_eff` refinement, `I-RMSNorm`, `Qwenputer-Norma9` |

With VRAM-resident hot experts (`orca-expert-profile.bin`) and `C16`–`C32` stationary continuous batching, active weight reads amortize across the batch, shifting execution from memory-bound to compute-bound (**`300–500+ agg tok/s`** target).

### Next-Sprint Blueprint `[Planned]`
1. **Fix Correctness First**: Pass `iqs` to `ozgraft_dot_q8_1` in `Split<48/49>::apply`, fix `native_expert_stride` and SM90 syntax, unify `quantize_ozgraft_id`, and enforce a mandatory unit test (`cos_sim > 0.9999` vs CPU ref) + coherence sanity gate before any benchmark.
2. **Wire All 6 Complementary Layers**: Rebase the 4 Basalt-Ada async/prefill patches, splice `--vision dynamic` + `Gauge-DFlash` (`--spec 8`) + `orca-expert-profile.bin` via `--sections-from`, and embed `Qwenputer-Norma9`.
3. **Implement True Tri-Pipe Stationary Megakernel**: Add `mma.m16n8k32` for `C4`–`C32` alongside concurrent `__dp4a` and `float4` Ozaki ternary FMA pipes.
4. **Full Untruncated Evaluation**: Run `C1`–`C32`, full AIME 2025, full HumanEval, 8+1 Vision, 16-Tool Prefix, and `64K`–`1M` NIAH/HITN (`max_tokens=64`) + 1M async restore.

---

## 6. Visualizations & Evidence Inventory

- ![Concurrency Scaling](images/magnum-opus-concurrency.png)
- ![SNR vs BPW](images/magnum-opus-snr-bpw.png)
- ![Long-Context TTFT](images/magnum-opus-niah-ttft.png)

### Key Files
- **Qwenputer-Norma9**: [compiler.py](../src/collabosm/qwenputer_norma9/compiler.py), [kernel.cu](../src/collabosm/qwenputer_norma9/kernel.cu), [test_qwenputer_norma9.py](../tests/test_qwenputer_norma9.py)
- **Patches**: [basalt-ada-magnum-opus-final-2026-12-15.patch](evidence/basalt-ada-magnum-opus-final-2026-12-15.patch), [basalt-ada-ozgraft-megakernel-2026-12-14.patch](evidence/basalt-ada-ozgraft-megakernel-2026-12-14.patch), [basalt-ada-dualpipe-megakernel-2026-12-14.patch](evidence/basalt-ada-dualpipe-megakernel-2026-12-14.patch)
- **Evidence JSONs**: [qwen4-l4-magnum-opus-final-2026-12-15.json](evidence/qwen4-l4-magnum-opus-final-2026-12-15.json), [qwen4-l4-basalt-dec14-2026-12-14.json](evidence/qwen4-l4-basalt-dec14-2026-12-14.json), [qwen4-l4-1m-hisparse-2026-12-09.json](evidence/qwen4-l4-1m-hisparse-2026-12-09.json), [qwen4-l4-ozgraft-mor-e2e-2026-12-14.json](evidence/qwen4-l4-ozgraft-mor-e2e-2026-12-14.json), [qwen4-l4-magnum-opus-full-2026-12-14.json](evidence/qwen4-l4-magnum-opus-full-2026-12-14.json), [qwen4-l4-magnum-opus-dualpipe-2026-12-14.json](evidence/qwen4-l4-magnum-opus-dualpipe-2026-12-14.json)
