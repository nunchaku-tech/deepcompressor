# Handoff: SVDQuant / NVFP4 quantization of Qwen-Image-Edit-2511 via DeepCompressor

**Audience:** the next Claude (or engineer) picking this up.
**Author:** Claude, from a read-only pass over `/mnt/checkpoints/REPO/deepcompressor` on 2026-07-09.
**Status:** scoping + orientation only. **No code has been written or changed.** Everything below is what I learned from reading the repo; treat line numbers as of the current `main` (HEAD `69f3473`).

---

## 0. Read this first — the human's context and warnings

- **Goal:** produce SVDQuant NVFP4 weights for **Qwen-Image-Edit-2511** (aka Qwen-Image-Edit-Plus, the `QwenImageEditPlusPipeline` model) using DeepCompressor, in the on-disk layout that Nunchaku's `NunchakuQwenImageTransformer2DModel` loads at runtime.
- **The human's own warning (take seriously):** *"it is outdated and probably buggy. A few months ago I spent weeks to get NVFP4 quantization working on it and it failed."* So do **not** assume the NVFP4 path is correct just because it exists. It compiled/ran but did not produce a working model last time.
- **New strategy this round:** the human will run a **second, independent quantization library in parallel** and **compare each layer minutely** against DeepCompressor's output. Your job is to make DeepCompressor emit per-layer tensors that can be diffed against that reference — so **per-layer observability and dumping intermediate tensors matters more than end-to-end convenience.**
- **2511 vs 2509:** the human said they'll confirm subtle arch differences between the 2509 and 2511 releases. Both use the same `QwenImageTransformer2DModel` architecture; 2511 = "Edit Plus". Do not assume they're byte-identical configs — wait for their confirmation or diff the two HF `config.json` yourself.

---

## 1. The single biggest finding: DeepCompressor has NO Qwen-Image support

The runtime stack has Qwen-Image; the **quantizer (this repo) does not.** Verified by grep across all branches (`main`, `deepcompressor-v0.2.0`, `deepcompressor-v0.3.0`):

| Repo (under `/mnt/checkpoints/REPO/`) | Qwen-Image? | Role |
|---|---|---|
| `nunchaku` | ✅ `nunchaku/models/transformers/transformer_qwenimage.py`, attn processor, 2509/2511 examples+tests | **runtime** (loads already-quantized weights) |
| `diffusers` (local fork) | ✅ `src/diffusers/models/transformers/transformer_qwenimage.py` + `pipeline_qwenimage_edit_plus.py` | model definition |
| `aip-image-generation` | ✅ serving variants: `model_repository/qwen_image_edit_2511/`, `_2511_trt`, `_2511_causal`, `qwen_2511_hybrid`, … | serving (Triton) |
| **`deepcompressor` (this repo)** | ❌ **none** | **calibration — what we must extend** |

DeepCompressor's diffusion app only knows **Flux, SD3, PixArt, Sana, SDXL/UNet**. Confirmed in:
- `deepcompressor/app/diffusion/nn/struct.py` — imports + `isinstance` dispatch only for those classes (block dispatch at ~lines 639–698; model dispatch at ~lines 1697+; `FluxStruct` at ~1789).
- `deepcompressor/app/diffusion/pipeline/config.py` — `_default_build` (~lines 327–367) hard-codes sdxl / pixart-sigma / flux.* / sana-*; everything else falls to a generic `AutoPipelineForText2Image` with **no** struct/quant wiring.
- `deepcompressor/backend/nunchaku/convert.py:399` — **hard guard: `assert "flux" in model_name.lower(), "Only Flux models are supported."`**

**Implication:** this is NOT "just write two YAML configs." Three code additions are required (Section 4) before any config can run. The good news: Qwen-Image is an MMDiT dual-stream joint-attention model structurally close to Flux, so `FluxStruct` + the Flux converter are strong templates.

---

## 2. How the algorithm actually works (correct mental model)

A common misconception is "run inputs through original tensors, run through tuned matrices, regress." **That is wrong.** The real flow (read from `deepcompressor/calib/`):

1. **Smoothing (`calib/smooth.py`, applied via `app/diffusion/quant/smooth.py`):**
   `smooth_scale = absmax(activation)^alpha / absmax(weight)^beta`. The calibrator **searches a small grid of (alpha, beta) pairs** in [0,1] (`get_smooth_scale`, `get_alpha_beta_pairs`), scoring each candidate by **actual quantized-layer output error** on cached activations. Output tensors: `smooth_factor` (possibly folded into preceding LayerNorm when `fuse_when_possible`) and `smooth_factor_orig` (raw).
2. **Low-rank branch (`calib/lowrank.py`):** a **truncated SVD** of the quantization residual `W - Q(W)` at `rank` (paper/dumps use 32 or 128), built as `LowRankBranch`. Optionally **iterated** `num_iters` times, alternating SVD ↔ re-quantize the new residual. This is linear algebra + search, **not** gradient regression. Output tensors: `proj_down`, `proj_up` (kept BF16).
3. **Residual quantization:** deterministic packing of `R = smoothed_W - L1L2` to 4-bit. Output tensors: `qweight` (packed), `wscales` (per-group), `wcscales` (per-channel).

Cached activations are used **only** for (a) the absmax statistics seeding the grid and (b) the output-error metric that *selects* winners — never as regression targets.

One-line summary: **grid-search smoothing + truncated-SVD low-rank branch, each scored by real quantized output error, then deterministic 4-bit packing.**

---

## 3. End-to-end pipeline & where things live

**Entry point:** `python -m deepcompressor.app.diffusion.ptq <model.yaml> <quant.yaml>`
(see `examples/diffusion/scripts/svdquant.sh`). Orchestration in `deepcompressor/app/diffusion/ptq.py`:

1. `config.pipeline.build()` → builds diffusers pipeline, grabs `.transformer` (or `.unet`).
2. `DiffusionModelStruct.construct(pipeline)` → **parses the model into the struct graph** ← *this is where Qwen fails today; no parser branch.*
3. `ptq(model, config, …)`:
   - `rotate_diffusion` (optional)
   - `smooth_diffusion` → writes `smooth.pt`
   - `quantize_diffusion_weights` → writes `wgts.pt` (quantizer settings), `branch.pt` (low-rank), and, if `save_model`, `scale.pt` + `model.pt`
   - `quantize_diffusion_activations` → writes `acts.pt`
4. **Export to Nunchaku layout (separate step):** `python -m deepcompressor.backend.nunchaku.convert --quant-path <cache_dir> --model-name flux…` → reads `model.pt` + `scale.pt` + `smooth.pt` + `branch.pt`, writes `transformer_blocks.safetensors` + `unquantized_layers.safetensors`.

**Cache/output files** (per `DiffusionQuantCacheConfig`): `smooth.pt`, `branch.pt`, `wgts.pt`, `acts.pt`, plus `scale.pt` and `model.pt` when saving. These `.pt` files are your **per-layer diff points** for the parallel-library comparison.

**Key files:**
- Orchestration: `deepcompressor/app/diffusion/ptq.py` (392 lines)
- Struct parser: `deepcompressor/app/diffusion/nn/struct.py`
- Pipeline build/registration: `deepcompressor/app/diffusion/pipeline/config.py`
- Smoothing: `deepcompressor/calib/smooth.py`, `deepcompressor/app/diffusion/quant/smooth.py`
- Low-rank SVD: `deepcompressor/calib/lowrank.py`
- Weight/act quant: `deepcompressor/app/diffusion/quant/{weight.py,activation.py}`
- **Nunchaku export:** `deepcompressor/backend/nunchaku/convert.py` + `utils.py`
- Configs: `examples/diffusion/configs/model/*.yaml`, `examples/diffusion/configs/svdquant/*.yaml`

---

## 4. What must be built to support Qwen-Image-Edit-2511

Three additions, all templated on existing Flux code:

### 4a. Struct parser — `deepcompressor/app/diffusion/nn/struct.py`
- Add recognition of `QwenImageTransformer2DModel` in `DiTStruct` model dispatch (~line 1697+, alongside the Flux/SD3/PixArt/Sana branches).
- Add a **block branch** for `QwenImageTransformerBlock` in `DiffusionTransformerBlockStruct` (~lines 639–698).
- **Qwen block specifics** (from `diffusers/.../transformer_qwenimage.py`):
  - Dual-stream joint attention built on the standard diffusers `Attention` module with `added_kv_proj_dim=dim` — so `to_q/to_k/to_v` (image stream) + `add_q_proj/add_k_proj/add_v_proj` (text stream) + `to_out` + `to_add_out`. This matches the `add_qkv_proj` fusion seen in the reference tensor dump. **The joint-attention projection discovery should largely reuse the SD3/Flux path.**
  - **Two separate FFNs:** `img_mlp` and `txt_mlp` (both `FeedForward`, gelu-approximate). Flux's non-single block has `ff` + `ff_context`; map Qwen's `img_mlp`→`ff` role and `txt_mlp`→`ff_context` role.
  - **Separate modulation:** `img_mod` and `txt_mod` (each `nn.Sequential(SiLU, Linear(dim, 6*dim))`) → these are the adanorm_zero analogues.
  - Norms: `img_norm1/img_norm2`, `txt_norm1/txt_norm2` (LayerNorm, no affine), plus `norm_q/norm_k/norm_added_q/norm_added_k` inside attention (qk_norm).
- Use `FluxStruct` (~line 1789) as the closest template. Qwen has **no "single-stream" blocks** (unlike Flux) — all blocks are dual-stream `QwenImageTransformerBlock`. Simpler in that respect.

### 4b. Pipeline registration — `deepcompressor/app/diffusion/pipeline/config.py`
- Add a name (e.g. `qwen-image-edit-2511`) to `_default_build` that loads `QwenImageEditPlusPipeline` from the **local diffusers fork**, grabs `pipeline.transformer`.
- Mirror how Flux is handled. Watch `replace_fused_linear_with_concat_linear` / `shift_input_activations` calls — decide whether Qwen needs them (Flux uses concat-linear for fused QKV).

### 4c. Nunchaku export mapping — `deepcompressor/backend/nunchaku/convert.py`
- **Remove/relax the `assert "flux" in model_name.lower()` guard at line 399.**
- Write `convert_to_nunchaku_qwenimage_transformer_block_state_dict` modeled on `convert_to_nunchaku_flux_transformer_block_state_dict` (lines ~262–360). That Flux function is the **exact template** — it defines `local_name_map`, `smooth_name_map`, `branch_name_map`, `convert_map` mapping diffusers module names → Nunchaku tensor names (`qkv_proj`, `qkv_proj_context`, `out_proj`, `out_proj_context`, `mlp_fc1/fc2`, `mlp_context_fc1/fc2`, adanorm).
  - For Qwen, map: image stream `attn.to_q/k/v`→`qkv_proj`, text stream `attn.add_q/k/v_proj`→`qkv_proj_context`, `attn.to_out.0`→`out_proj`, `attn.to_add_out`→`out_proj_context`, `img_mlp.net.*`→`mlp_fc1/fc2`, `txt_mlp.net.*`→`mlp_context_fc1/fc2`, `img_mod`/`txt_mod`→adanorm_zero.
  - **Verify these names against `nunchaku/nunchaku/models/transformers/transformer_qwenimage.py`** — the runtime side defines exactly which keys `NunchakuQwenImageTransformer2DModel` expects. Match bit-for-bit or the model won't load.
- Add a `convert_to_nunchaku_qwenimage_state_dicts` dispatcher (like `convert_to_nunchaku_flux_state_dicts`, lines ~362–398) and wire it into `__main__`.

---

## 5. NVFP4 specifics — where it likely broke last time

The reference tensor dump (`wscales [192, 9216] F8_E4M3`, `wcscales [9216] BF16`, `qweight I8`, group-16) is **NVFP4 with double scaling**, produced by the `nvfp4.yaml` recipe:

```yaml
# examples/diffusion/configs/svdquant/nvfp4.yaml
quant:
  wgts:
    dtype: sfp4_e2m1_all           # 4-bit float weights (E2M1)
    group_shapes: [[-1,-1], [1,16,1,1,1]]   # per-tensor + per-group-of-16
    scale_dtypes: [null, sfp8_e4m3_nan]      # group scale in FP8 E4M3  ← the [192, 9216] tensor
  ipts:
    dtype: sfp4_e2m1_all
    group_shapes: [[1,16,1,1,1]]
    scale_dtypes: [sfp8_e4m3_nan]
  enable_extra_wgts: true
  extra_wgts:                       # norms kept at INT4 group-64
    dtype: sint4
    group_shapes: [[1,64,1,1,1]]
    includes: [transformer_norm, transformer_add_norm]
```

**Landmines for the NVFP4 path (prioritize verifying these):**
1. **Micro-scale packing** (`backend/nunchaku/utils.py:pack_micro_scale`, lines ~109–150): hard-codes `group_size == 16`, `insn_k == 64`, `warp_n >= 32`, and asserts `scale.max() <= 448` / `>= -448` (FP8 E4M3 range). A layer whose scales exceed 448, or dims not matching the warp tiling, will assert or silently mis-pack. **This bespoke lane-permutation packing is the most fragile, hardware-tied code and a prime suspect for last time's failure.** The `includes: [transformer_norm, transformer_add_norm]` extra_wgts carve-out exists precisely because those layers don't fit the FP4 group-16 scheme.
2. **`float_point` flag:** the converter's `--float-point` arg switches INT4↔FP4 packing. NVFP4 export **must** pass `float_point=True` all the way through `convert_to_nunchaku_w4x4y16_linear_state_dict`. Easy to forget.
3. **`scale.pt` vs `wgts.pt`:** the FP8 group scales live in `scale.pt` (keys like `<layer>.weight.scale.0` = group scale, `.scale.1` = subscale/per-channel). The converter reads `scale.0`→`wscales`, `scale.1`→`wcscales` (see `convert.py` lines 31–41). If Qwen layers produce a different scale nesting, the wscales/wcscales split breaks.
4. **`extra_wgts` includes list is Flux-named** (`transformer_norm`, `transformer_add_norm`). Qwen norm module names differ (`img_mod`, `txt_mod`) — this include list must be updated or the norms won't be caught by the INT4 carve-out and will wrongly go through FP4.
5. The `nvfp4.yaml` does **not** set `low_rank.rank` — it inherits from `svdquant/__default__.yaml` (`rank: 32`, `num_iters: 100`). The reference dump shows **rank 128**. Confirm the intended rank and set it explicitly.

---

## 6. Concrete next steps (recommended order)

1. **Confirm the model.** Get the exact HF repo id / local checkpoint path for 2511. Diff 2509 vs 2511 `config.json` (num layers, dims, qk_norm, guidance embed). The human is doing this.
2. **Pick format:** NVFP4 (matches the dump — almost certainly this) vs INT4. Set `rank` explicitly (likely 128).
3. **Build 4a → 4b → 4c** (struct parser, pipeline reg, converter). Test parser first with a tiny dry run: `DiffusionModelStruct.construct(pipeline)` should enumerate all Qwen blocks without error before running full PTQ.
4. **Per-layer observability (the human's core need):** add hooks/dumps so each layer's `smooth_factor`, `proj_down/up`, `qweight`, `wscales`, `wcscales` can be exported and diffed against the parallel reference library. The `.pt` cache files already isolate stages — consider a small script that loads `model.pt`/`scale.pt`/`branch.pt` and dumps per-layer stats (shapes, dtypes, absmax, rank) to compare.
5. **Validate the NVFP4 packing early** on a single layer (Section 5 landmines) before running the full ~60-block calibration, which is slow.
6. Only after a single layer round-trips (quantize → convert → load in `NunchakuQwenImageTransformer2DModel` → matches reference) should you run the full model.

---

## 7. Open questions to resolve with the human

- Exact 2511 checkpoint path + confirmed 2509↔2511 diffs.
- NVFP4 vs INT4, and target `rank` (32 vs 128).
- Which second quantization library is the reference, and what layer-level artifact format should DeepCompressor dump to match it for diffing?
- Is the goal a Nunchaku-loadable safetensors, or just per-layer tensors for comparison (changes how much of 4c is needed now)?

---

## 8. Repo facts (quick reference)

- DeepCompressor HEAD: `69f3473` (branch `main`). Other branches (`deepcompressor-v0.2.0`, `-v0.3.0`) register the **same** model set — no Qwen anywhere.
- Local sibling repos: `/mnt/checkpoints/REPO/{nunchaku,diffusers,transformers,aip-image-generation}` (all with Qwen-Image runtime support).
- Deps: `transformers >= 4.46.0`, `diffusers >= 0.32.0` (pyproject); but a **local diffusers fork** with Qwen-Image is checked out at `REPO/diffusers` — make sure that one is on `PYTHONPATH`, not a pip-installed diffusers.
- The reference tensor dump that started this: `add_qkv_proj` fuses q+k+v of the text stream (out=9216=3×3072, in=3072); rank-128 low-rank branch; NVFP4 double-scaled.
