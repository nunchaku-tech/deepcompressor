# Handoff: Flux vs Qwen-Image-Edit — architecture diff for NVFP4 SVDQuant support in DeepCompressor

**Audience:** whoever adds Qwen-Image support to DeepCompressor's diffusion quantizer.
**Companion doc:** `HANDOFF_QWEN_NVFP4.md` (overall context, pipeline, warnings). This doc is the **narrow, code-accurate architecture diff**: exactly what to add and where, framed as "Flux already works — here's how Qwen differs."
**Grounding:** read directly from source on 2026-07-11. Sources:
- Qwen model def: `REPO/diffusers/src/diffusers/models/transformers/transformer_qwenimage.py`
- Flux model def: `REPO/diffusers/src/diffusers/models/transformers/transformer_flux.py`
- Nunchaku runtime (the loader contract): `REPO/nunchaku/nunchaku/models/transformers/transformer_qwenimage.py` + `REPO/nunchaku/nunchaku/models/attention.py`
- DeepCompressor Flux code to clone: `deepcompressor/app/diffusion/nn/struct.py` (`FluxStruct`) and `deepcompressor/backend/nunchaku/convert.py` (`convert_to_nunchaku_flux_*`)

> **The Nunchaku runtime is the source of truth.** It defines which modules get quantized and what the fused/quantized tensors are named. DeepCompressor's struct parser and converter must produce **exactly** those groupings/keys or `NunchakuQwenImageTransformer2DModel.load_state_dict` fails. Every mapping below is cross-checked against the Nunchaku side.

---

## 1. TL;DR — the four differences that matter

| # | Difference | Impact on your work |
|---|---|---|
| 1 | **Qwen has ONE block type; Flux has TWO.** Flux = dual-stream `FluxTransformerBlock` (×19) + single-stream `FluxSingleTransformerBlock` (×38). Qwen = `QwenImageTransformerBlock` (×60), all dual-stream. | You only need **one** block converter/parser branch (clone the Flux *dual-stream* one). **Delete/ignore** the single-stream path — Qwen has no analogue. Simpler. |
| 2 | **Modulation layout differs.** Flux uses `AdaLayerNormZero` modules where norm+modulation are fused (`norm1.linear`, `norm1_context.linear`). Qwen uses **separate** `img_mod`/`txt_mod` = `nn.Sequential(SiLU, Linear(dim, 6*dim))` **outside** plain `LayerNorm`s. | The modulation Linear you must quantize is at **`img_mod.1` / `txt_mod.1`** (index 1 of the Sequential), not `norm1.linear`. Same "adanorm_zero" W4A16 treatment, different module path. |
| 3 | **Text-input RMSNorm.** Qwen has a top-level `txt_norm = RMSNorm(joint_attention_dim)` applied before `txt_in`. Flux has no equivalent. Also Qwen `qk_norm="rms_norm"` (norm_q/k/added_q/added_k are RMSNorm). | Keep `txt_norm`, `img_in`, `txt_in` **unquantized** (they go in `unquantized_layers.safetensors`, like Flux's embedders). Just don't crash on them. |
| 4 | **NVFP4 changes the FF `mlp_fc2` activation.** Nunchaku: `net[2].act_unsigned = (precision != "nvfp4")`. INT4 shifts mlp_fc2 activations to unsigned; **NVFP4 does not.** | This is the concrete NVFP4-vs-INT4 behavioral fork. The INT4 recipe sets `shift_activations: true`; the NVFP4 recipe must **not** (see `nvfp4.yaml` — it has no shift). Getting this wrong corrupts the FF down-projection. |

---

## 2. Module-by-module map (diffusers name → Nunchaku quantized name → quantizer class)

From `NunchakuQwenAttention.__init__` and `NunchakuQwenImageTransformerBlock.__init__`, the runtime does this per block. Your converter must emit tensors under the **Nunchaku name**, fusing the listed diffusers modules:

| diffusers module(s) in `QwenImageTransformerBlock` | Nunchaku fused name | Quantizer | Notes |
|---|---|---|---|
| `attn.to_q`, `attn.to_k`, `attn.to_v` | `attn.to_qkv` | `SVDQW4A4Linear` | fused via `fuse_linears([to_q,to_k,to_v])` → out=3×dim |
| `attn.add_q_proj`, `attn.add_k_proj`, `attn.add_v_proj` | `attn.add_qkv_proj` | `SVDQW4A4Linear` | **this is the `add_qkv_proj [9216,…]` from the reference dump** (3×3072) |
| `attn.to_out.0` | `attn.to_out.0` | `SVDQW4A4Linear` | image-stream output proj |
| `attn.to_add_out` | `attn.to_add_out` | `SVDQW4A4Linear` | text-stream output proj |
| `img_mod.1` (Linear dim→6·dim) | `img_mod.1` | **`AWQW4A16Linear`** | **weight-only W4A16**, adanorm_zero path — NOT W4A4 |
| `txt_mod.1` (Linear dim→6·dim) | `txt_mod.1` | **`AWQW4A16Linear`** | same |
| `img_mlp.net.0.proj`, `img_mlp.net.2` | `img_mlp.net.0.proj`, `img_mlp.net.2` | `SVDQW4A4Linear` | gelu-approximate FF; fc2 = `net.2` |
| `txt_mlp.net.0.proj`, `txt_mlp.net.2` | `txt_mlp.net.0.proj`, `txt_mlp.net.2` | `SVDQW4A4Linear` | text-stream FF |
| `attn.norm_q/norm_k/norm_added_q/norm_added_k`, `img_norm1/2`, `txt_norm1/2` | kept as-is | none (RMSNorm/LayerNorm) | copy through, unquantized |

**Model-level (all unquantized → `unquantized_layers.safetensors`):** `pos_embed`, `time_text_embed`, `txt_norm`, `img_in`, `txt_in`, `norm_out` (AdaLayerNormContinuous), `proj_out`.

### The exact Flux analogue to clone
`convert_to_nunchaku_flux_transformer_block_state_dict` (in `backend/nunchaku/convert.py`, ~lines 262–360) already maps the **dual-stream** case. Its four maps translate almost 1:1 — you edit the diffusers-side names:

| Flux `local_name_map` key | Flux diffusers name | **Qwen diffusers name (change to this)** |
|---|---|---|
| `qkv_proj` | `[attn.to_q, attn.to_k, attn.to_v]` | *(same)* |
| `qkv_proj_context` | `[attn.add_q_proj, attn.add_k_proj, attn.add_v_proj]` | *(same)* |
| `out_proj` | `attn.to_out.0` | *(same)* |
| `out_proj_context` | `attn.to_add_out` | *(same)* |
| `norm1.linear` (adanorm_zero) | `norm1.linear` | **`img_mod.1`** |
| `norm1_context.linear` (adanorm_zero) | `norm1_context.linear` | **`txt_mod.1`** |
| `mlp_fc1` | `ff.net.0.proj` | **`img_mlp.net.0.proj`** |
| `mlp_fc2` | `ff.net.2[.linear]` | **`img_mlp.net.2[.linear]`** |
| `mlp_context_fc1` | `ff_context.net.0.proj` | **`txt_mlp.net.0.proj`** |
| `mlp_context_fc2` | `ff_context.net.2[.linear]` | **`txt_mlp.net.2[.linear]`** |

The `smooth_name_map`, `branch_name_map`, `convert_map` follow the same substitution. `convert_map`: `img_mod.1`/`txt_mod.1` → `"adanorm_zero"`; everything else → `"linear"`.

> ⚠️ **Verify the adanorm split count.** Flux's converter has `convert_to_nunchaku_w4x16_adanorm_zero_state_dict` with `adanorm_splits=6`. Qwen's `img_mod`/`txt_mod` also emit `6*dim` (chunked 2×3: norm1 shift/scale/gate + norm2 shift/scale/gate). So `adanorm_splits=6` should carry over — **but confirm the chunk ORDER matches** what Nunchaku's `_modulate` expects (Qwen chunks `img_mod_params.chunk(2)` then each `.chunk(3)`; Flux's AdaLayerNormZero has its own order). A mismatched split order silently scrambles modulation.

---

## 3. What to add to DeepCompressor — file by file

### 3a. `deepcompressor/app/diffusion/nn/struct.py`
- **Import** `QwenImageTransformer2DModel` and `QwenImageTransformerBlock` from the local diffusers fork.
- **Model dispatch** (`DiTStruct`, ~line 1697): add a branch recognizing `QwenImageTransformer2DModel`. Register `img_in/txt_in/txt_norm/time_text_embed/pos_embed/norm_out/proj_out` as non-quantized; `transformer_blocks` as the block list. (`inner_dim = 24 heads × 128 = 3072`, `num_layers=60`.)
- **Block parser** (`DiffusionTransformerBlockStruct`, ~lines 639–698): add a `QwenImageTransformerBlock` branch. Clone the **`FluxTransformerBlock`** branch (dual-stream), then:
  - attention projections: reuse the joint-attention discovery (to_q/k/v + add_q/k/v_proj + to_out + to_add_out) — same as Flux/SD3.
  - FFN: map `img_mlp`→ff role, `txt_mlp`→ff_context role.
  - modulation: point the adanorm targets at `img_mod[1]` / `txt_mod[1]` (Sequential index 1), not `norm1.linear`.
  - **no single-stream branch** — Qwen has none.
- **Template:** `FluxStruct` (~line 1789). Qwen is strictly simpler (one block type).
- **Smoke test before full runs:** `DiffusionModelStruct.construct(pipeline)` must enumerate all 60 blocks and every quantizable linear without error.

### 3b. `deepcompressor/app/diffusion/pipeline/config.py`
- Add name `qwen-image-edit-2511` (and/or `-2509`) to `_default_build`: load `QwenImageEditPlusPipeline` from the **local diffusers fork**, use `pipeline.transformer`.
- Decide on `replace_fused_linear_with_concat_linear` / `shift_input_activations`: Flux uses concat-linear for fused QKV. **For NVFP4 do NOT shift activations** (see §1 diff #4). Mirror `nvfp4.yaml` (no shift) vs `int4.yaml` (shift).

### 3c. `deepcompressor/backend/nunchaku/convert.py`
- **Relax the guard** at line 399: `assert "flux" in model_name.lower()` → allow `qwen`.
- Add `convert_to_nunchaku_qwenimage_transformer_block_state_dict` = the Flux dual-stream function with the §2 name substitutions.
- Add `convert_to_nunchaku_qwenimage_state_dicts` dispatcher (clone `convert_to_nunchaku_flux_state_dicts`, ~362–398). **Only `transformer_blocks.` prefix** (no `single_transformer_blocks.`).
- Wire into `__main__` by model name.

---

## 4. NVFP4-specific checklist (distinct from INT4)

These are the places NVFP4 diverges from the INT4 path that already "works" for Flux — and the likely reasons the earlier NVFP4 attempt failed. Verify each **per layer** against the parallel reference library:

1. **`mlp_fc2` activation sign (diff #4).** NVFP4: `act_unsigned=False`. INT4: `True`. Do **not** set `shift_activations: true` in the NVFP4 recipe. Nunchaku source: `attention.py:NunchakuFeedForward.__init__` → `self.net[2].act_unsigned = self.net[2].precision != "nvfp4"`.
2. **`float_point=True` must thread all the way** through `convert_to_nunchaku_w4x4y16_linear_state_dict` → `convert_to_nunchaku_w4x4y16_linear_weight`. The `--float-point` CLI flag controls this. Forgetting it silently produces INT4-packed data mislabeled as FP4.
3. **Double scaling → `wscales` + `wcscales`.** NVFP4 weights carry a per-group FP8-E4M3 scale (`scale.0` → `wscales`, shape like `[192, 9216]`) AND a per-channel BF16 scale (`scale.1` → `wcscales`, shape `[9216]`). The converter reads `<layer>.weight.scale.0`/`.scale.1` from `scale.pt` (convert.py:31–41). Confirm Qwen layers produce this **two-level** scale nesting; if only one level appears, the wscales/wcscales split is wrong.
4. **`pack_micro_scale` hard constraints** (`backend/nunchaku/utils.py:109`): `group_size==16`, `insn_k==64`, `warp_n>=32`, and **`abs(scale) <= 448`** (FP8-E4M3 max). Any Qwen layer whose group scales exceed 448 will assert. This bespoke lane-permutation packing is the most hardware-fragile code — **prime failure suspect.**
5. **`extra_wgts.includes` norm names are Flux-specific.** `nvfp4.yaml` lists `transformer_norm`, `transformer_add_norm` to keep norms at INT4 group-64. Qwen's modulation lives in `img_mod`/`txt_mod` (W4A16 via AWQ). **Update this include list** or those layers get wrongly forced through FP4.
6. **Rank.** `nvfp4.yaml` doesn't set `low_rank.rank`; it inherits `rank: 32` from `svdquant/__default__.yaml`. The reference dump shows **rank 128**. Nunchaku's loader reads `rank` from `quantization_config` (default 32) — **the rank in the checkpoint metadata must match what you calibrated with.** Set it explicitly on both sides.

---

## 5. Quick structural comparison (for orientation)

```
FLUX (transformer_flux.py)                 QWEN (transformer_qwenimage.py)
─────────────────────────────             ─────────────────────────────────
x_embedder (Linear)            unquant     img_in (Linear)              unquant
context_embedder (Linear)      unquant     txt_in (Linear)              unquant
                                           txt_norm (RMSNorm)  ← NEW     unquant
time_text_embed                unquant     time_text_embed              unquant
                                           pos_embed (RoPE)             unquant
19× FluxTransformerBlock (dual)            60× QwenImageTransformerBlock (dual)
38× FluxSingleTransformerBlock  ← GONE     (no single-stream blocks)
norm_out / proj_out            unquant     norm_out / proj_out          unquant

Dual block internals:
  norm1 (AdaLayerNormZero)                 img_mod[1] (Linear→6d) + img_norm1 (LN)
  norm1_context (AdaLayerNormZero)         txt_mod[1] (Linear→6d) + txt_norm1 (LN)
  attn.{to_q,to_k,to_v}                    attn.{to_q,to_k,to_v}          (same)
  attn.{add_q,add_k,add_v}_proj            attn.{add_q,add_k,add_v}_proj  (same)
  attn.to_out.0 / to_add_out               attn.to_out.0 / to_add_out     (same)
  ff / ff_context                          img_mlp / txt_mlp
                                           img_norm2 / txt_norm2 (LN, separate)
```

**Bottom line:** attention is identical to Flux (reuse as-is). The work is (a) re-pointing the two modulation linears from `norm1.linear`→`img_mod.1`/`txt_mod.1`, (b) renaming the FFN modules `ff/ff_context`→`img_mlp/txt_mlp`, (c) dropping the single-stream block path, and (d) the six NVFP4-specific correctness checks in §4 — especially the `mlp_fc2` unsigned-activation fork and the `pack_micro_scale` 448 ceiling.
