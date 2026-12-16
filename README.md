# ComfyUI — Distilled ResShift SR (×4/×2, 1-step)

A **1-step ResShift** super-resolution student as a pixel-space **`IMAGE → IMAGE`**
upscaler for ComfyUI, at **×4 or ×2** (a `scale` dropdown on the loader). The student is
distilled (paper [2603.22490](https://arxiv.org/abs/2503.13358), [repo](https://github.com/Daniil-Selikhanovych/RSD), *One-Step Residual
Shifting Diffusion via Distillation*) from a 15-step ResShift teacher, so it does the
whole super-resolution jump in a **single stochastic network step** — no multi-step
sampler, no CFG.

It is **model-agnostic**: drop it after `VAEDecode` / before `SaveImage` and it upscales
any RGB image, not just Anima / diffusion output.

```
… → VAEDecode → IMAGE ─┐
                       ├─► ResShiftUpscale ─► IMAGE (×scale) → SaveImage
ResShiftLoader ───┘
```

## ×2 from 0.6.0: `rsd_student_12k_v2`

![lace on a wing, ×2: previous | original | 12k v2](https://huggingface.co/sorryhyun/Distilled-ResShift-2x/resolve/main/assets/compare_07_lace.png)

×2 lace crop (2× zoom): left, the first ×2 release (`rsd_student_2k` with the released
vq-f4 decoder); middle, the original; right, `rsd_student_12k_v2` with the trained decoder
`res_decoder_261216`, the ×2 default from 0.6.0.

`rsd_student_12k_v2` was distilled from a ×2 teacher retrained on anime, with the LR's pixels
fed to the student beside its latent (`cond_lq = latent+lr` in the safetensors header) and a
discriminator on the decoded image. On 24 tiles of 12 anime images outside the training pool
(LR = the HR bicubic ×½): PSNR 28.31 → 30.15 dB and LPIPS 0.083 → 0.059 against the first
release, both better on every tile. Through this node on six of those images at about 1200 px, it is
0.2 dB over 0.5.0's default (`rsd_student_18k` with the trained decoder).

It was trained on clean LRs only. On a JPEG-compressed input the first release
(`rsd_student_2k`, `decoder = released`) held up better in our read; select it by name in
`student_name` (it is fetched from the -2x repo if missing).

## Nodes

| Node | In → Out | Notes |
|---|---|---|
| **ResShift SR Loader (distilled ×4/×2)** | → `RESSHIFT_MODEL` | Loads the student + vq-f4 VQGAN. `scale`: **x4** (default) or **x2** — picks the auto-download repo AND the diffusion schedule. Pick `(auto-download)` for `student_name` to fetch the scale's released student, or select a local checkpoint from `ComfyUI/models/resshift/`. `dtype`: bf16 (default, ~2× faster / ~half VRAM) or fp32. `decoder` (×2 only): **trained** (default) or released — see below. |
| **ResShift SR Upscale (1-step)** | `RESSHIFT_MODEL` + `IMAGE` → `IMAGE` | `seed` (the step is stochastic), `chop` / `overlap` / `tile_batch` for tiling large images. |

> The `scale` you pick on the loader must match the student it loads — the safetensors
> header carries the arch (`noise_mode`/`noise_channels`) but **not** the SR factor, so a
> ×4 checkpoint run under `scale=x2` (or vice-versa) upscales at the wrong ratio. The
> `(auto-download)` path always fetches the matching student, so it can't mismatch.

## Weights (auto-downloaded on first use)

Both land in `ComfyUI/models/resshift/`:

- **Student** (~478 MB, ema-only `.safetensors`) — per scale, from the public HF repos
  [`sorryhyun/Distilled-ResShift-4x`](https://huggingface.co/sorryhyun/Distilled-ResShift-4x)
  (×4) and [`sorryhyun/Distilled-ResShift-2x`](https://huggingface.co/sorryhyun/Distilled-ResShift-2x)
  (×2: `rsd_student_12k_v2` from 0.6.0; `rsd_student_18k`, 0.5.0's default, and
  `rsd_student_2k` stay on the repo and are fetched when selected by name). Arch metadata
  (`noise_mode` / `noise_channels` / `cond_lq`) is carried in the safetensors header, so the
  loader rebuilds the network from the file alone.
- **Trained ×2 decoder** (~211 MB, `res_decoder_261216.safetensors`, ×2 with `decoder =
  trained`) — from the -2x repo: the whole vq-f4 VQGAN with the released encoder and a
  decoder finetuned on anime that also reads the LR's pixels (a small conv stem added to its
  features at the LR's side). Same student, finer lines and texture. At ×2 it takes the
  place of the released VQGAN, which is then not downloaded.
- **vq-f4 VQGAN** (~211 MB, ×4, or ×2 with `decoder = released`) — from the upstream ResShift v1.0 GitHub release
  (`zsyOAOA/ResShift/releases/download/v1.0/autoencoder_vq_f4.pth`). If that download is
  blocked in your environment, place the file in `models/resshift/` by hand.

To use your own student, drop a `.safetensors` (or a training `.pth` with an `ema` key)
into `models/resshift/` and select it in the loader.

## How it works

The student is spatially **same-resolution** — the upscale lives in the residual-shift,
not a spatial resize. Each image is bicubic-upsampled ×scale, encoded to the vq-f4 latent,
run through one student step (`z_T = z_y + κ·randn`, plus injected noise ε), and decoded
(with the trained ×2 decoder, each tile's decode also reads that tile's LR crop). A
`latent+lr` student (`rsd_student_12k_v2`) also takes the tile's LR crop as input,
pixel-unshuffled by 2 onto the latent grid.
Large images are tiled (`ImageSpliterTh`, overlap-averaged); each tile is reflect-padded to
a multiple of the Swin alignment (256 px at ×4, 128 px at ×2) — `chop` is snapped to that
automatically.

`bf16` runs the student under bf16 autocast and the VQGAN natively in fp16 (keeping the
full-resolution GroupNorm activations — the VRAM peak — out of fp32). fp16 runs the VQGAN at
bf16's speed with about an eighth of its error against fp32.

## Dependencies

`torch` / `numpy` / `safetensors` ship with ComfyUI. The vendored ResShift network also
needs `einops`, `timm`, `omegaconf`, and `huggingface_hub` (auto-installed from
`pyproject.toml`). **No xformers** is required — the vendored VQGAN mid-attention uses a
query-chunked exact-SDPA path that runs on any GPU (including Blackwell / sm_120).

## Licensing

Node code: see `LICENSE`. The vendored ResShift network under `_vendor/resshift/` is
**S-Lab License 1.0 (non-commercial)**, from [zsyOAOA/ResShift](https://github.com/zsyOAOA/ResShift).
The distilled student weights inherit the same non-commercial terms.
