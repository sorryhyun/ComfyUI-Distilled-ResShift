"""ComfyUI nodes: distilled 1-step ResShift super-resolution (IMAGE → IMAGE), ×4 or ×2.

Two nodes:
  * ResShiftLoader   — load the RSD student + vq-f4 VQGAN -> RESSHIFT_MODEL socket
  * ResShiftUpscale  — RESSHIFT_MODEL + IMAGE -> IMAGE, super-resolved in ONE step

Unlike a latent/VAE-decode node, this is a pixel-space upscaler: it takes any RGB
image, bicubic-upsamples ×scale, runs one stochastic ResShift student step in vq-f4
latent space, and decodes scale× the input edge. The Loader's `scale` dropdown picks
×4 or ×2 (same arch + VQGAN — only the diffusion sf differs). Drop it after VAEDecode /
SaveImage — it is model-agnostic (works on any image, not just Anima output):

    ... -> VAEDecode -> IMAGE ─┐
                               ├─► ResShiftUpscale ─► IMAGE (×scale) -> SaveImage
    ResShiftLoader ───────┘

The student (~478 MB, ema-only safetensors) auto-downloads from the public
sorryhyun/Distilled-ResShift-4x (×4) or -2x (×2) HF repo per the selected scale (×2:
rsd_student_12k_v2, which also reads the LR's pixels). At ×2 the
VQGAN is the trained ×2 decoder (res_decoder_*.safetensors, ~211 MB, from the -2x repo: the
released encoder, a finetuned decoder that also reads the LR); at ×4, or with
decoder=released, it is the released vq-f4 VQGAN (~211 MB) from the upstream ResShift v1.0
GitHub release. All land in ComfyUI/models/resshift/.
"""
import os
import shutil

import torch
import torch.nn as nn

import comfy.model_management as mm
import comfy.model_patcher
import folder_paths
from comfy.utils import ProgressBar

from . import resshift_infer as R

# Register a ComfyUI models/resshift folder for the student / VQGAN checkpoints.
_RSD_DIR = os.path.join(folder_paths.models_dir, "resshift")
os.makedirs(_RSD_DIR, exist_ok=True)
folder_paths.add_model_folder_path("resshift", _RSD_DIR)

_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
_CKPT_EXTS = (".safetensors", ".pth", ".pt", ".ckpt", ".bin")

# The distilled students (ema-only safetensors, ~478 MB each) on the public HF repos,
# one per scale. Both share the vq-f4 VQGAN and the StochasticUNet arch — the only
# difference is the diffusion sf (see resshift_infer.CONFIGS).
_STUDENTS = {
    "x4": {"repo": "sorryhyun/Distilled-ResShift-4x", "file": "rsd_student_final.safetensors"},
    "x2": {"repo": "sorryhyun/Distilled-ResShift-2x", "file": "rsd_student_12k_v2.safetensors"},
}
# Every student file on the repos, so a saved workflow that names one fetches that file. The
# x2 default from 0.6.0 is rsd_student_12k_v2 (conditioned on the LR's pixels too, cond_lq
# latent+lr); rsd_student_18k was the default up to 0.5.0.
_KNOWN_STUDENTS = {spec["file"]: spec for spec in _STUDENTS.values()}
for _f in ("rsd_student_18k.safetensors", "rsd_student_2k.safetensors"):
    _KNOWN_STUDENTS[_f] = {"repo": "sorryhyun/Distilled-ResShift-2x", "file": _f}

# The trained decoders, one per scale that has one: the whole vq-f4 VQGAN (released encoder
# and quantizer) with a finetuned decoder that also reads the LR (decoder.lr_in.*), fp32.
_DECODERS = {
    "x2": {"repo": "sorryhyun/Distilled-ResShift-2x", "file": "res_decoder_261216.safetensors"},
}
_DECODER_CHOICES = ["trained", "released"]
_SCALES = list(_STUDENTS)  # dropdown order: ["x4", "x2"]

# The vq-f4 autoencoder is a ResShift v1.0 GitHub release asset (NOT on HF Hub).
_VQGAN_URL = "https://github.com/zsyOAOA/ResShift/releases/download/v2.0/autoencoder_vq_f4.pth"
_VQGAN_FILE = "autoencoder_vq_f4.pth"

# Stable dropdown sentinel for the student auto-download — ALWAYS present so a saved
# workflow that selected it stays valid across restarts. The `scale` input picks WHICH
# student the sentinel fetches (x4 or x2).
_AUTODL_ENTRY = "(auto-download)"


def _hf_fetch(spec, size) -> str:
    """Fetch spec['file'] from the HF repo spec['repo'] into models/resshift/ (one-time)."""
    dest = os.path.join(_RSD_DIR, spec["file"])
    if os.path.exists(dest):
        return dest
    from huggingface_hub import hf_hub_download

    print(f"[ResShift] fetching {spec['repo']}/{spec['file']} -> {dest} (one-time, {size}).")
    downloaded = hf_hub_download(repo_id=spec["repo"], filename=spec["file"])
    shutil.copyfile(downloaded, dest)
    return dest


def _download_student(scale) -> str:
    """Fetch the ema-only student safetensors for `scale` into models/resshift/ (one-time)."""
    return _hf_fetch(_STUDENTS[scale], "~478 MB")


def _ensure_vqgan() -> str:
    """Fetch the vq-f4 VQGAN from the ResShift v1.0 GitHub release (one-time)."""
    dest = os.path.join(_RSD_DIR, _VQGAN_FILE)
    if os.path.exists(dest):
        return dest
    print(f"[ResShift] fetching vq-f4 VQGAN {_VQGAN_URL} -> {dest} (one-time, ~211 MB).")
    try:
        torch.hub.download_url_to_file(_VQGAN_URL, dest, progress=True)
    except Exception as e:  # noqa: BLE001
        raise FileNotFoundError(
            f"Could not download the vq-f4 VQGAN ({e}). Download it manually from\n  {_VQGAN_URL}\n"
            f"and place it at {dest}."
        ) from e
    return dest


def _read_student(path):
    """Return (state_dict, noise_mode, noise_channels, cond_lq) from a student
    .safetensors or .pth.

    safetensors carries the arch metadata in its string header; a raw training .pth
    carries it as top-level keys alongside the 'ema' branch.

    `cond_lq` defaults to "latent": students distilled before 2026-07-11 carry no such
    key and were trained under the latent convention (the released x4 12k student and
    the whole x2 line). Pixel-conditioned students state it explicitly."""
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(path, "pt") as f:
            meta = f.metadata() or {}
        sd = load_file(path)
        noise_mode = meta.get("noise_mode", "concat")
        nc = meta.get("noise_channels")
        return (sd, noise_mode, (int(nc) if nc is not None else None),
                meta.get("cond_lq", "latent"))
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(blob, dict) and "ema" in blob:
        return (blob["ema"], blob.get("noise_mode", "concat"), blob.get("noise_channels"),
                blob.get("cond_lq", "latent"))
    return blob, "concat", None, "latent"


class _RSDBundle(nn.Module):
    """Container holding the student + VQGAN as one module so a single ComfyUI
    ModelPatcher owns both nets' load/offload residency (per-param dtypes preserved)."""

    def __init__(self, student, vqgan):
        super().__init__()
        self.student = student
        self.vqgan = vqgan


class ResShiftModel:
    """RESSHIFT_MODEL socket: ModelPatcher-wrapped student+VQGAN bundle + inference config."""

    def __init__(self, patcher, cfg, diff, scale, align, amp, cond_lq="latent"):
        self.patcher = patcher
        self.cfg = cfg
        self.diff = diff
        self.scale = scale
        self.align = align
        self.amp = amp
        self.cond_lq = cond_lq

    @property
    def student(self):
        return self.patcher.model.student

    @property
    def vqgan(self):
        return self.patcher.model.vqgan


class ResShiftLoader:
    @classmethod
    def INPUT_TYPES(cls):
        files = [f for f in folder_paths.get_filename_list("resshift")
                 if f.lower().endswith(_CKPT_EXTS) and os.path.basename(f) != _VQGAN_FILE
                 and not os.path.basename(f).startswith("res_decoder_")]
        files.insert(0, _AUTODL_ENTRY)
        return {
            "required": {
                "scale": (_SCALES, {"default": "x4",
                          "tooltip": "Super-resolution factor. x4 (default) = the released ×4 student; "
                                     "x2 = the ×2 student (finer input, gentler jump). Picks both the "
                                     "auto-download repo AND the diffusion schedule (sf), so a locally "
                                     "selected student must match the scale it was distilled at."}),
                "student_name": (files,),
                "dtype": (["bf16", "fp32"], {"default": "bf16",
                          "tooltip": "bf16 (default) matches training/eval: ~2x faster, ~half VRAM. "
                                     "fp32 is slower + 2x VRAM, use only to rule out a precision issue."}),
            },
            "optional": {
                "decoder": (_DECODER_CHOICES, {"default": "trained",
                            "tooltip": "x2 only (x4 always decodes with the released VQGAN). trained "
                                       "(default) = the ×2 decoder finetuned on anime and fed the LR's "
                                       "pixels (res_decoder_*.safetensors, auto-downloaded from the -2x "
                                       "repo): finer lines and texture for the same student. released = "
                                       "the upstream vq-f4 decoder."}),
            },
        }

    RETURN_TYPES = ("RESSHIFT_MODEL",)
    RETURN_NAMES = ("rsd_model",)
    FUNCTION = "load"
    CATEGORY = "ResShift"

    def load(self, scale, student_name, dtype, decoder="trained"):
        if student_name == _AUTODL_ENTRY or "(auto-download)" in student_name:
            student_path = _download_student(scale)
        else:
            student_path = folder_paths.get_full_path("resshift", student_name)
            # A saved workflow may store a known student's filename that isn't local yet
            # (e.g. after a cache wipe) — fetch that file to keep it valid.
            if (student_path is None or not os.path.exists(student_path)) and student_name in _KNOWN_STUDENTS:
                student_path = _hf_fetch(_KNOWN_STUDENTS[student_name], "~478 MB")
        if student_path is None or not os.path.exists(student_path):
            raise FileNotFoundError(
                f"student checkpoint {student_name!r} not found under {_RSD_DIR}. "
                f"Select the auto-download entry, or place a student .safetensors/.pth there."
            )
        trained = decoder == "trained" and scale in _DECODERS
        vqgan_path = _hf_fetch(_DECODERS[scale], "~211 MB") if trained else _ensure_vqgan()

        dt = _DTYPES[dtype]
        amp = dt == torch.bfloat16
        offload = mm.unet_offload_device()
        load_device = mm.get_torch_device()

        cfg = R.load_configs(vqgan_path, config_path=R.CONFIGS[scale])
        diff = R.build_diffusion(cfg)
        scale = int(cfg.diffusion.params.sf)
        align = R.swin_align(cfg)

        sd, noise_mode, noise_channels, cond_lq = _read_student(student_path)
        if cond_lq == "latent+lr" and scale != 2:
            raise ValueError(f"{os.path.basename(student_path)} is a ×2 student (it reads the LR "
                             f"at half the output's side); set scale to x2")
        # Student weights stay fp32 and run under bf16 autocast (matches infer.py); the
        # VQGAN runs natively in fp16, outside autocast, so its full-res GroupNorm
        # activations (the VRAM peak) stay 16-bit. fp16 over bf16: same speed, ~8x closer
        # to fp32 (activations peak ~2.1e3, far inside fp16 range). fp32 mode: both fp32.
        student = R.build_student(cfg, offload, dtype=torch.float32,
                                  noise_mode=noise_mode, noise_channels=noise_channels,
                                  lq_extra=R.lq_extra_planes(cond_lq))
        R.load_student_weights(student, sd)
        vq_dt = torch.float16 if amp else dt
        vqgan = R.build_autoencoder(cfg, offload, dtype=vq_dt)
        bundle = _RSDBundle(student, vqgan)

        patcher = comfy.model_patcher.ModelPatcher(bundle, load_device=load_device, offload_device=offload)
        print(f"[ResShift] loaded student ({noise_mode}/{student.noise_channels}ch, "
              f"lq={cond_lq}) + vq-f4 VQGAN "
              f"({os.path.basename(vqgan_path)}{', reads the LR' if R.decoder_takes_lr(vqgan) else ''}) as {str(vq_dt).removeprefix('torch.')} (×{scale}, align={align}; ComfyUI-managed)")
        return (ResShiftModel(patcher, cfg, diff, scale, align, amp, cond_lq),)


class ResShiftUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rsd_model": ("RESSHIFT_MODEL",),
                "image": ("IMAGE",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                                 "tooltip": "Seeds the stochastic step (z_T = z_y + κ·randn and the "
                                            "injected ε). Same seed + input = reproducible output."}),
                "chop": ("INT", {"default": 512, "min": 256, "max": 4096, "step": 256,
                                 "tooltip": "Tile size in px for large images (snapped to a multiple of the "
                                            "Swin align stride, 256). Lower it if VRAM-bound; a whole image "
                                            "≤ chop runs single-tile. Bigger tiles = more context per tile = "
                                            "weaker seams."}),
                "overlap": ("INT", {"default": 64, "min": 0, "max": 512, "step": 16,
                                    "tooltip": "Tile seam overlap in px. Tile stride = chop - overlap (must be "
                                               ">0). Also the feather ramp width (tile weights blend with a "
                                               "raised-cosine across the overlap); 0 = hard-abutted box tiles. "
                                               "Larger = fewer seams, more redundant compute."}),
                "tile_batch": ("INT", {"default": 4, "min": 1, "max": 32,
                                       "tooltip": "Tiles stacked into one forward — small tiles underfill the "
                                                  "GPU one-at-a-time, so batching amortizes launch overhead. "
                                                  "VRAM scales ~linearly; tune to the card."}),
            },
            "optional": {
                "shared_noise": ("BOOLEAN", {"default": True,
                                             "tooltip": "Draw one full-image noise field and share it across "
                                                        "overlapping tiles so the seam-average is discontinuity-"
                                                        "free (removes faint tile-block seams in flat regions). "
                                                        "A few MB, quality-neutral; only matters when tiled "
                                                        "(image > chop). Off = independent per-tile noise (old)."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "ResShift"

    def upscale(self, rsd_model, image, seed, chop, overlap, tile_batch, shared_noise=True):
        align = rsd_model.align
        # Swin needs each tile's dims % align == 0; snap chop, clamp overlap so stride > 0
        # (stride needs no alignment of its own — every tile is a full chop square; 16 keeps
        # it on the UI step so tile starts stay latent-exact for the shared noise slicing).
        chop = max(align, (chop // align) * align)
        overlap = max(0, min(overlap, chop - 16))

        mm.load_models_gpu([rsd_model.patcher])
        device = rsd_model.patcher.load_device
        student, vqgan, cfg, diff = rsd_model.student, rsd_model.vqgan, rsd_model.cfg, rsd_model.diff
        scale, amp = rsd_model.scale, rsd_model.amp

        # ComfyUI IMAGE: (B,H,W,C) in [0,1] -> (B,3,H,W) in [-1,1].
        x = image.permute(0, 3, 1, 2).contiguous().to(device) * 2.0 - 1.0
        B, _, H, W = x.shape

        ticks = 0
        for _ in range(B):
            import math
            n = R.count_tiles(H * scale, W * scale, chop, overlap)
            ticks += math.ceil(n / tile_batch)
        pbar = ProgressBar(ticks)

        outs = []
        for b in range(B):
            sr = R.upscale(cfg, diff, vqgan, student, x[b:b + 1], device, scale, align,
                           overlap=overlap, chop=chop, tile_batch=tile_batch, amp=amp,
                           seed=(int(seed) + b), progress=lambda: pbar.update(1),
                           shared_noise=shared_noise, cond_mode=rsd_model.cond_lq)
            outs.append(sr)
        out = torch.cat(outs, dim=0)  # (B,3,H*s,W*s) in [-1,1]
        img = (out.clamp(-1, 1) * 0.5 + 0.5).permute(0, 2, 3, 1).contiguous().float().cpu()
        return (img,)


NODE_CLASS_MAPPINGS = {
    "ResShiftLoader": ResShiftLoader,
    "ResShiftUpscale": ResShiftUpscale,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ResShiftLoader": "ResShift SR Loader (distilled ×4/×2)",
    "ResShiftUpscale": "ResShift SR Upscale (1-step)",
}
