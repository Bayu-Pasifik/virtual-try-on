"""HD snapshot with CatVTON (Chong et al., 2024): SD-1.5 inpainting UNet whose cross-attention
is removed and whose self-attention is fine-tuned; person and garment are concatenated along
the height axis and denoised together.

Weights (downloaded on first use into <data>/models/hf):
  booksforcharlie/stable-diffusion-inpainting   UNet + scheduler (SD-1.5 inpainting)
  stabilityai/sd-vae-ft-mse                       VAE
  zhengchong/CatVTON  mix-48k-1024/attention      self-attention weights (CC BY-NC-SA 4.0:
                                                  non-commercial use only)

The try-on mask comes from our MediaPipe segmenter + pose instead of CatVTON's DensePose/SCHP
masker, which needs detectron2 (hard to install on Windows).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

BASE_REPO = "booksforcharlie/stable-diffusion-inpainting"
VAE_REPO = "stabilityai/sd-vae-ft-mse"
ATTN_REPO = "zhengchong/CatVTON"
ATTN_SUBFOLDER = "mix-48k-1024/attention"
HD_SIZE = (768, 1024)  # width, height the mix model was trained at


# --- pure image helpers (no torch) -------------------------------------------------------------

def resize_and_crop(img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Centre-crop img to the aspect of size, then resize. Returns (image, crop box x0,y0,x1,y1)."""
    w, h = size
    ih, iw = img.shape[:2]
    target = w / h
    if iw / ih > target:
        cw = int(round(ih * target))
        x0 = (iw - cw) // 2
        box = (x0, 0, x0 + cw, ih)
    else:
        ch = int(round(iw / target))
        y0 = (ih - ch) // 2
        box = (0, y0, iw, y0 + ch)
    crop = img[box[1]:box[3], box[0]:box[2]]
    interp = cv2.INTER_NEAREST if img.ndim == 2 else cv2.INTER_AREA
    return cv2.resize(crop, (w, h), interpolation=interp), box


def resize_and_pad(img: np.ndarray, size: tuple[int, int], fill=(255, 255, 255)) -> np.ndarray:
    """Fit img inside size keeping aspect; pad with fill (white, like CatVTON training data)."""
    w, h = size
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    r = cv2.resize(img, (max(int(iw * s), 1), max(int(ih * s), 1)), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), fill, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def garment_on_white(bgra: np.ndarray) -> np.ndarray:
    a = bgra[..., 3:4].astype(np.float32) / 255
    return (bgra[..., :3] * a + 255 * (1 - a)).astype(np.uint8)


def upper_body_mask(category_mask: np.ndarray, lms: np.ndarray, size: tuple[int, int],
                    dilate_frac: float = 0.06) -> np.ndarray:
    """uint8 (h, w) inpainting mask for a top: clothes + arm/torso skin between neck and hips,
    plus the padded torso quad, dilated. Face and hair are never masked."""
    from app.core.mapping import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, target_points
    from app.core.mapping import MappingParams

    w, h = size
    cm = category_mask
    if cm.shape[:2] != (h, w):
        cm = cv2.resize(cm, (w, h), interpolation=cv2.INTER_NEAREST)
    mid_s = (lms[L_SHOULDER, :2] + lms[R_SHOULDER, :2]) / 2
    mid_h = (lms[L_HIP, :2] + lms[R_HIP, :2]) / 2
    torso_h = float(np.linalg.norm(mid_s - mid_h))
    top = int(min(lms[L_SHOULDER, 1], lms[R_SHOULDER, 1]) - 0.12 * torso_h)
    bottom = int(max(lms[L_HIP, 1], lms[R_HIP, 1]) + 0.15 * torso_h)
    m = np.isin(cm, (2, 4)).astype(np.uint8) * 255          # body skin, clothes
    m[:max(top, 0)] = 0
    m[max(bottom, 0):] = 0
    quad = target_points(lms, MappingParams(shoulder_pad=0.2, hip_pad=0.15)).astype(np.int32)
    cv2.fillPoly(m, [quad], 255)
    k = max(int(dilate_frac * torso_h), 3) | 1
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    face_hair = np.isin(cm, (1, 3))
    m[face_hair] = 0
    return m


@dataclass
class HDResult:
    image: np.ndarray       # BGR, same size as the input frame
    seconds: float
    peak_vram_gb: float


# --- model -------------------------------------------------------------------------------------

class CatVTON:
    """Lazily loaded; call .load() from a worker thread (first time downloads ~4 GB)."""

    def __init__(self, device: str = "cuda", dtype: str = "fp16"):
        self.device = device
        self.dtype_name = dtype
        self._lock = threading.Lock()
        self.loaded = False

    def load(self) -> None:
        with self._lock:
            if self.loaded:
                return
            import torch
            from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            self.torch = torch
            self.dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[self.dtype_name]
            self.scheduler = DDIMScheduler.from_pretrained(BASE_REPO, subfolder="scheduler")
            self.vae = AutoencoderKL.from_pretrained(VAE_REPO).to(self.device, dtype=self.dtype)
            unet = UNet2DConditionModel.from_pretrained(BASE_REPO, subfolder="unet")
            _skip_cross_attention(unet)
            attn = _self_attention_modules(unet)
            weights = hf_hub_download(ATTN_REPO, f"{ATTN_SUBFOLDER}/model.safetensors")
            missing, unexpected = attn.load_state_dict(load_file(weights), strict=False)
            if unexpected or missing:
                raise RuntimeError(f"CatVTON attention weights mismatch: missing={missing[:3]} "
                                   f"unexpected={unexpected[:3]}")
            self.unet = unet.to(self.device, dtype=self.dtype).eval()
            torch.backends.cuda.matmul.allow_tf32 = True
            self.loaded = True

    def _encode(self, img_bgr: np.ndarray):
        torch = self.torch
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        x = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.device, dtype=self.dtype)
        return self.vae.encode(x).latent_dist.sample() * self.vae.config.scaling_factor

    def __call__(self, frame_bgr: np.ndarray, garment_bgra: np.ndarray, mask: np.ndarray,
                 steps: int = 30, guidance: float = 2.5, seed: int = 42,
                 progress=None) -> HDResult:
        """frame: BGR (any size); mask: uint8 same size as frame (255 = repaint)."""
        self.load()
        torch = self.torch
        t0 = time.perf_counter()
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        person, box = resize_and_crop(frame_bgr, HD_SIZE)
        m, _ = resize_and_crop(mask, HD_SIZE)
        cloth = resize_and_pad(garment_on_white(garment_bgra), HD_SIZE)
        with torch.inference_mode():
            mask_t = torch.from_numpy((m > 127).astype(np.float32))[None, None].to(self.device, self.dtype)
            masked = person.copy()
            masked[m > 127] = 127                       # grey = 0 after normalisation
            masked_lat = self._encode(masked)
            cloth_lat = self._encode(cloth)
            mask_lat = torch.nn.functional.interpolate(mask_t, size=masked_lat.shape[-2:], mode="nearest")
            cat = -2                                      # concatenate along height
            masked_cat = torch.cat([masked_lat, cloth_lat], dim=cat)
            mask_cat = torch.cat([mask_lat, torch.zeros_like(mask_lat)], dim=cat)
            cfg = guidance > 1.0
            if cfg:
                masked_cat = torch.cat([torch.cat([masked_lat, torch.zeros_like(cloth_lat)], dim=cat),
                                        masked_cat])
                mask_cat = torch.cat([mask_cat] * 2)
            gen = torch.Generator(device=self.device).manual_seed(seed)
            latents = torch.randn(masked_lat.shape[:2] + (masked_lat.shape[2] * 2, masked_lat.shape[3]),
                                  generator=gen, device=self.device, dtype=self.dtype)
            self.scheduler.set_timesteps(steps, device=self.device)
            latents = latents * self.scheduler.init_noise_sigma
            for i, t in enumerate(self.scheduler.timesteps):
                inp = torch.cat([latents] * 2) if cfg else latents
                inp = self.scheduler.scale_model_input(inp, t)
                inp = torch.cat([inp, mask_cat, masked_cat], dim=1)
                noise = self.unet(inp, t, encoder_hidden_states=None, return_dict=False)[0]
                if cfg:
                    uncond, cond = noise.chunk(2)
                    noise = uncond + guidance * (cond - uncond)
                latents = self.scheduler.step(noise, t, latents, eta=1.0, generator=gen).prev_sample
                if progress:
                    progress(i + 1, steps)
            person_lat = latents.split(latents.shape[cat] // 2, dim=cat)[0]
            out = self.vae.decode(person_lat / self.vae.config.scaling_factor).sample
            out = ((out[0].float().clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        # Paste back into the original frame; keep unmasked pixels exactly (CatVTON "repaint").
        result = frame_bgr.copy()
        x0, y0, x1, y1 = box
        up = cv2.resize(out_bgr, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        a = cv2.GaussianBlur(mask[y0:y1, x0:x1], (0, 0), 3).astype(np.float32)[..., None] / 255
        result[y0:y1, x0:x1] = (up * a + result[y0:y1, x0:x1] * (1 - a)).astype(np.uint8)
        peak = torch.cuda.max_memory_allocated() / 2**30 if self.device == "cuda" else 0.0
        return HDResult(result, time.perf_counter() - t0, peak)


class _SkipAttn:
    """Cross-attention removed: return the hidden states unchanged."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, *args, **kwargs):
        return hidden_states


def _skip_cross_attention(unet) -> None:
    from diffusers.models.attention_processor import AttnProcessor2_0
    procs = {}
    for name in unet.attn_processors:
        procs[name] = AttnProcessor2_0() if name.endswith("attn1.processor") else _SkipAttn()
    unet.set_attn_processor(procs)


def _self_attention_modules(unet):
    """Same module list (and therefore state-dict keys) the CatVTON checkpoint was saved from:
    every module whose qualified name contains 'attn1', in named_modules() order."""
    import torch
    mods = torch.nn.ModuleList()
    for name, mod in unet.named_modules():
        if "attn1" in name:
            mods.append(mod)
    return mods
