"""Frozen DINOv2 Observer, Energy Distance, PixelCorridor, and optional benchmark Closeness.

Default corridor mode (``--crop-px 0 --pixel-max-tokens 0``):
1. Decode each student/teacher latent to its full native bucket in bf16 (clamped to [-1, 1]).
2. Edge-pad each RGB image to a multiple of the DINOv2 patch size (14 px) and extract L2-normalized
   patch tokens from block ``--dino-layer`` (default: 6) using fused SDPA.
3. Compute unbiased chunked Energy Distance over all patch tokens, normalized by the pre-training
   sigma=0 gap ``c_dino``.
4. Backpropagate state gradients ``dL_k / dz_i`` via two-stage exact chain rule (one image at a time)
   with VAE block checkpointing, keeping peak VAE/DINO memory bounded to a single image.
"""
from contextlib import nullcontext
import glob
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from hy_data import to_bucket, to_rgb_safely
from hy_model import decode_latents, vae_device

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------------------------------
# deterministic seeding & distribution metrics
# --------------------------------------------------------------------------------------------------

def seed_for(base, *parts):
    """Deterministic seed stable across processes, ranks, restarts, and epoch permutations."""
    payload = json.dumps([base, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def normal(shape, device, base, *parts):
    generator = torch.Generator(device="cpu").manual_seed(seed_for(base, *parts))
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(device)


def trajectory_noise(shape, device, count, base, *parts):
    """Sample ``count`` independent Gaussian noise tensors, one seed per trajectory index."""
    return torch.cat([normal(shape, device, base, *parts, j) for j in range(int(count))], 0)


def subsample(rows, k, generator):
    if rows.shape[0] <= k:
        return rows
    index = torch.randperm(rows.shape[0], generator=generator)[:k].to(rows.device)
    return rows[index]


def _ieee_fp32_matmul():
    if torch.cuda.is_available() and hasattr(torch.backends.cuda.matmul, "flags"):
        return torch.backends.cuda.matmul.flags(allow_tf32=False, allow_fp16_reduced_precision_reduction=False)
    return nullcontext()


def pairwise_distance(x, y, eps=1e-12):
    """IEEE-FP32 Euclidean distances with a finite gradient at 0."""
    with _ieee_fp32_matmul():
        x32, y32 = x.float(), y.float()
        sq = x32.square().sum(1)[:, None] + y32.square().sum(1)[None, :] - 2.0 * (x32 @ y32.T)
        return (sq.clamp_min(0.0) + eps).sqrt()


def energy_distance(x, y):
    """Unbiased U-statistic Energy Distance: 2E|X-Y| - E|X-X'| - E|Y-Y'|."""
    n, m = x.shape[0], y.shape[0]
    dxy = pairwise_distance(x, y).mean()
    dxx = pairwise_distance(x, x)
    dyy = pairwise_distance(y, y)
    dxx = (dxx.sum() - dxx.diagonal().sum()) / (n * (n - 1))
    dyy = (dyy.sum() - dyy.diagonal().sum()) / (m * (m - 1))
    return 2.0 * dxy - dxx - dyy


def _pair_sum(a, b, start):
    d = pairwise_distance(a, b)
    total = d.sum()
    if start >= 0:
        total = total - d[:, start:start + a.shape[0]].diagonal().sum()
    return total


def chunked_energy_distance(x, y, chunk=512):
    """Checkpointed row-chunked Energy Distance with O(chunk * n) memory."""
    n, m = int(x.shape[0]), int(y.shape[0])
    chunk = int(chunk)
    if chunk <= 0 or max(n, m) <= chunk:
        return energy_distance(x, y)

    def total(a, b, diagonal):
        out = a.new_zeros(())
        for i in range(0, a.shape[0], chunk):
            part = a[i:i + chunk]
            start = i if diagonal else -1
            if torch.is_grad_enabled() and (part.requires_grad or b.requires_grad):
                out = out + checkpoint(_pair_sum, part, b, start, use_reentrant=False)
            else:
                out = out + _pair_sum(part, b, start)
        return out

    dxy = total(x, y, False) / (n * m)
    dxx = total(x, x, True) / (n * (n - 1))
    with torch.no_grad():
        dyy = total(y.detach(), y.detach(), True) / (m * (m - 1))
    return 2.0 * dxy - dxx - dyy


def surrogate(next_states, gradient):
    """Scalar surrogate whose parameter gradient equals ``sum(dL/ds * ds/dtheta)``."""
    if next_states.shape != gradient.shape:
        gradient = gradient.reshape(next_states.shape)
    return (next_states.float() * gradient.detach().to(next_states.device).float()).sum()


# --------------------------------------------------------------------------------------------------
# frozen DINOv2 Observer
# --------------------------------------------------------------------------------------------------

class DinoFeatures:
    """Frozen DINOv2 backbone extracting L2-normalized patch tokens."""

    MEAN = IMAGENET_MEAN
    STD = IMAGENET_STD

    def __init__(self, path, device, crop_side=448, dtype=torch.bfloat16, full_image=False):
        from transformers import AutoModel

        try:
            model = AutoModel.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa")
        except (TypeError, ValueError):
            if full_image:
                raise
            model = AutoModel.from_pretrained(path, torch_dtype=dtype)
        self.model = model.to(device).eval()
        self.model.requires_grad_(False)
        self.device, self.dtype, self.crop_side = torch.device(device), dtype, int(crop_side)
        self.patch = int(self.model.config.patch_size)
        self.skip = 1 + int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.blocks = None
        if full_image:
            if self.model.config.model_type not in ("dinov2", "dinov2_with_registers"):
                raise ValueError("Full-image observer mode requires a DINOv2 checkpoint")
            if self.device.type == "cuda" and self.model.config._attn_implementation != "sdpa":
                raise RuntimeError("Full-image observer mode requires SDPA on CUDA")
            self.blocks = getattr(self.model, "encoder", self.model).layer

    def patch_tokens(self, pixel_values, layer):
        """Extract L2-normalized patch tokens from block ``layer``."""
        if self.blocks is None:
            result = self.model(pixel_values=pixel_values, output_hidden_states=True)
            hidden = result.hidden_states[layer]
        else:
            attention = (
                sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
                if pixel_values.is_cuda else nullcontext()
            )
            with attention:
                hidden = self.model.embeddings(pixel_values)
                for index in range(layer):
                    hidden = self.blocks[index](hidden)
                    if isinstance(hidden, tuple):
                        hidden = hidden[0]
        return F.normalize(hidden[:, self.skip:].float(), dim=-1)

    @torch.no_grad()
    def crop_layers(self, pixels, count=4, layers=()):
        rgb = (pixels[:, :3].float().to(self.device) + 1.0) / 2.0
        mean = torch.tensor(self.MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(self.STD, device=self.device).view(1, 3, 1, 1)
        out = {int(k): [] for k in layers}
        for view in self._crop_views(rgb, count):
            result = self.model(pixel_values=((view - mean) / std).to(self.dtype), output_hidden_states=True)
            for k in layers:
                out[int(k)].append(F.normalize(result.hidden_states[int(k)][:, self.skip:].float(), dim=-1))
        return {k: torch.cat(v, 1) for k, v in out.items()}

    def _crop_views(self, rgb, count):
        height, width = rgb.shape[-2:]
        side = min(self.crop_side, height, width) // self.patch * self.patch
        rows = max(1, int(round(math.sqrt(count))))
        cols = max(1, int(math.ceil(count / rows)))
        tops = np.linspace(0, height - side, rows).round().astype(int)
        lefts = np.linspace(0, width - side, cols).round().astype(int)
        return [rgb[:, :, t:t + side, l:l + side] for t in tops for l in lefts][:count]


def load_dino(path, device, what="--dino-model", dtype=torch.bfloat16, full_image=False):
    """Load DINOv2 from a local directory or a Hugging Face Hub repo ID."""
    is_local_hint = os.path.isdir(path) or path.startswith(("/", ".", "~"))
    if is_local_hint and not os.path.isfile(os.path.join(os.path.expanduser(path), "config.json")):
        raise FileNotFoundError(f"{what}: no DINO config.json at {path}")
    return DinoFeatures(os.path.expanduser(path) if is_local_hint else path, device, 448,
                        dtype=dtype, full_image=full_image)


# --------------------------------------------------------------------------------------------------
# PixelCorridor (DaRo distribution corridor supervision)
# --------------------------------------------------------------------------------------------------

class PixelCorridor:
    DECODE_DTYPE = torch.bfloat16
    GRAD_SCALES = (1.0,)

    def __init__(self, model, dino, args):
        self.model, self.dino = model, dino
        self.device = vae_device(model)
        self.factor = int(
            model.config.vae_downsample_factor[0]
            if isinstance(model.config.vae_downsample_factor, (list, tuple))
            else model.config.vae_downsample_factor
        )
        crop_px = int(args.crop_px)
        if crop_px < 0 or (crop_px > 0 and crop_px % self.factor):
            raise ValueError(f"--crop-px {crop_px} must be 0 or a positive multiple of {self.factor}")
        self.crop = crop_px // self.factor
        if self.crop and (self.crop * self.factor) % dino.patch:
            raise ValueError(f"window {self.crop * self.factor}px is not a multiple of DINO patch {dino.patch}")
        tile_px = int(getattr(args, "decode_tile_px", 0) or 0)
        if tile_px < 0 or (tile_px > 0 and tile_px % self.factor):
            raise ValueError(f"--decode-tile-px {tile_px} must be 0 or a positive multiple of {self.factor}")
        self.tile = tile_px // self.factor
        self.margin = int(args.crop_margin)
        self.crops = int(args.crops_per_image)
        self.teacher_crops = int(args.teacher_crops_per_image or self.crops)
        self.chunk = int(args.pixel_chunk)
        self.layer = int(args.dino_layer)
        self.max_tokens = int(args.pixel_max_tokens)
        self.level_weights = [float(w) for w in args.level_weights]
        self.seed = int(args.seed)
        self.c_dino = None
        self.mean = torch.tensor(IMAGENET_MEAN, device=dino.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=dino.device).view(1, 3, 1, 1)

    def _decode_rect(self, latent, top, left, side_y, side_x, checkpoint_blocks=True):
        height, width = latent.shape[-2:]
        r0, r1 = max(0, top - self.margin), min(height, top + side_y + self.margin)
        c0, c1 = max(0, left - self.margin), min(width, left + side_x + self.margin)
        image = decode_latents(self.model, latent[:, :, r0:r1, c0:c1], self.DECODE_DTYPE,
                               checkpoint_blocks=checkpoint_blocks)
        oy, ox = (top - r0) * self.factor, (left - c0) * self.factor
        window = image[:, :, oy:oy + side_y * self.factor, ox:ox + side_x * self.factor].float()
        return window.clamp(-1.0, 1.0)

    def _decode_full_one(self, latent, checkpoint_blocks=False):
        if self.tile <= 0:
            image = decode_latents(self.model, latent, self.DECODE_DTYPE, checkpoint_blocks=checkpoint_blocks)
            return image.float().clamp(-1.0, 1.0)
        height, width = latent.shape[-2:]
        row_spans = [(r, min(self.tile, height - r)) for r in range(0, height, self.tile)]
        col_spans = [(c, min(self.tile, width - c)) for c in range(0, width, self.tile)]
        rows = []
        for top, side_y in row_spans:
            cols = []
            for left, side_x in col_spans:
                if checkpoint_blocks:
                    patch = checkpoint(self._decode_rect, latent, top, left, side_y, side_x, use_reentrant=False)
                else:
                    patch = self._decode_rect(latent, top, left, side_y, side_x, checkpoint_blocks=False)
                cols.append(patch)
            rows.append(torch.cat(cols, dim=-1))
        return torch.cat(rows, dim=-2)

    def _full_tokens(self, rgb):
        patch = self.dino.patch
        h, w = rgb.shape[-2:]
        return self.tokens(F.pad(rgb, (0, -w % patch, 0, -h % patch), mode="replicate"))

    @torch.no_grad()
    def _extract_full_nograd(self, latents):
        toks = []
        for i in range(latents.shape[0]):
            rgb = self._decode_full_one(latents[i:i + 1], checkpoint_blocks=False)
            toks.append(self._full_tokens(rgb))
            del rgb
        return toks

    def windows(self, height, width, *key, count=None):
        count = self.crops if count is None else int(count)
        side = min(self.crop, height, width)
        generator = np.random.default_rng(seed_for(self.seed, *key))
        return [
            (int(generator.integers(0, height - side + 1)), int(generator.integers(0, width - side + 1)), side)
            for _ in range(count)
        ]

    def _decode(self, latent, top, left, side):
        return self._decode_rect(latent, top, left, side, side, checkpoint_blocks=True)

    def decode_crops(self, latents, windows, grad):
        crops = []
        for i in range(latents.shape[0]):
            for top, left, side in windows[i]:
                if grad:
                    crops.append(checkpoint(self._decode, latents[i:i + 1], top, left, side, use_reentrant=False))
                else:
                    with torch.no_grad():
                        crops.append(self._decode(latents[i:i + 1], top, left, side))
        return torch.cat(crops, 0)

    def tokens(self, rgb):
        rgb = rgb.to(self.dino.device)
        x = ((rgb + 1.0) / 2.0 - self.mean) / self.std
        return self.dino.patch_tokens(x.to(self.dino.dtype), self.layer)

    def _bag_loss_from_features(self, s_toks, t_toks, key):
        x = torch.cat(s_toks, 0).reshape(-1, s_toks[0].shape[-1])
        y = torch.cat(t_toks, 0).reshape(-1, t_toks[0].shape[-1])
        self.last_counts = (int(x.shape[0]), int(y.shape[0]))
        if self.max_tokens > 0:
            generator = torch.Generator().manual_seed(seed_for(self.seed, *key, "tokens") % 2**31)
            x = subsample(x, self.max_tokens, generator)
            y = subsample(y, self.max_tokens, generator)
        return chunked_energy_distance(x, y, self.chunk)

    def raw_dino(self, students, teachers, key, grad):
        if self.crop == 0:
            t_toks = self._extract_full_nograd(teachers)
            if not grad:
                s_toks = self._extract_full_nograd(students)
                return self._bag_loss_from_features(s_toks, t_toks, key)
            s_toks = []
            for i in range(students.shape[0]):
                rgb = self._decode_full_one(students[i:i + 1], checkpoint_blocks=True)
                s_toks.append(self._full_tokens(rgb))
            return self._bag_loss_from_features(s_toks, t_toks, key)

        height, width = students.shape[-2:]
        s_windows = [self.windows(height, width, *key, "s", i) for i in range(students.shape[0])]
        t_windows = [self.windows(height, width, *key, "t", j, count=self.teacher_crops)
                     for j in range(teachers.shape[0])]
        s_px = self.decode_crops(students, s_windows, grad)
        with torch.no_grad():
            t_px = self.decode_crops(teachers, t_windows, False)
            t_tok = self.tokens(t_px)
        if grad:
            s_tok = self.tokens(s_px)
        else:
            with torch.no_grad():
                s_tok = self.tokens(s_px)
        x = s_tok.reshape(-1, s_tok.shape[-1])
        y = t_tok.reshape(-1, t_tok.shape[-1])
        self.last_counts = (int(x.shape[0]), int(y.shape[0]))
        if self.max_tokens > 0:
            generator = torch.Generator().manual_seed(seed_for(self.seed, *key, "tokens") % 2**31)
            x = subsample(x, self.max_tokens, generator)
            y = subsample(y, self.max_tokens, generator)
        return chunked_energy_distance(x, y, self.chunk)

    def _whole_image_state_gradient(self, students, targets, level, key, scale):
        """Two-stage exact chain rule: keeps peak VAE/DINO memory bounded to a single image."""
        count = students.shape[0]
        t_toks = self._extract_full_nograd(targets)
        s_toks_det = self._extract_full_nograd(students.detach().to(self.device).float())

        tok_leaves = [t.detach().requires_grad_(True) for t in s_toks_det]
        with torch.enable_grad():
            dino = self._bag_loss_from_features(tok_leaves, t_toks, (*key, level))
            loss = self.level_weights[level] * (dino / self.c_dino)
            g_toks = torch.autograd.grad(loss * scale, tok_leaves)

        grads = []
        for i in range(count):
            z_i = students[i:i + 1].detach().to(self.device).float().requires_grad_(True)
            with torch.enable_grad():
                rgb_i = self._decode_full_one(z_i, checkpoint_blocks=True)
                tok_i = self._full_tokens(rgb_i)
                surr_i = (tok_i * g_toks[i].detach()).sum()
                grad_i, = torch.autograd.grad(surr_i, z_i)
            grads.append(grad_i.detach() / scale)
            del z_i, rgb_i, tok_i, surr_i, grad_i
        return loss.detach(), dino.detach(), torch.cat(grads, 0)

    def state_gradient(self, students, teachers, level, *key):
        """Return ``(weighted_loss, dL/d_students, info_dict)`` for one prompt and rollout level."""
        if self.c_dino is None:
            raise RuntimeError("PixelCorridor: calibrate() must be called before training")
        targets = teachers.detach().to(self.device).float()
        for scale in self.GRAD_SCALES:
            if self.crop == 0:
                loss, dino, gradient = self._whole_image_state_gradient(students, targets, level, key, scale)
            else:
                leaf = students.detach().to(self.device).float().requires_grad_(True)
                with torch.enable_grad():
                    dino = self.raw_dino(leaf, targets, (*key, level), grad=True)
                    loss = self.level_weights[level] * (dino / self.c_dino)
                    gradient, = torch.autograd.grad(loss * scale, leaf)
                gradient = gradient / scale
            if bool(torch.isfinite(gradient).all()):
                break
        self.last_scale = scale
        n, m = getattr(self, "last_counts", (0, 0))
        if self.max_tokens > 0:
            n, m = min(n, self.max_tokens), min(m, self.max_tokens)
        return (
            loss.detach(),
            gradient.detach().to(students.device),
            dict(dino=float(dino.detach()), tokens_s=n, tokens_t=m, grad_scale=scale),
        )

    @torch.no_grad()
    def calibration_terms(self, students, teachers, key):
        """Two-fold half-vs-half calibration terms: [dino_student, dino_holdout]."""
        count = int(teachers.shape[0])
        if count < 2 or count % 2 or int(students.shape[0]) != count:
            raise ValueError(
                f"calibration requires an even count >= 2 for students and teachers, got {students.shape[0]} and {count}"
            )
        students, teachers = students.to(self.device), teachers.to(self.device)
        first, second = slice(0, count // 2), slice(count // 2, count)
        out = np.zeros(2)
        if self.crop == 0:
            s_toks = self._extract_full_nograd(students)
            t_toks = self._extract_full_nograd(teachers)
            for fold, (ref, hold) in enumerate(((first, second), (second, first))):
                d_s = self._bag_loss_from_features(s_toks[ref], t_toks[ref], (*key, "calib", fold, "s"))
                d_h = self._bag_loss_from_features(t_toks[hold], t_toks[ref], (*key, "calib", fold, "h"))
                out += np.array([float(d_s), float(d_h)]) / 2.0
            return out
        for fold, (pair, other) in enumerate(((first, second), (second, first))):
            ref, hold, stud = teachers[pair], teachers[other], students[pair]
            d_s = self.raw_dino(stud, ref, (*key, "calib", fold, "s"), grad=False)
            d_h = self.raw_dino(hold, ref, (*key, "calib", fold, "h"), grad=False)
            out += np.array([float(d_s), float(d_h)]) / 2.0
        return out

    def set_normalisers(self, sums, count, floor=0.1):
        d_s, d_h = (np.asarray(sums, dtype=np.float64) / max(count, 1)).tolist()
        self.c_dino = max(d_s - d_h, floor * d_s, 1e-8)
        return dict(
            conditions=int(count), dino_student=d_s, dino_holdout=d_h, dino_gap=d_s - d_h,
            c_dino=self.c_dino, floor=floor, dino_layer=self.layer,
            crop_px=self.crop * self.factor, decode_tile_px=self.tile * self.factor,
            crops_per_image=self.crops, teacher_crops_per_image=self.teacher_crops,
            pixel_max_tokens=self.max_tokens,
        )

    def load_normalisers(self, path):
        data = json.loads(Path(path).read_text())
        self.c_dino = float(data["c_dino"])
        return data


# --------------------------------------------------------------------------------------------------
# optional benchmark closeness ruler
# --------------------------------------------------------------------------------------------------

def to_tensor(image):
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1)[None]


def bootstrap(values, n_boot=2000, seed=0):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


class Closeness:
    """DINOv2 Energy Distance between rendered benchmark images and their target references."""

    def __init__(self, dino, samples, canvases, layers=(6, 9), crops=4, max_tokens=2048):
        self.dino, self.layers, self.crops = dino, [int(k) for k in layers], int(crops)
        self.max_tokens = int(max_tokens)
        self.samples = [s for s in samples if s.get("reference")]
        self.references = {}
        for sample in self.samples:
            with Image.open(sample["reference"]) as image:
                reference = to_bucket(to_rgb_safely(image), canvases[int(sample["id"])])
            self.references[int(sample["id"])] = self._features(reference)

    def _features(self, image):
        out = self.dino.crop_layers(to_tensor(image), self.crops, self.layers)
        return {k: out[k][0].to("cpu", torch.float16) for k in self.layers}

    def score(self, folder, pooled_tokens=8192, seed=0):
        paired = {k: {} for k in self.layers}
        student_tokens = {k: [] for k in self.layers}
        ref_tokens = {k: [] for k in self.layers}
        count = 0
        for sample in self.samples:
            sid = int(sample["id"])
            matches = sorted(glob.glob(os.path.join(str(folder), f"{sid:04d}*.png")))
            if not matches:
                continue
            with Image.open(matches[0]) as image:
                student = image.convert("RGB")
            feat = self._features(student)
            count += 1
            for k in self.layers:
                generator = torch.Generator().manual_seed(sid)
                x = subsample(feat[k].float(), self.max_tokens, generator).to(self.dino.device)
                y = subsample(self.references[sid][k].float(), self.max_tokens, generator).to(self.dino.device)
                paired[k][sid] = float(energy_distance(x, y))
                student_tokens[k].append(feat[k])
                ref_tokens[k].append(self.references[sid][k])
        if not count:
            return None
        pooled = {}
        for k in self.layers:
            generator = torch.Generator().manual_seed(seed)
            x = subsample(torch.cat(student_tokens[k]).float(), pooled_tokens, generator)
            y = subsample(torch.cat(ref_tokens[k]).float(), pooled_tokens, generator)
            pooled[k] = float(energy_distance(x.to(self.dino.device), y.to(self.dino.device)))
        return dict(n=count, paired=paired, pooled=pooled)

    def compare(self, record, base):
        out = {}
        for k in self.layers:
            common = sorted(set(record["paired"][k]) & set(base["paired"][k]))
            if not common:
                continue
            diffs = [record["paired"][k][i] - base["paired"][k][i] for i in common]
            scale = float(np.mean([base["paired"][k][i] for i in common]))
            mean, lo, hi = bootstrap(diffs)
            out[k] = dict(
                change=100 * mean / scale, lo=100 * lo / scale, hi=100 * hi / scale,
                closer=float(np.mean(np.asarray(diffs) < 0)),
                paired=float(np.mean(list(record["paired"][k].values()))),
            )
        return out


def closeness_line(compare):
    parts = []
    for key, value in compare.items():
        parts.append(
            f"l{key} {value['change']:+.1f}% [{value['lo']:+.1f},{value['hi']:+.1f}] "
            f"closer {100 * value['closer']:.0f}%"
        )
    return " | ".join(parts)
