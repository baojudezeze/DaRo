"""Official 8-step Qwen-Image-Lightning sampling operator and forward-noising corridor helpers.

Reproduces ``QwenImagePipeline.__call__`` step-for-step:
* 2x2 latent packing/unpacking (``pack_latents`` / ``unpack_latents``)
* bf16 timestep round-trip: ``(sigma * 1000).to(latent_dtype) / 1000.0``
* Flow-matching Euler transition: ``states + (sigma_next - sigma) * velocity``
* Single-branch distilled contract (``true_cfg_scale = 1.0``, ``guidance = None``)
"""
import copy

import numpy as np
import torch


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    """``(B, C, h, w)`` unpacked grid -> ``(B, (h/2)*(w/2), 4C)`` packed tokens."""
    if latents.ndim != 4:
        raise ValueError(f"pack_latents expects (B, C, h, w), got {tuple(latents.shape)}")
    batch, channels, height, width = latents.shape
    if height % 2 or width % 2:
        raise ValueError(f"latent grid {height}x{width} is not divisible by 2x2 packing (canvas must be 16px-aligned)")
    value = latents.view(batch, channels, height // 2, 2, width // 2, 2)
    value = value.permute(0, 2, 4, 1, 3, 5)
    return value.reshape(batch, (height // 2) * (width // 2), channels * 4)


def unpack_latents(latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """``(B, (h/2)*(w/2), 4C)`` packed tokens -> ``(B, C, h, w)`` grid (exact inverse)."""
    if latents.ndim != 3:
        raise ValueError(f"unpack_latents expects (B, N, 4C), got {tuple(latents.shape)}")
    batch, tokens, packed_channels = latents.shape
    channels = packed_channels // 4
    if tokens != (height // 2) * (width // 2):
        raise ValueError(f"{tokens} tokens do not fill a {height}x{width} latent grid")
    value = latents.view(batch, height // 2, width // 2, channels, 2, 2)
    value = value.permute(0, 3, 1, 4, 2, 5)
    return value.reshape(batch, channels, height, width)


def latent_grid_size(pipe, height_px: int, width_px: int):
    factor = int(pipe.vae_scale_factor)
    return 2 * (int(height_px) // (factor * 2)), 2 * (int(width_px) // (factor * 2))


def image_shapes_for(pipe, height_px: int, width_px: int, batch_size: int):
    factor = int(pipe.vae_scale_factor)
    return [[(1, int(height_px) // factor // 2, int(width_px) // factor // 2)]] * int(batch_size)


def rollout_sigmas(pipe, num_steps: int, height_px: int, width_px: int, device):
    """Replay ``QwenImagePipeline.__call__`` scheduler setup and return ``K + 1`` sigmas ending at 0.0."""
    from diffusers.pipelines.qwenimage.pipeline_qwenimage import calculate_shift, retrieve_timesteps

    scheduler = copy.deepcopy(pipe.scheduler)
    if bool(scheduler.config.get("stochastic_sampling", False)):
        raise RuntimeError("stochastic_sampling=True is not supported for deterministic Euler rollout")
    latent_h, latent_w = latent_grid_size(pipe, height_px, width_px)
    image_seq_len = (latent_h // 2) * (latent_w // 2)
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096),
        scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )
    sigmas = np.linspace(1.0, 1.0 / int(num_steps), int(num_steps))
    retrieve_timesteps(scheduler, int(num_steps), device, sigmas=sigmas, mu=mu)
    values = [float(s) for s in scheduler.sigmas]
    if values[-1] != 0.0:
        values.append(0.0)
    return values


def qwen_timestep(sigma: float, batch_size: int, device, dtype):
    """Reproduce ``QwenImagePipeline``'s ``(sigma * 1000).to(latent_dtype) / 1000.0`` round-trip."""
    scaled = torch.full((int(batch_size),), float(sigma) * 1000.0, device=device, dtype=torch.float32)
    return scaled.to(dtype) / 1000.0


def transformer_forward(transformer, packed_latents, sigma, prompt_embeds, prompt_mask, img_shapes):
    if packed_latents.ndim != 3:
        raise ValueError(f"transformer_forward expects packed (B, N, 4C), got {tuple(packed_latents.shape)}")
    timestep = qwen_timestep(sigma, packed_latents.shape[0], packed_latents.device, packed_latents.dtype)
    output = transformer(
        hidden_states=packed_latents,
        timestep=timestep,
        guidance=None,
        encoder_hidden_states_mask=prompt_mask,
        encoder_hidden_states=prompt_embeds,
        img_shapes=img_shapes,
        return_dict=False,
    )[0]
    return output.float()


def solver_step(states, velocity, sigma: float, sigma_next: float):
    """One flow-matching Euler step: ``states + (sigma_next - sigma) * velocity``."""
    return states.float() + float(sigma_next - sigma) * velocity.float()


class QwenOperator:
    """K-step rollout transition for one prompt and canvas, batched across N trajectories."""

    def __init__(self, pipe, prompt_embeds, height_px, width_px, num_steps, device, batch_size):
        if prompt_embeds.ndim == 2:
            prompt_embeds = prompt_embeds.unsqueeze(0)
        if prompt_embeds.shape[0] != 1:
            raise ValueError("QwenOperator takes one prompt; its trajectories form the batch")
        self.batch_size = int(batch_size)
        self.latent_h, self.latent_w = latent_grid_size(pipe, height_px, width_px)
        self.tokens = (self.latent_h // 2) * (self.latent_w // 2)
        self.embeds = prompt_embeds.to(device=device, dtype=torch.bfloat16).expand(self.batch_size, -1, -1)
        self.prompt_mask = torch.ones(self.batch_size, self.embeds.shape[1], dtype=torch.long, device=device)
        self.img_shapes = image_shapes_for(pipe, height_px, width_px, self.batch_size)
        self.sigmas = rollout_sigmas(pipe, num_steps, height_px, width_px, device)
        self.steps = len(self.sigmas) - 1

    def transition(self, transformer, states, level: int):
        """Advance ``(B, 16, h, w)`` fp32 latents by one Euler step at rollout ``level``."""
        if states.shape[0] != self.batch_size:
            raise ValueError(f"expected {self.batch_size} trajectories, got {states.shape[0]}")
        packed = pack_latents(states).to(torch.bfloat16)
        velocity = transformer_forward(
            transformer, packed, self.sigmas[level], self.embeds, self.prompt_mask, self.img_shapes
        )
        velocity = unpack_latents(velocity, self.latent_h, self.latent_w)
        return solver_step(states, velocity, self.sigmas[level], self.sigmas[level + 1])


def noised_targets(teachers, noise, sigma_next: float):
    """Forward-noised teacher reference states: ``(1 - sigma) * z + sigma * eps``."""
    s = float(sigma_next)
    return ((1.0 - s) * teachers.float() + s * noise.float()).detach()


def teacher_slots(count: int, slots: int):
    """Map ``count`` available teacher images onto ``slots`` slots via ``j mod count``."""
    count, slots = int(count), int(slots)
    if not 1 <= count <= slots:
        raise ValueError(f"expected 1..{slots} teacher images, got {count}")
    return torch.arange(slots) % count
