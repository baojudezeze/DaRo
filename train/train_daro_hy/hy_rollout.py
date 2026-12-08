"""Official 8-step Instruct-Distil sampling operator and forward-noising corridor helpers.

Implements the exact deployed sampling transition of HunyuanImage-3.0-Instruct-Distil:
* 8-step Euler rollout with ``FlowMatchDiscreteScheduler`` (flow shift 3, reverse=True)
* CFG distilled into the ``<guidance>`` token (1000 * guidance_scale)
* MeanFlow ``<timestep_r>`` = next_sigma * 1000 (0 at the final step)
* Full prefill per step (``first_step=True``, no KV cache), batched over the N trajectories of one prompt
"""
import contextlib
import re

import torch

from hy_model import autocast


class _NoCache:
    """Placeholder for HunyuanStaticCache during uncached input preparation."""

    def __init__(self, *args, **kwargs):
        pass


@contextlib.contextmanager
def no_static_cache(hy):
    original = getattr(hy, "HunyuanStaticCache", None)
    if original is None:
        yield
        return
    hy.HunyuanStaticCache = _NoCache
    try:
        yield
    finally:
        hy.HunyuanStaticCache = original


def make_scheduler(hy, flow_shift, steps, device):
    scheduler = hy.FlowMatchDiscreteScheduler(shift=flow_shift, reverse=True, solver="euler")
    scheduler.set_timesteps(int(steps), device=device)
    return scheduler


def official_sigmas(model, hy, steps=None, flow_shift=None, device="cpu"):
    """Return ``(sigmas[K+1], timesteps_full[K+1])`` as float32 tensors from the model's scheduler."""
    gen = model.generation_config
    steps = int(steps or gen.diff_infer_steps)
    shift = float(flow_shift if flow_shift is not None else gen.flow_shift)
    scheduler = make_scheduler(hy, shift, steps, device)
    sigmas = scheduler.sigmas.to(device=device, dtype=torch.float32)
    full = scheduler.timesteps_full.to(device=device, dtype=torch.float32)
    if len(sigmas) != steps + 1 or float(sigmas[-1]) != 0.0:
        raise RuntimeError(f"unexpected sigma schedule {sigmas.tolist()}")
    return sigmas, full


def initial_noise(model, height, width, seed):
    """Sample deterministic initial bf16 noise matching the official pipeline."""
    from diffusers.utils.torch_utils import randn_tensor

    factor = model.config.vae_downsample_factor
    factor = (factor, factor) if isinstance(factor, int) else tuple(factor)
    shape = (1, int(model.config.vae["latent_channels"]), int(height) // factor[0], int(width) // factor[1])
    generator = torch.Generator(model.device).manual_seed(int(seed))
    return randn_tensor(shape, generator=[generator], device=model.device, dtype=torch.bfloat16)


def check_prompt_tokens(model, condition, prompt):
    """Sanity-check that the prompt survives tokenization intact."""
    def norm(text):
        return re.sub(r"\s+([.,!?;:'])", r"\1", " ".join(text.split()))

    text = model.tokenizer.decode(condition["input_ids"][0].tolist(), skip_special_tokens=False)
    if norm(prompt)[:120] not in norm(text):
        raise RuntimeError(
            f"prompt did not survive tokenization: {norm(prompt)[:80]!r} not in {norm(text)[-400:]!r}"
        )
    return text


class HyOperator:
    """K-step rollout transition for one prompt on one bucket canvas, batched across N trajectories."""

    def __init__(self, model, hy, prompt, width, height, batch, sigmas, timesteps,
                 guidance_scale=None, system_prompt=""):
        self.device = model.device
        self.batch = int(batch)
        gen = model.generation_config
        scale = float(guidance_scale if guidance_scale is not None else gen.diff_guidance_scale)
        with no_static_cache(hy):
            kwargs = model.prepare_model_inputs(
                prompt=prompt, mode="gen_image", system_prompt=system_prompt,
                seed=0, image_size=f"{int(height)}x{int(width)}",
            )
        ids = kwargs["input_ids"]
        if ids.shape[0] != 1:
            raise RuntimeError(f"expected 1 condition row, got {tuple(ids.shape)}")
        info = kwargs["batch_gen_image_info"][0]
        if (int(info.image_width), int(info.image_height)) != (int(width), int(height)):
            raise ValueError(
                f"{width}x{height} is not a native bucket (model selected {info.image_width}x{info.image_height})"
            )
        mask = model._prepare_attention_mask_for_generation(ids, gen, model_kwargs=kwargs)

        def rows(value):
            if not isinstance(value, torch.Tensor):
                return value
            if value.shape[0] != 1:
                raise RuntimeError(f"expected a single-row condition tensor, got {tuple(value.shape)}")
            value = value.to(self.device)
            return value.repeat(self.batch, *([1] * (value.dim() - 1))) if self.batch > 1 else value

        rope = kwargs["rope_image_info"]
        if rope is not None:
            if len(rope) != 1:
                raise RuntimeError(f"expected one rope_image_info entry, got {len(rope)}")
            rope = list(rope) * self.batch
        ids = rows(ids)
        self.inputs = dict(
            input_ids=ids,
            attention_mask=rows(mask),
            position_ids=rows(kwargs["position_ids"]),
            rope_image_info=rope,
            image_mask=rows(kwargs["image_mask"]),
            timesteps_index=rows(kwargs["timesteps_index"]),
            guidance_index=rows(kwargs["guidance_index"]),
            timesteps_r_index=rows(kwargs["timesteps_r_index"]),
            gen_timestep_scatter_index=rows(kwargs.get("gen_timestep_scatter_index")),
        )
        self.tokens = int(ids.shape[1])
        self.image_tokens = int(info.image_token_length)
        self.ratio_index = int(info.ratio_index)
        self.width, self.height = int(width), int(height)
        self.latent_shape = (
            int(model.config.vae["latent_channels"]),
            int(info.token_height),
            int(info.token_width),
        )
        self.guidance = torch.full((self.batch,), 1000.0 * scale, device=self.device, dtype=torch.bfloat16)
        self.sigmas = sigmas.to(self.device)
        self.timesteps = timesteps.to(self.device)
        self.steps = len(self.sigmas) - 1
        self.text_ids = ids[0]

    def transition(self, model, states, level):
        """Advance ``(B, 32, h, w)`` fp32 latents by one Euler step at rollout ``level``."""
        if states.shape[0] != self.batch:
            raise ValueError(f"expected {self.batch} trajectories, got {states.shape[0]}")
        t = self.timesteps[level].repeat(self.batch)
        r = self.timesteps[level + 1].repeat(self.batch)
        with autocast(self.device, torch.bfloat16):
            out = model(
                **self.inputs,
                past_key_values=None,
                use_cache=False,
                mode="gen_image",
                first_step=True,
                images=states,
                timesteps=t,
                timesteps_r=r,
                guidance=self.guidance,
                return_dict=True,
            )
        prediction = out.diffusion_prediction.to(states.device, torch.float32)
        return states.float() + prediction * (self.sigmas[level + 1] - self.sigmas[level])


def noised_targets(teachers, noise, sigma_next):
    """Forward-noised teacher reference states: ``(1 - sigma) * z + sigma * eps``."""
    s = float(sigma_next)
    return ((1.0 - s) * teachers.float() + s * noise.float()).detach()


def teacher_slots(count, slots):
    """Map ``count`` available teacher images onto ``slots`` slots via ``j mod count``."""
    count, slots = int(count), int(slots)
    if not 1 <= count <= slots:
        raise ValueError(f"expected 1..{slots} teacher images, got {count}")
    return torch.arange(slots) % count
