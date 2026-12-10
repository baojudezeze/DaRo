"""Qwen-Image + Qwen-Image-Lightning model loading, LoRA merging, scheduler verification, and VAE helpers.

Base model contract:
* Base checkpoint: ``Qwen/Qwen-Image`` with ``lightx2v/Qwen-Image-Lightning`` 8-step V2.0 LoRA
  folded into the transformer (``prepare_base_model.py``).
* Scheduler: official Lightning 8-step Euler config (``base_shift = max_shift = log(3)``,
  ``shift_terminal = None``, ``true_cfg_scale = 1.0``), producing sigmas
  ``1, 0.9545, 0.9, 0.8333, 0.75, 0.6429, 0.5, 0.3 -> 0``.
* Checkpoints: saved as full bf16 transformer ``safetensors`` (streamed one parameter at a time
  under ZeRO-3 to keep peak memory bounded).
"""
from contextlib import contextmanager
from copy import deepcopy
import glob
import hashlib
import json
from math import isclose, log
import os
import shutil

import torch

# --------------------------------------------------------------------------------------------------
# Qwen-Image-Lightning 8-step V2.0 configuration
# --------------------------------------------------------------------------------------------------

LORA_REPO_ID = "lightx2v/Qwen-Image-Lightning"
LORA_FILENAME = "Qwen-Image-Lightning-8steps-V2.0.safetensors"
EXPECTED_LORA_RANK = 64
EXPECTED_LORA_ALPHA = 8.0
EXPECTED_MERGE_SCALE = EXPECTED_LORA_ALPHA / EXPECTED_LORA_RANK  # 0.125
EXPECTED_LORA_MODULES = 720  # 60 blocks x 12 projections

NUM_STEPS = 8
TRUE_CFG_SCALE = 1.0

RAW_SIGMAS = tuple(i / NUM_STEPS for i in range(NUM_STEPS, 0, -1))
SAMPLE_SIGMAS = tuple(3.0 * s / (1.0 + 2.0 * s) for s in RAW_SIGMAS)

SCHEDULER_CONFIG = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "base_image_seq_len": 256,
    "base_shift": log(3),
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}

CHECKED_SCHEDULER_FIELDS = (
    "base_shift", "max_shift", "shift", "shift_terminal", "use_dynamic_shifting",
    "time_shift_type", "num_train_timesteps", "stochastic_sampling",
    "invert_sigmas", "use_beta_sigmas", "use_exponential_sigmas",
    "use_karras_sigmas", "base_image_seq_len", "max_image_seq_len",
)

TRANSFORMER_SUBFOLDER = "transformer"
SCHEDULER_SUBFOLDER = "scheduler"
MERGE_FORMAT_VERSION = 2

_LORA_KEYS = ("lora_A", "lora_a", "lora_down", "lora_B", "lora_b", "lora_up", "lora_alpha", ".alpha")


def lightning_scheduler():
    """Instantiate the official Qwen-Image-Lightning 8-step FlowMatchEulerDiscreteScheduler."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    config = {k: v for k, v in SCHEDULER_CONFIG.items() if not k.startswith("_")}
    return FlowMatchEulerDiscreteScheduler(**config)


def write_scheduler_config(model_dir, subfolder=SCHEDULER_SUBFOLDER):
    """Write the Lightning 8-step scheduler_config.json into a merged model directory."""
    target = os.path.join(model_dir, subfolder)
    os.makedirs(target, exist_ok=True)
    path = os.path.join(target, "scheduler_config.json")
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(SCHEDULER_CONFIG, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)
    return path


def validate_scheduler(scheduler, num_steps=NUM_STEPS, tolerance=2e-7):
    """Verify that ``scheduler`` reproduces the official Lightning 8-step sigma schedule."""
    for name in CHECKED_SCHEDULER_FIELDS:
        actual, expected = getattr(scheduler.config, name, None), SCHEDULER_CONFIG[name]
        if isinstance(expected, float):
            if actual is None or not isclose(float(actual), expected, abs_tol=1e-9):
                raise ValueError(
                    f"scheduler.{name} = {actual!r}, expected {expected!r} (Qwen-Image-Lightning 8-step V2.0)"
                )
        elif actual != expected:
            raise ValueError(
                f"scheduler.{name} = {actual!r}, expected {expected!r} (Qwen-Image-Lightning 8-step V2.0)"
            )
    probe = deepcopy(scheduler)
    raw = [i / int(num_steps) for i in range(int(num_steps), 0, -1)]
    expected_sigmas = [3.0 * s / (1.0 + 2.0 * s) for s in raw]
    probe.set_timesteps(sigmas=raw, mu=log(3), device="cpu")
    if len(probe.timesteps) != int(num_steps) or len(probe.sigmas) != int(num_steps) + 1:
        raise ValueError(
            f"expected {num_steps} Euler steps and {int(num_steps) + 1} sigmas, "
            f"got {len(probe.timesteps)} and {len(probe.sigmas)}"
        )
    if float(probe.sigmas[-1]) != 0.0:
        raise ValueError(f"terminal sigma is {float(probe.sigmas[-1])}, expected 0.0")
    for index, (actual, expected) in enumerate(zip(probe.sigmas, expected_sigmas)):
        if not isclose(float(actual), expected, abs_tol=tolerance):
            raise ValueError(
                f"sigma[{index}] = {float(actual):.9f}, expected {expected:.9f}; "
                "scheduler config does not match Qwen-Image-Lightning"
            )
    return [float(s) for s in probe.sigmas]


def verify_merged_schedule(merged_dir, num_steps=NUM_STEPS, verbose=True):
    """Load the scheduler from ``merged_dir`` and validate the Lightning 8-step schedule."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(merged_dir, subfolder=SCHEDULER_SUBFOLDER)
    sigmas = validate_scheduler(scheduler, num_steps=int(num_steps))
    if verbose:
        print(f"[lora] schedule OK ({len(sigmas) - 1} steps): " + " ".join(f"{s:.6g}" for s in sigmas))
    return sigmas


# --------------------------------------------------------------------------------------------------
# LoRA merging (Qwen-Image + Qwen-Image-Lightning)
# --------------------------------------------------------------------------------------------------

def is_lora_state_dict(state):
    if not state:
        return False
    keys = list(state)
    return any(marker in key for marker in _LORA_KEYS for key in keys[:64])


def _strip_adapter_prefixes(key):
    changed = True
    while changed:
        changed = False
        for prefix in ("base_model.model.", "base_model.", "transformer.",
                       "module.", "model.diffusion_model.", "diffusion_model."):
            if key.startswith(prefix):
                key, changed = key[len(prefix):], True
    return key


def _split_adapter_key(key):
    key = _strip_adapter_prefixes(key)
    for suffix, kind in (
        (".lora_A.weight", "down"), (".lora_a.weight", "down"), (".lora_down.weight", "down"),
        (".lora_B.weight", "up"), (".lora_b.weight", "up"), (".lora_up.weight", "up"),
    ):
        if key.endswith(suffix):
            return key[:-len(suffix)], kind
    if key.endswith(".lora_alpha") or key.endswith(".alpha") or key.endswith(".lora_alpha.weight"):
        return None, "alpha"
    if ".lora_magnitude_vector" in key:
        return None, "unsupported"
    return None, None


def _alpha_table(lora_state):
    table = {}
    for key, value in lora_state.items():
        stripped = _strip_adapter_prefixes(key)
        for suffix in (".lora_alpha.weight", ".lora_alpha", ".alpha"):
            if stripped.endswith(suffix):
                table[stripped[:-len(suffix)]] = float(value.reshape(-1)[0])
                break
    return table


def _alpha_from_adapter_config(lora_path):
    directory = os.path.dirname(os.path.abspath(os.path.expanduser(lora_path)))
    for name in ("adapter_config.json", os.path.basename(lora_path).replace(".safetensors", ".json")):
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                config = json.load(handle)
        except (OSError, ValueError):
            continue
        alpha, rank = config.get("lora_alpha"), config.get("r")
        if alpha is not None:
            return float(alpha), (int(rank) if rank else None), path
    return None


def merge_lora_into_state_dict(base_state, lora_state, alpha_override=None, verbose=True):
    """Fold ``W <- W + (alpha / r) * (B @ A)`` into ``base_state`` in place using fp32 accumulation."""
    down, up = {}, {}
    unsupported, alpha_keys = [], []
    for key, value in lora_state.items():
        module, kind = _split_adapter_key(key)
        if kind == "down":
            down[module] = value
        elif kind == "up":
            up[module] = value
        elif kind == "unsupported":
            unsupported.append(key)
        elif kind == "alpha":
            alpha_keys.append(key)

    if unsupported:
        raise ValueError(f"unsupported adapter tensors: {unsupported[:5]}")
    if not down and not up:
        raise ValueError(f"no LoRA pairs found in adapter (sample keys: {list(lora_state)[:8]})")
    only_a, only_b = sorted(set(down) - set(up)), sorted(set(up) - set(down))
    if only_a or only_b:
        raise ValueError(f"unpaired adapter tensors (down-only {only_a[:4]}, up-only {only_b[:4]})")

    alphas = _alpha_table(lora_state)
    merged, skipped, scales, ranks = [], [], [], []
    for module in sorted(set(down) & set(up)):
        target = f"{module}.weight"
        if target not in base_state:
            skipped.append(target)
            continue
        a, b = down[module].float(), up[module].float()
        rank = int(a.shape[0])
        if int(b.shape[1]) != rank:
            raise ValueError(f"{module}: lora_down rank {rank} != lora_up rank {int(b.shape[1])}")
        alpha = alpha_override if alpha_override is not None else alphas.get(module, rank)
        scale = float(alpha) / rank

        weight = base_state[target]
        delta = (b @ a) * scale
        if tuple(delta.shape) != tuple(weight.shape):
            raise ValueError(f"{module}: delta shape {tuple(delta.shape)} != weight shape {tuple(weight.shape)}")
        base_state[target] = (weight.float() + delta).to(weight.dtype)
        merged.append(module)
        scales.append(scale)
        ranks.append(rank)

    if skipped:
        raise ValueError(f"{len(skipped)} adapter module(s) missing from base transformer, e.g. {skipped[:5]}")

    report = dict(
        modules=len(merged),
        scales=sorted(set(round(s, 8) for s in scales)),
        ranks=sorted(set(ranks)),
        alpha_in_file=bool(alpha_keys),
        sample=merged[:5],
    )
    if verbose:
        print(
            f"[lora] merged {report['modules']} modules | rank(s) {report['ranks']} | "
            f"scale(alpha/r) {report['scales']} | alpha {'from file' if alpha_keys else 'defaulted to r'}"
        )
    return report


def check_expected_lora_shape(report, expected_modules=None, expected_scale=None):
    if expected_scale is not None and report["scales"] != [round(float(expected_scale), 8)]:
        raise ValueError(
            f"merge scale {report['scales']} != expected {expected_scale}; check LoRA alpha tensors "
            "or pass --allow-unexpected-scale for a custom adapter"
        )
    if expected_modules is not None and int(report["modules"]) != int(expected_modules):
        raise ValueError(
            f"merged {report['modules']} modules, expected {expected_modules}; "
            "pass --allow-unexpected-scale for a custom adapter"
        )


def _transformer_weight_files(transformer_dir):
    single = os.path.join(transformer_dir, "diffusion_pytorch_model.safetensors")
    index = os.path.join(transformer_dir, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as handle:
            weight_map = json.load(handle)["weight_map"]
        shards = sorted({os.path.join(transformer_dir, name) for name in weight_map.values()})
        return shards, True
    if os.path.isfile(single):
        return [single], False
    raise FileNotFoundError(f"no diffusion_pytorch_model.safetensors (or .index.json) under {transformer_dir}")


def _load_transformer_state(transformer_dir):
    from safetensors.torch import load_file

    state = {}
    for path in _transformer_weight_files(transformer_dir)[0]:
        state.update(load_file(path))
    return state


def _input_fingerprint(paths):
    entries = []
    for path in sorted(paths):
        stat = os.stat(path)
        entries.append([os.path.basename(path), stat.st_size, stat.st_mtime_ns])
    return entries


def _merge_stamp(transformer_dir, lora_path, alpha_override=None):
    base_files = _transformer_weight_files(transformer_dir)[0]
    payload = dict(
        version=MERGE_FORMAT_VERSION,
        base=_input_fingerprint(base_files),
        lora=_input_fingerprint([lora_path]),
        alpha_override=alpha_override,
    )
    payload["digest"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return payload


def ensure_merged_base_model(model_dir, lora_path, merged_dir, alpha_override=None,
                             expected_modules=EXPECTED_LORA_MODULES,
                             expected_scale=EXPECTED_MERGE_SCALE, verbose=True):
    """Merge ``lora_path`` into ``model_dir``'s transformer and write a self-contained diffusers repo.

    Idempotent: reuses ``merged_dir`` when ``merge_info.json`` matches both input fingerprints.
    """
    from safetensors.torch import load_file, save_file

    model_dir = os.path.abspath(os.path.expanduser(model_dir))
    lora_path = os.path.abspath(os.path.expanduser(lora_path))
    merged_dir = os.path.abspath(os.path.expanduser(merged_dir))
    source_transformer = os.path.join(model_dir, TRANSFORMER_SUBFOLDER)
    if not os.path.isdir(source_transformer):
        raise FileNotFoundError(f"{source_transformer} not found: --model-dir must be a local Qwen-Image repo")
    if not os.path.isfile(lora_path):
        raise FileNotFoundError(f"LoRA file not found: {lora_path}")

    if alpha_override is None:
        from_config = _alpha_from_adapter_config(lora_path)
        if from_config is not None:
            alpha, rank, config_path = from_config
            if rank:
                alpha_override = alpha
                if verbose:
                    print(f"[lora] alpha {alpha:g} / r {rank} from {os.path.basename(config_path)}")

    stamp = _merge_stamp(source_transformer, lora_path, alpha_override)
    stamp_path = os.path.join(merged_dir, "merge_info.json")
    merged_weights = os.path.join(merged_dir, TRANSFORMER_SUBFOLDER, "diffusion_pytorch_model.safetensors")
    if os.path.isfile(stamp_path) and os.path.isfile(merged_weights):
        try:
            with open(stamp_path, encoding="utf-8") as handle:
                existing = json.load(handle)
        except (OSError, ValueError):
            existing = {}
        if existing.get("stamp", {}).get("digest") == stamp["digest"]:
            if verbose:
                print(f"[lora] reusing merged base model at {merged_dir} (digest {stamp['digest']})")
            write_scheduler_config(merged_dir, SCHEDULER_SUBFOLDER)
            verify_merged_schedule(merged_dir, verbose=verbose)
            return merged_dir
        if verbose:
            print("[lora] inputs changed; rebuilding merged base model")

    if verbose:
        print(f"[lora] merging base={source_transformer} + lora={lora_path} -> {merged_dir}")
    base_state = _load_transformer_state(source_transformer)
    for key in list(base_state):
        if _split_adapter_key(key)[1] in ("down", "up", "alpha"):
            base_state.pop(key)
    lora_state = load_file(lora_path, device="cpu")
    if not is_lora_state_dict(lora_state):
        raise ValueError(f"{lora_path} does not look like a LoRA adapter")
    lora_state = {k: v for k, v in lora_state.items() if _split_adapter_key(k)[1]}
    with torch.no_grad():
        report = merge_lora_into_state_dict(base_state, lora_state, alpha_override=alpha_override, verbose=verbose)
    check_expected_lora_shape(report, expected_modules, expected_scale)

    transformer_out = os.path.join(merged_dir, TRANSFORMER_SUBFOLDER)
    os.makedirs(transformer_out, exist_ok=True)
    for name in sorted(os.listdir(source_transformer)):
        source = os.path.join(source_transformer, name)
        if not os.path.isfile(source) or name.endswith(".safetensors") or name.endswith(".index.json"):
            continue
        target = os.path.join(transformer_out, name)
        if not os.path.exists(target):
            shutil.copyfile(source, target)
    temporary = merged_weights + ".tmp"
    save_file({k: v.contiguous() for k, v in base_state.items()}, temporary)
    os.replace(temporary, merged_weights)
    del base_state, lora_state

    for name in sorted(os.listdir(model_dir)):
        if name in (TRANSFORMER_SUBFOLDER, SCHEDULER_SUBFOLDER):
            continue
        target = os.path.join(merged_dir, name)
        if not os.path.lexists(target):
            os.symlink(os.path.join(model_dir, name), target)
    write_scheduler_config(merged_dir, SCHEDULER_SUBFOLDER)
    sigmas = verify_merged_schedule(merged_dir, verbose=verbose)

    with open(stamp_path, "w", encoding="utf-8") as handle:
        json.dump(
            dict(
                stamp=stamp, report=report, lora_path=lora_path, alpha_override=alpha_override,
                base_transformer=source_transformer, sample_sigmas=sigmas,
            ),
            handle, indent=2,
        )
    if verbose:
        print(f"[lora] wrote {merged_weights}")
    return merged_dir


# --------------------------------------------------------------------------------------------------
# pipeline loading & checkpoint I/O
# --------------------------------------------------------------------------------------------------

@contextmanager
def suppress_load_bars():
    """Silence HF/diffusers/tqdm weight-loading progress bars during distributed startup."""
    env_keys = ("HF_HUB_DISABLE_PROGRESS_BARS", "TQDM_DISABLE", "TRANSFORMERS_VERBOSITY")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    try:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
    except Exception:
        pass
    tf_verbosity = diff_verbosity = None
    try:
        from transformers.utils import logging as tf_logging
        tf_verbosity = tf_logging.get_verbosity()
        tf_logging.set_verbosity_error()
    except Exception:
        pass
    try:
        from diffusers.utils import logging as diff_logging
        diff_verbosity = diff_logging.get_verbosity()
        diff_logging.set_verbosity_error()
    except Exception:
        pass
    try:
        yield
    finally:
        if diff_verbosity is not None:
            try:
                from diffusers.utils import logging as diff_logging
                diff_logging.set_verbosity(diff_verbosity)
            except Exception:
                pass
        if tf_verbosity is not None:
            try:
                from transformers.utils import logging as tf_logging
                tf_logging.set_verbosity(tf_verbosity)
            except Exception:
                pass
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def build_pipeline(model_dir, torch_dtype=torch.bfloat16, device=None, load_text_encoder=True):
    """Load QwenImagePipeline from a local directory or Hugging Face repo ID."""
    from diffusers import QwenImagePipeline

    is_local = os.path.isdir(os.path.expanduser(model_dir))
    source = os.path.abspath(os.path.expanduser(model_dir)) if is_local else model_dir
    skipped = {} if load_text_encoder else {"text_encoder": None, "tokenizer": None}
    with suppress_load_bars():
        pipe = QwenImagePipeline.from_pretrained(
            source,
            torch_dtype=torch_dtype,
            local_files_only=is_local,
            low_cpu_mem_usage=True,
            **skipped,
        )
    if device is not None:
        pipe.to(device)
    return pipe


def describe_pipeline(pipe):
    scheduler_config = dict(pipe.scheduler.config)
    return {
        "pipeline_class": type(pipe).__name__,
        "transformer_class": type(pipe.transformer).__name__,
        "vae_class": type(pipe.vae).__name__,
        "vae_scale_factor": int(pipe.vae_scale_factor),
        "latent_channels": int(pipe.transformer.config.in_channels) // 4,
        "transformer_in_channels": int(pipe.transformer.config.in_channels),
        "joint_attention_dim": int(pipe.transformer.config.joint_attention_dim),
        "guidance_embeds": bool(pipe.transformer.config.guidance_embeds),
        "num_layers": int(pipe.transformer.config.num_layers),
        "scheduler": {
            key: scheduler_config.get(key)
            for key in (
                "shift", "base_shift", "max_shift", "base_image_seq_len",
                "max_image_seq_len", "use_dynamic_shifting", "shift_terminal",
                "time_shift_type", "num_train_timesteps", "invert_sigmas",
                "stochastic_sampling",
            )
        },
    }


def load_transformer_checkpoint(transformer, checkpoint_path, strict_ratio=0.999, verbose=True):
    """Load a full bf16 QwenImageTransformer2DModel checkpoint (.safetensors)."""
    from safetensors.torch import load_file

    state = load_file(checkpoint_path)
    for prefix in ("transformer.", "module.", "model.diffusion_model."):
        if state and all(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items()}
    target_keys = set(transformer.state_dict().keys())
    missing, unexpected = transformer.load_state_dict(state, strict=False)
    total = len(target_keys)
    matched = total - len(missing)
    if verbose:
        print(
            f"[ckpt] {os.path.basename(checkpoint_path)}: matched {matched}/{total}, "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )
    if matched < total * strict_ratio:
        raise RuntimeError(
            f"checkpoint match ratio too low ({matched}/{total}); expected full Qwen-Image transformer weights"
        )
    return missing, unexpected


def save_transformer_checkpoint(transformer, path, gather_zero3=True):
    """Export bf16 transformer weights, streaming one parameter at a time under ZeRO-3."""
    from safetensors.torch import save_file

    partitioned = gather_zero3 and any(hasattr(p, "ds_id") for p in transformer.parameters())
    state = {}
    if not partitioned:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return None
        for key, value in transformer.state_dict().items():
            state[key] = value.detach().to(torch.bfloat16).cpu().contiguous()
    else:
        import deepspeed

        for name, parameter in transformer.named_parameters():
            with deepspeed.zero.GatheredParameters([parameter], modifier_rank=0):
                if torch.distributed.get_rank() == 0:
                    state[name] = parameter.data.detach().to(torch.bfloat16).cpu().contiguous()
        for name, buffer in transformer.named_buffers():
            if torch.distributed.get_rank() == 0:
                state[name] = buffer.detach().to(torch.bfloat16).cpu().contiguous()
        if torch.distributed.get_rank() != 0:
            return None
    tmp = str(path) + ".tmp"
    save_file(state, tmp)
    os.replace(tmp, path)
    return path


def find_latest_checkpoint(ckpt_dir):
    files = glob.glob(os.path.join(ckpt_dir, "step-*.safetensors"))
    if not files:
        return None
    return max(files, key=lambda p: int(os.path.splitext(os.path.basename(p))[0].split("-")[-1]))


# --------------------------------------------------------------------------------------------------
# VAE & online text encoding helpers
# --------------------------------------------------------------------------------------------------

def latent_normalizers(pipe, device, dtype):
    """Return ``(latents_mean, 1 / latents_std)`` shaped for ``(B, C, 1, h, w)``."""
    z_dim = int(pipe.vae.config.z_dim)
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, z_dim, 1, 1, 1).to(device, dtype)
    inverse_std = (1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, z_dim, 1, 1, 1)).to(device, dtype)
    return mean, inverse_std


@torch.no_grad()
def encode_teachers(pipe, pixels, device):
    """Encode ``(M, 3, H, W)`` RGB in [-1, 1] -> ``(M, 16, H/8, W/8)`` fp32 scheduler-space latents."""
    pixels = pixels.to(device=device, dtype=pipe.vae.dtype)
    if pixels.ndim != 4:
        raise ValueError(f"encode_teachers expects (M, 3, H, W), got {tuple(pixels.shape)}")
    latent = pipe.vae.encode(pixels.unsqueeze(2)).latent_dist.mode()
    mean, inverse_std = latent_normalizers(pipe, latent.device, latent.dtype)
    return ((latent - mean) * inverse_std).squeeze(2).float()


def decode_latents(pipe, latents):
    """Differentiably decode ``(B, 16, h, w)`` latents -> ``(B, 3, 8h, 8w)`` RGB in [-1, 1]."""
    vae = pipe.vae
    value = latents.unsqueeze(2).to(device=vae.device, dtype=vae.dtype)
    mean, inverse_std = latent_normalizers(pipe, value.device, value.dtype)
    return vae.decode(value / inverse_std + mean, return_dict=False)[0][:, :3, 0].float()


@torch.no_grad()
def decode_to_pils(pipe, latents):
    decoded = decode_latents(pipe, latents)
    return pipe.image_processor.postprocess(decoded, output_type="pil")


@torch.no_grad()
def encode_prompt_online(pipe, prompt, max_tokens, device):
    """Encode a single prompt with Qwen2.5-VL, matching ``precompute_text_embeds.py`` exactly."""
    embeds, mask = pipe._get_qwen_prompt_embeds([prompt], device)
    length = int(mask[0].sum().item())
    if max_tokens:
        length = min(length, int(max_tokens))
    return embeds[0, :length]
