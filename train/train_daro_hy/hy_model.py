"""HunyuanImage-3.0-Instruct-Distil model loading, trainable parameter selection, MasterAdamW, and VAE helpers.

* Model sharding: each process holds one full bf16 model copy distributed across its visible GPUs
  via ``device_map="sequential"`` with a per-GPU weight budget (``max_memory_gib``), leaving headroom
  for optimizer state, activations, VAE, and DINOv2 Observer.
* Trainable parameters (~2.6B): attention, shared MLP, layer norms, and image in/out modules
  (``patch_embed``, ``final_layer``, timestep/guidance embedders). Routed MoE experts, MoE routers,
  text embeddings / LM head, VAE, and ViT stay frozen.
* ``MasterAdamW``: maintains fp32 master weights in flat per-device buffers, accumulates bf16
  gradients directly into fp32 via post-accumulate hooks, averages across model copies, clips,
  steps AdamW, and writes updated bf16 weights back to the model.
* Differentiable VAE decoding: re-implements ``Decoder.forward`` without ``torch.no_grad()`` and
  supports block-level gradient checkpointing, verified against ``vae.decoder`` at start-up.
"""
import contextlib
import inspect
import json
import math
import os
import tempfile
import time
import types
from pathlib import Path

import torch
import torch.distributed as dist

IMAGE_MODULES = (
    "patch_embed.", "final_layer.", "time_embed.", "time_embed_2.",
    "timestep_emb.", "timestep_r_emb.", "guidance_emb.",
)
LAYER_TRAINABLE = ("self_attn.", "mlp.shared_mlp.", "input_layernorm.", "post_attention_layernorm.")
LAYER_FROZEN = ("mlp.experts.", "mlp.gate.")

TOKENIZER_PROBE = (
    "You are an advanced multimodal model.\n\n"
    "User: A red cat sitting on a wooden table, golden light, 35mm photo.\n\n"
    "Assistant: "
)

LOOP_CALLS = [0]  # counter incremented by each patched MoE forward


# --------------------------------------------------------------------------------------------------
# utilities & remote-code compatibility
# --------------------------------------------------------------------------------------------------

def autocast(device, dtype):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def remote_module(model):
    import sys
    return sys.modules[type(model).__module__]


def reso_group(model):
    processor = model.image_processor
    return getattr(processor, "vae_reso_group", None) or processor.reso_group


def bucket_list(model):
    """Return [(w, h)] of the model's native generation buckets."""
    return [(int(r.w), int(r.h)) for r in reso_group(model).data]


def loadable_dir(model_dir, link_root=None):
    """Ensure the model directory basename contains no dots (required by trust_remote_code imports)."""
    model_dir = os.path.abspath(os.path.expanduser(model_dir)).rstrip("/")
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        raise FileNotFoundError(f"{model_dir}/config.json not found")
    name = os.path.basename(model_dir)
    if "." not in name:
        return model_dir
    root = link_root or os.path.join(tempfile.gettempdir(), f"hunyuan3_links_{os.getuid()}")
    os.makedirs(root, exist_ok=True)
    link = os.path.join(root, name.replace(".", "_"))
    try:
        os.symlink(model_dir, link)
    except FileExistsError:
        pass
    if os.path.realpath(link) != os.path.realpath(model_dir):
        raise RuntimeError(f"{link} exists and does not point to {model_dir}; remove it or pass --link-root")
    return link


def check_remote_code(model):
    params = inspect.signature(model.forward).parameters
    needed = ("rope_image_info", "timesteps", "timesteps_r", "guidance", "guidance_index", "first_step")
    missing = [name for name in needed if name not in params]
    if missing:
        raise RuntimeError(
            f"{type(model).__module__}.forward is missing {missing}: expected HunyuanImage-3.0-Instruct-Distil code"
        )
    if not (model.config.cfg_distilled and model.config.use_meanflow):
        raise RuntimeError(
            "Expected a CFG-distilled MeanFlow checkpoint "
            f"(cfg_distilled={model.config.cfg_distilled}, use_meanflow={model.config.use_meanflow})"
        )


def ensure_model_version(model, logger=None):
    if getattr(model.config, "model_version", None) is None:
        model.config.model_version = "HunyuanImage-3.0-Instruct"
        if logger:
            logger.info("config.model_version unset; defaulted to 'HunyuanImage-3.0-Instruct'")


def fix_tokenizer(model, path, logger=None):
    """Verify the loaded tokenizer against tokenizer.json and rebuild if transformers >= 5 altered it."""
    from tokenizers import Tokenizer
    import transformers

    file = os.path.join(path, "tokenizer.json")
    if not os.path.isfile(file):
        raise FileNotFoundError(f"{file} not found: cannot verify tokenizer")
    want = Tokenizer.from_file(file).encode(TOKENIZER_PROBE, add_special_tokens=False).ids
    got = model.tokenizer.encode(TOKENIZER_PROBE, add_special_tokens=False)
    if got != want:
        if logger:
            logger.info("rebuilding tokenizer from tokenizer.json for transformers %s (%d -> %d probe tokens)",
                        transformers.__version__, len(got), len(want))
        broken = model.tokenizer
        model._tokenizer = type(broken).from_pretrained(
            path, model_version=model.config.model_version,
            tokenizer_object=Tokenizer.from_file(file),
        )
        got = model.tokenizer.encode(TOKENIZER_PROBE, add_special_tokens=False)
        if got != want:
            raise RuntimeError(f"tokenizer still differs from tokenizer.json ({len(got)} vs {len(want)} tokens)")
        specials = [
            "<|startoftext|>", "<|endoftext|>", "<boi>", "<eoi>", "<img>", "<timestep>", "<guidance>",
            "<timestep_r>", "<answer>", "</answer>", "<img_size_1024>", "<img_ratio_0>", "<img_ratio_36>",
        ]
        before = broken.convert_tokens_to_ids(specials)
        after = model.tokenizer.convert_tokens_to_ids(specials)
        if before != after or len(broken) != len(model.tokenizer):
            raise RuntimeError(f"special-token ids changed when rebuilding tokenizer: {before} -> {after}")
    text = model.tokenizer.decode(got)
    if text != TOKENIZER_PROBE:
        raise RuntimeError(f"tokenizer round-trip failed: {text!r}")
    return len(got)


def load_tokenizer(model, path, logger=None):
    ensure_model_version(model, logger)
    model.load_tokenizer(path)
    return fix_tokenizer(model, path, logger)


# --------------------------------------------------------------------------------------------------
# MoE loop & gradient checkpointing
# --------------------------------------------------------------------------------------------------

def patch_moe_loop(hy, model=None):
    """Replace HunyuanMoE.forward with a memory-efficient per-expert gather loop."""
    moe = hy.HunyuanMoE

    def forward(self, hidden_states):
        LOOP_CALLS[0] += 1
        if hidden_states.is_cuda:
            torch.cuda.set_device(hidden_states.device.index)
        bsz, seq_len, hidden = hidden_states.shape
        shared = self.shared_mlp(hidden_states) if self.config.use_mixed_mlp_moe else None
        with torch.autocast(hidden_states.device.type, enabled=False):
            weights, experts = self.gate(hidden_states, topk_impl="easy")
        flat = hidden_states.reshape(-1, hidden)
        out = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)
        for index in range(self.num_experts):
            token, slot = torch.where(experts == index)
            if token.numel() == 0:
                continue
            y = self.experts[index](flat[token].unsqueeze(0)).squeeze(0)
            out.index_add_(0, token, y.float() * weights[token, slot].unsqueeze(-1).float())
        out = out.to(hidden_states.dtype).view(bsz, seq_len, hidden)
        return out + shared if shared is not None else out

    moe.forward = forward
    patched = 0
    for module in (model.modules() if model is not None else ()):
        if isinstance(module, moe):
            bound = types.MethodType(forward, module)
            if hasattr(module, "_old_forward"):
                module._old_forward = bound
            else:
                module.forward = bound
            patched += 1
    return patched


def _expert_contribution(expert, x, weight):
    return expert(x.unsqueeze(0)).squeeze(0).float() * weight.unsqueeze(-1).float()


def enable_moe_expert_checkpointing(model, hy):
    """Wrap each routed expert forward inside the MoE loop with non-reentrant checkpointing."""
    from torch.utils.checkpoint import checkpoint

    def forward(self, hidden_states):
        LOOP_CALLS[0] += 1
        if hidden_states.is_cuda:
            torch.cuda.set_device(hidden_states.device.index)
        bsz, seq_len, hidden = hidden_states.shape
        shared = self.shared_mlp(hidden_states) if self.config.use_mixed_mlp_moe else None
        with torch.autocast(hidden_states.device.type, enabled=False):
            weights, experts = self.gate(hidden_states, topk_impl="easy")
        flat = hidden_states.reshape(-1, hidden)
        out = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)
        grad = torch.is_grad_enabled()
        for index in range(self.num_experts):
            token, slot = torch.where(experts == index)
            if token.numel() == 0:
                continue
            inputs = (self.experts[index], flat[token], weights[token, slot])
            if grad:
                y = checkpoint(_expert_contribution, *inputs, use_reentrant=False)
            else:
                y = _expert_contribution(*inputs)
            out.index_add_(0, token, y)
        out = out.to(hidden_states.dtype).view(bsz, seq_len, hidden)
        return out + shared if shared is not None else out

    patched = 0
    for module in model.modules():
        if isinstance(module, hy.HunyuanMoE):
            bound = types.MethodType(forward, module)
            if hasattr(module, "_old_forward"):
                module._old_forward = bound
            else:
                module.forward = bound
            patched += 1
    return patched


def enable_layer_checkpointing(model):
    """Wrap every decoder layer in non-reentrant ``torch.utils.checkpoint`` when grad is enabled."""
    from torch.utils.checkpoint import checkpoint

    count = 0
    for layer in model.model.layers:
        inner = layer._old_forward if hasattr(layer, "_old_forward") else layer.forward

        def wrapped(*args, __inner=inner, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(__inner, *args, use_reentrant=False, **kwargs)
            return __inner(*args, **kwargs)

        if hasattr(layer, "_old_forward"):
            layer._old_forward = wrapped
        else:
            layer.forward = wrapped
        count += 1
    return count


# --------------------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------------------

def load_student(model_dir, max_memory_gib=50, link_root=None, logger=None, device_map="sequential"):
    """Load HunyuanImage-3.0-Instruct-Distil across this process's visible GPUs without CPU offload."""
    from transformers import AutoModelForCausalLM

    path = loadable_dir(model_dir, link_root)
    gpus = torch.cuda.device_count()
    if gpus == 0:
        raise RuntimeError("no CUDA GPU visible")
    started = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        path,
        attn_implementation="sdpa",
        trust_remote_code=True,
        torch_dtype="auto",
        device_map=device_map,
        max_memory={i: f"{int(max_memory_gib)}GiB" for i in range(gpus)},
        moe_impl="eager",
    )
    offloaded = sorted({str(v) for v in (getattr(model, "hf_device_map", None) or {}).values()}
                       & {"cpu", "disk", "meta"})
    if offloaded:
        raise RuntimeError(
            f"part of the model was offloaded to {offloaded}: allocate more GPUs per copy or raise --max-memory-gib"
        )
    model, hy = prepare_loaded(model, path, logger)
    if logger:
        logger.info("loaded %s in %.0fs on %d GPU(s); weights per GPU (GiB): %s", path,
                    time.time() - started, gpus,
                    " ".join(f"{torch.cuda.memory_allocated(i) / 2**30:.1f}" for i in range(gpus)))
    return model, hy, path


def prepare_loaded(model, path, logger=None):
    load_tokenizer(model, path, logger)
    model.eval()
    check_remote_code(model)
    hy = remote_module(model)
    if not hasattr(model, "post_token_len"):
        model.post_token_len = None
    patch_moe_loop(hy, model)
    return model, hy


def device_map_signature(model):
    mapping = getattr(model, "hf_device_map", None) or {}
    return json.dumps(sorted((str(k), str(v)) for k, v in mapping.items()))


# --------------------------------------------------------------------------------------------------
# trainable parameters & MasterAdamW
# --------------------------------------------------------------------------------------------------

def is_trainable(name):
    if name.startswith("model.layers."):
        rest = name.split(".", 3)[3]
        if rest.startswith(LAYER_FROZEN):
            return False
        return rest.startswith(LAYER_TRAINABLE)
    return name.startswith(IMAGE_MODULES)


def select_trainable(model):
    """Freeze all parameters, enable gradients on the trainable subset, and return [(name, param)]."""
    named = []
    for name, param in model.named_parameters():
        param.requires_grad_(False)
        if is_trainable(name):
            named.append((name, param))
    for _, param in named:
        param.requires_grad_(True)
    if not named:
        raise RuntimeError("no trainable parameters selected")
    return named


def trainable_group(name):
    if name.startswith("model.layers."):
        key = name.split(".", 3)[3].split(".")[0]
        return "mlp.shared_mlp" if key == "mlp" else key
    return name.split(".")[0]


def describe_trainable(model, named):
    total = sum(p.numel() for p in model.parameters())
    groups = {}
    for name, param in named:
        key = trainable_group(name)
        groups[key] = groups.get(key, 0) + param.numel()
    trained = sum(p.numel() for _, p in named)
    return trained, total, {k: v for k, v in sorted(groups.items())}


class MasterAdamW:
    """fp32 master weights + AdamW for bf16 parameters sharded across multiple GPUs."""

    STAGING = 1 << 28  # fp32 elements (~1 GiB) per all-reduce chunk staged on local GPU 0

    def __init__(self, named, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, max_grad_norm=1.0,
                 group=None):
        self.names = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.max_grad_norm = float(max_grad_norm)
        self.group = group
        self.buckets, self.where = [], {}
        by_device = {}
        for name, param in named:
            by_device.setdefault(str(param.device), []).append((name, param))
        for device in sorted(by_device):
            items = by_device[device]
            numel = sum(p.numel() for _, p in items)
            master = torch.empty(numel, dtype=torch.float32, device=items[0][1].device)
            grad = torch.zeros_like(master)
            offset = 0
            for name, param in items:
                n = param.numel()
                master[offset:offset + n].copy_(param.detach().reshape(-1).float())
                self.where[name] = (len(self.buckets), offset, n)
                offset += n
            self.buckets.append(dict(device=device, items=items, master=torch.nn.Parameter(master), grad=grad))
        for bucket in self.buckets:
            bucket["master"].grad = bucket["grad"]
        self.optimizer = torch.optim.AdamW(
            [b["master"] for b in self.buckets], lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )
        self.hooks = [param.register_post_accumulate_grad_hook(self._hook(name)) for name, param in named]

    def _hook(self, name):
        index, offset, n = self.where[name]
        grad = self.buckets[index]["grad"]

        def hook(param):
            if param.grad is not None:
                grad[offset:offset + n].add_(param.grad.reshape(-1).float())
                param.grad = None
        return hook

    def numel(self):
        return sum(b["master"].numel() for b in self.buckets)

    def zero_grad(self):
        for bucket in self.buckets:
            bucket["grad"].zero_()

    @torch.no_grad()
    def average(self, world):
        home = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        if home.type == "cuda":
            torch.cuda.set_device(home)
        staging = None
        for bucket in self.buckets:
            grad = bucket["grad"]
            if grad.device == home:
                dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=self.group)
            else:
                if staging is None:
                    staging = torch.empty(
                        min(self.STAGING, max(b["grad"].numel() for b in self.buckets)),
                        dtype=torch.float32, device=home,
                    )
                for start in range(0, grad.numel(), self.STAGING):
                    part = grad[start:start + self.STAGING]
                    buffer = staging[:part.numel()]
                    buffer.copy_(part)
                    dist.all_reduce(buffer, op=dist.ReduceOp.SUM, group=self.group)
                    part.copy_(buffer)
            grad.div_(world)
        del staging

    @torch.no_grad()
    def step(self):
        """Average gradients across model copies, clip, step AdamW, and cast back to bf16."""
        world = dist.get_world_size(self.group) if dist.is_initialized() else 1
        if world > 1:
            self.average(world)
        norm = math.sqrt(sum(float(torch.linalg.vector_norm(b["grad"])) ** 2 for b in self.buckets))
        self.last_group_norms = self.group_norms()
        if not math.isfinite(norm):
            self.zero_grad()
            raise FloatingPointError(f"non-finite gradient norm {norm}")
        if self.max_grad_norm > 0 and norm > self.max_grad_norm:
            scale = self.max_grad_norm / (norm + 1e-6)
            for bucket in self.buckets:
                bucket["grad"].mul_(scale)
        self.optimizer.step()
        self.zero_grad()
        self.write_back()
        return norm

    @torch.no_grad()
    def group_norms(self):
        squares = {}
        for bucket in self.buckets:
            grad, offset = bucket["grad"], 0
            parts = {}
            for name, param in bucket["items"]:
                n = param.numel()
                key = trainable_group(name)
                value = grad[offset:offset + n].square().sum()
                parts[key] = parts[key] + value if key in parts else value
                offset += n
            for key, value in parts.items():
                squares[key] = squares.get(key, 0.0) + float(value)
        return {key: math.sqrt(value) for key, value in sorted(squares.items())}

    @torch.no_grad()
    def write_back(self):
        for bucket in self.buckets:
            master, offset = bucket["master"], 0
            for _, param in bucket["items"]:
                n = param.numel()
                param.copy_(master[offset:offset + n].view_as(param).to(param.dtype))
                offset += n

    def state_dict(self):
        return dict(
            names=self.names,
            masters=[b["master"].detach().cpu() for b in self.buckets],
            optimizer=self.optimizer.state_dict(),
        )

    def load_state_dict(self, state):
        if state["names"] != self.names:
            raise ValueError("trainable parameter list differs from saved optimizer state")
        with torch.no_grad():
            for bucket, master in zip(self.buckets, state["masters"]):
                bucket["master"].copy_(master.to(bucket["master"].device))
        self.optimizer.load_state_dict(state["optimizer"])
        self.write_back()

    def load_weights(self, tensors):
        missing = [n for n in self.names if n not in tensors]
        if missing:
            raise KeyError(f"{len(missing)} trainable tensors missing from checkpoint, e.g. {missing[:3]}")
        with torch.no_grad():
            for name in self.names:
                index, offset, n = self.where[name]
                master = self.buckets[index]["master"]
                master[offset:offset + n].copy_(tensors[name].reshape(-1).to(master.device, torch.float32))
        self.write_back()


# --------------------------------------------------------------------------------------------------
# checkpoint I/O
# --------------------------------------------------------------------------------------------------

def save_trainable(named, path, metadata=None):
    """Export bf16 trainable weights as a safetensors overlay (compatible with infer_daro.py)."""
    from safetensors.torch import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {name: param.detach().to("cpu", torch.bfloat16).contiguous() for name, param in named}
    temporary = path.with_name(path.name + ".tmp")
    save_file(tensors, str(temporary), metadata={k: str(v) for k, v in (metadata or {}).items()})
    os.replace(temporary, path)
    return path


def read_trainable(path):
    from safetensors.torch import load_file
    return load_file(str(path))


def apply_trainable(model, tensors):
    """Overlay saved trainable safetensors onto a loaded base model."""
    params = dict(model.named_parameters())
    unknown = [n for n in tensors if n not in params]
    if unknown:
        raise KeyError(f"checkpoint tensors not found in model: {unknown[:3]}")
    with torch.no_grad():
        for name, value in tensors.items():
            params[name].copy_(value.to(params[name].device, params[name].dtype))
    return len(tensors)


# --------------------------------------------------------------------------------------------------
# VAE encoding & differentiable decoding
# --------------------------------------------------------------------------------------------------

def vae_device(model):
    return next(model.vae.parameters()).device


def vae_autocast_dtype(model):
    return getattr(model, "vae_autocast_dtype", torch.float16)


@torch.no_grad()
def encode_teachers(model, pixels):
    """Encode ``(M, 3, H, W)`` RGB in [-1, 1] -> ``(M, 32, H/16, W/16)`` fp32 latents."""
    vae, device = model.vae, vae_device(model)
    config = vae.config
    out = []
    for row in pixels:
        x = row[None, :, None].to(device=device, dtype=torch.float32)
        with autocast(device, vae_autocast_dtype(model)):
            result = vae.encode(x)
            if isinstance(result, torch.Tensor):
                latent = result
            else:
                posterior = result.latent_dist
                latent = posterior.mode() if hasattr(posterior, "mode") else posterior.mean
        latent = latent.float()
        if getattr(config, "shift_factor", None):
            latent = latent - config.shift_factor
        if getattr(config, "scaling_factor", None):
            latent = latent * config.scaling_factor
        if latent.shape[2] != 1:
            raise RuntimeError(f"encoded {latent.shape[2]} latent frames for one image")
        out.append(latent.squeeze(2))
    return torch.cat(out, 0)


def decoder_forward(decoder, z, checkpoint_blocks=False):
    """Differentiable ``Decoder.forward`` with optional per-block gradient checkpointing."""
    from torch.utils.checkpoint import checkpoint

    def run(fn, h):
        if checkpoint_blocks and torch.is_grad_enabled():
            return checkpoint(fn, h, use_reentrant=False)
        return fn(h)

    def tail(h):
        h = decoder.norm_out(h)
        h = h * torch.sigmoid(h)
        return decoder.conv_out(h)

    repeats = decoder.block_out_channels[0] // decoder.z_channels
    h = decoder.conv_in(z) + z.repeat_interleave(repeats=repeats, dim=1)
    h = run(decoder.mid.block_1, h)
    h = run(decoder.mid.attn_1, h)
    h = run(decoder.mid.block_2, h)
    for i_level in range(len(decoder.block_out_channels)):
        for i_block in range(decoder.num_res_blocks + 1):
            h = run(decoder.up[i_level].block[i_block], h)
        if hasattr(decoder.up[i_level], "upsample"):
            h = run(decoder.up[i_level].upsample, h)
    return run(tail, h)


def decode_latents(model, latents, dtype=None, checkpoint_blocks=False):
    """Differentiably decode ``(B, 32, h, w)`` latents -> ``(B, 3, 16h, 16w)`` RGB in ~[-1, 1]."""
    vae, device = model.vae, vae_device(model)
    config = vae.config
    z = latents.to(device)
    if getattr(config, "scaling_factor", None):
        z = z / config.scaling_factor
    if getattr(config, "shift_factor", None):
        z = z + config.shift_factor
    z = z.float().unsqueeze(2)
    with autocast(device, dtype or vae_autocast_dtype(model)):
        image = decoder_forward(vae.decoder, z, checkpoint_blocks)
    return image[:, :, -1].float()


@torch.no_grad()
def check_vae_decode(model, size=8, seed=0, dtype=None):
    """Verify differentiable ``decode_latents`` against ``vae.decoder``."""
    vae, device = model.vae, vae_device(model)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn((1, int(vae.config.latent_channels), size, size), generator=generator).to(device)
    ours = decode_latents(model, latents, dtype)
    z = (latents / vae.config.scaling_factor).float().unsqueeze(2)
    with autocast(device, vae_autocast_dtype(model)):
        theirs = vae.decoder(z)
    theirs = theirs[:, :, -1].float()
    return float((ours - theirs).abs().max()), float(theirs.abs().max())


@torch.no_grad()
def decode_to_pils(model, latents):
    image = decode_latents(model, latents)
    return model.pipeline.image_processor.postprocess(
        image, output_type="pil", do_denormalize=[True] * image.shape[0]
    )
