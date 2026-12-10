"""Prepare the Qwen-Image + Qwen-Image-Lightning 8-step V2.0 base model for DaRo post-training.

What this script does:
1. Downloads ``Qwen-Image-Lightning-8steps-V2.0.safetensors`` from ``lightx2v/Qwen-Image-Lightning``
   into ``--lora-dir`` (skipped if already present; disable network access with ``--no-download``).
2. Folds the LoRA into ``--model-dir``'s transformer in fp32 and writes ``--merged-model-dir``:
   a self-contained diffusers directory containing the merged ``transformer/``, the official
   Lightning 8-step ``scheduler/`` config, and symlinks to the base ``vae/``, ``text_encoder/``,
   ``tokenizer/``, and pipeline metadata.
3. Verifies the merge shape (720 modules, rank 64, alpha 8, scale 0.125) and the official
   8-step sigma schedule ``1, 0.954545, 0.9, 0.833333, 0.75, 0.642857, 0.5, 0.3 -> 0``.
4. With ``--verify`` (requires a GPU), also verifies ``QwenOperator`` (schedule, packing, and
   one Euler step) against a live ``QwenImagePipeline`` call.
"""
import argparse
import copy
import json
import os
import shutil

from qwen_model import (
    EXPECTED_LORA_MODULES, EXPECTED_MERGE_SCALE, LORA_FILENAME, LORA_REPO_ID, NUM_STEPS,
    SAMPLE_SIGMAS, TRUE_CFG_SCALE, build_pipeline, describe_pipeline, ensure_merged_base_model,
    validate_scheduler,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", default="./Qwen-Image",
                   help="local base Qwen/Qwen-Image repository directory")
    p.add_argument("--lora-dir", default="./Qwen-Image-Lightning",
                   help=f"directory to store {LORA_FILENAME}")
    p.add_argument("--lora-file", default="",
                   help="explicit path to a local LoRA .safetensors file (overrides --lora-dir/--lora-filename)")
    p.add_argument("--lora-filename", default=LORA_FILENAME,
                   help="filename inside lightx2v/Qwen-Image-Lightning")
    p.add_argument("--merged-model-dir", default="./Qwen-Image-Combined",
                   help="output directory for the merged base model (passed to train_daro_qwen.py --model-dir)")
    p.add_argument("--download", action=argparse.BooleanOptionalAction, default=True,
                   help="download the Lightning LoRA from Hugging Face Hub if missing (default: on)")
    p.add_argument("--lora-alpha-override", type=float, default=None,
                   help="override LoRA alpha (default: read from adapter tensors)")
    p.add_argument("--allow-unexpected-scale", action="store_true",
                   help="skip the 720-module / scale=0.125 assertion (for custom adapters)")
    p.add_argument("--force", action="store_true",
                   help="remove an existing --merged-model-dir and rebuild from scratch")
    p.add_argument("--verify", action="store_true",
                   help="after merging, run a live pipeline operator check on GPU/CPU")
    p.add_argument("--verify-out", default="",
                   help="optional PNG path to save the --verify sanity-check image")
    return p.parse_args(argv)


def fetch_lora(args):
    if args.lora_file:
        path = os.path.abspath(os.path.expanduser(args.lora_file))
        if not os.path.isfile(path):
            raise SystemExit(f"--lora-file {path} does not exist")
        return path
    directory = os.path.abspath(os.path.expanduser(args.lora_dir))
    path = os.path.join(directory, args.lora_filename)
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        print(f"[lora] found local file: {path} ({os.path.getsize(path) / 2**30:.2f} GiB)")
        return path
    if not args.download:
        raise SystemExit(f"{path} is missing; re-run with --download or pass --lora-file")
    os.makedirs(directory, exist_ok=True)
    from huggingface_hub import hf_hub_download

    print(f"[lora] downloading {LORA_REPO_ID}/{args.lora_filename} -> {directory}")
    fetched = hf_hub_download(repo_id=LORA_REPO_ID, filename=args.lora_filename, local_dir=directory)
    print(f"[lora] downloaded {fetched} ({os.path.getsize(fetched) / 2**30:.2f} GiB)")
    return fetched


def verify_operator(merged_dir, steps=NUM_STEPS, height=1024, width=1024, out_png=""):
    """Verify QwenOperator schedule, packing, and Euler step against live QwenImagePipeline."""
    import torch
    from qwen_rollout import (
        image_shapes_for, latent_grid_size, pack_latents, rollout_sigmas,
        solver_step, transformer_forward, unpack_latents,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = build_pipeline(merged_dir, torch_dtype=torch.bfloat16)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    print("[verify] pipeline:", json.dumps(describe_pipeline(pipe)))

    validate_scheduler(pipe.scheduler, num_steps=steps)
    trainer_grid = rollout_sigmas(pipe, steps, height, width, device)
    with torch.no_grad():
        image = pipe(
            prompt="A red ceramic cube on a wooden table, soft natural studio light.",
            height=height, width=width, num_inference_steps=steps,
            true_cfg_scale=TRUE_CFG_SCALE,
            generator=torch.Generator(device="cpu").manual_seed(0),
        ).images[0]
    if out_png:
        image.save(out_png)
        print(f"[verify] wrote {out_png}")

    pipeline_grid = [float(s) for s in pipe.scheduler.sigmas]
    left = [s for s in trainer_grid if s != 0.0]
    right = [s for s in pipeline_grid if s != 0.0]
    if len(left) != len(right) or max(abs(a - b) for a, b in zip(left, right)) >= 1e-5:
        raise RuntimeError(f"schedule mismatch: trainer={trainer_grid} vs pipeline={pipeline_grid}")

    latent_h, latent_w = latent_grid_size(pipe, height, width)
    channels = pipe.transformer.config.in_channels // 4
    grid = torch.randn(2, channels, latent_h, latent_w, device=device)
    ours = pack_latents(grid)
    theirs = pipe._pack_latents(grid, 2, channels, latent_h, latent_w)
    back = unpack_latents(ours, latent_h, latent_w)
    theirs_back = pipe._unpack_latents(ours, height, width, pipe.vae_scale_factor).squeeze(2)
    pack_err = max(
        (ours - theirs).abs().max().item(),
        (back - grid).abs().max().item(),
        (back - theirs_back).abs().max().item(),
    )
    if pack_err >= 1e-6:
        raise RuntimeError(f"packing mismatch: max error {pack_err:.3e}")

    with torch.no_grad():
        prompt_embeds, prompt_mask = pipe.encode_prompt(
            prompt=["A red ceramic cube on a wooden table, soft natural studio light."],
            device=device, max_sequence_length=512,
        )
        if prompt_mask is None:
            prompt_mask = torch.ones(prompt_embeds.shape[:2], device=device, dtype=torch.long)
        latents_packed = torch.randn(
            (1, (latent_h // 2) * (latent_w // 2), channels * 4), device=device, dtype=torch.bfloat16
        )
        sigma, sigma_next = trainer_grid[0], trainer_grid[1]
        img_shapes = image_shapes_for(pipe, height, width, 1)
        velocity = transformer_forward(pipe.transformer, latents_packed, sigma, prompt_embeds, prompt_mask, img_shapes)
        ours_next = solver_step(
            unpack_latents(latents_packed.float(), latent_h, latent_w),
            unpack_latents(velocity, latent_h, latent_w), sigma, sigma_next,
        )
        sched = copy.deepcopy(pipe.scheduler)
        sched._step_index = None
        sched._begin_index = None
        sched.set_begin_index(0)
        theirs_packed = sched.step(velocity.to(latents_packed.dtype), sched.timesteps[0], latents_packed, return_dict=False)[0]
        theirs_next = unpack_latents(theirs_packed.float(), latent_h, latent_w)
        step_err = (ours_next - theirs_next).abs().max().item()
    if step_err >= 2e-2:
        raise RuntimeError(f"Euler step mismatch: max error {step_err:.3e}")
    print(f"[verify] MATCH: schedule, lightning, packing ({pack_err:.2e}), step ({step_err:.2e})")


def main(argv=None):
    args = parse_args(argv)
    lora_path = fetch_lora(args)
    merged = os.path.abspath(os.path.expanduser(args.merged_model_dir))
    if args.force and os.path.isdir(merged):
        print(f"[merge] --force: removing {merged}")
        shutil.rmtree(merged)
    expected_modules = None if args.allow_unexpected_scale else EXPECTED_LORA_MODULES
    expected_scale = None if args.allow_unexpected_scale else EXPECTED_MERGE_SCALE
    out = ensure_merged_base_model(
        args.model_dir, lora_path, merged,
        alpha_override=args.lora_alpha_override,
        expected_modules=expected_modules,
        expected_scale=expected_scale,
    )
    with open(os.path.join(out, "merge_info.json"), encoding="utf-8") as handle:
        report = json.load(handle)["report"]
    print(f"[merge] ready: {out}")
    print(
        f"[merge]   modules={report['modules']}  ranks={report['ranks']}  "
        f"scales={report['scales']}  alpha_in_file={report['alpha_in_file']}"
    )
    print(f"[merge]   {NUM_STEPS}-step sigmas: " + " ".join(f"{s:.6g}" for s in SAMPLE_SIGMAS) + " -> 0")
    if args.verify:
        verify_operator(out, steps=NUM_STEPS, out_png=args.verify_out)


if __name__ == "__main__":
    main()
