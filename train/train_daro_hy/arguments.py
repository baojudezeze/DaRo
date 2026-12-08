"""Hyperparameters and CLI argument parsing for DaRo post-training of HunyuanImage-3.0-Instruct-Distil."""
import argparse
import math

OFFICIAL_STEPS = 8  # generation_config.diff_infer_steps (verified at start-up)
ROLLOUT_MODES = {
    "1x1": (1, 1),
    "4x1": (4, 1),
    "4x4": (4, 4),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # --- model ----------------------------------------------------------------------------------
    p.add_argument("--model-dir", default="./HunyuanImage-3-Instruct-Distil",
                   help="path to local HunyuanImage-3.0-Instruct-Distil checkpoint directory")
    p.add_argument("--link-root", default=None,
                   help="directory for dot-free symlink if --model-dir contains dots (default: system temp)")
    p.add_argument("--max-memory-gib", type=int, default=50,
                   help="sequential model-weight budget in GiB per GPU, leaving headroom for training")
    p.add_argument("--system-prompt", default="None", choices=["None", "en_unified"],
                   help="None: no system prompt (default); en_unified: official release default")
    p.add_argument("--init-checkpoint", default="",
                   help="optional trainable weights (.safetensors) to initialize from")
    p.add_argument("--no-gradient-checkpointing", action="store_true",
                   help="disable per-layer gradient checkpointing")
    p.add_argument("--moe-checkpointing", action=argparse.BooleanOptionalAction, default=True,
                   help="checkpoint every routed expert inside the MoE loop to reduce activation memory")

    # --- data -----------------------------------------------------------------------------------
    p.add_argument("--data-jsonl", nargs="+", default=["./data/train.jsonl"],
                   help="one or more training JSONL files (each line: {'prompt': ..., 'image' or 'teacher_images': ...})")
    p.add_argument("--image-root", default="",
                   help="optional root directory for resolving relative image paths in JSONL")
    p.add_argument("--image-cache-dir", default="",
                   help="optional local cache directory for remote URL images")
    p.add_argument("--extra-image-cache-dirs", nargs="*", default=[],
                   help="optional additional read-only URL cache directories")
    p.add_argument("--download", action=argparse.BooleanOptionalAction, default=False,
                   help="allow downloading missing URL images into --image-cache-dir")
    p.add_argument("--url-timeout", type=float, default=20.0)
    p.add_argument("--url-retries", type=int, default=2)
    p.add_argument("--prefetch", type=int, default=8)
    p.add_argument("--prefetch-threads", type=int, default=4)
    p.add_argument("--max-upscale", type=float, default=1.0,
                   help="largest cover scale allowed when fitting an image to its bucket (1.0 = never upscale)")

    # --- rollout / optimization -----------------------------------------------------------------
    p.add_argument("--rollout-mode", default="1x1", choices=tuple(ROLLOUT_MODES),
                   help="student x teacher pairing per prompt: 1x1 (default), 4x1, or 4x4")
    p.add_argument("--prompts-per-rank", type=int, default=1,
                   help="prompts per model copy per optimizer update")
    p.add_argument("--max-train-steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.999)
    p.add_argument("--adam-eps", type=float, default=1e-8)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)

    # --- observer (distribution corridor) -------------------------------------------------------
    p.add_argument("--dino-model", default="facebook/dinov2-base",
                   help="local path or Hugging Face repo ID for the frozen DINOv2 Observer")
    p.add_argument("--dino-layer", type=int, default=6,
                   help="DINOv2 transformer block index used for patch-token extraction")
    p.add_argument("--crop-px", type=int, default=0,
                   help="0 = whole-image decoding (default); positive = random window size in pixels")
    p.add_argument("--decode-tile-px", type=int, default=0,
                   help="optional VAE tile size in whole-image mode; 0 decodes the full latent at once")
    p.add_argument("--crops-per-image", type=int, default=2,
                   help="number of random windows per student image (only used when --crop-px > 0)")
    p.add_argument("--teacher-crops-per-image", type=int, default=0,
                   help="number of random windows per teacher image (0 = --crops-per-image)")
    p.add_argument("--crop-margin", type=int, default=4,
                   help="latent border margin for tiled or windowed VAE decoding")
    p.add_argument("--pixel-max-tokens", type=int, default=0,
                   help="maximum patch tokens per side for Energy Distance (0 = use all tokens)")
    p.add_argument("--pixel-chunk", type=int, default=512,
                   help="row chunk size for memory-efficient Energy Distance")
    p.add_argument("--level-weights", type=float, nargs="+", default=None,
                   help=f"per-level loss weights ({OFFICIAL_STEPS} nonnegative floats; default: all 1.0)")
    p.add_argument("--calib-conditions", type=int, default=2,
                   help="number of prompts per copy used for pre-training normalizer calibration")

    # --- checkpoints / optional benchmark -------------------------------------------------------
    p.add_argument("--output-dir", default="./outputs/daro_hy")
    p.add_argument("--checkpointing-steps", type=int, default=100)
    p.add_argument("--checkpoints-total-limit", type=int, default=0,
                   help="keep only the newest N checkpoints (0 = keep all)")
    p.add_argument("--save-training-state", action="store_true",
                   help="also save fp32 masters + AdamW state (newest only) for exact resume")
    p.add_argument("--benchmark-dir", default="",
                   help="optional benchmark directory containing manifest.json for periodic evaluation")
    p.add_argument("--benchmark-every", type=int, default=0,
                   help="evaluate benchmark every N steps (0 = disabled)")
    p.add_argument("--benchmark-samples", type=int, default=50)
    p.add_argument("--benchmark-holdout", action=argparse.BooleanOptionalAction, default=True,
                   help="exclude benchmark prompts from the training set when --benchmark-dir is set")
    p.add_argument("--skip-initial-benchmark", action="store_true")
    p.add_argument("--closeness-model", default="",
                   help="DINO model for benchmark closeness metric (default: --dino-model)")
    p.add_argument("--closeness-layers", type=int, nargs="*", default=[6, 9])
    p.add_argument("--dist-timeout-minutes", type=float, default=360.0)

    a = p.parse_args(argv)
    a.students_per_prompt, a.teachers_per_prompt = ROLLOUT_MODES[a.rollout_mode]
    if not a.closeness_model:
        a.closeness_model = a.dino_model
    if a.level_weights is None:
        a.level_weights = [1.0] * OFFICIAL_STEPS
    if len(a.level_weights) != OFFICIAL_STEPS:
        p.error(f"--level-weights needs {OFFICIAL_STEPS} values (one per rollout step)")
    if any(w < 0 for w in a.level_weights):
        p.error("--level-weights must be nonnegative")
    for name in ("max_train_steps", "prompts_per_rank", "checkpointing_steps", "crops_per_image",
                 "dino_layer", "calib_conditions", "max_memory_gib", "pixel_chunk"):
        if getattr(a, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("lr", "adam_eps", "dist_timeout_minutes", "max_upscale"):
        if not math.isfinite(getattr(a, name)) or getattr(a, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be finite and positive")
    for name in ("benchmark_every", "benchmark_samples", "checkpoints_total_limit", "crop_margin",
                 "crop_px", "decode_tile_px", "pixel_max_tokens", "teacher_crops_per_image", "prefetch",
                 "prefetch_threads", "max_grad_norm", "weight_decay"):
        if getattr(a, name) < 0:
            p.error(f"--{name.replace('_', '-')} must be nonnegative")
    if a.crop_px and a.decode_tile_px:
        p.error("--decode-tile-px requires --crop-px 0")
    if a.pixel_max_tokens == 1:
        p.error("--pixel-max-tokens must be 0 or at least 2 for energy distance")
    return a
