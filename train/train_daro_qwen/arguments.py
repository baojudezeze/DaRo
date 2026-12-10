"""Hyperparameters and CLI argument parsing for DaRo post-training of Qwen-Image (Lightning 8-step)."""
import argparse
import math

OFFICIAL_STEPS = 8
ROLLOUT_MODES = {
    "1x1": (1, 1),
    "4x1": (4, 1),
    "4x4": (4, 4),
}

DEFAULT_MAX_PIXELS = 1536 * 1024  # 1,572,864 px (~6,144 packed tokens)
DEFAULT_MIN_PIXELS = 1024 * 768   # 786,432 px (smaller images skipped in native mode)
DEFAULT_MAX_ASPECT = 2.5


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # --- model ----------------------------------------------------------------------------------
    p.add_argument("--model-dir", default="./Qwen-Image-Combined",
                   help="path to Qwen-Image directory with Lightning 8-step V2.0 LoRA merged "
                        "(build via prepare_base_model.py)")
    p.add_argument("--init-checkpoint", default="",
                   help="optional transformer weights (.safetensors) to initialize from (new optimizer)")
    p.add_argument("--resume", default="",
                   help="optional DeepSpeed training_state directory to resume from")
    p.add_argument("--check-lightning-schedule", action=argparse.BooleanOptionalAction, default=True,
                   help="verify that --model-dir uses the official Qwen-Image-Lightning 8-step scheduler")
    p.add_argument("--no-gradient-checkpointing", action="store_true",
                   help="disable transformer gradient checkpointing (increases VRAM usage significantly)")

    # --- data & text conditioning ---------------------------------------------------------------
    p.add_argument("--data-jsonl", nargs="+", default=["./data/train.jsonl"],
                   help="one or more training JSONL files (each line: {'prompt': ..., 'image' or 'teacher_images': ...})")
    p.add_argument("--image-root", default="",
                   help="optional root directory for resolving relative image paths in JSONL")
    p.add_argument("--canvas", choices=["native", "bucket"], default="native",
                   help="native (default): preserve aspect ratio, downscale above --max-pixels, "
                        "center-crop to 16px multiples, never upscale; bucket: cover-resize to nearest ~1.5MP bucket")
    p.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS,
                   help="native canvas: images above this pixel count are downscaled with Lanczos")
    p.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS,
                   help="native canvas: images below this pixel count are skipped (0 = no minimum)")
    p.add_argument("--max-aspect", type=float, default=DEFAULT_MAX_ASPECT,
                   help="native canvas: skip images with long/short side above this ratio (0 = no limit)")
    p.add_argument("--image-cache-dir", default="",
                   help="optional local cache directory for remote URL images")
    p.add_argument("--extra-image-cache-dirs", nargs="*", default=[],
                   help="optional additional read-only URL cache directories")
    p.add_argument("--download", action=argparse.BooleanOptionalAction, default=False,
                   help="allow downloading missing URL images into --image-cache-dir")
    p.add_argument("--url-timeout", type=float, default=20.0)
    p.add_argument("--url-retries", type=int, default=2)
    p.add_argument("--prefetch", type=int, default=16)
    p.add_argument("--prefetch-threads", type=int, default=4)

    p.add_argument("--text-cache", default="",
                   help="optional offline Qwen2.5-VL prompt embedding cache directory (built via "
                        "precompute_text_embeds.py); omit to encode prompts online with Qwen2.5-VL")
    p.add_argument("--text-cache-model-dir", default="",
                   help="optional base model directory that built --text-cache (verified byte-identical "
                        "on text_encoder/ and tokenizer/ against --model-dir)")
    p.add_argument("--allow-missing-text", action=argparse.BooleanOptionalAction, default=False,
                   help="keep rows not yet present in --text-cache and skip them at load time "
                        "(useful when building the cache concurrently with --append)")
    p.add_argument("--text-cache-reload-seconds", type=float, default=120.0,
                   help="re-read growing --text-cache index at most every N seconds on cache misses (0 = off)")
    p.add_argument("--max-text-tokens", type=int, default=512,
                   help="maximum prompt token length passed to QwenImageTransformer2DModel")

    # --- rollout / optimization -----------------------------------------------------------------
    p.add_argument("--rollout-mode", default="1x1", choices=tuple(ROLLOUT_MODES),
                   help="student x teacher pairing per prompt: 1x1 (default), 4x1, or 4x4")
    p.add_argument("--num-training-steps", type=int, default=OFFICIAL_STEPS,
                   help="number of rollout denoising steps K (default: 8)")
    p.add_argument("--prompts-per-rank", type=int, default=4,
                   help="prompts rolled out per GPU per optimizer update")
    p.add_argument("--max-train-steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.999)
    p.add_argument("--adam-eps", type=float, default=1e-8)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deepspeed-config", default="configs/zero2.json",
                   help="DeepSpeed JSON config (configs/zero2.json default; configs/zero3.json for lower VRAM)")

    # --- observer (distribution corridor) -------------------------------------------------------
    p.add_argument("--dino-model", default="facebook/dinov2-base",
                   help="local path or Hugging Face repo ID for the frozen DINOv2 Observer")
    p.add_argument("--dino-layer", type=int, default=6,
                   help="DINOv2 transformer block index (1-based) for patch-token extraction")
    p.add_argument("--crop-px", type=int, default=0,
                   help="0 = whole-image decoding (default); positive = random window size in pixels")
    p.add_argument("--decode-tile-px", type=int, default=768,
                   help="VAE decode tile size in pixels for whole-image mode (0 = decode full canvas at once)")
    p.add_argument("--crops-per-image", type=int, default=2,
                   help="number of random windows per student image (only used when --crop-px > 0)")
    p.add_argument("--teacher-crops-per-image", type=int, default=0,
                   help="number of random windows per teacher image (0 = --crops-per-image)")
    p.add_argument("--crop-margin", type=int, default=4,
                   help="latent border margin for tiled or windowed VAE decoding")
    p.add_argument("--pixel-max-tokens", type=int, default=0,
                   help="maximum patch tokens per side for Energy Distance (0 = use all tokens)")
    p.add_argument("--pixel-chunk", type=int, default=4096,
                   help="row chunk size for memory-efficient Energy Distance")
    p.add_argument("--level-weights", type=float, nargs="+", default=None,
                   help="per-level loss weights (K nonnegative floats; default: all 1.0)")
    p.add_argument("--calib-conditions", type=int, default=2,
                   help="number of prompts per rank used for pre-training normalizer calibration")
    p.add_argument("--calib-order", choices=["training", "independent"], default="training",
                   help="training (default): sample calibration prompts from the head of the training order; "
                        "independent: use a separate permutation")

    # --- checkpoints / optional benchmark -------------------------------------------------------
    p.add_argument("--output-dir", default="./outputs/daro_qwen")
    p.add_argument("--checkpointing-steps", type=int, default=100)
    p.add_argument("--checkpoints-total-limit", type=int, default=0,
                   help="keep only the newest N checkpoints (0 = keep all)")
    p.add_argument("--save-training-state", action="store_true",
                   help="also save DeepSpeed optimizer + cursor + RNG state (newest only) for exact resume")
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
    p.add_argument("--local_rank", "--local-rank", type=int, default=-1)

    a = p.parse_args(argv)
    a.students_per_prompt, a.teachers_per_prompt = ROLLOUT_MODES[a.rollout_mode]
    if not a.closeness_model:
        a.closeness_model = a.dino_model
    if a.level_weights is None:
        a.level_weights = [1.0] * a.num_training_steps
    if len(a.level_weights) != a.num_training_steps:
        p.error(f"--level-weights needs {a.num_training_steps} values (one per rollout step)")
    if any(w < 0 for w in a.level_weights):
        p.error("--level-weights must be nonnegative")
    for name in ("max_train_steps", "num_training_steps", "prompts_per_rank", "checkpointing_steps",
                 "crops_per_image", "dino_layer", "calib_conditions", "max_text_tokens", "pixel_chunk"):
        if getattr(a, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("lr", "adam_eps", "dist_timeout_minutes", "url_timeout"):
        if not math.isfinite(getattr(a, name)) or getattr(a, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be finite and positive")
    for name in ("benchmark_every", "benchmark_samples", "checkpoints_total_limit", "crop_margin",
                 "crop_px", "decode_tile_px", "pixel_max_tokens", "teacher_crops_per_image", "prefetch",
                 "prefetch_threads", "url_retries", "max_grad_norm", "weight_decay", "min_pixels",
                 "text_cache_reload_seconds"):
        if getattr(a, name) < 0:
            p.error(f"--{name.replace('_', '-')} must be nonnegative")
    if a.max_pixels < 16 * 16 or a.min_pixels > a.max_pixels:
        p.error("--max-pixels must be >= 256 and >= --min-pixels")
    if a.max_aspect and a.max_aspect < 1.0:
        p.error("--max-aspect must be >= 1.0 (or 0 for no limit)")
    if a.pixel_max_tokens == 1:
        p.error("--pixel-max-tokens must be 0 or at least 2 for energy distance")
    if a.resume and a.init_checkpoint:
        p.error("--resume and --init-checkpoint are mutually exclusive")
    return a
