"""CLI inference script for Qwen-Image-DaRo checkpoints (single-GPU or multi-GPU via torchrun)."""
import argparse
import json
import logging
import os
from pathlib import Path
import time

import torch

from qwen_model import (
    NUM_STEPS, TRUE_CFG_SCALE, build_pipeline, find_latest_checkpoint,
    lightning_scheduler, load_transformer_checkpoint,
)

DEFAULT_PROMPTS = [
    "A cinematic 35mm photograph of a red fox sitting on a snowy pine branch at golden hour, crisp fur detail, shallow depth of field.",
    "A cozy sunlit Japanese cafe interior with wooden tables, pour-over coffee on a ceramic tray, warm natural light through large windows.",
    "An isometric miniature diorama of a futuristic coastal city with glowing glass towers and calm turquoise water, clean studio lighting.",
    "A portrait of an elderly craftsman in a workshop surrounded by wooden violins, dramatic window light, realistic skin texture.",
]


def load_prompts(args):
    if args.prompt:
        return [p.strip() for p in args.prompt if p.strip()]
    if args.prompts_file:
        path = Path(args.prompts_file)
        prompts = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                if path.suffix.lower() == ".jsonl" or line.startswith("{"):
                    row = json.loads(line)
                    text = str(row.get("prompt", "")).strip()
                    if text:
                        prompts.append(text)
                else:
                    prompts.append(line)
        return prompts
    return list(DEFAULT_PROMPTS)


def parse_size(text):
    parts = str(text).lower().replace("*", "x").split("x")
    if len(parts) != 2:
        raise ValueError(f"invalid --image-size {text!r}, expected WxH such as 1328x1328")
    width, height = int(parts[0]), int(parts[1])
    if width % 16 or height % 16:
        raise ValueError(f"--image-size {width}x{height} must be multiples of 16")
    return width, height


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default="./Qwen-Image-Combined",
                   help="path to Qwen-Image-Combined or Qwen/Qwen-Image base directory / HF repo ID")
    p.add_argument("--checkpoint", default="",
                   help="path to trained DaRo transformer weights (.safetensors), 'latest', or empty for base model")
    p.add_argument("--train-dir", default="",
                   help="checkpoints directory used when --checkpoint latest")
    p.add_argument("--output-dir", default="./outputs/infer_daro")
    p.add_argument("--prompt", action="append", default=None,
                   help="prompt to generate (can be passed multiple times)")
    p.add_argument("--prompts-file", default="",
                   help="optional .txt (one prompt per line) or .jsonl file with {'prompt': ...}")
    p.add_argument("--image-size", default="1328x1328",
                   help="WxH image size (must be multiples of 16, e.g. 1328x1328, 1664x928, 928x1664)")
    p.add_argument("--steps", type=int, default=NUM_STEPS)
    p.add_argument("--max-text-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-lightning-scheduler", action=argparse.BooleanOptionalAction, default=True,
                   help="use the official Lightning 8-step scheduler (shift=3, shift_terminal=None)")
    return p.parse_args(argv)


@torch.inference_mode()
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("infer_daro")
    args = parse_args(argv)
    prompts = load_prompts(args)
    if not prompts:
        raise ValueError("no prompts provided")
    width, height = parse_size(args.image_size)

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    checkpoint = args.checkpoint
    if checkpoint == "latest":
        if not args.train_dir:
            raise ValueError("--train-dir is required with --checkpoint latest")
        checkpoint = find_latest_checkpoint(args.train_dir)
        if not checkpoint:
            raise FileNotFoundError(f"no step-*.safetensors found under {args.train_dir}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    pipe = build_pipeline(args.model_dir, torch_dtype=torch_dtype, load_text_encoder=True)
    if args.use_lightning_scheduler:
        pipe.scheduler = lightning_scheduler()
    if checkpoint:
        load_transformer_checkpoint(pipe.transformer, checkpoint, verbose=(rank == 0))
    pipe.to(device)
    pipe.set_progress_bar_config(disable=(rank != 0))

    if rank == 0:
        logger.info(
            "generating %d image(s) at %dx%d, steps=%d, cfg=%.1f, seed=%d+ (%d rank(s))",
            len(prompts), width, height, args.steps, TRUE_CFG_SCALE, args.seed, world,
        )

    for idx in range(rank, len(prompts), world):
        started = time.monotonic()
        seed = args.seed + idx
        image = pipe(
            prompt=prompts[idx],
            height=height, width=width,
            num_inference_steps=args.steps,
            true_cfg_scale=TRUE_CFG_SCALE,
            max_sequence_length=args.max_text_tokens,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        ).images[0]
        save_path = out_dir / f"{idx:04d}.png"
        tmp_path = out_dir / f"{idx:04d}.tmp.png"
        image.save(tmp_path)
        os.replace(tmp_path, save_path)
        logger.info("[rank %d] [%d/%d] saved %s (%.1fs)", rank, idx + 1, len(prompts), save_path, time.monotonic() - started)


if __name__ == "__main__":
    main()
