"""CLI inference script for HunyuanImage-3.0-Instruct-Distil-DaRo checkpoints."""
import argparse
import json
import logging
import os
from pathlib import Path
import time

import torch

from hy_model import apply_trainable, decode_to_pils, load_student, read_trainable, reso_group
from hy_rollout import HyOperator, initial_noise, official_sigmas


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
                if path.suffix.lower() == ".jsonl":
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
        raise ValueError(f"invalid --image-size {text!r}, expected WxH such as 1024x1024")
    return int(parts[0]), int(parts[1])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default="./HunyuanImage-3-Instruct-Distil",
                   help="path to local HunyuanImage-3.0-Instruct-Distil base checkpoint")
    p.add_argument("--checkpoint", default="",
                   help="path to trained DaRo weights (.safetensors); omit to run base model")
    p.add_argument("--output-dir", default="./outputs/infer_daro")
    p.add_argument("--prompt", action="append", default=None,
                   help="prompt to generate (can be passed multiple times)")
    p.add_argument("--prompts-file", default="",
                   help="optional .txt (one prompt per line) or .jsonl file with {'prompt': ...}")
    p.add_argument("--image-size", default="1024x1024",
                   help="requested WxH image size (snapped to nearest native bucket)")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--system-prompt", default="None", choices=["None", "en_unified"])
    p.add_argument("--max-memory-gib", type=int, default=70,
                   help="per-GPU weight budget in GiB for device_map='auto'")
    p.add_argument("--link-root", default=None)
    return p.parse_args(argv)


@torch.inference_mode()
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("infer_daro")
    args = parse_args(argv)
    prompts = load_prompts(args)
    if not prompts:
        raise ValueError("no prompts provided")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, hy, _ = load_student(
        args.model_dir, max_memory_gib=args.max_memory_gib,
        link_root=args.link_root, logger=logger, device_map="auto",
    )
    if args.checkpoint:
        n = apply_trainable(model, read_trainable(args.checkpoint))
        logger.info("applied %d DaRo tensors from %s", n, args.checkpoint)

    req_w, req_h = parse_size(args.image_size)
    width, height = tuple(int(v) for v in reso_group(model).get_target_size(req_w, req_h))
    sigmas, timesteps = official_sigmas(model, hy, steps=args.steps, device=model.device)
    system_prompt = (hy.get_system_prompt(args.system_prompt, "image", None) or "").strip()
    logger.info("generating %d image(s) at %dx%d, steps=%d, seed=%d+", len(prompts), width, height, args.steps, args.seed)

    for idx, prompt in enumerate(prompts):
        started = time.monotonic()
        seed = args.seed + idx
        operator = HyOperator(
            model, hy, prompt, width, height, 1, sigmas, timesteps, system_prompt=system_prompt
        )
        states = initial_noise(model, height, width, seed)
        for level in range(len(sigmas) - 1):
            states = operator.transition(model, states, level)
        image = decode_to_pils(model, states)[0]
        save_path = out_dir / f"{idx:04d}.png"
        tmp_path = out_dir / f"{idx:04d}.tmp.png"
        image.save(tmp_path)
        os.replace(tmp_path, save_path)
        logger.info("[%d/%d] saved %s (%.1fs)", idx + 1, len(prompts), save_path, time.monotonic() - started)


if __name__ == "__main__":
    main()
