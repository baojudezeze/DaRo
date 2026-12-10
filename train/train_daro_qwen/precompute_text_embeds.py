"""Precompute an offline Qwen2.5-VL prompt embedding cache for DaRo Qwen-Image training.

Using an offline cache lets ``train_daro_qwen.py`` skip loading the 7B Qwen2.5-VL text encoder
(~17 GiB bf16 per GPU) and avoid re-encoding prompts every epoch.

Prompts are encoded in the trainer's exact epoch-shuffled cursor order (with benchmark prompts
encoded first), and the index is published atomically every ``--publish-every`` prompts so the
cache can be resumed or even grown concurrently while training runs with ``--allow-missing-text``.
"""
import argparse
import os
import random
import time

import torch

from arguments import DEFAULT_MAX_ASPECT, DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS, ROLLOUT_MODES
from observers import seed_for
from qwen_data import (
    TeacherDataset, TextEmbeddingCacheWriter, benchmark_manifest, load_manifest, prompt_key,
)
from qwen_model import suppress_load_bars

NEGATIVE_PROMPTS = ("", " ")


class _KeepUrlRows:
    """Minimal stand-in for ImageSource so URL rows are kept during offline prompt precomputation."""

    download = True

    def cached_path(self, url):
        return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", default="./Qwen-Image-Combined",
                   help="local Qwen-Image or Qwen-Image-Combined directory (uses text_encoder/ + tokenizer/)")
    p.add_argument("--data-jsonl", nargs="+", default=["./data/train.jsonl"],
                   help="one or more training JSONL files")
    p.add_argument("--image-root", default="",
                   help="optional root directory for resolving relative image paths in JSONL")
    p.add_argument("--cache-dir", default="./data/text_cache_qwen",
                   help="output directory for embeds.bin and index.json")
    p.add_argument("--benchmark-dir", default="",
                   help="optional benchmark directory whose manifest prompts are encoded first")
    p.add_argument("--benchmark-samples", type=int, default=50)
    p.add_argument("--benchmark-holdout", action=argparse.BooleanOptionalAction, default=True,
                   help="must match the trainer's --benchmark-holdout setting to preserve cursor order")
    p.add_argument("--rollout-mode", default="1x1", choices=tuple(ROLLOUT_MODES))
    p.add_argument("--canvas", choices=["native", "bucket"], default="native")
    p.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    p.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    p.add_argument("--max-aspect", type=float, default=DEFAULT_MAX_ASPECT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epoch", type=int, default=0)
    p.add_argument("--start", type=int, default=0, help="skip first N entries of the training order")
    p.add_argument("--limit", type=int, default=0, help="stop after encoding N new prompts (0 = all)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--publish-every", type=int, default=500,
                   help="atomically republish index.json every N newly encoded prompts")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--overwrite", action="store_true",
                   help="discard an existing cache in --cache-dir and start fresh")
    return p.parse_args(argv)


def build_text_pipeline(model_dir, dtype, device):
    from diffusers import QwenImagePipeline

    is_local = os.path.isdir(os.path.expanduser(model_dir))
    source = os.path.abspath(os.path.expanduser(model_dir)) if is_local else model_dir
    with suppress_load_bars():
        pipe = QwenImagePipeline.from_pretrained(
            source, transformer=None, vae=None, torch_dtype=dtype,
            local_files_only=is_local, low_cpu_mem_usage=True,
        )
    pipe.text_encoder.to(device)
    pipe.text_encoder.requires_grad_(False)
    pipe.text_encoder.eval()
    return pipe


def collect_prompts(args):
    holdout = []
    if args.benchmark_dir and benchmark_manifest(args.benchmark_dir) is not None:
        samples = load_manifest(args.benchmark_dir, n=args.benchmark_samples)
        holdout = [str(s.get("prompt", "")).strip() for s in samples if str(s.get("prompt", "")).strip()]

    _, max_teachers = ROLLOUT_MODES[args.rollout_mode]
    dataset = TeacherDataset(
        args.data_jsonl, text_cache=None, max_tokens=0, max_teachers=max_teachers,
        canvas=args.canvas, max_pixels=args.max_pixels, min_pixels=args.min_pixels,
        max_aspect=args.max_aspect, images=_KeepUrlRows(),
        exclude_prompts=holdout if args.benchmark_holdout else (),
        allow_missing_text=True, image_root=args.image_root,
    )
    order = list(range(len(dataset)))
    random.Random(seed_for(args.seed, "order", int(args.epoch))).shuffle(order)
    if args.start:
        order = order[int(args.start):]

    ordered, seen = [], set()
    for prompt in list(NEGATIVE_PROMPTS) + holdout:
        if prompt not in seen:
            seen.add(prompt)
            ordered.append(prompt)
    for index in order:
        prompt = dataset.rows[index]["prompt"]
        if prompt not in seen:
            seen.add(prompt)
            ordered.append(prompt)
    return ordered, dataset, holdout


def main(argv=None):
    args = parse_args(argv)
    prompts, dataset, holdout = collect_prompts(args)
    if not prompts:
        raise RuntimeError("no prompts found to encode")
    print(
        f"[cache] {len(dataset)} rows -> {len(prompts)} unique prompts "
        f"({len(holdout)} benchmark first), fingerprint={dataset.fingerprint}",
        flush=True,
    )

    index_path = os.path.join(args.cache_dir, "index.json")
    append = os.path.isfile(index_path) and not args.overwrite
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    pipe = build_text_pipeline(args.model_dir, dtype, device)

    with torch.no_grad():
        probe, _ = pipe._get_qwen_prompt_embeds([prompts[0]], device)
    dim = int(probe.shape[-1])
    meta = {
        "model_dir": os.path.abspath(os.path.expanduser(args.model_dir)),
        "data_jsonl": [os.path.abspath(p) for p in args.data_jsonl],
        "benchmark_dir": os.path.abspath(args.benchmark_dir) if args.benchmark_dir else None,
        "prompt_template": pipe.prompt_template_encode,
        "prompt_template_start_idx": int(pipe.prompt_template_encode_start_idx),
        "tokenizer_max_length": int(pipe.tokenizer_max_length),
        "dataset_fingerprint": dataset.fingerprint,
        "built_at": time.strftime("%F %T"),
    }
    writer = TextEmbeddingCacheWriter(args.cache_dir, dim, meta=meta, append=append)
    if append:
        print(
            f"[cache] appending to {args.cache_dir}: {len(writer.entries)} prompts, "
            f"{writer.rows} token rows already present",
            flush=True,
        )
    todo = [p for p in prompts if prompt_key(p) not in writer.entries]
    if args.limit:
        todo = todo[:args.limit]
    print(f"[cache] {len(todo)} prompt(s) to encode ({len(prompts) - len(writer.entries)} remaining)", flush=True)

    started = time.time()
    written, longest, since_publish = 0, 0, 0
    with torch.no_grad():
        for offset in range(0, len(todo), args.batch_size):
            chunk = todo[offset:offset + args.batch_size]
            embeds, mask = pipe._get_qwen_prompt_embeds(chunk, device)
            lengths = mask.sum(dim=1).tolist()
            embeds = embeds.float().cpu().numpy()
            for index, prompt in enumerate(chunk):
                length = int(lengths[index])
                longest = max(longest, length)
                if writer.add(prompt, embeds[index, :length]):
                    written += 1
                    since_publish += 1
            if args.publish_every and since_publish >= args.publish_every:
                meta_now = writer.publish()
                since_publish = 0
                done = offset + len(chunk)
                rate = done / max(time.time() - started, 1e-6)
                print(
                    f"[cache] {done}/{len(todo)}  {rate:.1f} prompt/s  "
                    f"{meta_now['count']} prompts ({meta_now['rows'] * dim * 2 / 1e9:.2f} GB)",
                    flush=True,
                )

    meta_final = writer.close()
    print(
        f"[cache] wrote {written} new prompt(s); total {meta_final['count']} prompts, "
        f"{meta_final['rows']} token rows, dim={dim}, max_len={longest}, "
        f"{meta_final['rows'] * dim * 2 / 1e9:.2f} GB -> {args.cache_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
