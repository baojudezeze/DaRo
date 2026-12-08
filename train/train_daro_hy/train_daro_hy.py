"""DaRo (Data-aligned Rollout Distribution Matching) post-training for HunyuanImage-3.0-Instruct-Distil.

Trains the official 8-step distilled sampler (CFG distilled into ``<guidance>``, MeanFlow
``<timestep_r>``, flow shift 3) by matching all K=8 rollout marginals against forward-noised target
images via a frozen DINOv2 Observer and unbiased Energy Distance.
"""
import atexit
from collections import Counter
from datetime import timedelta
import hashlib
import json
import logging
import os
from pathlib import Path
import queue
import random
import sys
import threading
import time

import numpy as np
import torch
import torch.distributed as dist

from arguments import OFFICIAL_STEPS, parse_args
from hy_data import OFFICIAL_BUCKETS, BucketDataset, ImageSource, benchmark_manifest, load_manifest, sample_size
from hy_model import (
    LOOP_CALLS, MasterAdamW, apply_trainable, bucket_list, check_vae_decode, decode_to_pils,
    describe_trainable, device_map_signature, enable_layer_checkpointing, enable_moe_expert_checkpointing,
    encode_teachers, load_student, read_trainable, reso_group, save_trainable, select_trainable, vae_device,
)
from hy_rollout import HyOperator, check_prompt_tokens, initial_noise, noised_targets, official_sigmas, teacher_slots
from observers import Closeness, PixelCorridor, closeness_line, load_dino, seed_for, surrogate, trajectory_noise


# --------------------------------------------------------------------------------------------------
# non-blocking logging & jsonl writer (keeps slow filesystem writes off the NCCL critical path)
# --------------------------------------------------------------------------------------------------

class BackgroundWriter:
    def __init__(self, name="daro-writer", slow_seconds=30.0, retries=5, max_backoff=60.0):
        self._queue = queue.Queue()
        self._slow_seconds = float(slow_seconds)
        self._retries = int(retries)
        self._max_backoff = float(max_backoff)
        self._lock = threading.Lock()
        self._busy_since = None
        self._busy_target = None
        self._stalls = []
        self._dropped = 0
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()
        atexit.register(self.close, 120.0)

    def append(self, path, text):
        self._put((os.fspath(path), None, str(text)))

    def append_jsonl(self, path, record):
        self.append(path, json.dumps(record, ensure_ascii=False) + "\n")

    def write(self, stream, text):
        self._put((None, stream, str(text)))

    def _put(self, item):
        if self._closed:
            raise RuntimeError("BackgroundWriter is closed")
        self._queue.put(item)

    def status(self):
        with self._lock:
            blocked = 0.0 if self._busy_since is None else time.monotonic() - self._busy_since
            target, dropped = self._busy_target, self._dropped
        return dict(pending=self._queue.unfinished_tasks, blocked_seconds=blocked,
                    blocked_target=target, dropped=dropped)

    def take_stalls(self):
        with self._lock:
            stalls, self._stalls = self._stalls, []
        return stalls

    def flush(self, timeout=None):
        if not self._thread.is_alive():
            return self._queue.unfinished_tasks == 0
        done = threading.Event()
        self._queue.put((None, None, done))
        return done.wait(timeout)

    def close(self, timeout=None):
        if self._closed:
            return True
        ok = self.flush(timeout)
        self._closed = True
        return ok

    def _run(self):
        while True:
            path, stream, payload = self._queue.get()
            try:
                if isinstance(payload, threading.Event):
                    payload.set()
                    continue
                target = path if path is not None else getattr(stream, "name", "<stream>")
                started = time.monotonic()
                with self._lock:
                    self._busy_since, self._busy_target = started, target
                self._write(path, stream, payload)
                seconds = time.monotonic() - started
                with self._lock:
                    self._busy_since = self._busy_target = None
                    if seconds >= self._slow_seconds:
                        self._stalls.append(dict(seconds=seconds, target=str(target),
                                                 pending_after=self._queue.qsize()))
            except Exception:
                with self._lock:
                    self._busy_since = self._busy_target = None
                    self._dropped += 1
            finally:
                self._queue.task_done()

    def _write(self, path, stream, text):
        if stream is not None:
            try:
                stream.write(text)
                stream.flush()
            except Exception:
                with self._lock:
                    self._dropped += 1
            return
        for attempt in range(self._retries + 1):
            try:
                with open(path, "a", encoding="utf-8") as handle:
                    handle.write(text)
                return
            except OSError:
                if attempt == self._retries:
                    with self._lock:
                        self._dropped += 1
                    return
                time.sleep(min(self._max_backoff, 2.0 ** attempt))


class AsyncLogHandler(logging.Handler):
    def __init__(self, writer, path=None, stream=None, level=logging.NOTSET):
        super().__init__(level)
        if (path is None) == (stream is None):
            raise ValueError("AsyncLogHandler requires exactly one of path= or stream=")
        self.writer = writer
        self.path = os.fspath(path) if path is not None else None
        self.stream = stream

    def emit(self, record):
        try:
            text = self.format(record) + "\n"
            if self.path is not None:
                self.writer.append(self.path, text)
            else:
                self.writer.write(self.stream, text)
        except Exception:
            self.handleError(record)


def set_aside_rows_after(path, step):
    """On resume, archive any JSONL rows written after ``step`` to avoid duplicates."""
    path = Path(path)
    if not path.is_file():
        return 0
    keep, later = [], []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            line = line if line.endswith("\n") else line + "\n"
            try:
                row_step = json.loads(line).get("step")
            except (ValueError, AttributeError):
                later.append(line)
                continue
            (later if row_step is not None and int(row_step) > int(step) else keep).append(line)
    if not later:
        return 0
    with open(path.with_name(f"{path.stem}.after-step-{int(step)}.jsonl"), "a", encoding="utf-8") as handle:
        handle.writelines(later)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(keep), encoding="utf-8")
    os.replace(temporary, path)
    return len(later)


def save_png(image, path):
    tmp = str(path) + ".tmp.png"
    image.save(tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------------
# distributed helpers
# --------------------------------------------------------------------------------------------------

def collective_device():
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        return torch.device("cuda", 0)
    return torch.device("cpu")


def barrier():
    device = collective_device()
    if device.type == "cuda":
        dist.barrier(device_ids=[device.index])
    else:
        dist.barrier()


def gather_objects(value):
    collective_device()
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, value)
    return out


def all_ok(value):
    flag = torch.tensor(int(bool(value)), device=collective_device())
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def init_distributed(minutes):
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29531")
    timeout = timedelta(minutes=float(minutes))
    import torch.distributed.distributed_c10d as c10d
    for name in ("default_pg_nccl_timeout", "default_pg_timeout"):
        if isinstance(getattr(c10d, name, None), timedelta):
            setattr(c10d, name, timeout)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo", timeout=timeout)
    return dist.get_rank(), dist.get_world_size()


class Cursor:
    """Global epoch-shuffled dataset order shared in lockstep across all model copies."""

    QUIET_AFTER = 5

    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed
        self.epoch, self.offset, self.visits = 0, 0, 0
        self.order = None
        self.skips = Counter()

    def state_dict(self):
        return dict(epoch=self.epoch, offset=self.offset, visits=self.visits)

    def load_state_dict(self, values):
        self.epoch, self.offset, self.visits = (int(values[k]) for k in ("epoch", "offset", "visits"))
        self.order = None

    def _ensure_order(self):
        if self.order is None:
            self.order = list(range(len(self.dataset)))
            random.Random(seed_for(self.seed, "order", self.epoch)).shuffle(self.order)

    def upcoming(self, rank, world, count):
        if count <= 0 or self.offset >= len(self.dataset):
            return []
        self._ensure_order()
        positions = range(self.offset + int(rank), len(self.dataset), int(world))
        return [self.order[p] for p in list(positions)[:int(count)]]

    def advance(self):
        if self.offset >= len(self.dataset):
            self.epoch, self.offset, self.order = self.epoch + 1, 0, None
        self._ensure_order()
        index = self.order[self.offset]
        self.offset += 1
        visit = self.visits
        self.visits += 1
        return index, visit

    def take(self, per_rank, logger):
        rank, world = dist.get_rank(), dist.get_world_size()
        mine, rounds = [], 0
        while True:
            picks = [self.advance() for _ in range(world)]
            error = None
            if len(mine) < per_rank:
                index, visit = picks[rank]
                sample, error = self.dataset.load(index)
                if sample is not None:
                    mine.append((sample, visit))
            reports = gather_objects(error)
            for r, message in enumerate(reports):
                if message and rank == 0:
                    tagged = message.startswith("[") and "]" in message
                    tag = message[1:message.index("]")] if tagged else "unreadable"
                    self.skips[tag] += 1
                    if not tagged or self.skips[tag] <= self.QUIET_AFTER:
                        logger.warning("rank %d skips %s condition: %s", r, tag, message)
            if all_ok(len(mine) >= per_rank):
                return mine
            rounds += 1
            if rounds * world > 2 * len(self.dataset) + world:
                raise RuntimeError(f"no readable condition in two dataset traversals ({dict(self.skips)})")


# --------------------------------------------------------------------------------------------------
# training step & calibration
# --------------------------------------------------------------------------------------------------

def operator_for(model, hy, sample, batch, run):
    width, height = sample["size"]
    return HyOperator(
        model, hy, sample["prompt"], width, height, batch,
        run["sigmas"], run["timesteps"], system_prompt=run["system_prompt"],
    )


def train_window(model, hy, conditions, args, pixel, run, gas):
    """Roll out this copy's prompts; one detached backward per (prompt, level), scaled by 1 / gas."""
    K, N = run["steps"], args.students_per_prompt
    rank = dist.get_rank()
    records = []
    for sample, visit in conditions:
        teachers = encode_teachers(model, torch.from_numpy(sample.pop("pixels"))).to(model.device)
        teachers = teachers[teacher_slots(teachers.shape[0], N).to(teachers.device)]
        operator = operator_for(model, hy, sample, N, run)
        check_prompt_tokens(model, dict(input_ids=operator.inputs["input_ids"]), sample["prompt"])
        shape = (1,) + tuple(teachers.shape[1:])
        states = trajectory_noise(shape, model.device, N, args.seed, "student", visit)
        for level in range(K):
            sigma_next = float(run["sigmas"][level + 1])
            with torch.enable_grad():
                next_states = operator.transition(model, states, level)
            targets = noised_targets(
                teachers, trajectory_noise(shape, model.device, N, args.seed, "teacher", visit, level), sigma_next
            )
            objective, gradient, pix = pixel.state_gradient(next_states, targets, level, "train", visit)
            finite = bool(torch.isfinite(objective)) and bool(torch.isfinite(gradient).all())
            if not all_ok(finite):
                raise FloatingPointError("non-finite loss or state gradient detected")
            with torch.no_grad():
                student = next_states.detach().float()
                records.append(dict(
                    rank=rank, visit=visit, source_line=sample["source_line"], canvas=list(sample["size"]),
                    source_size=sample["source_size"], level=level, sigma=sigma_next,
                    loss=float(objective), dino=pix["dino"],
                    tokens_s=pix["tokens_s"], tokens_t=pix["tokens_t"], grad_scale=pix["grad_scale"],
                    state_grad_rms=float(gradient.float().square().mean().sqrt()),
                    state_grad_max=float(gradient.float().abs().max()),
                    student_rms=float(student.square().mean().sqrt()),
                    teacher_rms=float(targets.square().mean().sqrt()),
                    mean_gap=float((student.mean() - targets.mean()).abs()),
                    std_ratio=float(student.std() / targets.std().clamp_min(1e-8)),
                ))
            (surrogate(next_states, gradient) / gas).backward()
            states = next_states.detach()
            del next_states, targets, gradient
        del states, teachers, operator
    return records


@torch.no_grad()
def calibrate(model, hy, pixel, dataset, args, run, logger):
    """Estimate initial sigma=0 student-vs-teacher gap to normalize the DINOv2 Energy Distance."""
    K = run["steps"]
    C = max(2, args.students_per_prompt + args.students_per_prompt % 2)
    cursor = Cursor(dataset, args.seed + 7919)
    conditions = cursor.take(args.calib_conditions, logger)
    device = collective_device()
    sums = torch.zeros(K, 2, dtype=torch.float64, device=device)
    count = torch.zeros(1, dtype=torch.float64, device=device)
    for sample, visit in conditions:
        teachers = encode_teachers(model, torch.from_numpy(sample["pixels"])).to(model.device)
        teachers = teachers[teacher_slots(teachers.shape[0], C).to(teachers.device)]
        operator = operator_for(model, hy, sample, C, run)
        shape = (1,) + tuple(teachers.shape[1:])
        states = trajectory_noise(shape, model.device, C, args.seed, "calib", visit)
        for level in range(K):
            states = operator.transition(model, states, level)
            targets = noised_targets(
                teachers, trajectory_noise(shape, model.device, C, args.seed, "calib-teacher", visit, level),
                run["sigmas"][level + 1],
            )
            terms = pixel.calibration_terms(states, targets, ("calib", visit, level))
            sums[level] += torch.tensor(terms, dtype=torch.float64, device=device)
        count += 1
    collective_device()
    dist.all_reduce(sums)
    dist.all_reduce(count)
    n = int(count.item())
    result = pixel.set_normalisers(sums[-1].cpu().numpy(), n)
    levels = []
    for level in range(K):
        d_s, d_h = (sums[level] / max(n, 1)).tolist()
        weight = pixel.level_weights[level]
        levels.append(dict(
            level=level, dino_student=d_s, dino_floor=d_h,
            loss=weight * (d_s / pixel.c_dino),
            loss_floor=weight * (d_h / pixel.c_dino),
        ))
    result["per_level"] = levels
    return result


# --------------------------------------------------------------------------------------------------
# optional periodic benchmark
# --------------------------------------------------------------------------------------------------

@torch.no_grad()
def render_benchmark(model, hy, samples, canvases, folder, run):
    rank, world = dist.get_rank(), dist.get_world_size()
    folder.mkdir(parents=True, exist_ok=True)
    written = 0
    for i in range(rank, len(samples), world):
        sample = samples[i]
        path = folder / f"{int(sample['id']):04d}.png"
        if path.is_file():
            continue
        width, height = canvases[int(sample["id"])]
        prompt = str(sample["prompt"]).strip()
        operator = HyOperator(
            model, hy, prompt, width, height, 1,
            run["sigmas"], run["timesteps"], system_prompt=run["system_prompt"],
        )
        check_prompt_tokens(model, dict(input_ids=operator.inputs["input_ids"]), prompt)
        states = initial_noise(model, height, width, int(sample["seed"]))
        for level in range(run["steps"]):
            states = operator.transition(model, states, level)
        save_png(decode_to_pils(model, states)[0], path)
        written += 1
    return written


def benchmark_at(step, model, hy, samples, canvases, args, run, logger, writer, closeness, state):
    if not samples:
        return
    root = Path(args.output_dir) / "benchmark"
    folder = root / f"step_{step}"
    started = time.monotonic()
    render_benchmark(model, hy, samples, canvases, folder, run)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    barrier()
    if dist.get_rank() == 0:
        step0 = root / "step_0"
        record = dict(name=folder.name, step=step, samples=len(samples), seconds=time.monotonic() - started)
        if closeness is not None:
            scored = closeness.score(str(folder), seed=int(step))
            if scored is not None:
                if "base" not in state:
                    base = scored if folder == step0 or not step0.is_dir() else (
                        closeness.score(str(step0), seed=0) or scored
                    )
                    state["base"] = base
                compare = closeness.compare(scored, state["base"])
                record["closeness"] = {str(k): v for k, v in compare.items()}
                logger.info("benchmark %s vs step_0: %s", folder.name, closeness_line(compare))
        writer.append_jsonl(Path(args.output_dir) / "benchmark_metrics.jsonl", record)
        logger.info("benchmark %s rendered (%d samples, %.0fs)", folder.name, len(samples), record["seconds"])
    barrier()


# --------------------------------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------------------------------

def save_checkpoint(step, named, optimizer, cursor, args, contract, fingerprint, logger):
    root = Path(args.output_dir) / "checkpoints"
    if dist.get_rank() == 0:
        root.mkdir(parents=True, exist_ok=True)
        save_trainable(named, root / f"step-{step}.safetensors", dict(step=step))
        if args.save_training_state:
            state_dir = root / "training_state"
            state_dir.mkdir(exist_ok=True)
            temporary = state_dir / f"step-{step}.pt.tmp"
            torch.save(optimizer.state_dict(), temporary)
            os.replace(temporary, state_dir / f"step-{step}.pt")
            for old in state_dir.glob("step-*.pt"):
                if old.name != f"step-{step}.pt":
                    old.unlink()
        info = dict(
            step=step, cursor=cursor.state_dict(), contract=contract,
            fingerprint=fingerprint, training_state=bool(args.save_training_state),
        )
        (root / f"step-{step}.json").write_text(json.dumps(info, indent=2))
        temporary = root / "latest.json.tmp"
        temporary.write_text(json.dumps(dict(step=step), indent=2))
        os.replace(temporary, root / "latest.json")
        if args.checkpoints_total_limit:
            files = sorted(root.glob("step-*.safetensors"), key=lambda p: int(p.stem.split("-")[-1]))
            for old in files[:-args.checkpoints_total_limit]:
                old.unlink()
                old.with_suffix(".json").unlink(missing_ok=True)
        logger.info("saved checkpoint %s", root / f"step-{step}.safetensors")
    barrier()


def weights_checksum(optimizer):
    return float(sum(float(b["master"].detach().sum()) for b in optimizer.buckets))


# --------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------

def setup_logging(root, rank):
    writer = BackgroundWriter()
    logging.basicConfig(
        level=logging.INFO, force=True,
        format=f"%(asctime)s [rank {rank}] %(levelname)s %(message)s",
        handlers=[
            AsyncLogHandler(writer, path=root / f"train-rank{rank}.log"),
            AsyncLogHandler(writer, stream=sys.stderr),
        ],
    )
    return writer, logging.getLogger("daro")


def gpu_loader(args, logger, rank):
    """Load the student model and place its VAE on the last visible GPU for Observer headroom."""
    model, hy, path = load_student(args.model_dir, args.max_memory_gib, args.link_root, logger)
    last = torch.device("cuda", torch.cuda.device_count() - 1)
    if vae_device(model) != last:
        from accelerate.hooks import remove_hook_from_module
        remove_hook_from_module(model.vae, recurse=True)
        model.vae.to(last)
        logger.info("VAE moved to %s", last)
    return model, hy, path


def main(argv=None, loader=None):
    args = parse_args(argv)
    rank, world = init_distributed(args.dist_timeout_minutes)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(args.output_dir)
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
    barrier()

    latest = root / "checkpoints" / "latest.json"
    resume_step = json.loads(latest.read_text())["step"] if latest.is_file() else 0
    if not resume_step and (root / "metrics.jsonl").exists():
        raise ValueError(f"{root} already contains a run without a checkpoint; choose a new --output-dir")
    writer, logger = setup_logging(root, rank)

    # ---- dataset ---------------------------------------------------------------------------------
    images = ImageSource(
        args.image_cache_dir, args.extra_image_cache_dirs, download=args.download,
        timeout=args.url_timeout, retries=args.url_retries, threads=args.prefetch_threads,
    )
    holdout, samples = [], []
    if args.benchmark_dir and benchmark_manifest(args.benchmark_dir) is not None:
        all_samples = load_manifest(args.benchmark_dir, images=images)
        samples = all_samples[:args.benchmark_samples] if args.benchmark_samples else all_samples
        if args.benchmark_holdout:
            holdout = [str(s.get("prompt", "")).strip() for s in all_samples]
    elif args.benchmark_every:
        raise FileNotFoundError(f"--benchmark-every > 0 requires manifest.json in --benchmark-dir ({args.benchmark_dir!r})")

    dataset = BucketDataset(
        args.data_jsonl, images=images, exclude_prompts=holdout,
        max_upscale=args.max_upscale, max_teachers=args.teachers_per_prompt, image_root=args.image_root,
    )
    fingerprints = gather_objects(dataset.fingerprint)
    if not len(dataset):
        raise RuntimeError(f"no usable training rows: {dict(dataset.skipped)} ({images.describe()})")
    if len(set(fingerprints)) != 1:
        raise RuntimeError("all model copies must see the exact same dataset")
    logger.info("rollout_mode=%s (N=%d students x M=%d teachers) | conditions=%d skipped=%s remote=%d",
                args.rollout_mode, args.students_per_prompt, args.teachers_per_prompt,
                len(dataset), dict(dataset.skipped), dataset.remote_rows)
    for line in dataset.describe():
        logger.info("  data %s", line)

    # ---- model -----------------------------------------------------------------------------------
    model, hy, _ = (loader or gpu_loader)(args, logger, rank)
    signatures = gather_objects(device_map_signature(model))
    if len(set(signatures)) != 1:
        raise RuntimeError("model copies were sharded differently across their GPUs")
    gen = model.generation_config
    if int(gen.diff_infer_steps) != OFFICIAL_STEPS:
        raise RuntimeError(f"generation_config.diff_infer_steps={gen.diff_infer_steps}, expected {OFFICIAL_STEPS}")

    diff, scale = check_vae_decode(model)
    logger.info("differentiable VAE decode vs vae.decoder: max |diff|=%.3g (scale=%.3g)", diff, scale)
    if diff > 2e-2 * max(scale, 1.0):
        raise RuntimeError(f"decode_latents differs from vae.decoder by {diff}")
    diff_bf16, _ = check_vae_decode(model, dtype=PixelCorridor.DECODE_DTYPE)
    logger.info("corridor VAE decode (bf16) vs fp16: max |diff|=%.3g (scale=%.3g)", diff_bf16, scale)
    if diff_bf16 > 0.1 * max(scale, 1.0):
        raise RuntimeError(f"bf16 corridor decode differs from vae.decoder by {diff_bf16}")

    group = reso_group(model)
    native_buckets = bucket_list(model)
    logger.info("native generation buckets: %d (base size %s)", len(native_buckets), group.base_size)
    if tuple(native_buckets) != OFFICIAL_BUCKETS:
        logger.warning("checkpoint buckets differ from default Distil list; using checkpoint rules")
    dataset.set_buckets(group.get_target_size)

    if args.init_checkpoint:
        loaded_n = apply_trainable(model, read_trainable(args.init_checkpoint))
        logger.info("initialized %d tensors from %s", loaded_n, args.init_checkpoint)

    named = select_trainable(model)
    trained, total, groups = describe_trainable(model, named)
    logger.info("trainable %.3fB / %.1fB parameters: %s", trained / 1e9, total / 1e9,
                {k: f"{v / 1e6:.1f}M" for k, v in groups.items()})
    if not args.no_gradient_checkpointing:
        logger.info("gradient checkpointing enabled on %d decoder layers", enable_layer_checkpointing(model))
    if args.moe_checkpointing:
        logger.info("per-expert checkpointing enabled on %d MoE layers", enable_moe_expert_checkpointing(model, hy))

    optimizer = MasterAdamW(
        named, args.lr, (args.adam_beta1, args.adam_beta2), args.adam_eps,
        args.weight_decay, args.max_grad_norm,
    )
    logger.info("fp32 masters + AdamW: %.2f GiB per copy (%s)", optimizer.numel() * 16 / 2**30,
                ", ".join(f"{b['device']}: {b['master'].numel() / 1e9:.2f}B" for b in optimizer.buckets))

    sigmas, timesteps = official_sigmas(model, hy, device=model.device)
    system_prompt = (hy.get_system_prompt(args.system_prompt, "image", None) or "").strip()
    run = dict(sigmas=sigmas, timesteps=timesteps, steps=len(sigmas) - 1, system_prompt=system_prompt)
    logger.info("operator: %d steps, sigma=[%s], guidance=%.1f, system_prompt=%s",
                run["steps"], " ".join(f"{float(s):.4g}" for s in sigmas),
                1000 * float(gen.diff_guidance_scale), args.system_prompt)

    gas = run["steps"] * args.prompts_per_rank
    contract = dict(
        world=world, seed=args.seed, rollout_mode=args.rollout_mode,
        students=args.students_per_prompt, teachers=args.teachers_per_prompt,
        prompts_per_rank=args.prompts_per_rank, lr=args.lr, max_grad_norm=args.max_grad_norm,
        model_dir=os.path.abspath(args.model_dir), system_prompt=args.system_prompt,
        dino_model=args.dino_model, dino_layer=args.dino_layer,
        crop_px=args.crop_px, crops=args.crops_per_image,
        decode_tile_px=args.decode_tile_px, crop_margin=args.crop_margin,
        teacher_crops=args.teacher_crops_per_image, pixel_max_tokens=args.pixel_max_tokens,
        level_weights=args.level_weights, data=[os.path.abspath(p) for p in args.data_jsonl],
        image_caches=[os.path.abspath(p) for p in [args.image_cache_dir, *args.extra_image_cache_dirs] if p],
        max_upscale=args.max_upscale,
        trainable=hashlib.sha256(json.dumps(optimizer.names).encode()).hexdigest(),
        holdout=hashlib.sha256(json.dumps(sorted(set(holdout)), ensure_ascii=False).encode()).hexdigest(),
    )

    cursor = Cursor(dataset, args.seed)
    start_step = 0
    if resume_step:
        info = json.loads((root / "checkpoints" / f"step-{resume_step}.json").read_text())
        if info["contract"] != contract or info["fingerprint"] != dataset.fingerprint:
            raise ValueError("resume failed: training config or dataset differs from checkpoint; use a new --output-dir")
        optimizer.load_weights(read_trainable(root / "checkpoints" / f"step-{resume_step}.safetensors"))
        state_path = root / "checkpoints" / "training_state" / f"step-{resume_step}.pt"
        if state_path.is_file():
            optimizer.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=False))
            logger.info("resumed fp32 masters + AdamW state from step %d", resume_step)
        else:
            logger.warning("resumed bf16 weights from step %d with fresh AdamW state (--save-training-state saves it)",
                           resume_step)
        cursor.load_state_dict(info["cursor"])
        start_step = resume_step
        if rank == 0:
            rescore = bool(samples and args.benchmark_every and not args.skip_initial_benchmark)
            for name, after in (("metrics.jsonl", start_step),
                                ("benchmark_metrics.jsonl", start_step - 1 if rescore else start_step)):
                moved = set_aside_rows_after(root / name, after)
                if moved:
                    logger.info("resume: archived %d row(s) of %s after step %d", moved, name, after)
    if rank == 0:
        (root / "args.json").write_text(json.dumps(vars(args), indent=2))
    dataset.prefetch(cursor.upcoming(rank, world, args.prefetch))

    # ---- observer & calibration ------------------------------------------------------------------
    dino = load_dino(args.dino_model, vae_device(model), "--dino-model", full_image=args.crop_px == 0)
    if not 1 <= args.dino_layer <= int(dino.model.config.num_hidden_layers):
        raise ValueError(f"--dino-layer {args.dino_layer} out of range for observer")
    pixel = PixelCorridor(model, dino, args)
    calibration_path = root / "pixel_calibration.json"
    if start_step and calibration_path.is_file():
        calibration = pixel.load_normalisers(calibration_path)
    else:
        logger.info("calibrating %s observer on %d condition(s) per copy",
                    "full-image" if args.crop_px == 0 else "windowed", args.calib_conditions)
        calibration = calibrate(model, hy, pixel, dataset, args, run, logger)
        if rank == 0:
            calibration_path.write_text(json.dumps(calibration, indent=2))
    decode_desc = f"{args.decode_tile_px}px tiles" if args.decode_tile_px else "full canvas"
    geom_desc = (f"{pixel.crops}/{pixel.teacher_crops} windows x {args.crop_px}px" if args.crop_px
                 else f"full image, VAE decode {decode_desc}")
    logger.info("corridor: DINO block %d, %s, max_tokens=%s; c_dino=%.4g",
                args.dino_layer, geom_desc, args.pixel_max_tokens or "all", pixel.c_dino)
    for row in calibration.get("per_level", []):
        logger.info("  calib level %d: loss %.3f (floor %.3f) | dino %.4g (floor %.4g)",
                    row["level"], row["loss"], row["loss_floor"], row["dino_student"], row["dino_floor"])

    # ---- optional benchmark ----------------------------------------------------------------------
    canvases = {int(s["id"]): tuple(int(v) for v in group.get_target_size(*sample_size(s))) for s in samples}
    closeness, closeness_state = None, {}
    if samples and args.benchmark_every and args.closeness_layers and rank == 0:
        same = args.closeness_model == args.dino_model
        ruler = dino if same else load_dino(args.closeness_model, vae_device(model), "--closeness-model")
        closeness = Closeness(ruler, samples, canvases, args.closeness_layers)
        logger.info("benchmark closeness ruler: %s blocks %s (%d references)",
                    args.closeness_model, args.closeness_layers, len(closeness.samples))
    if samples and args.benchmark_every and not args.skip_initial_benchmark:
        benchmark_at(start_step, model, hy, samples, canvases, args, run, logger, writer, closeness, closeness_state)

    # ---- training loop ---------------------------------------------------------------------------
    logger.info("training: K=%d, mode=%s, %d prompt(s)/copy x %d copies, GAS=%d, lr=%g",
                run["steps"], args.rollout_mode, args.prompts_per_rank, world, gas, args.lr)
    for step in range(start_step + 1, args.max_train_steps + 1):
        started = time.monotonic()
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(index)
        conditions = cursor.take(args.prompts_per_rank, logger)
        dataset.prefetch(cursor.upcoming(rank, world, args.prefetch))
        records = train_window(model, hy, conditions, args, pixel, run, gas)
        grad_norm = optimizer.step()
        peaks = ([torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())]
                 if torch.cuda.is_available() else [])
        gathered = gather_objects(dict(records=records, peaks=peaks))
        if rank == 0:
            every = [r for g in gathered for r in g["records"]]
            per_level = []
            for level in range(run["steps"]):
                rows = [r for r in every if r["level"] == level]
                per_level.append(dict(
                    level=level,
                    **{key: float(np.nanmean([r[key] for r in rows]))
                       for key in ("sigma", "loss", "dino", "state_grad_rms",
                                   "student_rms", "teacher_rms", "mean_gap", "std_ratio")},
                    state_grad_max=float(max(r["state_grad_max"] for r in rows)),
                ))
            peaks_by_gpu = [
                max(g["peaks"][i] for g in gathered if len(g["peaks"]) > i)
                for i in range(max((len(g["peaks"]) for g in gathered), default=0))
            ]
            summary = dict(
                step=step, epoch=cursor.epoch, visits=cursor.visits,
                seconds=time.monotonic() - started, grad_norm=grad_norm,
                grad_norm_by_group=getattr(optimizer, "last_group_norms", {}), lr=args.lr,
                loss=float(np.mean([r["loss"] for r in every])),
                peak_gib_by_copy=[g["peaks"] for g in gathered], per_level=per_level, records=every,
            )
            io_stat = writer.status()
            summary.update(io_pending=io_stat["pending"], io_blocked_seconds=io_stat["blocked_seconds"])
            writer.append_jsonl(root / "metrics.jsonl", summary)
            logger.info(
                "step=%d loss=%.5g grad_norm=%.3g %.0fs peak=%.1fGiB (by GPU %s) | loss/level %s | "
                "dino/level %s",
                step, summary["loss"], grad_norm, summary["seconds"], max(peaks_by_gpu or [0.0]),
                " ".join(f"{p:.1f}" for p in peaks_by_gpu),
                " ".join(f"{p['loss']:.4g}" for p in per_level),
                " ".join(f"{p['dino']:.4g}" for p in per_level),
            )
            if step % 50 == 0 or step == start_step + 1:
                logger.info("data: skips=%s fits=%s canvases=%s tokens(s,t)=%s",
                            dict(cursor.skips), dict(dataset.fits),
                            sorted({tuple(r["canvas"]) for r in every}),
                            sorted({(r["tokens_s"], r["tokens_t"]) for r in every}))
            for stall in writer.take_stalls():
                logger.warning("storage stall: write to %s blocked %.0fs", stall["target"], stall["seconds"])

        if step % args.checkpointing_steps == 0 or step == args.max_train_steps:
            sums = gather_objects(weights_checksum(optimizer))
            if rank == 0 and max(sums) - min(sums) > 1e-6 * max(1.0, abs(sums[0])):
                logger.warning("model copies drifted apart: weight sums %s", sums)
            save_checkpoint(step, named, optimizer, cursor, args, contract, dataset.fingerprint, logger)
        if samples and args.benchmark_every and step % args.benchmark_every == 0:
            benchmark_at(step, model, hy, samples, canvases, args, run, logger, writer, closeness, closeness_state)

    logger.info("training complete; MoE loop calls=%d", LOOP_CALLS[0])
    barrier()
    images.close()
    dist.destroy_process_group()
    writer.close()


if __name__ == "__main__":
    main(loader=gpu_loader)
