"""DaRo (Data-aligned Rollout Distribution Matching) post-training for Qwen-Image (Lightning 8-step).

Trains the merged 8-step Qwen-Image-Lightning transformer (``true_cfg_scale = 1.0``, shift = 3)
with DeepSpeed ZeRO-2 / ZeRO-3 by matching all K=8 rollout marginals against forward-noised target
images via a frozen DINOv2 Observer and unbiased Energy Distance.
"""
import atexit
from collections import Counter
from datetime import timedelta
import json
import logging
import os
from pathlib import Path
import queue
import random
import shutil
import sys
import threading
import time

import numpy as np
import torch
import torch.distributed as dist

from arguments import parse_args
from observers import Closeness, PixelCorridor, closeness_line, load_dino, seed_for, surrogate, trajectory_noise
from qwen_data import (
    ImageSource, TeacherDataset, TextEmbeddingCache, benchmark_canvas, benchmark_manifest,
    encoder_equivalence, load_manifest,
)
from qwen_model import (
    TRUE_CFG_SCALE, build_pipeline, describe_pipeline, encode_prompt_online, encode_teachers,
    load_transformer_checkpoint, save_transformer_checkpoint, validate_scheduler,
)
from qwen_rollout import QwenOperator, noised_targets, teacher_slots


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
        return dict(
            pending=self._queue.unfinished_tasks, blocked_seconds=blocked,
            blocked_target=target, dropped=dropped,
        )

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
# distributed helpers & dataset cursor
# --------------------------------------------------------------------------------------------------

def all_ok(value, device):
    flag = torch.tensor(int(bool(value)), device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def gather_objects(value):
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, value)
    return out


def set_collective_timeout(minutes):
    timeout = timedelta(minutes=float(minutes))
    import torch.distributed.distributed_c10d as c10d

    for name in ("default_pg_nccl_timeout", "default_pg_timeout"):
        if isinstance(getattr(c10d, name, None), timedelta):
            setattr(c10d, name, timeout)
    return timeout


def settle_zero3_params(engine):
    getter = getattr(getattr(engine, "optimizer", None), "get_param_coordinator", None)
    if getter is None:
        return
    try:
        coordinator = getter()
    except TypeError:
        try:
            coordinator = getter(training=False)
        except Exception:
            return
    except Exception:
        return
    if hasattr(coordinator, "reset_step"):
        try:
            coordinator.reset_step()
        except Exception:
            pass


class Cursor:
    """Global epoch-shuffled dataset order shared in lockstep across all ranks."""

    QUIET_AFTER = 5

    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed
        self.epoch, self.offset, self.visits, self.used = 0, 0, 0, 0
        self.order = None
        self.skips = Counter()

    def state_dict(self):
        return dict(
            epoch=self.epoch, offset=self.offset, visits=self.visits,
            used=self.used, skips=dict(self.skips),
        )

    def load_state_dict(self, values):
        self.epoch, self.offset, self.visits = (int(values[k]) for k in ("epoch", "offset", "visits"))
        self.used = int(values.get("used", 0))
        self.skips = Counter(values.get("skips", {}))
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

    def take(self, per_rank, device, logger):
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
                    self.used += 1
            reports = gather_objects(error)
            for r, message in enumerate(reports):
                if message and rank == 0:
                    tagged = message.startswith("[") and "]" in message
                    tag = message[1:message.index("]")] if tagged else "unreadable"
                    self.skips[tag] += 1
                    if not tagged or self.skips[tag] <= self.QUIET_AFTER:
                        logger.warning("rank %d skips %s condition: %s", r, tag, message)
            if all_ok(len(mine) >= per_rank, device):
                return mine
            rounds += 1
            if rounds * world > 2 * len(self.dataset) + world:
                raise RuntimeError(f"no readable condition in two dataset traversals ({dict(self.skips)})")


# --------------------------------------------------------------------------------------------------
# prompt conditioning, training window & calibration
# --------------------------------------------------------------------------------------------------

def prompt_embeds_for(pipe, sample, max_text_tokens, device):
    cached = sample.get("embeds")
    if cached is not None:
        return torch.from_numpy(np.asarray(cached, dtype=np.float32)).to(device)
    return encode_prompt_online(pipe, sample["prompt"], max_text_tokens, device)


def train_window(engine, pipe, conditions, args, pixel, device, gas):
    """Roll out this rank's prompts; one detached backward per (prompt, level)."""
    K, N = args.num_training_steps, args.students_per_prompt
    rank = dist.get_rank()
    records, micro_index = [], 0
    for sample, visit in conditions:
        width, height = sample["size"]
        pixels = torch.from_numpy(sample.pop("pixels"))
        teachers = encode_teachers(pipe, pixels, device)
        del pixels
        teachers = teachers[teacher_slots(teachers.shape[0], N).to(teachers.device)]
        embeds = prompt_embeds_for(pipe, sample, args.max_text_tokens, device)
        sample.pop("embeds", None)
        operator = QwenOperator(pipe, embeds, height, width, K, device, N)
        if operator.steps != K:
            raise RuntimeError(f"scheduler produced {operator.steps} steps, expected {K}")
        shape = (1,) + tuple(teachers.shape[1:])
        states = trajectory_noise(shape, device, N, args.seed, "student", visit)
        for level in range(K):
            sigma_next = float(operator.sigmas[level + 1])
            next_states = operator.transition(engine, states, level)
            targets = noised_targets(
                teachers, trajectory_noise(shape, device, N, args.seed, "teacher", visit, level), sigma_next
            )
            objective, gradient, pix = pixel.state_gradient(next_states, targets, level, "train", visit)
            finite = bool(torch.isfinite(objective)) and bool(torch.isfinite(gradient).all())
            if not all_ok(finite, device):
                raise FloatingPointError("non-finite loss or state gradient detected")
            with torch.no_grad():
                student = next_states.detach().float()
                records.append(dict(
                    rank=rank, visit=visit, source_line=sample["source_line"], canvas=[width, height],
                    source_size=sample["source_size"], level=level, sigma=sigma_next,
                    loss=float(objective), dino=pix["dino"],
                    tokens_s=pix["tokens_s"], tokens_t=pix["tokens_t"],
                    state_grad_rms=float(gradient.float().square().mean().sqrt()),
                    state_grad_max=float(gradient.float().abs().max()),
                    student_rms=float(student.square().mean().sqrt()),
                    teacher_rms=float(targets.square().mean().sqrt()),
                    mean_gap=float((student.mean() - targets.mean()).abs()),
                    std_ratio=float(student.std() / targets.std().clamp_min(1e-8)),
                ))
            if engine.is_gradient_accumulation_boundary() != (micro_index == gas - 1):
                raise RuntimeError("unexpected gradient accumulation boundary inside rollout")
            engine.backward(surrogate(next_states, gradient))
            engine.step()
            micro_index += 1
            states = next_states.detach()
            del next_states, targets, gradient
        del states, teachers, operator, embeds
    if micro_index != gas:
        raise RuntimeError(f"incomplete gradient accumulation window ({micro_index} vs {gas})")
    return records


@torch.no_grad()
def calibrate(engine, pipe, pixel, dataset, args, device, logger):
    """Estimate initial sigma=0 student-vs-teacher gap to normalize the DINOv2 Energy Distance."""
    K = args.num_training_steps
    C = max(2, args.students_per_prompt + args.students_per_prompt % 2)
    calib_seed = args.seed if args.calib_order == "training" else args.seed + 7919
    cursor = Cursor(dataset, calib_seed)
    conditions = cursor.take(args.calib_conditions, device, logger)
    sums = torch.zeros(K, 2, dtype=torch.float64, device=device)
    count = torch.zeros(1, dtype=torch.float64, device=device)
    transformer = engine.module
    was_training = transformer.training
    transformer.eval()
    for sample, visit in conditions:
        width, height = sample["size"]
        teachers = encode_teachers(pipe, torch.from_numpy(sample["pixels"]), device)
        teachers = teachers[teacher_slots(teachers.shape[0], C).to(teachers.device)]
        embeds = prompt_embeds_for(pipe, sample, args.max_text_tokens, device)
        operator = QwenOperator(pipe, embeds, height, width, K, device, C)
        shape = (1,) + tuple(teachers.shape[1:])
        states = trajectory_noise(shape, device, C, args.seed, "calib", visit)
        for level in range(K):
            states = operator.transition(transformer, states, level)
            targets = noised_targets(
                teachers, trajectory_noise(shape, device, C, args.seed, "calib-teacher", visit, level),
                operator.sigmas[level + 1],
            )
            terms = pixel.calibration_terms(states, targets, ("calib", visit, level))
            sums[level] += torch.tensor(terms, dtype=torch.float64, device=device)
        count += 1
        del teachers, operator, states, embeds
    if was_training:
        transformer.train()
    torch.cuda.empty_cache()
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
# optional periodic benchmark (ZeRO-3 safe: all ranks execute identical forward counts)
# --------------------------------------------------------------------------------------------------

def _shared_done_ids(samples, folder):
    done = sorted(
        int(s["id"]) for s in samples
        if (folder / f"{int(s['id']):04d}.png").is_file()
    )
    if dist.get_world_size() > 1:
        payload = [done]
        dist.broadcast_object_list(payload, src=0)
        done = payload[0]
    return set(done)


def _benchmark_plan(samples, done_ids, rank, world):
    todo = [s for s in samples if int(s["id"]) not in done_ids]
    if not todo:
        return []
    per_rank = -(-len(todo) // world)
    plan = [(s, True) for s in todo[rank::world]]
    plan += [(todo[0], False)] * (per_rank - len(plan))
    return plan


@torch.no_grad()
def render_benchmark(engine, pipe, samples, canvases, folder, args, text_cache, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    folder.mkdir(parents=True, exist_ok=True)
    engine.eval()
    settle_zero3_params(engine)
    pipe.set_progress_bar_config(disable=True)
    plan = _benchmark_plan(samples, _shared_done_ids(samples, folder), rank, world)
    written = 0
    try:
        for sample, save in plan:
            sid = int(sample["id"])
            width, height = canvases[sid]
            prompt = str(sample["prompt"]).strip()
            if text_cache is not None:
                emb = torch.from_numpy(
                    np.asarray(text_cache.get(prompt, args.max_text_tokens), dtype=np.float32)
                ).to(device=device, dtype=torch.bfloat16).unsqueeze(0)
            else:
                emb = encode_prompt_online(pipe, prompt, args.max_text_tokens, device).to(torch.bfloat16).unsqueeze(0)
            mask = torch.ones(1, emb.shape[1], device=device, dtype=torch.long)
            result = pipe(
                prompt=None,
                prompt_embeds=emb,
                prompt_embeds_mask=mask,
                true_cfg_scale=TRUE_CFG_SCALE,
                height=height, width=width,
                num_inference_steps=int(args.num_training_steps),
                max_sequence_length=args.max_text_tokens,
                generator=torch.Generator(device="cpu").manual_seed(int(sample["seed"])),
                output_type="pil" if save else "latent",
            )
            if save:
                save_png(result.images[0], folder / f"{sid:04d}.png")
                written += 1
    finally:
        engine.train()
    return written


def benchmark_at(step, engine, pipe, samples, canvases, args, text_cache, device, logger, writer, closeness, state):
    if not samples:
        return
    root = Path(args.output_dir) / "benchmark"
    folder = root / f"step_{step}"
    started = time.monotonic()
    render_benchmark(engine, pipe, samples, canvases, folder, args, text_cache, device)
    torch.cuda.empty_cache()
    dist.barrier()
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
    dist.barrier()


# --------------------------------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------------------------------

def save_checkpoint(step, engine, cursor, args, contract, fingerprint, logger):
    root = Path(args.output_dir) / "checkpoints"
    if dist.get_rank() == 0:
        root.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    ckpt_path = root / f"step-{step}.safetensors"
    save_transformer_checkpoint(engine.module, str(ckpt_path))
    if args.save_training_state:
        local_rng = dict(
            torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
            numpy=np.random.get_state(), python=random.getstate(),
        )
        state_root = root / "training_state"
        engine.save_checkpoint(
            str(state_root), tag=f"step-{step}",
            client_state=dict(
                step=step, cursor=cursor.state_dict(),
                fingerprint=fingerprint, contract=contract, rng=local_rng,
            ),
        )
    dist.barrier()
    if dist.get_rank() == 0:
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
        if args.save_training_state:
            state_dir = root / "training_state"
            for old in state_dir.glob("step-*"):
                if old.name != f"step-{step}" and old.is_dir():
                    shutil.rmtree(old)
            (state_dir / "latest").write_text(f"step-{step}\n")
        logger.info("saved checkpoint %s", ckpt_path)
    dist.barrier()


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


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA and DeepSpeed")
    import deepspeed

    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    if local_rank < 0:
        raise RuntimeError("Launch with torchrun --standalone --nproc_per_node=<gpus> train_daro_qwen.py ...")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    timeout = set_collective_timeout(args.dist_timeout_minutes)
    deepspeed.init_distributed(dist_backend="nccl", timeout=timeout)
    rank, world = dist.get_rank(), dist.get_world_size()

    torch.manual_seed(args.seed + rank)
    np.random.seed((args.seed + rank) % 2**32)
    random.seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = False

    root = Path(args.output_dir)
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    state_dir = root / "checkpoints" / "training_state"
    if not args.resume and (state_dir / "latest").is_file():
        args.resume = str(state_dir)
    if not args.resume and ((root / "metrics.jsonl").exists() or (root / "checkpoints").exists()):
        raise ValueError(f"{root} already contains a run; choose a new --output-dir or pass --resume")
    writer, logger = setup_logging(root, rank)

    # ---- dataset & optional text cache -----------------------------------------------------------
    text_cache = (
        TextEmbeddingCache(args.text_cache, reload_seconds=args.text_cache_reload_seconds)
        if args.text_cache else None
    )
    images = (
        ImageSource(
            args.image_cache_dir, args.extra_image_cache_dirs, download=args.download,
            timeout=args.url_timeout, retries=args.url_retries, threads=args.prefetch_threads,
        )
        if (args.image_cache_dir or args.extra_image_cache_dirs) else None
    )

    holdout, samples = [], []
    if args.benchmark_dir and benchmark_manifest(args.benchmark_dir) is not None:
        all_samples = load_manifest(args.benchmark_dir, images=images)
        samples = all_samples[:args.benchmark_samples] if args.benchmark_samples else all_samples
        if args.benchmark_holdout:
            holdout = [str(s.get("prompt", "")).strip() for s in all_samples]
    elif args.benchmark_every:
        raise FileNotFoundError(f"--benchmark-every > 0 requires manifest.json in --benchmark-dir ({args.benchmark_dir!r})")

    dataset = TeacherDataset(
        args.data_jsonl, text_cache=text_cache, max_tokens=args.max_text_tokens,
        max_teachers=args.teachers_per_prompt, canvas=args.canvas,
        max_pixels=args.max_pixels, min_pixels=args.min_pixels, max_aspect=args.max_aspect,
        images=images, exclude_prompts=holdout,
        allow_missing_text=args.allow_missing_text, image_root=args.image_root,
    )
    fingerprints = gather_objects(dataset.fingerprint)
    if not len(dataset):
        raise RuntimeError(f"no usable training rows: {dict(dataset.skipped)}")
    if len(set(fingerprints)) != 1:
        raise RuntimeError("all ranks must see the exact same dataset")
    logger.info(
        "rollout_mode=%s (N=%d students x M=%d teachers) | conditions=%d skipped=%s remote=%d | canvas=%s",
        args.rollout_mode, args.students_per_prompt, args.teachers_per_prompt,
        len(dataset), dict(dataset.skipped), dataset.remote_rows, dataset.describe_canvas(),
    )
    for line in dataset.describe():
        logger.info("  data %s", line)

    # ---- model & DeepSpeed engine ----------------------------------------------------------------
    pipe = build_pipeline(args.model_dir, torch_dtype=torch.bfloat16, load_text_encoder=(text_cache is None))
    if args.check_lightning_schedule:
        validate_scheduler(pipe.scheduler, num_steps=args.num_training_steps)

    if text_cache is not None:
        equivalent = []
        if args.text_cache_model_dir:
            verdict = [None]
            if rank == 0:
                ok, report = encoder_equivalence(args.model_dir, args.text_cache_model_dir)
                verdict = [dict(ok=ok, report=report)]
            dist.broadcast_object_list(verdict, src=0)
            if not verdict[0]["ok"]:
                raise RuntimeError(
                    f"text_encoder/ or tokenizer/ of {args.text_cache_model_dir} differ from {args.model_dir}: "
                    f"{verdict[0]['report']}"
                )
            equivalent = [args.text_cache_model_dir]
        text_cache.check_compatible(
            args.model_dir, pipe.prompt_template_encode, pipe.prompt_template_encode_start_idx,
            equivalent_models=equivalent,
        )
        logger.info("text conditioning: offline cache %s (%d prompts)", args.text_cache, len(text_cache))
    else:
        pipe.text_encoder.requires_grad_(False)
        pipe.text_encoder.eval()
        pipe.text_encoder.to(device)
        logger.info("text conditioning: online Qwen2.5-VL encoder (pass --text-cache to save ~17 GiB VRAM/GPU)")

    facts = describe_pipeline(pipe)
    logger.info("pipeline: %s", facts)
    if facts["transformer_in_channels"] != 4 * facts["latent_channels"]:
        raise ValueError(f"unexpected packed transformer geometry: {facts}")
    if facts["guidance_embeds"]:
        raise ValueError("expected guidance-free Qwen-Image-Lightning transformer")
    if text_cache is not None and text_cache.dim != facts["joint_attention_dim"]:
        raise ValueError(f"text cache dim {text_cache.dim} != transformer dim {facts['joint_attention_dim']}")

    if args.init_checkpoint:
        load_transformer_checkpoint(pipe.transformer, args.init_checkpoint, verbose=(rank == 0))

    pipe.vae.requires_grad_(False)
    pipe.vae.eval()
    pipe.vae.to(device=device, dtype=torch.bfloat16)
    pipe.transformer.requires_grad_(True)
    if not args.no_gradient_checkpointing:
        pipe.transformer.enable_gradient_checkpointing()

    gas = args.prompts_per_rank * args.num_training_steps
    ds_cfg_path = Path(args.deepspeed_config)
    if not ds_cfg_path.is_file():
        ds_cfg_path = Path(__file__).resolve().parent / args.deepspeed_config
    with open(ds_cfg_path, encoding="utf-8") as handle:
        ds_config = json.load(handle)
    stage = int(ds_config.get("zero_optimization", {}).get("stage", 0))
    if stage not in (2, 3):
        raise ValueError(f"Qwen-Image 20B requires DeepSpeed ZeRO-2 or ZeRO-3, got stage {stage}")
    offload = bool(ds_config.get("zero_optimization", {}).get("offload_optimizer"))
    ds_config.update(
        gradient_accumulation_steps=gas,
        train_micro_batch_size_per_gpu=1,
        train_batch_size=gas * world,
        gradient_clipping=args.max_grad_norm,
    )
    if "optimizer" in ds_config:
        raise ValueError("remove 'optimizer' from DeepSpeed config; CLI flags configure the optimizer directly")

    pipe.transformer.to(device)
    parameters = [p for p in pipe.transformer.parameters() if p.requires_grad]
    if offload:
        optimizer = deepspeed.ops.adam.DeepSpeedCPUAdam(
            parameters, lr=args.lr, betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_eps, weight_decay=args.weight_decay, adamw_mode=True,
        )
    else:
        optimizer = torch.optim.AdamW(
            parameters, lr=args.lr, betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_eps, weight_decay=args.weight_decay,
        )
    engine, _, _, _ = deepspeed.initialize(model=pipe.transformer, optimizer=optimizer, config=ds_config)
    pipe.transformer = engine.module
    engine.train()
    logger.info("DeepSpeed ZeRO-%d | optimizer=%s | GAS=%d", stage, type(optimizer).__name__, gas)

    contract = dict(
        world=world, gas=gas, seed=args.seed, rollout_mode=args.rollout_mode,
        steps=args.num_training_steps, prompts_per_rank=args.prompts_per_rank,
        lr=args.lr, max_grad_norm=args.max_grad_norm, max_text_tokens=args.max_text_tokens,
        model_dir=os.path.abspath(args.model_dir),
        text_cache=os.path.abspath(args.text_cache) if args.text_cache else "",
        canvas=args.canvas, max_pixels=args.max_pixels, min_pixels=args.min_pixels, max_aspect=args.max_aspect,
        dino_model=args.dino_model, dino_layer=args.dino_layer,
        crop_px=args.crop_px, decode_tile_px=args.decode_tile_px,
        crops=args.crops_per_image, teacher_crops=args.teacher_crops_per_image,
        crop_margin=args.crop_margin, pixel_max_tokens=args.pixel_max_tokens,
        level_weights=args.level_weights, data=[os.path.abspath(p) for p in args.data_jsonl],
    )

    cursor = Cursor(dataset, args.seed)
    start_step = 0
    if args.resume:
        loaded, state = engine.load_checkpoint(args.resume)
        if loaded is None or state is None:
            raise RuntimeError(f"no DeepSpeed training_state found at {args.resume}")
        if state.get("fingerprint") != dataset.fingerprint or state.get("contract") != contract:
            raise ValueError("resume failed: training config or dataset differs; use --init-checkpoint with a new --output-dir")
        cursor.load_state_dict(state["cursor"])
        start_step = int(state["step"])
        rng = state.get("rng")
        if rng is not None:
            torch.set_rng_state(rng["torch"].cpu())
            torch.cuda.set_rng_state(rng["cuda"].cpu(), device)
            np.random.set_state(rng["numpy"])
            random.setstate(rng["python"])
        if rank == 0:
            for name in ("metrics.jsonl", "benchmark_metrics.jsonl"):
                moved = set_aside_rows_after(root / name, start_step)
                if moved:
                    logger.info("resume: archived %d row(s) of %s after step %d", moved, name, start_step)
        logger.info("resumed full training state at step %d from %s", start_step, args.resume)

    if rank == 0:
        (root / "args.json").write_text(json.dumps(vars(args), indent=2))
    dataset.prefetch(cursor.upcoming(rank, world, args.prefetch))

    # ---- observer & calibration ------------------------------------------------------------------
    dino = load_dino(args.dino_model, device, "--dino-model", full_image=(args.crop_px == 0))
    if not 1 <= args.dino_layer <= int(dino.model.config.num_hidden_layers):
        raise ValueError(f"--dino-layer {args.dino_layer} out of range for observer")
    pixel = PixelCorridor(pipe, dino, args, device)
    calibration_path = root / "pixel_calibration.json"
    if start_step and calibration_path.is_file():
        calibration = pixel.load_normalisers(calibration_path)
    else:
        logger.info(
            "calibrating %s observer on %d condition(s) per rank",
            "full-image" if args.crop_px == 0 else "windowed", args.calib_conditions,
        )
        calibration = calibrate(engine, pipe, pixel, dataset, args, device, logger)
        if rank == 0:
            calibration_path.write_text(json.dumps(calibration, indent=2))
    decode_desc = f"{args.decode_tile_px}px tiles" if args.decode_tile_px else "full canvas"
    geom_desc = (
        f"{pixel.crops}/{pixel.teacher_crops} windows x {args.crop_px}px" if args.crop_px
        else f"full image, VAE decode {decode_desc}"
    )
    logger.info(
        "corridor: DINO block %d, %s, max_tokens=%s; c_dino=%.4g",
        args.dino_layer, geom_desc, args.pixel_max_tokens or "all", pixel.c_dino,
    )
    for row in calibration.get("per_level", []):
        logger.info(
            "  calib level %d: loss %.3f (floor %.3f) | dino %.4g (floor %.4g)",
            row["level"], row["loss"], row["loss_floor"], row["dino_student"], row["dino_floor"],
        )

    # ---- optional benchmark ----------------------------------------------------------------------
    canvases = {
        int(s["id"]): benchmark_canvas(s, canvas=args.canvas, max_pixels=args.max_pixels)
        for s in samples
    }
    if samples and args.benchmark_every and text_cache is not None:
        missing = [s["id"] for s in samples if str(s["prompt"]).strip() not in text_cache]
        if missing:
            raise RuntimeError(
                f"benchmark prompts {missing[:5]} are missing from --text-cache; "
                "run precompute_text_embeds.py --benchmark-dir first"
            )
    closeness, closeness_state = None, {}
    if samples and args.benchmark_every and args.closeness_layers and rank == 0:
        same = args.closeness_model == args.dino_model
        ruler = dino if same else load_dino(args.closeness_model, device, "--closeness-model")
        closeness = Closeness(ruler, samples, canvases, args.closeness_layers)
        logger.info(
            "benchmark closeness ruler: %s blocks %s (%d references)",
            args.closeness_model, args.closeness_layers, len(closeness.samples),
        )
    if samples and args.benchmark_every and not args.skip_initial_benchmark:
        benchmark_at(start_step, engine, pipe, samples, canvases, args, text_cache, device, logger, writer, closeness, closeness_state)

    # ---- training loop ---------------------------------------------------------------------------
    logger.info(
        "training: K=%d, mode=%s, %d prompt(s)/rank x %d ranks = %d pairs/update, GAS=%d, lr=%g",
        args.num_training_steps, args.rollout_mode, args.prompts_per_rank, world,
        args.prompts_per_rank * world, gas, args.lr,
    )
    for step in range(start_step + 1, args.max_train_steps + 1):
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        conditions = cursor.take(args.prompts_per_rank, device, logger)
        dataset.prefetch(cursor.upcoming(rank, world, args.prefetch))
        records = train_window(engine, pipe, conditions, args, pixel, device, gas)
        grad_norm = engine.get_global_grad_norm()
        grad_norm = float(grad_norm) if grad_norm is not None else float("nan")
        peak_gib = torch.cuda.max_memory_allocated(device) / 2**30
        gathered = gather_objects(dict(records=records, peak=peak_gib))

        if rank == 0:
            every = [r for g in gathered for r in g["records"]]
            per_level = []
            for level in range(args.num_training_steps):
                rows = [r for r in every if r["level"] == level]
                per_level.append(dict(
                    level=level,
                    **{
                        key: float(np.nanmean([r[key] for r in rows]))
                        for key in ("sigma", "loss", "dino", "state_grad_rms",
                                    "student_rms", "teacher_rms", "mean_gap", "std_ratio")
                    },
                    state_grad_max=float(max(r["state_grad_max"] for r in rows)),
                ))
            peaks = [g["peak"] for g in gathered]
            summary = dict(
                step=step, epoch=cursor.epoch, visits=cursor.visits,
                pairs=cursor.used * world, pairs_this_step=args.prompts_per_rank * world,
                seconds=time.monotonic() - started, grad_norm=grad_norm, lr=args.lr,
                loss=float(np.mean([r["loss"] for r in every])),
                peak_gib_by_rank=peaks, per_level=per_level, records=every,
            )
            io_stat = writer.status()
            summary.update(io_pending=io_stat["pending"], io_blocked_seconds=io_stat["blocked_seconds"])
            writer.append_jsonl(root / "metrics.jsonl", summary)
            logger.info(
                "step=%d loss=%.5g grad_norm=%.3g %.0fs peak=%.1fGiB | loss/level %s | dino/level %s",
                step, summary["loss"], grad_norm, summary["seconds"], max(peaks or [0.0]),
                " ".join(f"{p['loss']:.4g}" for p in per_level),
                " ".join(f"{p['dino']:.4g}" for p in per_level),
            )
            if step % 50 == 0 or step == start_step + 1:
                logger.info(
                    "data: pairs=%d skips=%s fits=%s canvases=%s tokens(s,t)=%s",
                    summary["pairs"], dict(cursor.skips), dict(dataset.fits),
                    sorted({tuple(r["canvas"]) for r in every}),
                    sorted({(r["tokens_s"], r["tokens_t"]) for r in every}),
                )
            for stall in writer.take_stalls():
                logger.warning("storage stall: write to %s blocked %.0fs", stall["target"], stall["seconds"])

        if step % args.checkpointing_steps == 0 or step == args.max_train_steps:
            save_checkpoint(step, engine, cursor, args, contract, dataset.fingerprint, logger)
        if samples and args.benchmark_every and step % args.benchmark_every == 0:
            benchmark_at(step, engine, pipe, samples, canvases, args, text_cache, device, logger, writer, closeness, closeness_state)

    logger.info("training complete")
    dist.barrier()
    if images is not None:
        images.close()
    dist.destroy_process_group()
    writer.close()


if __name__ == "__main__":
    main()
