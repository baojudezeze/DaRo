"""Dataset loading, canvas fitting, optional URL caching, offline prompt embedding cache, and benchmark helpers.

Each JSONL line represents one training condition:
    {"prompt": "...", "image": "path/to/img.png"}
or (for multi-reference modes such as 4x4):
    {"prompt": "...", "teacher_images": ["path/1.png", "path/2.png", "path/3.png", "path/4.png"]}

Two canvas modes are supported:
* ``native`` (default): keep the teacher image's aspect ratio, Lanczos-downscale only if area
  exceeds ``max_pixels`` (default 1536x1024), center-crop to 16px multiples, never upscale.
* ``bucket``: Lanczos cover-resize and center-crop to the nearest ~1.5MP aspect bucket.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import threading
import time
import urllib.request

import numpy as np
from PIL import Image

from arguments import DEFAULT_MAX_ASPECT, DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS

BUCKET_RATIOS = (
    (1248, 1248),                  # 1:1
    (1440, 1088), (1088, 1440),    # 4:3
    (1536, 1024), (1024, 1536),    # 3:2
    (1664, 928), (928, 1664),      # 16:9
    (1888, 832), (832, 1888),      # 21:9
)
NATIVE_MULTIPLE = 16  # vae_scale_factor (8) x 2x2 patch packing

INDEX_NAME = "index.json"
BLOB_NAME = "embeds.bin"
ENCODER_PARTS = ("text_encoder", "tokenizer")


# --------------------------------------------------------------------------------------------------
# image & canvas helpers
# --------------------------------------------------------------------------------------------------

def native_canvas_and_resize(width: int, height: int, max_pixels: int = DEFAULT_MAX_PIXELS):
    """Return ``((canvas_w, canvas_h), (resized_w, resized_h))`` floored to 16px multiples."""
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"image size must be positive, got {width}x{height}")
    resized = (width, height)
    if max_pixels and width * height > int(max_pixels):
        scale = math.sqrt(float(max_pixels) / (width * height))
        resized = (max(1, int(width * scale)), max(1, int(height * scale)))
    w = resized[0] // NATIVE_MULTIPLE * NATIVE_MULTIPLE
    h = resized[1] // NATIVE_MULTIPLE * NATIVE_MULTIPLE
    if w < NATIVE_MULTIPLE or h < NATIVE_MULTIPLE:
        raise ValueError(f"image {width}x{height} is too small for a Qwen-Image canvas")
    return (w, h), resized


def native_canvas(width: int, height: int, max_pixels: int = DEFAULT_MAX_PIXELS):
    return native_canvas_and_resize(width, height, max_pixels)[0]


def native_skip_reason(width: int, height: int, min_pixels: int = DEFAULT_MIN_PIXELS,
                       max_aspect: float = DEFAULT_MAX_ASPECT):
    width, height = int(width), int(height)
    if min(width, height) < NATIVE_MULTIPLE or (min_pixels and width * height < int(min_pixels)):
        return "too_small"
    if max_aspect and max(width, height) / max(min(width, height), 1) > float(max_aspect):
        return "aspect"
    return None


def nearest_bucket(width: int, height: int):
    aspect = float(width) / max(float(height), 1.0)
    return min(BUCKET_RATIOS, key=lambda size: abs(math.log(aspect) - math.log(size[0] / size[1])))


def to_native_canvas(image: Image.Image, canvas, resized):
    if image.size != tuple(resized):
        image = image.resize(tuple(resized), resample=Image.Resampling.LANCZOS)
    left = (image.size[0] - canvas[0]) // 2
    top = (image.size[1] - canvas[1]) // 2
    return image.crop((left, top, left + canvas[0], top + canvas[1]))


def to_bucket(image: Image.Image, bucket):
    """Lanczos cover-resize + center crop to ``bucket`` = (w, h)."""
    width, height = image.size
    scale = max(bucket[0] / width, bucket[1] / height)
    size = (max(bucket[0], int(round(width * scale))), max(bucket[1], int(round(height * scale))))
    if size != image.size:
        image = image.resize(size, resample=Image.Resampling.LANCZOS)
    left, top = round((size[0] - bucket[0]) / 2), round((size[1] - bucket[1]) / 2)
    return image.crop((left, top, left + bucket[0], top + bucket[1]))


def has_transparency(image: Image.Image) -> bool:
    if image.mode in ("RGBA", "LA"):
        return True
    return image.mode == "P" and "transparency" in image.info


def to_rgb_safely(image: Image.Image, bg=(255, 255, 255)) -> Image.Image:
    if has_transparency(image):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, bg)
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _is_url(value: str) -> bool:
    return value.startswith("http://") or value.startswith("https://")


def cache_path_for_url(url: str, cache_dir: str) -> str:
    ext = os.path.splitext(url.split("?")[0])[1] or ".jpg"
    name = hashlib.sha256(url.encode()).hexdigest()[:32] + ext
    return os.path.join(cache_dir, name)


def resolve_local_image(raw_path, jsonl_dir, image_root=""):
    """Resolve a local image path against absolute path, --image-root, or the JSONL directory."""
    expanded = Path(raw_path).expanduser()
    if expanded.is_absolute():
        if expanded.is_file():
            return expanded.resolve()
    else:
        if image_root:
            candidate = (Path(image_root).expanduser() / expanded).resolve()
            if candidate.is_file():
                return candidate
        rel = (Path(jsonl_dir) / expanded).resolve()
        if rel.is_file():
            return rel
    for fallback in (Path(jsonl_dir) / "images" / expanded.name, Path(jsonl_dir) / expanded.name):
        if fallback.is_file():
            return fallback.resolve()
    if image_root:
        candidate = Path(image_root).expanduser() / expanded.name
        if candidate.is_file():
            return candidate.resolve()
    return (expanded if expanded.is_absolute() else (Path(jsonl_dir) / expanded)).resolve()


def teacher_image_candidates(item):
    """Extract candidate image path(s)/URL(s) from a JSONL row."""
    value = item.get("teacher_images")
    if value is None:
        value = item.get("images")
    if value is None:
        value = item.get("image")
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(entry).strip() for entry in value if str(entry).strip()]
    return []


# --------------------------------------------------------------------------------------------------
# optional remote URL cache
# --------------------------------------------------------------------------------------------------

class DownloadError(OSError):
    """Raised when a remote teacher image is not cached and cannot be fetched."""


class ImageSource:
    """URL -> local file resolver with a writable primary cache and optional read-only caches."""

    def __init__(self, cache_dir="", extra_dirs=(), download=False, timeout=20.0, retries=2, threads=4):
        self.cache_dir = str(cache_dir or "")
        self.extra_dirs = [str(d) for d in (extra_dirs or ()) if d]
        self.download = bool(download) and bool(self.cache_dir)
        self.timeout, self.retries = float(timeout), int(retries)
        self.threads = int(threads)
        self._lock = threading.Lock()
        self._inflight = {}
        self._failed = set()
        self._executor = None
        self.counts = Counter()
        if self.download:
            os.makedirs(self.cache_dir, exist_ok=True)

    def describe(self):
        return (
            f"cache {self.cache_dir or '<none>'} (+{len(self.extra_dirs)} read-only: "
            f"{', '.join(self.extra_dirs) or '-'}), download {'on' if self.download else 'off'}, "
            f"{self.threads} prefetch threads"
        )

    def stats(self):
        with self._lock:
            return dict(self.counts, failed_urls=len(self._failed), inflight=len(self._inflight))

    def cached_path(self, url):
        for directory in [self.cache_dir] + self.extra_dirs:
            if not directory:
                continue
            path = cache_path_for_url(url, directory)
            try:
                if os.path.getsize(path) > 0:
                    return path
            except OSError:
                continue
        return None

    def _fetch(self, url):
        last = None
        target = cache_path_for_url(url, self.cache_dir)
        for attempt in range(self.retries + 1):
            temporary = f"{target}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = response.read()
                if not payload:
                    raise DownloadError("empty response")
                with Image.open(io.BytesIO(payload)) as probe:
                    probe.verify()
                with open(temporary, "wb") as handle:
                    handle.write(payload)
                os.replace(temporary, target)
                with self._lock:
                    self.counts["downloaded"] += 1
                return target
            except Exception as error:
                last = error
                try:
                    os.remove(temporary)
                except OSError:
                    pass
                if attempt < self.retries:
                    time.sleep(1.0 + attempt)
        with self._lock:
            self._failed.add(url)
            self.counts["download_failed"] += 1
        raise DownloadError(f"{type(last).__name__}: {last}")

    def _fetch_tracked(self, url):
        try:
            return self._fetch(url)
        finally:
            with self._lock:
                self._inflight.pop(url, None)

    def path(self, url):
        cached = self.cached_path(url)
        if cached is not None:
            with self._lock:
                self.counts["cache_hit"] += 1
            return cached
        with self._lock:
            future = self._inflight.get(url)
            failed = url in self._failed
        if future is not None:
            try:
                return future.result(timeout=self.timeout * (self.retries + 2) + 30)
            except Exception as error:
                raise DownloadError(f"prefetch failed: {error}") from error
        if failed:
            raise DownloadError("failed earlier in this run")
        if not self.download:
            raise DownloadError("not cached and downloading is off")
        return self._fetch(url)

    def prefetch(self, urls):
        if not self.download or self.threads <= 0:
            return 0
        started = 0
        for url in urls:
            if not _is_url(url) or self.cached_path(url) is not None:
                continue
            with self._lock:
                if url in self._inflight or url in self._failed:
                    continue
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(self.threads, thread_name_prefix="image-prefetch")
                self._inflight[url] = self._executor.submit(self._fetch_tracked, url)
                self.counts["prefetched"] += 1
                started += 1
        return started

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None


# --------------------------------------------------------------------------------------------------
# offline Qwen2.5-VL prompt embedding cache (optional; saves ~17 GiB VRAM per GPU)
# --------------------------------------------------------------------------------------------------

def prompt_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _sha256(path, chunk=64 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def encoder_equivalence(model_dir: str, other_dir: str):
    """Check whether ``text_encoder/`` and ``tokenizer/`` of two diffusers directories are byte-identical."""
    report = dict(model_dir=os.path.abspath(model_dir), other_dir=os.path.abspath(other_dir), parts={})
    ok = True
    for part in ENCODER_PARTS:
        a_root = os.path.join(model_dir, part)
        b_root = os.path.join(other_dir, part)
        info = dict(files=0, same_file=0, hashed=0, problems=[])
        if not os.path.isdir(a_root) or not os.path.isdir(b_root):
            info["problems"].append("missing directory")
        else:
            def listing(root):
                out = set()
                for base, _, names in os.walk(root, followlinks=True):
                    for name in names:
                        if not name.startswith("."):
                            out.add(os.path.relpath(os.path.join(base, name), root))
                return out

            a_files, b_files = listing(a_root), listing(b_root)
            if a_files != b_files:
                info["problems"].append(
                    f"file lists differ: only in {model_dir}: {sorted(a_files - b_files)[:5]}, "
                    f"only in {other_dir}: {sorted(b_files - a_files)[:5]}"
                )
            for name in sorted(a_files & b_files):
                a, b = os.path.join(a_root, name), os.path.join(b_root, name)
                info["files"] += 1
                if os.path.realpath(a) == os.path.realpath(b):
                    info["same_file"] += 1
                    continue
                if os.path.getsize(a) != os.path.getsize(b):
                    info["problems"].append(f"{name}: size differs")
                    continue
                info["hashed"] += 1
                if _sha256(a) != _sha256(b):
                    info["problems"].append(f"{name}: sha256 differs")
            if not info["files"]:
                info["problems"].append("no files")
        ok = ok and not info["problems"]
        report["parts"][part] = info
    report["identical"] = ok
    return ok, report


class TextEmbeddingCacheWriter:
    """Append-only writer used by ``precompute_text_embeds.py``."""

    def __init__(self, cache_dir: str, dim: int, meta: dict, append: bool = False):
        os.makedirs(cache_dir, exist_ok=True)
        self.cache_dir = cache_dir
        self.dim = int(dim)
        self.meta = dict(meta)
        self.entries = {}
        self.rows = 0
        index_path = os.path.join(cache_dir, INDEX_NAME)
        blob_path = os.path.join(cache_dir, BLOB_NAME)
        if append and os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as handle:
                payload = json.load(handle)
            stored_dim = int(payload["meta"]["dim"])
            if stored_dim != self.dim:
                raise ValueError(f"existing cache has dim {stored_dim}, encoder produces {self.dim}")
            self.entries = {k: list(v) for k, v in payload["entries"].items()}
            self.rows = int(payload["meta"]["rows"])
            self.meta = {**payload["meta"], **self.meta}
            on_disk = os.path.getsize(blob_path) // (2 * self.dim)
            if on_disk < self.rows:
                raise ValueError(f"{blob_path} holds {on_disk} rows but index expects {self.rows}")
            self._handle = open(blob_path, "r+b")
            self._handle.truncate(self.rows * 2 * self.dim)
            self._handle.seek(0, os.SEEK_END)
        else:
            self._handle = open(blob_path, "wb")

    def __contains__(self, prompt: str) -> bool:
        return prompt_key(prompt) in self.entries

    def add(self, prompt: str, embedding: np.ndarray) -> bool:
        key = prompt_key(prompt)
        if key in self.entries:
            return False
        value = np.ascontiguousarray(embedding, dtype=np.float16)
        if value.ndim != 2 or value.shape[1] != self.dim:
            raise ValueError(f"expected (L, {self.dim}) embedding, got {value.shape}")
        self._handle.write(value.tobytes())
        self.entries[key] = [self.rows, int(value.shape[0])]
        self.rows += int(value.shape[0])
        return True

    def publish(self):
        self._handle.flush()
        os.fsync(self._handle.fileno())
        payload = {
            "meta": {
                **self.meta, "dim": self.dim, "rows": self.rows,
                "count": len(self.entries), "dtype": "float16",
            },
            "entries": self.entries,
        }
        index_path = os.path.join(self.cache_dir, INDEX_NAME)
        temporary = index_path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(temporary, index_path)
        return payload["meta"]

    def close(self):
        meta = self.publish()
        self._handle.close()
        return meta


class TextEmbeddingCache:
    """Read-only memmap view over precomputed Qwen2.5-VL prompt embeddings."""

    def __init__(self, cache_dir: str, reload_seconds: float = 0.0):
        self.cache_dir = cache_dir
        index_path = os.path.join(cache_dir, INDEX_NAME)
        if not os.path.isfile(index_path):
            raise FileNotFoundError(
                f"no prompt embedding cache at {cache_dir}; build it with precompute_text_embeds.py "
                "or omit --text-cache to encode prompts online"
            )
        self.reload_seconds = float(reload_seconds or 0.0)
        self._stat = None
        self._last_reload = 0.0
        self._blob = None
        self._load_index()

    def _index_path(self):
        return os.path.join(self.cache_dir, INDEX_NAME)

    def _load_index(self):
        path = self._index_path()
        stat = os.stat(path)
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        self.meta = payload["meta"]
        self.entries = payload["entries"]
        self.dim = int(self.meta["dim"])
        self.rows = int(self.meta["rows"])
        self._stat = (stat.st_mtime_ns, stat.st_size)
        self._last_reload = time.monotonic()
        self._blob = None
        return self.rows

    def reload_if_grown(self, force: bool = False):
        if not self.reload_seconds and not force:
            return False
        if not force and time.monotonic() - self._last_reload < self.reload_seconds:
            return False
        try:
            stat = os.stat(self._index_path())
        except OSError:
            return False
        self._last_reload = time.monotonic()
        if (stat.st_mtime_ns, stat.st_size) == self._stat:
            return False
        before = len(self.entries)
        self._load_index()
        return len(self.entries) != before

    def check_compatible(self, model_dir: str, template: str, drop_idx: int, equivalent_models=()):
        stored_model = os.path.abspath(os.path.expanduser(self.meta.get("model_dir", "")))
        wanted_model = os.path.abspath(os.path.expanduser(model_dir))
        accepted = {wanted_model} | {os.path.abspath(os.path.expanduser(m)) for m in equivalent_models}
        if stored_model not in accepted:
            # Also accept when text_encoder/ and tokenizer/ symlink to the same real directory.
            same_encoder = (
                os.path.isdir(stored_model)
                and os.path.isdir(wanted_model)
                and all(
                    os.path.realpath(os.path.join(stored_model, p))
                    == os.path.realpath(os.path.join(wanted_model, p))
                    for p in ENCODER_PARTS
                )
            )
            if not same_encoder:
                raise RuntimeError(
                    f"prompt cache was built from {stored_model!r}, but training uses {wanted_model!r}. "
                    "Pass --text-cache-model-dir if both directories share identical text_encoder/ and tokenizer/."
                )
        if self.meta.get("prompt_template") != template:
            raise RuntimeError("prompt cache was built with a different prompt template; rebuild the cache")
        if int(self.meta.get("prompt_template_start_idx", -1)) != int(drop_idx):
            raise RuntimeError("prompt cache was built with a different template drop index; rebuild the cache")

    def __contains__(self, prompt: str) -> bool:
        key = prompt_key(prompt)
        if key in self.entries:
            return True
        if self.reload_if_grown():
            return key in self.entries
        return False

    def __len__(self) -> int:
        return len(self.entries)

    def _open(self):
        if self._blob is None:
            self._blob = np.memmap(
                os.path.join(self.cache_dir, BLOB_NAME),
                dtype=np.float16, mode="r", shape=(self.rows, self.dim),
            )
        return self._blob

    def get(self, prompt: str, max_tokens: int | None = None) -> np.ndarray:
        entry = self.entries.get(prompt_key(prompt))
        if entry is None and self.reload_if_grown():
            entry = self.entries.get(prompt_key(prompt))
        if entry is None:
            raise KeyError("prompt not found in embedding cache; re-run precompute_text_embeds.py")
        offset, length = entry
        if max_tokens:
            length = min(length, int(max_tokens))
        return np.array(self._open()[offset:offset + length], dtype=np.float16)


# --------------------------------------------------------------------------------------------------
# dataset & benchmark manifest
# --------------------------------------------------------------------------------------------------

class TeacherDataset:
    """One JSONL row = one prompt and up to ``max_teachers`` reference images, identical across ranks."""

    def __init__(self, jsonl, text_cache=None, max_tokens=512, max_teachers=1,
                 canvas="native", max_pixels=DEFAULT_MAX_PIXELS, min_pixels=DEFAULT_MIN_PIXELS,
                 max_aspect=DEFAULT_MAX_ASPECT, images=None, exclude_prompts=(),
                 allow_missing_text=False, image_root=""):
        if canvas not in ("native", "bucket"):
            raise ValueError(f"canvas must be 'native' or 'bucket', got {canvas!r}")
        self.canvas = canvas
        self.max_teachers = max(1, int(max_teachers))
        self.max_pixels, self.min_pixels = int(max_pixels or 0), int(min_pixels or 0)
        self.max_aspect = float(max_aspect or 0)
        self.images = images
        self.text_cache = text_cache
        self.max_tokens = int(max_tokens or 0)
        self.exclude_prompts = {str(p).strip() for p in (exclude_prompts or ()) if str(p).strip()}
        self.allow_missing_text = bool(allow_missing_text)
        self.image_root = str(image_root or "")
        self.rows, self.skipped, self.fits = [], Counter(), Counter()

        paths = [jsonl] if isinstance(jsonl, (str, os.PathLike)) else list(jsonl)
        self.sources = [str(Path(p).resolve()) for p in paths]
        if len(set(self.sources)) != len(self.sources):
            raise ValueError(f"duplicate JSONL path: {self.sources}")
        self.per_source = []
        for source, path in enumerate(self.sources):
            before_rows, before_skipped = len(self.rows), Counter(self.skipped)
            self._read(source, path)
            self.per_source.append(dict(
                path=path, rows=len(self.rows) - before_rows,
                skipped=dict(self.skipped - before_skipped),
            ))
        self.remote_rows = sum(1 for r in self.rows if any(_is_url(p) for p in r["paths"]))
        self.fingerprint = hashlib.sha256(
            json.dumps(self.rows, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()

    def describe(self):
        return [f"{e['path']}: {e['rows']} conditions, skipped {e['skipped']}" for e in self.per_source]

    def describe_canvas(self):
        if self.canvas == "bucket":
            return f"bucket: nearest ~1.5MP ratio ({len(BUCKET_RATIOS)} buckets)"
        return (
            f"native: downscale above {self.max_pixels}px, 16px center crop, never upscale "
            f"(skip < {self.min_pixels}px or aspect > {self.max_aspect:g})"
        )

    def _read(self, source, jsonl):
        base = Path(jsonl).resolve().parent
        with open(jsonl, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    self.skipped["invalid_json"] += 1
                    continue
                if not isinstance(row, dict):
                    self.skipped["invalid_row"] += 1
                    continue
                prompt = row.get("prompt")
                prompt = prompt.strip() if isinstance(prompt, str) else prompt
                if not isinstance(prompt, str) or not prompt or row.get("task", "t2i") != "t2i":
                    self.skipped["invalid_condition"] += 1
                    continue
                if prompt in self.exclude_prompts:
                    self.skipped["benchmark_holdout"] += 1
                    continue
                candidates = teacher_image_candidates(row)[:self.max_teachers]
                if not candidates:
                    self.skipped["no_image"] += 1
                    continue
                resolved_paths = []
                miss_tag = None
                for raw in candidates:
                    if _is_url(raw):
                        if self.images is None or (not self.images.download and self.images.cached_path(raw) is None):
                            miss_tag = miss_tag or "not_cached"
                            continue
                        resolved_paths.append(raw)
                    else:
                        resolved = resolve_local_image(raw, base, self.image_root)
                        if not resolved.is_file():
                            miss_tag = miss_tag or "missing_file"
                            continue
                        resolved_paths.append(str(resolved))
                if not resolved_paths:
                    self.skipped[miss_tag or "no_image"] += 1
                    continue
                if self.text_cache is not None and prompt not in self.text_cache:
                    if not self.allow_missing_text:
                        self.skipped["missing_text"] += 1
                        continue
                    self.skipped["text_pending_at_startup"] += 1
                self.rows.append(dict(prompt=prompt, paths=resolved_paths, source=source, source_line=number))

    def __len__(self):
        return len(self.rows)

    def urls(self, indices):
        return [p for idx in indices for p in self.rows[int(idx)]["paths"] if _is_url(p)]

    def prefetch(self, indices):
        if self.images is None:
            return 0
        return self.images.prefetch(self.urls(indices))

    def _where(self, row):
        source = Path(self.sources[row.get("source", 0)])
        return f"{source.parent.name}/{source.name} line {row['source_line']}"

    def _open(self, path):
        if _is_url(path):
            path = self.images.path(path)
        with Image.open(path) as image:
            image.load()
            return to_rgb_safely(image)

    def _fit_images(self, images):
        if self.canvas == "bucket":
            size = nearest_bucket(*images[0].size)
            self.fits["bucket"] += 1
            return [to_bucket(im, size) for im in images], size
        width, height = images[0].size
        reason = native_skip_reason(width, height, self.min_pixels, self.max_aspect)
        if reason:
            return reason
        canvas, resized = native_canvas_and_resize(width, height, self.max_pixels)
        self.fits["exact" if (width, height) == canvas else ("downscaled" if resized != (width, height) else "cropped")] += 1
        fitted = []
        for image in images:
            if image.size == (width, height):
                fitted.append(to_native_canvas(image, canvas, resized))
            else:
                fitted.append(to_bucket(image, canvas))
        return fitted, canvas

    def load(self, index):
        """Return ``(sample_dict, None)`` with ``pixels`` of shape ``(M, 3, H, W)`` in [-1, 1],
        or ``(None, error_message)`` if unreadable, missing text cache, or filtered by size."""
        row = self.rows[index]
        if self.text_cache is not None and row["prompt"] not in self.text_cache:
            return None, f"[text] {self._where(row)}: prompt not in text cache yet"
        try:
            opened = []
            for p in row["paths"]:
                try:
                    opened.append(self._open(p))
                except DownloadError as error:
                    if not opened:
                        return None, f"[download] {self._where(row)}: {error}"
            placed = self._fit_images(opened)
            if isinstance(placed, str):
                w, h = opened[0].size
                return None, f"[{placed}] {self._where(row)}: {w}x{h}"
            fitted, size = placed
            pixels = np.stack(
                [np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0 for im in fitted],
                axis=0,
            )
            embeds = self.text_cache.get(row["prompt"], self.max_tokens) if self.text_cache is not None else None
            if embeds is not None and (embeds.ndim != 2 or not len(embeds) or not np.isfinite(embeds).all()):
                raise ValueError("invalid cached prompt embedding")
            return dict(
                **row, pixels=pixels, size=tuple(size),
                source_size=list(opened[0].size), embeds=embeds,
            ), None
        except (OSError, ValueError, KeyError, Image.DecompressionBombError) as error:
            return None, f"{self._where(row)}: {type(error).__name__}: {error}"


def benchmark_manifest(bench_dir):
    if not bench_dir:
        return None
    for name in ("manifest.json", "manifest.jsonl"):
        path = Path(bench_dir) / name
        if path.is_file():
            return path
    return None


def load_manifest(bench_dir, n=0, images=None):
    """Read optional benchmark manifest metadata and locate local reference images."""
    manifest_path = benchmark_manifest(bench_dir)
    if manifest_path is None:
        raise FileNotFoundError(f"no manifest.json or manifest.jsonl in {bench_dir}")
    with open(manifest_path, encoding="utf-8") as handle:
        data = json.load(handle)
    samples = [dict(sample) for sample in data.get("samples", [])]
    if n and n > 0:
        samples = samples[:n]
    for sample in samples:
        source_url = sample.get("source_url")
        if images is not None and isinstance(source_url, str) and _is_url(source_url):
            cached = images.cached_path(source_url)
            if cached is not None:
                sample["reference"] = cached
                continue
        reference = str(sample.get("reference") or "")
        if not (reference and os.path.isfile(reference)):
            candidate = os.path.join(bench_dir, "reference", os.path.basename(reference)) if reference else ""
            if not (candidate and os.path.isfile(candidate)):
                candidate = os.path.join(bench_dir, "reference", f"{int(sample['id']):04d}.png")
            reference = candidate if os.path.isfile(candidate) else ""
        sample["reference"] = reference
    return samples


def sample_size(sample, fallback=1248):
    if sample.get("reference") and os.path.isfile(sample["reference"]):
        with Image.open(sample["reference"]) as image:
            return image.size
    width, height = sample.get("target_width"), sample.get("target_height")
    if width and height:
        return int(width), int(height)
    return int(fallback), int(fallback)


def benchmark_canvas(sample, canvas="native", max_pixels=DEFAULT_MAX_PIXELS, fallback=1248):
    w, h = sample_size(sample, fallback=fallback)
    if canvas == "bucket":
        return nearest_bucket(w, h)
    return native_canvas(w, h, max_pixels=max_pixels)
