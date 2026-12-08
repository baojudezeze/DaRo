"""Dataset loading, URL caching, and official ~1MP bucket fitting for HunyuanImage-3.0 DaRo training.

Each JSONL line represents one training condition:
    {"prompt": "...", "image": "path/to/img.png"}
or (for multi-reference modes such as 4x4):
    {"prompt": "...", "teacher_images": ["path/1.png", "path/2.png", "path/3.png", "path/4.png"]}

Reference images are fitted to the nearest official HunyuanImage-3.0 generation bucket
(``vae_reso_group.get_target_size``) via Lanczos cover-resize and center crop, normalized to [-1, 1].
"""
import hashlib
import io
import json
import os
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

# Official 37 buckets (w, h) of HunyuanImage-3.0-Instruct-Distil:
# ResolutionGroup(base_size=1024, align=16) + (768, 1024), (720, 1280), (1024, 768), (1280, 720).
OFFICIAL_BUCKETS = (
    (2048, 512), (1984, 512), (1920, 512), (1856, 512), (1792, 512), (1728, 512), (1664, 512),
    (1600, 512), (1536, 512), (1472, 576), (1408, 640), (1344, 704), (1280, 768), (1216, 832),
    (1152, 896), (1088, 960), (1024, 1024), (960, 1088), (896, 1152), (832, 1216), (768, 1280),
    (704, 1344), (640, 1408), (576, 1472), (512, 1536), (512, 1600), (512, 1664), (512, 1728),
    (512, 1792), (512, 1856), (512, 1920), (512, 1984), (512, 2048),
    (768, 1024), (720, 1280), (1024, 768), (1280, 720),
)
OFFICIAL_RATIOS = np.array([h / w for w, h in OFFICIAL_BUCKETS], dtype=np.float64)


def official_target_size(width, height):
    """Return the first official bucket whose aspect ratio h / w is nearest to height / width."""
    return OFFICIAL_BUCKETS[int(np.argmin(np.abs(OFFICIAL_RATIOS - float(height) / float(width))))]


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


def has_transparency(image):
    if image.mode in ("RGBA", "LA"):
        return True
    return image.mode == "P" and "transparency" in image.info


def to_rgb_safely(image, bg=(255, 255, 255)):
    if has_transparency(image):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, bg)
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _is_url(value):
    return value.startswith("http://") or value.startswith("https://")


def cache_path_for_url(url, cache_dir):
    ext = os.path.splitext(url.split("?")[0])[1] or ".jpg"
    name = hashlib.sha256(url.encode()).hexdigest()[:32] + ext
    return os.path.join(cache_dir, name)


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
        return (f"cache {self.cache_dir or '<none>'} (+{len(self.extra_dirs)} read-only: "
                f"{', '.join(self.extra_dirs) or '-'}), download {'on' if self.download else 'off'}, "
                f"{self.threads} prefetch threads")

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


def bucket_fit(width, height, target_size, max_upscale=1.0):
    """Return ``(bucket (w, h), cover_scale)`` or ``'too_small'`` if upscaling exceeds ``max_upscale``."""
    bucket = tuple(int(v) for v in target_size(int(width), int(height)))
    scale = max(bucket[0] / width, bucket[1] / height)
    if scale > float(max_upscale) + 1e-9:
        return "too_small"
    return bucket, scale


def to_bucket(image, bucket):
    """Lanczos cover-resize + center crop to ``bucket`` = (w, h)."""
    width, height = image.size
    scale = max(bucket[0] / width, bucket[1] / height)
    size = (max(bucket[0], int(round(width * scale))), max(bucket[1], int(round(height * scale))))
    if size != image.size:
        image = image.resize(size, resample=Image.Resampling.LANCZOS)
    left, top = round((size[0] - bucket[0]) / 2), round((size[1] - bucket[1]) / 2)
    return image.crop((left, top, left + bucket[0], top + bucket[1]))


class BucketDataset:
    """One JSONL row = one prompt and up to ``max_teachers`` reference images, identical across ranks."""

    def __init__(self, jsonl, images=None, exclude_prompts=(), max_upscale=1.0,
                 max_teachers=1, image_root=""):
        self.exclude_prompts = {str(p).strip() for p in (exclude_prompts or ()) if str(p).strip()}
        self.images = images
        self.max_upscale = float(max_upscale)
        self.max_teachers = max(1, int(max_teachers))
        self.image_root = str(image_root or "")
        self.target_size = None  # set via set_buckets()
        self.rows, self.skipped, self.fits = [], Counter(), Counter()

        paths = [jsonl] if isinstance(jsonl, (str, os.PathLike)) else list(jsonl)
        self.sources = [str(Path(p).resolve()) for p in paths]
        if len(set(self.sources)) != len(self.sources):
            raise ValueError(f"duplicate JSONL path: {self.sources}")
        self.per_source = []
        for source, path in enumerate(self.sources):
            before_rows, before_skipped = len(self.rows), Counter(self.skipped)
            self._read(source, path)
            self.per_source.append(dict(path=path, rows=len(self.rows) - before_rows,
                                        skipped=dict(self.skipped - before_skipped)))
        self.remote_rows = sum(1 for r in self.rows if any(_is_url(p) for p in r["paths"]))
        self.fingerprint = hashlib.sha256(
            json.dumps(self.rows, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()

    def set_buckets(self, target_size):
        """Set ``target_size(w, h) -> (bw, bh)`` from the loaded model's ``vae_reso_group``."""
        self.target_size = target_size

    def describe(self):
        return [f"{e['path']}: {e['rows']} conditions, skipped {e['skipped']}" for e in self.per_source]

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
                entry = dict(prompt=prompt, paths=resolved_paths, source=source, source_line=number)
                self.rows.append(entry)

    def __len__(self):
        return len(self.rows)

    def urls(self, indices):
        out = []
        for idx in indices:
            for p in self.rows[int(idx)]["paths"]:
                if _is_url(p):
                    out.append(p)
        return out

    def prefetch(self, indices):
        if self.images is None:
            return 0
        return self.images.prefetch(self.urls(indices))

    def _where(self, row):
        source = Path(self.sources[row.get("source", 0)])
        return f"{source.parent.name}/{source.name} line {row['source_line']}"

    def open_path(self, path):
        if _is_url(path):
            path = self.images.path(path)
        with Image.open(path) as image:
            image.load()
            return to_rgb_safely(image)

    def load(self, index):
        """Return ``(sample_dict, None)`` with ``pixels`` of shape ``(M, 3, H, W)`` in [-1, 1],
        or ``(None, error_message)`` if unreadable or too small."""
        if self.target_size is None:
            raise RuntimeError("BucketDataset.set_buckets() was not called")
        row = self.rows[index]
        try:
            opened = []
            for p in row["paths"]:
                try:
                    opened.append(self.open_path(p))
                except DownloadError as error:
                    if not opened:
                        return None, f"[download] {self._where(row)}: {error}"
            first = opened[0]
            fit = bucket_fit(first.size[0], first.size[1], self.target_size, self.max_upscale)
            if isinstance(fit, str):
                return None, f"[{fit}] {self._where(row)}: {first.size[0]}x{first.size[1]}"
            bucket, scale = fit
            self.fits["exact" if first.size == bucket else ("cropped" if scale == 1.0 else "downscaled")] += 1

            arrays = []
            for img in opened:
                img_scale = max(bucket[0] / img.size[0], bucket[1] / img.size[1])
                if img_scale > self.max_upscale + 1e-9:
                    continue
                picture = to_bucket(img, bucket)
                arrays.append(np.asarray(picture, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0)
            if not arrays:
                return None, f"[too_small] {self._where(row)}: {first.size[0]}x{first.size[1]}"
            pixels = np.stack(arrays, axis=0)  # (M, 3, H, W)
            return dict(**row, pixels=pixels, size=bucket, source_size=list(first.size)), None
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


def sample_size(sample, fallback=1024):
    """Return (w, h) of a benchmark reference image, falling back to manifest dimensions."""
    if sample.get("reference") and os.path.isfile(sample["reference"]):
        with Image.open(sample["reference"]) as image:
            return image.size
    width, height = sample.get("target_width"), sample.get("target_height")
    if width and height:
        return int(width), int(height)
    return int(fallback), int(fallback)
