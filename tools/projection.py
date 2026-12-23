"""(Copied from draw_3d/projection.py; draw_2d only uses Frame.  2026-11-12 additions, all off by
default so the old figures are unchanged: ``dims`` / ``select_dims`` (which feature coordinates),
``shrink`` (noise-whitened metric), ``fit_keys`` + ``CrossFitFrame`` (out-of-fold coordinates);
see "5. Metric and dimensions" below.)

Features -> 2-D "teacher-direction" coordinates -> density surfaces.

Notation (one feature vector phi per picture, rows L2-normalised, pictures keyed by prompt p):

1. Prompt centring (``centering: prompt``).  For every prompt p in the frame set
       c(p) = mean of phi over the FRAME sources (base + teachers) that have a picture of p
       delta(x) = phi(x) - c(p(x))
   Content (what the prompt depicts) dominates any image embedding; subtracting the same
   per-prompt anchor from every source removes it.  Because every source is evaluated on the
   same prompts, the anchor cancels in every difference of source means: it lowers the spread
   inside each cloud but does not move any cloud's mean relative to another.  Students and
   checkpoints never enter c(p) -- they are projected out of sample.

2. Origin: v = delta - mean(delta over base pictures), so the base cloud is centred at (0, 0).
   Prompt domains: keys may be (domain, id).  Groups whose benchmarks use different prompts
   bring their own base folder (the same base model rendered on THEIR prompts); each domain is
   centred on its own base, and every paired comparison stays inside one domain.

3. Axes (``axes`` / ``frame.axes``):
   * ``teacher`` (default): u_1 = direction of teacher-1's mean shift, u_2 = teacher-2's mean
     shift with the u_1 component removed (Gram-Schmidt).
     ``scale: isotropic`` (default): both axes share ONE unit, |teacher-1 shift|, so distances on
     the floor are comparable in every direction and teacher-1 sits at x = 1; a small teacher-2
     shift stays small instead of being blown up to y = 1.  ``scale: per_axis``: each teacher
     sits at 1 on its own axis.
     A candidate direction is used only if it is a real shift, tested by a paired SIGN-FLIP
     permutation test (below) with ``alpha``.  If a teacher fails (e.g. a self-teacher that IS
     the base) the axis falls back to that group's STUDENT shift (``fallback: student``), then to
     PCA of the residual; every test is printed and saved in ``summary.json``.  A student-defined
     axis is fitted on the student itself -- fine for a test figure, not for a paper figure.
   * ``pca``: the two leading principal directions of all non-base pictures.

   Test of "source S differs from base along what is left after removing the axes already
   chosen": d_p = P (phi_S(p) - phi_base(p)) over shared prompts (P = that projection),
       T = |mean_p d_p|^2,   SNR = T / (trace(cov d) / n)   (~1 when S = base up to noise)
   Under H0 (S and base exchangeable within each prompt) every d_p is symmetric around 0, so the
   null distribution of T is obtained by flipping the sign of each d_p at random.  p-value =
   (1 + #{T_flip >= T}) / (1 + n_perm).  Unlike a fixed SNR cut-off this is calibrated for any
   n and any feature dimension (with high-dimensional features a real shift can have SNR ~ 3).

4. Density: Gaussian KDE on a regular grid.  ``bandwidth: shared`` uses ONE diagonal bandwidth
   for every surface (Scott factor n^(-1/6) times the pooled within-source std of each axis), so
   peak widths are comparable; ``scott`` gives each source its own; a number (or [hx, hy]) fixes it.
   ``height: peak`` rescales every surface to its role height (display normalisation, say so in
   the caption); ``height: density`` keeps true densities under one common scale.

5. Metric and dimensions (2026-11-12).  The mean-shift axis in the raw (Euclidean) feature space
   weighs every direction equally, so directions with large picture-to-picture noise but little
   systematic difference dilute the teacher direction.  Options, applied in this order to every
   centred row (all linear, so prompt centring and the base origin are unaffected):
   * ``dims``: a fixed coordinate subset, e.g. the ``full`` or ``tiles`` half of a full+tiles vector;
   * ``select_dims: k``: the k coordinates with the largest paired |t| (teacher vs base, max over
     the teachers), computed on the fit prompts only;
   * ``shrink``: whiten with the pooled within-source noise covariance of the frame sources (base and
     teachers, each minus its own mean), shrunk towards a multiple of the identity:
         Sigma = (1 - lam) S + lam (tr S / d) I,   x -> Sigma^(-1/2) x
     ``lam = 1`` is the plain Euclidean frame; ``"auto"`` = Ledoit-Wolf.  The teacher axis then is
     the (regularised) Fisher discriminant direction of teacher vs base.
   None of these looks at the students.  Because a discriminant direction fitted on n pictures
   also fits their noise, ``CrossFitFrame`` splits the prompts into K folds and gives every picture
   (base, teachers, students, checkpoints) the coordinates of the frame fitted WITHOUT its prompt;
   teachers then land a little short of 1 and student/teacher ratios are unbiased.
"""

import math

import numpy as np


# ----------------------------------------------------------------------------- statistics
def paired_snr(phi_s, phi_b):
    """SNR of the mean of paired differences (rows already matched by prompt)."""
    d = np.asarray(phi_s, np.float64) - np.asarray(phi_b, np.float64)
    return _snr(d)


def _snr(d):
    n = d.shape[0]
    if n < 3:
        return float("nan")
    mean = d.mean(0)
    noise = d.var(0, ddof=1).sum() / n
    return float(mean @ mean / max(noise, 1e-12))


def sign_flip_test(d, n_perm=4999, seed=0):
    """Paired sign-flip permutation test of H0: E[d] = 0.  Returns (p_value, snr)."""
    d = np.asarray(d, np.float64)
    n = d.shape[0]
    if n < 3:
        return 1.0, float("nan")
    stat = float(np.square(d.mean(0)).sum())
    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0, n_perm, 1000):
        m = min(1000, n_perm - start)
        signs = rng.choice((-1.0, 1.0), size=(m, n))
        means = signs @ d / n
        exceed += int((np.square(means).sum(1) >= stat).sum())
    return (1 + exceed) / (1 + n_perm), _snr(d)


def _unit(v):
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v, norm


def _project_out(x, dirs):
    x = np.array(x, np.float64, copy=True)
    for u in dirs:
        x = x - np.outer(x @ u, u) if x.ndim == 2 else x - (x @ u) * u
    return x


# ----------------------------------------------------------------------------- frame
class Frame:
    """Prompt centring + base origin + 2 axes, fitted on base and teachers (see module doc)."""

    def __init__(self, base, teachers, students=None, centering="prompt", mode="teacher",
                 alpha=0.01, fallback="student", scale="isotropic", min_snr=1.0, n_perm=4999,
                 dims=None, select_dims=0, shrink=1.0, fit_keys=None, verbose=True):
        """``base``: {key: phi}; ``teachers`` / ``students``: lists (one per group) of {key: phi}
        (``students`` only matter for a fallback axis).  Feature dicts must share a dimension.
        ``dims`` / ``select_dims`` / ``shrink`` / ``fit_keys``: see module doc, section 5."""
        students = list(students) if students is not None else [None] * len(teachers)
        if not 1 <= len(teachers) <= 2:
            raise ValueError("draw_3d supports 1 or 2 teacher groups")
        if scale not in ("isotropic", "per_axis"):
            raise ValueError(f"frame.scale must be isotropic or per_axis, got {scale!r}")
        self.centering = centering
        self.base = base
        self.verbose = verbose
        self.alpha, self.min_snr, self.n_perm = float(alpha), float(min_snr), int(n_perm)
        self.info = {"centering": centering, "axes_mode": mode, "alpha": self.alpha,
                     "min_snr": self.min_snr, "scale": scale, "axes": [], "tests": []}
        self.mask, self.white = None, None

        # prompt anchors from the frame sources only (base + the teachers that have the prompt).
        # Keys may be (domain, id): one domain per prompt set / base folder; each domain gets its
        # own origin, so every comparison is "same prompts, same base".
        every = sorted((k for k in base if any(k in t for t in teachers)), key=str)
        # anchors for EVERY frame prompt (held-out prompts of a cross-fit need theirs too); all
        # statistics below use the fit prompts only
        self.anchor = {k: np.mean([base[k]] + [t[k] for t in teachers if k in t], axis=0)
                       for k in every}
        keys = [k for k in every if fit_keys is None or k in fit_keys]
        if len(keys) < 3:
            raise ValueError(f"only {len(keys)} prompts are shared by base and the teachers")
        self.keys = keys
        self.fitset = set(keys)
        self.raw_dim = int(np.asarray(next(iter(base.values()))).shape[-1])
        self.dim = self.raw_dim
        self.info["frame_prompts"] = len(keys)
        if dims is not None:
            self.mask = np.asarray(dims, int)
        if select_dims:
            self.mask = self._select(teachers, int(select_dims))
        if self.mask is not None:
            self.dim = len(self.mask)
            self.info["dims"] = int(self.dim)
        if shrink is not None and shrink != 1 and shrink != 1.0:
            self._fit_whitening(teachers, shrink)
        self.origin = {}
        for dom in sorted({self._domain(k) for k in keys}, key=str):
            dk = [k for k in keys if self._domain(k) == dom]
            self.origin[dom] = self._delta(base, dk).mean(0)
        self.info["domains"] = {str(d): sum(self._domain(k) == d for k in keys) for d in self.origin}

        if mode == "pca":
            self._fit_pca(teachers, students)
        elif mode == "teacher":
            self._fit_teacher(teachers, students, fallback, scale)
        else:
            raise ValueError(f"axes.mode must be teacher or pca, got {mode!r}")

    # -------------------------------------------------------------- centring
    @staticmethod
    def _domain(key):
        return key[0] if isinstance(key, tuple) else 0

    def _transform(self, rows):
        """Coordinate subset, then whitening (both linear; identity when unset)."""
        if self.mask is not None:
            rows = rows[:, self.mask]
        if self.white is not None:
            basis, gain, iso = self.white
            rows = rows * iso + ((rows @ basis) * gain) @ basis.T
        return rows

    def _delta(self, src, keys):
        rows = np.stack([np.asarray(src[k], np.float64) for k in keys], 0)
        if self.centering == "prompt":
            rows = rows - np.stack([self.anchor[k] for k in keys], 0)
        elif self.centering != "none":
            raise ValueError(f"centering must be prompt or none, got {self.centering!r}")
        return self._transform(rows)

    def _fit_only(self, src):
        return {k: v for k, v in src.items() if k in self.fitset}

    def _select(self, teachers, k):
        """Top-k coordinates by paired |t| of teacher vs base (fit prompts, max over teachers)."""
        score = np.zeros(self.raw_dim)
        base_mask, self.mask = self.mask, None
        for t in teachers:
            shared = [p for p in self.keys if p in t]
            d = np.stack([np.asarray(t[p], np.float64) - np.asarray(self.base[p], np.float64)
                          for p in shared], 0)
            if base_mask is not None:
                d = d[:, base_mask]
            tstat = np.abs(d.mean(0)) / (d.std(0, ddof=1) / math.sqrt(len(d)) + 1e-12)
            score = np.maximum(score[:len(tstat)], tstat)
        top = np.sort(np.argsort(-score)[:min(k, len(score))])
        return top if base_mask is None else base_mask[top]

    def _fit_whitening(self, teachers, shrink):
        """Shrunk noise covariance of base + teachers (each minus its own per-domain mean)."""
        residuals = []
        for src in [self.base] + list(teachers):
            for dom in sorted({self._domain(k) for k in self.keys}, key=str):
                dk = [k for k in self.keys if self._domain(k) == dom and k in src]
                if len(dk) > 1:
                    r = self._delta(src, dk)
                    residuals.append(r - r.mean(0))
        X = np.concatenate(residuals, 0)
        n, d = X.shape
        gram = X @ X.T
        mu = float(np.trace(gram)) / (n * d)                       # tr(S) / d, S = X^T X / n
        if shrink == "auto":                                        # Ledoit-Wolf
            s_frob = float(np.square(gram).sum()) / n ** 2          # ||S||_F^2
            delta2 = s_frob - 2 * mu * float(np.trace(gram)) / n + mu * mu * d
            norms = np.diag(gram)
            beta = (np.square(norms) - 2 * np.square(gram).sum(1) / n + s_frob).sum() / n ** 2
            lam = float(min(max(beta / max(delta2, 1e-30), 0.0), 1.0))
        else:
            lam = float(shrink)
        if not 0.0 < lam <= 1.0:
            raise ValueError(f"frame.shrink must be in (0, 1] or 'auto', got {shrink!r}")
        _, sv, vt = np.linalg.svd(X, full_matrices=False)
        keep = sv > sv[0] * 1e-6
        basis, eig = vt[keep].T, sv[keep] ** 2 / n
        floor = lam * mu
        gain = 1.0 / np.sqrt((1 - lam) * eig + floor) - 1.0 / math.sqrt(floor)
        self.white = (basis, gain, 1.0 / math.sqrt(floor))
        self.info["whitening"] = {"shrink": lam, "noise_rows": int(n), "rank": int(keep.sum())}

    def center(self, src, keys=None):
        """{key: phi} -> (n, D) rows of v = delta - origin, for keys in the frame."""
        keys = [k for k in (keys if keys is not None else src) if k in self.anchor]
        if not keys:
            return np.zeros((0, self.dim))
        origin = np.stack([self.origin[self._domain(k)] for k in keys], 0)
        return self._delta(src, keys) - origin

    def project(self, src):
        """{key: phi} -> ((n, 2) coordinates, keys used)."""
        keys = [k for k in src if k in self.anchor]
        v = self.center(src, keys)
        return (v @ self.U.T) / self.scale, keys

    def paired_diffs(self, src):
        shared = [k for k in self.keys if k in src]
        return self._transform(np.stack([np.asarray(src[k], np.float64) - np.asarray(self.base[k], np.float64)
                                         for k in shared], 0)) if shared else np.zeros((0, self.dim))

    def test_shift(self, src, dirs, label):
        """Sign-flip test of src vs base in the complement of ``dirs``; logs and returns a dict."""
        d = _project_out(self.paired_diffs(src), dirs)
        p, snr = sign_flip_test(d, self.n_perm)
        mean = _project_out(self.center(self._fit_only(src)).mean(0), dirs)
        ok = bool(p < self.alpha and snr >= self.min_snr)
        rec = {"candidate": label, "n": int(d.shape[0]), "p_value": p, "snr": snr,
               "shift_norm": float(np.linalg.norm(mean)), "accepted": ok}
        self.info["tests"].append(rec)
        return ok, mean, rec

    # -------------------------------------------------------------- axes
    def _fit_teacher(self, teachers, students, fallback, scale):
        dirs, units, labels = [], [], []
        for axis in range(2):
            options = []
            if axis < len(teachers):
                options.append(("teacher", axis, teachers[axis]))
                if fallback == "student" and students[axis] is not None:
                    options.append(("student", axis, students[axis]))
            elif fallback == "student" and students[0] is not None:   # single group, axis 2
                options.append(("student", 0, students[0]))
            chosen = None
            for source, g, src in options:
                ok, mean, rec = self.test_shift(src, dirs, f"axis {axis + 1}: {source} of group {g}")
                if self.verbose: print(f"[axes] axis {axis + 1}: {source} of group {g} vs base"
                      f"{' (orthogonal part)' if dirs else ''}: p = {rec['p_value']:.4f}, "
                      f"SNR = {rec['snr']:.2f}, |shift| = {rec['shift_norm']:.4f} -> "
                      f"{'accepted' if ok else 'rejected'}")
                if ok:
                    chosen = (source, g, mean, rec)
                    break
            if chosen is None:
                unit = self._pca_residual(dirs, teachers, students)
                dirs.append(unit); units.append(None); labels.append(("pca", None))
                if self.verbose:
                    print(f"[axes] axis {axis + 1}: no significant teacher/student shift; "
                          f"using the leading PCA direction of the residual")
                self.info["axes"].append({"axis": axis + 1, "source": "pca"})
                continue
            source, g, mean, rec = chosen
            unit, norm = _unit(mean)
            dirs.append(unit); labels.append((source, g))
            units.append(float(mean @ unit))
            if source == "student" and self.verbose:
                print(f"[axes] axis {axis + 1}: FALLBACK to the student of group {g} "
                      f"(its teacher is not separable from base). Test figures only.")
            self.info["axes"].append({"axis": axis + 1, "source": source, "group": g,
                                      "p_value": rec["p_value"], "snr": rec["snr"]})
        self.U = np.stack(dirs, 0)
        pooled = self._pooled(teachers, students)
        # unit of length: |shift| of the first axis that came from a teacher (x = 1 at that
        # teacher), else of the first non-PCA axis, else the std of the pooled cloud on axis 1
        first = next((u for u, (src, _) in zip(units, labels) if src == "teacher"), None)
        if first is None:
            first = next((u for u in units if u is not None), None)
        if first is None:
            first = float(np.std(pooled @ self.U[0])) or 1.0
        if scale == "isotropic":
            scales = [first, first]
        else:
            scales = [u if u is not None else first for u in units]
        self.scale = np.array(scales, np.float64)
        self.axis_sources = labels
        for entry, s in zip(self.info["axes"], self.scale):
            entry["unit_length"] = float(s)

    def _pooled(self, teachers, students):
        rows = ([self.center(self._fit_only(t)) for t in teachers]
                + [self.center(self._fit_only(s)) for s in students if s])
        return np.concatenate([r for r in rows if len(r)], 0)

    def _pca_residual(self, dirs, teachers, students):
        pooled = _project_out(self._pooled(teachers, students), dirs)
        pooled = pooled - pooled.mean(0)
        _, _, vt = np.linalg.svd(pooled, full_matrices=False)
        return vt[0]

    def _fit_pca(self, teachers, students):
        pooled = self._pooled(teachers, students)
        centered = pooled - pooled.mean(0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        U = vt[:2].copy()
        for i in range(min(2, len(teachers))):   # make teacher i's mean land on +axis i
            if self.center(teachers[i]).mean(0) @ U[i] < 0:
                U[i] = -U[i]
        self.U = U
        self.scale = np.array([float(np.std(pooled @ u)) or 1.0 for u in U])
        self.axis_sources = [("pca", None), ("pca", None)]
        self.info["axes"] = [{"axis": i + 1, "source": "pca", "unit_length": float(s)}
                             for i, s in enumerate(self.scale)]


class CrossFitFrame:
    """K frames, each fitted without one fold of prompts; a picture gets the coordinates of the
    frame that did not see its prompt (section 5).  Folds: frame prompts sorted, dealt round-robin
    inside each domain.  ``full`` (fitted on every prompt) supplies labels, tests and ``center``."""

    def __init__(self, base, teachers, students=None, folds=5, **kwargs):
        self.full = Frame(base, teachers, students, **kwargs)
        quiet = dict(kwargs, verbose=False)
        every = sorted(self.full.anchor, key=str)
        self.fold_of = {}
        for dom in sorted({Frame._domain(k) for k in every}, key=str):
            for i, k in enumerate(k for k in every if Frame._domain(k) == dom):
                self.fold_of[k] = i % int(folds)
        self.frames = [Frame(base, teachers, students, fit_keys={k for k, f in self.fold_of.items() if f != i},
                             **quiet) for i in range(int(folds))]
        self.anchor, self.keys, self.dim = self.full.anchor, self.full.keys, self.full.dim
        self.axis_sources = self.full.axis_sources
        self.info = dict(self.full.info, cross_fit=int(folds))
        # Each fold's origin / unit come from its own (in-sample) base and teacher pictures, which
        # the fitted direction also fits: an unseen base picture does not land on 0 there.  So the
        # out-of-fold coordinates are re-anchored: base mean of every domain -> (0, 0), and the unit
        # = the out-of-fold teacher shift(s), with the same isotropic / per-axis rule as Frame.
        self.offset, self.unit = {}, np.ones(2)
        xy, keys = self._raw(base)
        for dom in {Frame._domain(k) for k in keys}:
            self.offset[dom] = xy[[Frame._domain(k) == dom for k in keys]].mean(0)
        units = []
        for axis, (source, g) in enumerate(self.axis_sources):
            if source == "teacher":
                txy, tkeys = self.project(teachers[g])
                units.append(abs(float(txy[:, axis].mean())))
            else:
                units.append(None)
        first = next((u for u in units if u), 1.0)
        if self.full.info["scale"] == "isotropic":
            self.unit = np.array([first, first])
        else:
            self.unit = np.array([u or first for u in units])
        self.info["cross_fit_unit"] = self.unit.round(4).tolist()

    def _raw(self, src):
        keys = [k for k in src if k in self.fold_of]
        xy = np.zeros((len(keys), 2))
        for i, frame in enumerate(self.frames):
            idx = [j for j, k in enumerate(keys) if self.fold_of[k] == i]
            if idx:
                xy[idx] = frame.project({keys[j]: src[keys[j]] for j in idx})[0]
        return xy, keys

    def project(self, src):
        xy, keys = self._raw(src)
        if not keys:
            return np.zeros((0, 2)), []
        if self.offset:
            xy = xy - np.stack([self.offset[Frame._domain(k)] for k in keys], 0)
        return xy / self.unit, keys

    def center(self, src, keys=None):
        return self.full.center(src, keys)


# ----------------------------------------------------------------------------- density
def scott_bandwidth(points):
    n = max(len(points), 2)
    return np.std(points, axis=0, ddof=1) * n ** (-1.0 / 6.0)


def shared_bandwidth(point_sets):
    """One diagonal bandwidth: Scott factor of the median n times the pooled within-source std."""
    variances = [np.var(p, axis=0, ddof=1) for p in point_sets if len(p) > 2]
    pooled = np.sqrt(np.mean(variances, axis=0))
    n = float(np.median([len(p) for p in point_sets]))
    return pooled * n ** (-1.0 / 6.0)


def kde_grid(points, gx, gy, bandwidth):
    """Gaussian KDE (diagonal bandwidth) on the grid; returns (len(gy), len(gx)), integrates to 1."""
    hx, hy = float(bandwidth[0]), float(bandwidth[1])
    ex = np.exp(-0.5 * ((gx[None, :] - points[:, 0:1]) / hx) ** 2)      # (n, nx)
    ey = np.exp(-0.5 * ((gy[None, :] - points[:, 1:2]) / hy) ** 2)      # (n, ny)
    dens = ey.T @ ex / (len(points) * 2.0 * math.pi * hx * hy)
    return dens


def gaussian_grid(points, gx, gy, ridge=1e-9):
    """One full-covariance Gaussian fitted to the points (mean + sample covariance): a smooth
    single-peak summary of the cloud; the floor dots still show the actual samples."""
    mean = points.mean(0)
    cov = np.cov(points.T) + ridge * np.eye(2)
    inv = np.linalg.inv(cov)
    X, Y = np.meshgrid(gx, gy)
    d = np.stack([X - mean[0], Y - mean[1]], -1)
    q = np.einsum("...i,ij,...j->...", d, inv, d)
    return np.exp(-0.5 * q) / (2.0 * math.pi * math.sqrt(np.linalg.det(cov)))


def grid_extent(point_sets, bandwidth, include=(), pad=3.0, clip=(1.0, 99.0)):
    stacked = np.concatenate([p for p in point_sets if len(p)] + [np.atleast_2d(i) for i in include], 0)
    lo = np.percentile(stacked, clip[0], axis=0) - pad * np.asarray(bandwidth)
    hi = np.percentile(stacked, clip[1], axis=0) + pad * np.asarray(bandwidth)
    lo = np.minimum(lo, stacked.min(0) - 0.5 * np.asarray(bandwidth))
    hi = np.maximum(hi, stacked.max(0) + 0.5 * np.asarray(bandwidth))
    return lo, hi
