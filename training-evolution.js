(() => {
  const viewer = document.getElementById("training-evolution");
  if (!viewer) return;

  const frames = [...viewer.querySelectorAll("[data-evo-frame]")];
  const ticks = [...viewer.querySelectorAll("[data-evo-step]")];
  const label = document.getElementById("evolution-label");
  const progressBar = document.getElementById("evolution-progress");
  if (frames.length < 2) return;

  const steps = frames.map(img => Number(img.dataset.evoFrame));
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  // Timing per segment (ms): hold at checkpoint, then smooth optical crossfade
  const holdTime = 650;
  const fadeTime = 850;
  const finalHoldTime = 1750;
  const wrapFadeTime = 750;

  // Build segment schedule: 0->1, 1->2, ..., (N-2)->(N-1), and wrap (N-1)->0
  const segments = steps.map((_, idx) => {
    const isWrap = idx === steps.length - 1;
    const hold = isWrap ? finalHoldTime : holdTime;
    const fade = isWrap ? wrapFadeTime : fadeTime;
    return {
      from: idx,
      to: (idx + 1) % steps.length,
      hold,
      fade,
      duration: hold + fade,
      isWrap,
    };
  });
  const totalDuration = segments.reduce((sum, seg) => sum + seg.duration, 0);

  let elapsed = 0;
  let lastTime = null;
  let rafId = 0;
  let activeTickIndex = -1;
  let isVisible = true;

  function smoothstep(t) {
    return t * t * (3 - 2 * t);
  }

  function formatLabel(step) {
    return step === 0 ? "Base (Step 0)" : `Step ${step}`;
  }

  function updateIndicators(displayIndex, progressFraction) {
    if (progressBar) {
      progressBar.style.width = `${(progressFraction * 100).toFixed(2)}%`;
    }
    if (displayIndex === activeTickIndex) return;
    activeTickIndex = displayIndex;
    if (label) {
      label.textContent = formatLabel(steps[displayIndex]);
    }
    ticks.forEach((tick, i) => {
      tick.classList.toggle("is-active", i === displayIndex);
      tick.classList.toggle("is-passed", i < displayIndex);
    });
  }

  function renderAt(timeMs) {
    const tLoop = ((timeMs % totalDuration) + totalDuration) % totalDuration;
    let acc = 0;
    let seg = segments[0];
    for (const candidate of segments) {
      if (tLoop < acc + candidate.duration) {
        seg = candidate;
        break;
      }
      acc += candidate.duration;
    }

    const local = tLoop - acc;
    const rawAlpha = local <= seg.hold ? 0 : Math.min(1, (local - seg.hold) / seg.fade);
    const alpha = smoothstep(rawAlpha);

    // Optical dissolve: outgoing stays at opacity 1 underneath, incoming fades 0 -> 1 on top
    frames.forEach((img, idx) => {
      if (idx === seg.from) {
        img.style.opacity = "1";
        img.style.zIndex = "1";
      } else if (idx === seg.to && alpha > 0) {
        img.style.opacity = alpha.toFixed(4);
        img.style.zIndex = "2";
      } else {
        img.style.opacity = "0";
        img.style.zIndex = "0";
      }
    });

    const lastIdx = steps.length - 1;
    let progressFraction;
    if (!seg.isWrap) {
      progressFraction = (seg.from + alpha) / lastIdx;
    } else {
      progressFraction = 1 - alpha;
    }

    const displayIndex = alpha >= 0.5 ? seg.to : seg.from;
    updateIndicators(displayIndex, progressFraction);
  }

  function stop() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    lastTime = null;
  }

  function tick(timestamp) {
    if (lastTime !== null) {
      elapsed = (elapsed + (timestamp - lastTime)) % totalDuration;
    }
    lastTime = timestamp;
    renderAt(elapsed);
    rafId = requestAnimationFrame(tick);
  }

  function start() {
    if (rafId || reduceMotion.matches || !isVisible) return;
    lastTime = null;
    rafId = requestAnimationFrame(tick);
  }

  reduceMotion.addEventListener("change", event => {
    if (event.matches) {
      stop();
      renderAt(0);
    } else {
      start();
    }
  });

  renderAt(0);

  if (reduceMotion.matches) return;

  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      entries => {
        isVisible = entries.some(entry => entry.isIntersecting);
        if (isVisible) start();
        else stop();
      },
      { threshold: 0.1 }
    );
    observer.observe(viewer);
  } else {
    start();
  }
})();
