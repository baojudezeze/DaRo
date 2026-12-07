(() => {
  "use strict";

  const SCENES = [
    {
      baseSrc: "./assets/compare/0002-base.png",
      daroSrc: "./assets/compare/0002-daro.png",
      baseLabel: "HunyuanImage-3.0-Distil · 8 Steps",
      daroLabel: "GPT-Image-2.0 Aligned · 8 Steps",
      targetType: "gpt",
    },
    {
      baseSrc: "./assets/compare/0260-base.png",
      daroSrc: "./assets/compare/0260-daro.png",
      baseLabel: "HunyuanImage-3.0-Distil · 8 Steps",
      daroLabel: "GPT-Image-2.0 Aligned · 8 Steps",
      targetType: "gpt",
    },
    {
      baseSrc: "./assets/compare/0370-base.png",
      daroSrc: "./assets/compare/0370-daro.png",
      baseLabel: "HunyuanImage-3.0-Distil · 8 Steps",
      daroLabel: "GPT-Image-2.0 Aligned · 8 Steps",
      targetType: "gpt",
    },
    {
      baseSrc: "./assets/compare/0093-base.webp",
      daroSrc: "./assets/compare/0093-daro.webp",
      baseLabel: "HunyuanImage-3.0-Distil · 8 Steps",
      daroLabel: "GPT-Image-2.0 Aligned · 8 Steps",
      targetType: "gpt",
    },
    {
      baseSrc: "./assets/compare/0410-base.png",
      daroSrc: "./assets/compare/0410-daro.png",
      baseLabel: "HunyuanImage-3.0-Distil · 8 Steps",
      daroLabel: "GPT-Image-2.0 Aligned · 8 Steps",
      targetType: "gpt",
    },
    {
      baseSrc: "./assets/compare/0165-base.png",
      daroSrc: "./assets/compare/0165-daro.png",
      baseLabel: "HunyuanImage-3.0-Distil · 8 Steps",
      daroLabel: "GPT-Image-2.0 Aligned · 8 Steps",
      targetType: "gpt",
    },
  ];

  const stage = document.getElementById("compare-stage");
  const imgBase = document.getElementById("img-base");
  const imgDaro = document.getElementById("img-daro");
  const badgeLeft = document.getElementById("badge-left");
  const badgeRight = document.getElementById("badge-right");
  const labelBaseModel = document.getElementById("label-base-model");
  const labelDaroModel = document.getElementById("label-daro-model");
  const sceneChips = Array.from(document.querySelectorAll(".scene-chip"));
  const toggleSweepBtn = document.getElementById("toggle-sweep");
  const sweepLabel = document.getElementById("sweep-label");
  const toastEl = document.getElementById("status-toast");

  let splitPercent = 50;
  let isDragging = false;
  let autoSweep = true;
  let sweepPhase = 0;
  let lastFrameTime = null;
  let toastTimer = null;
  let sceneRequest = 0;

  // Preload remaining comparison image pairs in idle background
  const preloadImages = () => {
    SCENES.slice(1).forEach((scene) => {
      const a = new Image();
      const b = new Image();
      a.src = scene.baseSrc;
      b.src = scene.daroSrc;
    });
  };

  if ("requestIdleCallback" in window) {
    window.requestIdleCallback(preloadImages);
  } else {
    setTimeout(preloadImages, 600);
  }

  function setSplit(percent) {
    const clamped = Math.max(2, Math.min(98, percent));
    splitPercent = clamped;
    stage.style.setProperty("--split", `${clamped.toFixed(2)}%`);
    stage.setAttribute("aria-valuenow", String(Math.round(clamped)));

    // Smoothly hide corner badges if the divider moves right across them
    badgeLeft.classList.toggle("is-occluded", clamped < 16);
    badgeRight.classList.toggle("is-occluded", clamped > 84);
  }

  function setAutoSweepState(enabled) {
    autoSweep = enabled;
    toggleSweepBtn.classList.toggle("is-sweeping", enabled);
    toggleSweepBtn.setAttribute("aria-pressed", String(enabled));
    sweepLabel.textContent = enabled ? "Auto Sweep" : "Resume Sweep";
    if (enabled) {
      // Align sinusoidal phase smoothly with current slider position
      const normalized = Math.max(-1, Math.min(1, (splitPercent - 50) / 26));
      sweepPhase = Math.asin(normalized);
      lastFrameTime = null;
    }
  }

  function updateFromClientX(clientX) {
    const rect = stage.getBoundingClientRect();
    if (!rect.width) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplit(pct);
  }

  // Smooth autonomous sweeping motion ("动态效果图") until user drags
  function tick(timestamp) {
    if (autoSweep && !isDragging) {
      if (lastFrameTime !== null) {
        const dt = (timestamp - lastFrameTime) / 1000;
        // ~7.2 second full smooth cycle between 24% and 76%
        sweepPhase += dt * ((Math.PI * 2) / 7.2);
        const nextPct = 50 + 26 * Math.sin(sweepPhase);
        setSplit(nextPct);
      }
      lastFrameTime = timestamp;
    } else {
      lastFrameTime = null;
    }
    window.requestAnimationFrame(tick);
  }

  // Pointer drag / click interaction
  stage.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    isDragging = true;
    stage.classList.add("is-dragging");
    if (autoSweep) {
      setAutoSweepState(false);
    }
    stage.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  });

  stage.addEventListener("pointermove", (e) => {
    if (!isDragging) return;
    updateFromClientX(e.clientX);
  });

  const endDrag = (e) => {
    if (!isDragging) return;
    isDragging = false;
    stage.classList.remove("is-dragging");
    if (e && stage.hasPointerCapture(e.pointerId)) {
      stage.releasePointerCapture(e.pointerId);
    }
  };

  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", endDrag);

  // Keyboard accessibility (Left / Right arrows)
  stage.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 10 : 3;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (autoSweep) setAutoSweepState(false);
      setSplit(splitPercent - step);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      if (autoSweep) setAutoSweepState(false);
      setSplit(splitPercent + step);
    }
  });

  // Toggle Auto Sweep button
  toggleSweepBtn.addEventListener("click", () => {
    setAutoSweepState(!autoSweep);
  });

  // Scene switcher tabs
  function selectScene(index) {
    const scene = SCENES[index];
    if (!scene) return;

    sceneChips.forEach((chip, i) => {
      const active = i === index;
      chip.classList.toggle("is-active", active);
      chip.setAttribute("aria-selected", String(active));
    });

    const request = ++sceneRequest;
    stage.classList.add("is-switching");
    const nextBase = new Image();
    const nextDaro = new Image();
    let loaded = 0;

    const commitSwap = () => {
      loaded += 1;
      if (loaded < 2 || request !== sceneRequest) return;

      const ratioSource = nextBase.naturalWidth ? nextBase : nextDaro;
      if (ratioSource.naturalWidth && ratioSource.naturalHeight) {
        stage.style.setProperty("--compare-ratio", String(ratioSource.naturalWidth / ratioSource.naturalHeight));
      }
      imgBase.src = scene.baseSrc;
      imgDaro.src = scene.daroSrc;
      labelBaseModel.textContent = scene.baseLabel;
      labelDaroModel.textContent = scene.daroLabel;
      badgeRight.setAttribute("data-target", scene.targetType);
      requestAnimationFrame(() => {
        if (request === sceneRequest) stage.classList.remove("is-switching");
      });
    };

    nextBase.onload = commitSwap;
    nextDaro.onload = commitSwap;
    nextBase.onerror = commitSwap;
    nextDaro.onerror = commitSwap;
    nextBase.src = scene.baseSrc;
    nextDaro.src = scene.daroSrc;
  }

  sceneChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const idx = Number(chip.getAttribute("data-index"));
      selectScene(idx);
    });
  });

  // Polite toast feedback for placeholder resource / author links
  function showToast(message) {
    if (!toastEl) return;
    toastEl.hidden = false;
    toastEl.textContent = message;
    requestAnimationFrame(() => {
      toastEl.classList.add("is-visible");
    });
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.classList.remove("is-visible");
      setTimeout(() => {
        toastEl.hidden = true;
      }, 220);
    }, 2400);
  }

  document.querySelectorAll("[data-coming-soon]").forEach((link) => {
    link.addEventListener("click", (e) => {
      const href = link.getAttribute("href") || "";
      if (href.startsWith("#")) {
        e.preventDefault();
        showToast(link.getAttribute("data-coming-soon"));
      }
    });
  });

  // Group the gallery into rows so the image under the pointer can borrow room from its neighbors.
  const galleryGrid = document.getElementById("gallery-grid");
  const galleryFilterBtns = Array.from(document.querySelectorAll("[data-gallery-filter]"));
  const galleryItems = Array.from(galleryGrid.querySelectorAll(".gallery-item"));
  let galleryColumns = 0;
  let galleryFocus = null;

  function focusGallery(item) {
    if (item === galleryFocus) return;
    if (galleryFocus) {
      galleryFocus.classList.remove("is-gallery-focused");
      galleryFocus.parentElement.classList.remove("is-gallery-focused");
    }
    galleryFocus = item;
    galleryGrid.classList.toggle("has-gallery-focus", Boolean(item));
    if (item) {
      item.classList.add("is-gallery-focused");
      item.parentElement.classList.add("is-gallery-focused");
    }
  }

  function layoutGallery(force = false) {
    const columns = Number(getComputedStyle(galleryGrid).getPropertyValue("--gallery-columns"));
    if (!force && columns === galleryColumns) return;
    focusGallery(null);
    galleryColumns = columns;
    galleryGrid.classList.toggle("has-gallery-rows", columns > 1);

    if (columns === 1) {
      galleryItems.forEach((item) => item.removeAttribute("tabindex"));
      galleryGrid.replaceChildren(...galleryItems);
      return;
    }

    const rows = document.createDocumentFragment();
    let row = null;
    let used = 0;
    function finishRow() {
      if (!row) return;
      const empty = columns - used;
      if (empty > 0) {
        row.classList.add("gallery-row--partial");
        row.style.setProperty("--gallery-empty", empty);
      }
      rows.append(row);
    }
    for (const item of galleryItems) {
      if (item.hidden) continue;
      const span = item.classList.contains("gallery-item--wide") ? 2 : 1;
      if (!row || used + span > columns) {
        finishRow();
        row = document.createElement("div");
        row.className = "gallery-row";
        used = 0;
      }
      item.tabIndex = 0;
      row.append(item);
      used += span;
    }
    finishRow();
    galleryGrid.replaceChildren(rows, ...galleryItems.filter((item) => item.hidden));
  }

  galleryGrid.addEventListener("pointermove", (event) => {
    if (galleryColumns === 1 || event.pointerType !== "mouse") return;
    const item = event.target.closest(".gallery-item");
    if (item) focusGallery(item);
  });
  galleryGrid.addEventListener("pointerleave", () => {
    if (!galleryFocus?.matches(":focus-visible")) focusGallery(null);
  });
  galleryGrid.addEventListener("focusin", (event) => {
    if (galleryColumns > 1 && event.target.matches(".gallery-item:focus-visible")) {
      focusGallery(event.target);
    }
  });
  galleryGrid.addEventListener("focusout", () => focusGallery(null));
  window.addEventListener("resize", () => layoutGallery());
  layoutGallery();

  galleryFilterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const filter = btn.getAttribute("data-gallery-filter");
      galleryFilterBtns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      galleryItems.forEach((item) => {
        const match = filter === "all" || item.getAttribute("data-source") === filter;
        item.hidden = !match;
      });
      layoutGallery(true);
    });
  });

  // Quantitative benchmark tabs
  const benchTabs = Array.from(document.querySelectorAll("[data-bench-tab]"));
  const benchPanels = Array.from(document.querySelectorAll("[data-bench-panel]"));
  benchTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.getAttribute("data-bench-tab");
      benchTabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", String(active));
      });
      benchPanels.forEach((panel) => {
        const active = panel.getAttribute("data-bench-panel") === target;
        panel.classList.toggle("is-active", active);
        panel.hidden = !active;
      });
    });
  });

  // One-click Copy BibTeX button
  const copyBtn = document.getElementById("copy-bibtex");
  const copyLabel = document.getElementById("copy-bibtex-label");
  const bibtexCode = document.getElementById("bibtex-code");
  if (copyBtn && bibtexCode) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(bibtexCode.textContent.trim());
        copyLabel.textContent = "Copied!";
        copyBtn.classList.add("is-copied");
        setTimeout(() => {
          copyLabel.textContent = "Copy BibTeX";
          copyBtn.classList.remove("is-copied");
        }, 2000);
      } catch (_err) {
        showToast("Select the BibTeX block below and press Cmd+C to copy.");
      }
    });
  }

  // Respect reduced-motion preference on initial load while still allowing manual toggle
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    setAutoSweepState(false);
  }

  setSplit(50);
  window.requestAnimationFrame(tick);
})();
