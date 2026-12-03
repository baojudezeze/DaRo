function setupCheckpointAnimation({ steps, buttons, motion, panel, draw, autoplayTarget }) {
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const legTime = 1580;
  const holdTime = 440;
  const travelTime = legTime - holdTime;
  const finalIndex = steps.length - 1;
  const duration = finalIndex * legTime;

  let elapsed = 0;
  let playing = false;
  let lastTime = null;
  let animation = 0;
  let drawnStep = -1;
  let observer;

  function render(position) {
    draw(position);
    const reached = Math.floor(position);
    if (reached === drawnStep) return;
    drawnStep = reached;
    panel.dataset.step = steps[reached];
    buttons.forEach((button, index) => {
      if (index === reached) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
    });
  }

  function positionAt(time) {
    if (time >= duration) return finalIndex;
    const leg = Math.floor(time / legTime);
    const t = Math.max(0, (time % legTime - holdTime) / travelTime);
    return leg + t * t * (3 - 2 * t);
  }

  function updateButton() {
    motion.textContent = playing ? "Pause" : elapsed >= duration ? "Replay" : "Play";
  }

  function stop() {
    playing = false;
    lastTime = null;
    cancelAnimationFrame(animation);
    updateButton();
  }

  function tick(timestamp) {
    if (lastTime !== null) elapsed = Math.min(duration, elapsed + timestamp - lastTime);
    lastTime = timestamp;
    render(positionAt(elapsed));
    if (elapsed >= duration) stop();
    else animation = requestAnimationFrame(tick);
  }

  function play() {
    observer?.disconnect();
    if (elapsed >= duration) {
      elapsed = 0;
      render(0);
    }
    playing = true;
    updateButton();
    animation = requestAnimationFrame(tick);
  }

  motion.addEventListener("click", () => {
    if (playing) stop();
    else play();
  });
  buttons.forEach((button, index) => {
    button.addEventListener("click", () => {
      observer?.disconnect();
      elapsed = index * legTime;
      stop();
      render(index);
    });
  });
  reduceMotion.addEventListener("change", event => {
    if (event.matches) stop();
  });
  render(0);

  if (reduceMotion.matches) return;
  if (!autoplayTarget || !("IntersectionObserver" in window)) {
    play();
    return;
  }
  observer = new IntersectionObserver(entries => {
    if (entries.some(entry => entry.isIntersecting) && !reduceMotion.matches) play();
  }, { threshold: 0.3 });
  observer.observe(autoplayTarget);
}
