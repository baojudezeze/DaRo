(() => {
  const noiseLevels = [1, 0.95, 0.9, 0.83, 0.75, 0.64, 0.5, 0.3, 0];
  // Column centers and plot bounds in the 1150 × 507 overlay coordinates.
  const columns = [145, 260, 375, 491, 606, 721, 837, 952, 1067];
  const panel = document.getElementById("corridor-violin");
  const canvas = panel.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const controls = panel.querySelector(".migration-controls");
  const buttons = [...controls.querySelectorAll("[data-corridor-step]")];
  const motion = controls.querySelector(".corridor-motion");
  const highlightWidth = 100;

  function draw(position) {
    const lower = Math.floor(position);
    const upper = Math.min(lower + 1, columns.length - 1);
    const x = columns[lower] + (position - lower) * (columns[upper] - columns[lower]);
    const left = x - highlightWidth / 2;
    const right = x + highlightWidth / 2;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    for (const [top, bottom] of [[74, 240], [287, 452]]) {
      const height = bottom - top;
      ctx.fillStyle = "rgba(3, 7, 15, 0.49)";
      ctx.fillRect(77, top, left - 77, height);
      ctx.fillRect(right, top, 1135 - right, height);
      ctx.fillStyle = "rgba(147, 197, 253, 0.075)";
      ctx.fillRect(left, top, highlightWidth, height);
      ctx.beginPath();
      ctx.moveTo(x, bottom - 9);
      ctx.lineTo(x, bottom + 3);
      ctx.strokeStyle = "rgba(219, 234, 254, 0.86)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  controls.hidden = false;
  canvas.hidden = false;
  setupCheckpointAnimation({ steps: noiseLevels, buttons, motion, panel, draw, autoplayTarget: canvas });
})();
