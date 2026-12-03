(() => {
  const panel = document.getElementById("target-adaptation");
  const controls = panel.querySelector(".migration-controls");
  const buttons = [...controls.querySelectorAll("[data-adaptation-step]")];
  const steps = buttons.map(button => Number(button.dataset.adaptationStep));
  const motion = document.getElementById("adaptation-motion");

  function linePath(coordinates) {
    const path = new Path2D();
    path.moveTo(coordinates[0], coordinates[1]);
    for (let i = 2; i < coordinates.length; i += 2) {
      path.lineTo(coordinates[i], coordinates[i + 1]);
    }
    return path;
  }

  function samplePath(coordinates) {
    const path = new Path2D();
    for (let i = 0; i < coordinates.length; i += 2) {
      const x = coordinates[i];
      const y = coordinates[i + 1];
      path.moveTo(x + 1.4, y);
      path.arc(x, y, 1.4, 0, 2 * Math.PI);
    }
    return path;
  }

  const plots = TARGET_ADAPTATION_DATA.map(({ id, branches }) => {
    const canvas = panel.querySelector(`[data-adaptation-plot="${id}"]`);
    return {
      canvas,
      ctx: canvas.getContext("2d"),
      branches: branches.map(({ color, checkpoints, clouds, marginals }) => ({
        color,
        checkpoints,
        finish: checkpoints.at(-1)[0],
        samples: clouds.map(([step, points]) => ({ step, path: samplePath(points) })),
        marginalPaths: marginals.map(linePath),
      })),
    };
  });

  function drawSamples(ctx, branch, step) {
    const nextIndex = branch.samples.findIndex(sample => sample.step > step);
    if (nextIndex === 0) return;

    ctx.save();
    ctx.fillStyle = branch.color;
    if (nextIndex === -1) {
      ctx.globalAlpha = 0.5;
      ctx.fill(branch.samples.at(-1).path);
    } else {
      const previous = branch.samples[nextIndex - 1];
      const next = branch.samples[nextIndex];
      const fraction = (step - previous.step) / (next.step - previous.step);
      ctx.globalAlpha = 0.5 * (1 - fraction);
      ctx.fill(previous.path);
      ctx.globalAlpha = 0.5 * fraction;
      ctx.fill(next.path);
    }
    if (step < branch.finish) {
      ctx.restore();
      return;
    }
    ctx.globalAlpha = 0.95;
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = branch.color;
    ctx.setLineDash([4, 3]);
    branch.marginalPaths.forEach(path => ctx.stroke(path));
    ctx.restore();
  }

  function marker(ctx, x, y, fill, radius) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = "#edf1f8";
    ctx.stroke();
  }

  function arrow(ctx, previous, x, y, color) {
    const angle = Math.atan2(y - previous[2], x - previous[1]);
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.beginPath();
    ctx.moveTo(7, 0);
    ctx.lineTo(-4, 4.2);
    ctx.lineTo(-4, -4.2);
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = "#edf1f8";
    ctx.stroke();
    ctx.restore();
  }

  function drawTrajectory(ctx, { checkpoints, color }, step) {
    const nextIndex = checkpoints.findIndex(([checkpoint]) => checkpoint > step);
    const reached = nextIndex === -1 ? checkpoints.length - 1 : nextIndex - 1;
    const [lastStep, lastX, lastY] = checkpoints[reached];
    let x = lastX;
    let y = lastY;
    if (nextIndex !== -1) {
      const [nextStep, nextX, nextY] = checkpoints[nextIndex];
      const fraction = (step - lastStep) / (nextStep - lastStep);
      x += fraction * (nextX - lastX);
      y += fraction * (nextY - lastY);
    }

    if (step > 0) {
      ctx.beginPath();
      ctx.moveTo(checkpoints[0][1], checkpoints[0][2]);
      for (let i = 1; i <= reached; i++) {
        ctx.lineTo(checkpoints[i][1], checkpoints[i][2]);
      }
      ctx.lineTo(x, y);
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.lineWidth = 5;
      ctx.strokeStyle = "#0c0f16";
      ctx.stroke();
      ctx.lineWidth = 2.7;
      ctx.strokeStyle = color;
      ctx.stroke();
    }

    for (let i = 0; i <= Math.min(reached, checkpoints.length - 2); i++) {
      const [, markerX, markerY] = checkpoints[i];
      marker(ctx, markerX, markerY, i === 0 ? "#8e99a9" : color, i === 0 ? 4.5 : 3.5);
    }
    if (nextIndex === -1) {
      arrow(ctx, checkpoints[reached - 1], x, y, color);
    } else if (step > lastStep) {
      marker(ctx, x, y, color, 2.8);
    }
  }

  function draw(position) {
    const lower = Math.floor(position);
    const nextStep = steps[Math.min(lower + 1, steps.length - 1)];
    const step = steps[lower] + (position - lower) * (nextStep - steps[lower]);
    plots.forEach(({ canvas, ctx, branches }) => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      branches.forEach(branch => drawSamples(ctx, branch, step));
      branches.forEach(branch => drawTrajectory(ctx, branch, step));
    });
  }

  panel.hidden = false;
  setupCheckpointAnimation({ steps, buttons, motion, panel, draw, autoplayTarget: controls });
})();
