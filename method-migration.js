(() => {
  const { steps, projection, extent, side, limits, groups } = DISTRIBUTION_MIGRATION_DATA;
  const canvas = document.getElementById("migration-canvas");
  const ctx = canvas.getContext("2d");
  const motion = document.getElementById("migration-motion");
  const stepButtons = [...document.querySelectorAll("[data-migration-step]")];
  const [origin, basisX, basisY, basisZ] = projection;
  const finalIndex = steps.length - 1;
  const spacing = 2 * extent / (side - 1);

  const lerp = (a, b, fraction) => a + (b - a) * fraction;

  function project(x, y, z) {
    return [
      origin[0] + x * basisX[0] + y * basisY[0] + z * basisZ[0],
      origin[1] + x * basisX[1] + y * basisY[1] + z * basisZ[1],
    ];
  }

  function wireframe(center, lower, upper, fraction, color) {
    const vertices = [];
    const heights = [];
    for (let row = 0; row < side; row++) {
      const y = center[1] - extent + row * spacing;
      for (let column = 0; column < side; column++) {
        const x = center[0] - extent + column * spacing;
        const i = row * side + column;
        const z = lerp(lower[i], upper[i], fraction);
        heights.push(z);
        vertices.push(x < limits[0][0] || x > limits[0][1] || y < limits[1][0] || y > limits[1][1]
          ? null : project(x, y, z));
      }
    }
    const strokes = [new Path2D(), new Path2D(), new Path2D()];
    function addSegment(a, b) {
      const height = Math.max(heights[a], heights[b]);
      if (height < 0.026 || !vertices[a] || !vertices[b]) return;
      const path = strokes[height < 0.14 ? 0 : height < 0.35 ? 1 : 2];
      path.moveTo(...vertices[a]);
      path.lineTo(...vertices[b]);
    }
    for (let row = 0; row < side; row++) {
      for (let column = 0; column < side; column++) {
        const i = row * side + column;
        if (row % 3 === 0 && column < side - 1) addSegment(i, i + 1);
        if (column % 3 === 0 && row < side - 1) addSegment(i, i + side);
      }
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.05;
    const alphas = [0.28, 0.48, 0.76];
    strokes.forEach((path, i) => {
      ctx.globalAlpha = alphas[i];
      ctx.stroke(path);
    });
    ctx.globalAlpha = 1;
  }

  function pointCloud(center, lower, upper, fraction, color) {
    const dots = new Path2D();
    for (let i = 0; i < lower.length; i += 2) {
      const x = center[0] + lerp(lower[i], upper[i], fraction);
      const y = center[1] + lerp(lower[i + 1], upper[i + 1], fraction);
      if (x < limits[0][0] || x > limits[0][1] || y < limits[1][0] || y > limits[1][1]) continue;
      const [px, py] = project(x, y, .023);
      dots.moveTo(px + 1.25, py);
      dots.arc(px, py, 1.25, 0, 2 * Math.PI);
    }
    ctx.globalAlpha = .42;
    ctx.fillStyle = color;
    ctx.fill(dots);
    ctx.globalAlpha = 1;
  }

  function marker(center, color, radius = 4) {
    const [x, y] = project(center[0], center[1], .04);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#edf1f8";
    ctx.stroke();
  }

  function endpointArrow(previous, center, color) {
    const [x, y] = project(...center, .04);
    const [previousX, previousY] = project(...previous, .04);
    const distance = Math.hypot(x - previousX, y - previousY);
    if (distance === 0) return;

    const dx = (x - previousX) / distance;
    const dy = (y - previousY) / distance;
    ctx.beginPath();
    ctx.moveTo(x + 6 * dx, y + 6 * dy);
    ctx.lineTo(x - 3 * dx - 4 * dy, y - 3 * dy + 4 * dx);
    ctx.lineTo(x - 3 * dx + 4 * dy, y - 3 * dy - 4 * dx);
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#edf1f8";
    ctx.stroke();
  }

  function trail(group, reached, center) {
    const start = project(0, 0, .04);
    ctx.beginPath();
    ctx.moveTo(...start);
    for (let i = 1; i <= reached; i++) ctx.lineTo(...project(...group.frames[i].center, .04));
    ctx.lineTo(...project(...center, .04));
    ctx.strokeStyle = group.color;
    ctx.lineWidth = 2.6;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.stroke();

    for (let i = 1; i <= Math.min(reached, finalIndex - 1); i++) {
      marker(group.frames[i].center, group.color);
    }
    if (reached === finalIndex) {
      endpointArrow(group.frames[finalIndex - 1].center, center, group.color);
    }
  }

  function draw(position) {
    const reached = Math.floor(position);
    const lower = Math.min(reached, finalIndex - 1);
    const fraction = position - lower;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (position > 0) {
      const centers = groups.map(group => {
        const a = group.frames[lower];
        const b = group.frames[lower + 1];
        const center = a.center.map((value, i) => lerp(value, b.center[i], fraction));
        pointCloud(center, a.points, b.points, fraction, group.color);
        wireframe(center, a.density, b.density, fraction, group.color);
        return center;
      });
      groups.forEach((group, index) => trail(group, reached, centers[index]));
    }
    marker([0, 0], "#a4adbc", 4.5);
  }

  setupCheckpointAnimation({ steps, buttons: stepButtons, motion, panel: canvas, draw });
})();
