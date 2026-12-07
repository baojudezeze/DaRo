(() => {
  // Set this to your deployed Hugging Face Space direct URL, e.g.:
  // "https://<your-username>-daro-arena.hf.space"
  // You can also override locally via ?api=http://127.0.0.1:7860
  const DEFAULT_ARENA_API_BASE = "https://zeyujiang1-daro-arena.hf.space";

  const params = new URLSearchParams(window.location.search);
  const apiBase = (params.get("api") || DEFAULT_ARENA_API_BASE).replace(/\/+$/, "");

  const bar = document.getElementById("arena-live-bar");
  const statusDot = document.getElementById("arena-status-dot");
  const statusText = document.getElementById("arena-status-text");
  const startBtn = document.getElementById("arena-open-eval");
  const evalPanel = document.getElementById("arena-eval-panel");
  const tbody = document.getElementById("arena-table-body");
  const metaPrimary = document.getElementById("arena-meta-primary");
  const metaSecondary = document.getElementById("arena-meta-secondary");

  if (!bar || !evalPanel || !tbody) return;

  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fmt = (v, d = 1) => (v === null || v === undefined ? "–" : v.toFixed(d));
  const fmtInt = v => Number(v).toLocaleString("en-US");

  const state = {
    connected: false,
    open: true,
    view: "intro", // intro | study | done | error
    session: localStorage.getItem("daro_arena_session") || "",
    trial: null,
    busy: false,
    zoom: null,
    lastReveal: null,
    errorMsg: "",
  };

  async function api(path, body) {
    if (!apiBase) throw new Error("ARENA_API_BASE is not configured yet.");
    const res = await fetch(`${apiBase}${path}`, body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : { cache: "no-store" }
    );
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function setStatus(kind, text) {
    statusDot.dataset.state = kind;
    statusText.textContent = text;
  }

  function renderLeaderboard(board) {
    if (!board || !Array.isArray(board.rows)) return;
    metaPrimary.textContent =
      `${fmtInt(board.votes)} votes (${fmtInt(board.cross_group_votes)} across model groups) · ` +
      `${fmtInt(board.sessions)} voting sessions · ${fmtInt(board.raters)} rater identifiers · ` +
      `${board.models} models`;

    const updated = board.updated_at ? board.updated_at.replace("T", " ").replace("+00:00", " UTC") : "";
    metaSecondary.textContent =
      `${board.pairs} model pairs · Votes per pair (min / median / max) ` +
      `${board.pair_votes_min} / ${board.pair_votes_median} / ${board.pair_votes_max}` +
      (updated ? ` · Live updated ${updated}` : "");

    tbody.innerHTML = board.rows.map(r => {
      const isDaro = /DaRo/i.test(r.model);
      let rankCell = String(r.rank);
      if (r.rank === 1) rankCell = '<span class="rank-medal rank-medal--gold">1</span>';
      else if (r.rank === 2) rankCell = '<span class="rank-medal rank-medal--silver">2</span>';
      else if (r.rank === 3) rankCell = '<span class="rank-medal rank-medal--bronze">3</span>';

      const scoreText = fmtInt(Math.round(r.score));
      const winText = r.win_rate === null || r.win_rate === undefined ? "–" : `${fmt(r.win_rate)}%`;
      const prefText = r.expected === null || r.expected === undefined ? "–" : `${fmt(r.expected)}%`;

      return `<tr${isDaro ? ' class="row-daro"' : ""}>
        <td>${rankCell}</td>
        <th scope="row">${esc(r.model)}</th>
        <td>${esc(r.group)}</td>
        <td>${isDaro ? `<strong>${scoreText}</strong>` : scoreText}</td>
        <td>${prefText}</td>
        <td>${r.wins}</td>
        <td>${r.ties}</td>
        <td>${r.losses}</td>
        <td>${r.games}</td>
        <td>${r.opponents}</td>
        <td>${isDaro ? `<strong>${winText}</strong>` : winText}</td>
      </tr>`;
    }).join("");
  }

  function renderEvalPanel() {
    evalPanel.hidden = !state.open;
    startBtn.textContent = state.open ? "Hide Blind Evaluation" : "Start Blind Evaluation";
    if (!state.open) return;

    if (!apiBase) {
      evalPanel.innerHTML = `
        <div class="arena-eval-box">
          <h3>Live Arena Backend Not Linked Yet</h3>
          <p class="arena-eval-desc">
            Deploy the Hugging Face Space from <code>DaRo_Arena_Space/</code> and set
            <code>DEFAULT_ARENA_API_BASE</code> in <code>arena-live.js</code> to your Space URL
            (or preview locally with <code>?api=http://127.0.0.1:7860</code>).
          </p>
        </div>`;
      return;
    }

    if (state.view === "intro") {
      const savedRater = localStorage.getItem("daro_arena_rater") || "";
      evalPanel.innerHTML = `
        <div class="arena-eval-box">
          <div class="arena-eval-head">
            <h3>Blind Pairwise Evaluation</h3>
            <span class="arena-eval-pill">17 Models · Real-Time Bradley–Terry Fit</span>
          </div>
          <p class="arena-eval-desc">
            Two images generated from the same prompt are shown side by side without model names.
            Pick the image with better overall visual quality (detail, structure, aesthetics), or choose <strong>Tie</strong>.
            Every vote immediately updates the live leaderboard below.
          </p>
          <div class="arena-eval-form">
            <input id="arena-rater-input" type="text" maxlength="64" placeholder="Your name or handle (optional)" value="${esc(savedRater)}" />
            <button type="button" class="inline-cta" id="arena-begin-btn" ${state.busy ? "disabled" : ""}>
              ${state.busy ? "Starting…" : "Begin 20-Trial Session"}
            </button>
          </div>
          ${state.errorMsg ? `<p class="arena-eval-error">${esc(state.errorMsg)}</p>` : ""}
        </div>`;
      document.getElementById("arena-begin-btn")?.addEventListener("click", beginSession);
      return;
    }

    if (state.view === "study" && state.trial) {
      const t = state.trial;
      const imgL = `${apiBase}/img/${encodeURIComponent(t.trial_id)}/L`;
      const imgR = `${apiBase}/img/${encodeURIComponent(t.trial_id)}/R`;
      evalPanel.innerHTML = `
        <div class="arena-eval-box">
          <div class="arena-eval-head">
            <h3>Which image is better overall?</h3>
            <span class="arena-eval-pill">Trial ${t.index} / ${t.total}</span>
          </div>
          ${t.prompt ? `<p class="arena-eval-prompt"><strong>Prompt:</strong> ${esc(t.prompt)}</p>` : ""}
          ${state.lastReveal ? `<p class="arena-eval-reveal">Previous vote saved: <strong>${esc(state.lastReveal.left)}</strong> vs. <strong>${esc(state.lastReveal.right)}</strong> — live leaderboard updated.</p>` : ""}
          <div class="arena-eval-grid">
            <figure class="arena-eval-tile">
              <img src="${imgL}" alt="Model A (Left)" data-zoom="L" />
              <figcaption>Model A (Left)</figcaption>
            </figure>
            <figure class="arena-eval-tile">
              <img src="${imgR}" alt="Model B (Right)" data-zoom="R" />
              <figcaption>Model B (Right)</figcaption>
            </figure>
          </div>
          <div class="arena-eval-actions">
            <button type="button" class="inline-cta" data-choice="left" ${state.busy ? "disabled" : ""}>Left is Better (1 / ←)</button>
            <button type="button" class="inline-cta inline-cta--muted" data-choice="tie" ${state.busy ? "disabled" : ""}>Tie (3 / ↓)</button>
            <button type="button" class="inline-cta" data-choice="right" ${state.busy ? "disabled" : ""}>Right is Better (2 / →)</button>
          </div>
          <p class="arena-eval-hint">Click any image to zoom fullscreen · Keyboard shortcuts: 1 / ← Left, 3 / ↓ Tie, 2 / → Right</p>
          ${state.errorMsg ? `<p class="arena-eval-error">${esc(state.errorMsg)}</p>` : ""}
        </div>
        ${state.zoom ? `<div class="arena-zoom-overlay" id="arena-zoom-overlay"><img src="${state.zoom === "L" ? imgL : imgR}" alt="Zoomed preview" /></div>` : ""}`;

      evalPanel.querySelectorAll("[data-choice]").forEach(btn => {
        btn.addEventListener("click", () => submitVote(btn.dataset.choice));
      });
      evalPanel.querySelectorAll("[data-zoom]").forEach(img => {
        img.addEventListener("click", () => {
          state.zoom = img.dataset.zoom;
          renderEvalPanel();
        });
      });
      document.getElementById("arena-zoom-overlay")?.addEventListener("click", () => {
        state.zoom = null;
        renderEvalPanel();
      });
      return;
    }

    if (state.view === "done") {
      evalPanel.innerHTML = `
        <div class="arena-eval-box">
          <h3>Session Complete — Thank You!</h3>
          <p class="arena-eval-desc">Your votes have been recorded and the live Bradley–Terry leaderboard below is up to date.</p>
          <div class="arena-eval-actions" style="justify-content:flex-start">
            <button type="button" class="inline-cta" id="arena-again-btn">Start Another Session</button>
          </div>
        </div>`;
      document.getElementById("arena-again-btn")?.addEventListener("click", () => {
        state.view = "intro";
        state.lastReveal = null;
        renderEvalPanel();
      });
    }
  }

  async function loadNextTrial() {
    const res = await api(`/api/next?session=${encodeURIComponent(state.session)}`);
    if (res.done) {
      localStorage.removeItem("daro_arena_session");
      state.session = "";
      state.trial = null;
      state.view = "done";
      renderEvalPanel();
      return;
    }
    state.trial = res.trial;
    state.view = "study";
    renderEvalPanel();
  }

  async function beginSession() {
    const rater = (document.getElementById("arena-rater-input")?.value || "").trim();
    localStorage.setItem("daro_arena_rater", rater);
    state.busy = true;
    state.errorMsg = "";
    renderEvalPanel();
    try {
      const res = await api("/api/start", { rater, size: 20 });
      state.session = res.session;
      localStorage.setItem("daro_arena_session", state.session);
      state.busy = false;
      await loadNextTrial();
    } catch (err) {
      state.busy = false;
      state.errorMsg = `Could not reach live Arena backend (${err.message}). If the Space just woke up, wait a few seconds and retry.`;
      renderEvalPanel();
    }
  }

  async function submitVote(choice) {
    if (state.busy || state.view !== "study" || !state.trial) return;
    state.busy = true;
    state.errorMsg = "";
    renderEvalPanel();
    try {
      const res = await api("/api/vote", {
        session: state.session,
        trial_id: state.trial.trial_id,
        choice,
      });
      state.lastReveal = { left: res.left_model, right: res.right_model };
      if (res.board) {
        renderLeaderboard(res.board);
        setStatus("live", `Live Arena · ${fmtInt(res.board.votes)} votes`);
      }
      state.busy = false;
      state.zoom = null;
      await loadNextTrial();
    } catch (err) {
      state.busy = false;
      state.errorMsg = `Failed to save vote: ${err.message}`;
      renderEvalPanel();
    }
  }

  async function syncLiveLeaderboard(attempt = 1, maxAttempts = 6) {
    if (!apiBase) {
      setStatus("static", "Paper Snapshot · 1,278 votes");
      return;
    }
    setStatus(
      "connecting",
      attempt === 1
        ? "Connecting to Hugging Face Space…"
        : `Waking Hugging Face Space… (${attempt}/${maxAttempts})`
    );
    try {
      const board = await api("/api/leaderboard");
      state.connected = true;
      renderLeaderboard(board);
      setStatus("live", `Live Arena · ${fmtInt(board.votes)} votes`);
    } catch {
      if (attempt < maxAttempts) {
        await new Promise(resolve => setTimeout(resolve, 4000));
        return syncLiveLeaderboard(attempt + 1, maxAttempts);
      }
      setStatus("static", "Paper Snapshot · Space waking or offline");
    }
  }

  startBtn.addEventListener("click", async () => {
    state.open = !state.open;
    state.errorMsg = "";
    if (state.open && apiBase && state.session) {
      try {
        await loadNextTrial();
        return;
      } catch {
        localStorage.removeItem("daro_arena_session");
        state.session = "";
        state.view = "intro";
      }
    }
    renderEvalPanel();
  });

  document.addEventListener("keydown", event => {
    if (!state.open || state.view !== "study") return;
    if (event.target && ["INPUT", "TEXTAREA"].includes(event.target.tagName)) return;
    if (event.key === "Escape" && state.zoom) {
      state.zoom = null;
      renderEvalPanel();
      return;
    }
    if (state.zoom) return;
    const map = { "1": "left", ArrowLeft: "left", "2": "right", ArrowRight: "right", "3": "tie", ArrowDown: "tie" };
    const choice = map[event.key];
    if (choice) {
      event.preventDefault();
      submitVote(choice);
    }
  });

  renderEvalPanel();
  syncLiveLeaderboard().then(async () => {
    if (state.open && state.connected && state.session) {
      try {
        await loadNextTrial();
      } catch {
        localStorage.removeItem("daro_arena_session");
        state.session = "";
        state.view = "intro";
        renderEvalPanel();
      }
    }
  });
})();
