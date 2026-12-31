/* BoardLens web client — vanilla JS, no build step, no dependencies. */
(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const FILES = "abcdefgh";
  const PIECE_NAMES = { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" };

  /* ------------------------------------------------------------ pieces */
  // Simple geometric piece set drawn in a 45x45 viewBox; coloured via CSS vars.
  const SHAPES = {
    p: `<circle class="body" cx="22.5" cy="15" r="5.4"/>
        <path class="body" d="M 15.5 34 C 16 29 17.4 24 19.4 21.2 L 25.6 21.2 C 27.6 24 29 29 29.5 34 Z"/>
        <rect class="body" x="11.2" y="33.2" width="22.6" height="4.6" rx="1.8"/>`,
    r: `<path class="body" d="M 11 11 H 16.5 V 15 H 20 V 11 H 25 V 15 H 28.5 V 11 H 34 V 19.5 H 31 L 32.6 33 H 12.4 L 14 19.5 H 11 Z"/>
        <path class="detail" d="M 14 19.5 H 31"/>
        <rect class="body" x="10" y="33" width="25" height="4.6" rx="1.8"/>`,
    n: `<path class="body" d="M 13.5 34 C 13.5 28.5 15.5 24 20.3 21.5 C 18.5 20.5 17.6 18.8 17.6 16.8 C 17.6 15.4 18.1 14 18.8 13 L 20.8 16 C 21.8 15.8 23 16 24.2 16.8 C 30.6 19.2 34 24.5 34 34 Z"/>
        <circle cx="22.6" cy="20.4" r="1.05" fill="var(--stroke)"/>
        <path class="detail" d="M 27 20 C 29 24 30 28.5 30 33"/>
        <rect class="body" x="10" y="33" width="25" height="4.6" rx="1.8"/>`,
    b: `<circle class="body" cx="22.5" cy="8" r="2.5"/>
        <path class="body" d="M 22.5 10.4 C 28.6 13.6 31.6 18 31.6 23.2 C 31.6 28 28 31.6 22.5 32.8 C 17 31.6 13.4 28 13.4 23.2 C 13.4 18 16.4 13.6 22.5 10.4 Z"/>
        <path class="detail" d="M 18.6 21.4 L 26.4 17.6"/>
        <rect class="body" x="12.6" y="31.8" width="19.8" height="3.2" rx="1.2"/>
        <rect class="body" x="10" y="34.6" width="25" height="4.6" rx="1.8"/>`,
    q: `<path class="body" d="M 12.5 31.5 L 8 15.5 L 12.5 20 L 15.2 11.5 L 18.7 19 L 22.5 10 L 26.3 19 L 29.8 11.5 L 32.5 20 L 37 15.5 L 32.5 31.5 Z"/>
        <circle class="body" cx="8" cy="13.6" r="2.1"/><circle class="body" cx="15.2" cy="9.8" r="2.1"/>
        <circle class="body" cx="22.5" cy="8" r="2.2"/><circle class="body" cx="29.8" cy="9.8" r="2.1"/>
        <circle class="body" cx="37" cy="13.6" r="2.1"/>
        <rect class="body" x="11.4" y="30.6" width="22.2" height="3.4" rx="1.2"/>
        <rect class="body" x="10" y="34.4" width="25" height="4.6" rx="1.8"/>`,
    k: `<path class="body" d="M 20.5 5 H 24.5 V 9.2 H 28.6 V 13.1 H 24.5 V 17.2 H 20.5 V 13.1 H 16.4 V 9.2 H 20.5 Z"/>
        <path class="body" d="M 12.4 32.8 C 12.4 25 16.4 20 22.5 17 C 28.6 20 32.6 25 32.6 32.8 Z"/>
        <rect class="body" x="11.4" y="31.4" width="22.2" height="3.3" rx="1.2"/>
        <rect class="body" x="10" y="34.4" width="25" height="4.6" rx="1.8"/>`,
  };

  function pieceSvg(fenChar) {
    const isWhite = fenChar === fenChar.toUpperCase();
    const type = fenChar.toLowerCase();
    const body = SHAPES[type] || "";
    return `<svg viewBox="0 0 45 45" class="piece-svg piece-${isWhite ? "w" : "b"}" aria-hidden="true">${body}</svg>`;
  }

  function colorOf(fenChar) {
    return fenChar === fenChar.toUpperCase() ? "w" : "b";
  }

  function parseFen(fen) {
    const [placement, turn, , ep] = (fen || "").split(" ");
    const board = {};
    let rank = 8;
    let file = 0;
    for (const ch of placement || "") {
      if (ch === "/") { rank--; file = 0; }
      else if (ch >= "1" && ch <= "8") { file += Number(ch); }
      else { board[FILES[file] + rank] = ch; file++; }
    }
    return { board, turn, ep: ep && ep !== "-" ? ep : null };
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  /* --------------------------------------------------------------- state */
  const S = {
    meta: null,
    state: null,
    moves: [],
    orientation: "w",
    playerColor: "w",
    mode: "lookahead",
    temperature: 0.0,
    depth: 3,
    width: 6,
    autoPlay: false,
    thinking: false,
    selected: null,
    targets: new Map(),
    promo: null,
    lastEngine: null,
    analysis: null,
    gen: 0,
    analysisReq: 0,
    cells: {},
    prevPieces: {},
    toastTimer: null,
    overTimer: null,
  };

  const boardEl = $("#board");

  /* --------------------------------------------------------------- helpers */
  function isHumanTurn() {
    if (!S.state || S.state.over) return false;
    if (S.autoPlay) return false;
    return S.state.turn === S.playerColor;
  }

  function shouldEngineMove() {
    if (!S.state || S.state.over) return false;
    if (S.meta && !S.meta.loaded) return false;
    if (S.autoPlay) return true;
    return S.state.turn !== S.playerColor;
  }

  function engineTemperature() {
    return S.mode === "lookahead" ? S.temperature : S.temperature;
  }

  function showBanner(text) {
    const b = $("#banner");
    b.textContent = text;
    b.hidden = false;
  }

  function toast(msg) {
    const t = $("#toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(S.toastTimer);
    S.toastTimer = setTimeout(() => t.classList.remove("show"), 2600);
  }

  function showError(e) {
    const msg = e && e.message ? e.message : String(e);
    toast(msg);
    if (/model not loaded|503/i.test(msg)) showBanner(msg + " — start the server with --model pointing at a trained checkpoint.");
    console.error(e);
  }

  async function api(path, body) {
    const opts = body === undefined ? {} : {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    };
    let res;
    try {
      res = await fetch(path, opts);
    } catch (err) {
      throw new Error("Cannot reach the BoardLens server. Is it still running?");
    }
    let data = null;
    try { data = await res.json(); } catch (_) { /* ignore */ }
    if (!res.ok) throw new Error((data && data.error) || `Request failed (HTTP ${res.status})`);
    return data;
  }

  function setThinking(on, label) {
    S.thinking = on;
    const pill = $("#thinkingPill");
    pill.classList.toggle("thinking", on);
    pill.textContent = label || (on ? "Thinking…" : "Ready");
  }

  function clearSelection() {
    S.selected = null;
    S.targets = new Map();
  }

  /* ------------------------------------------------------------- rendering */
  function buildBoard() {
    boardEl.innerHTML = "";
    S.cells = {};
    S.prevPieces = {};
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const file = S.orientation === "w" ? c : 7 - c;
        const rank = S.orientation === "w" ? 8 - r : r + 1;
        const sq = FILES[file] + rank;
        const light = (file + rank) % 2 === 0;
        const cell = document.createElement("button");
        cell.type = "button";
        cell.className = "sq " + (light ? "light" : "dark");
        cell.dataset.sq = sq;
        cell.setAttribute("role", "gridcell");
        cell.innerHTML = `<span class="mhint-layer"></span><span class="piece"></span>`;
        if (r === 7) cell.insertAdjacentHTML("beforeend", `<span class="coord file">${FILES[file]}</span>`);
        if (c === 0) cell.insertAdjacentHTML("beforeend", `<span class="coord rank">${rank}</span>`);
        cell.addEventListener("click", () => onSquareClick(sq));
        boardEl.appendChild(cell);
        S.cells[sq] = cell;
      }
    }
    if (S.state) updateBoard();
  }

  function findKing(board, turn) {
    const target = turn === "w" ? "K" : "k";
    for (const [sq, pc] of Object.entries(board)) if (pc === target) return sq;
    return null;
  }

  function updateBoard() {
    const st = S.state;
    if (!st) return;
    const info = parseFen(st.fen);
    const checkSq = st.check ? findKing(info.board, info.turn) : null;
    const lastFrom = st.last_move ? st.last_move.slice(0, 2) : null;
    const lastTo = st.last_move ? st.last_move.slice(2, 4) : null;

    for (const [sq, cell] of Object.entries(S.cells)) {
      const pc = info.board[sq] || "";
      const pieceEl = cell.querySelector(".piece");
      if (S.prevPieces[sq] !== pc) {
        pieceEl.innerHTML = pc ? pieceSvg(pc) : "";
        if (pc) {
          pieceEl.style.animation = "none";
          void pieceEl.offsetWidth;
          pieceEl.style.animation = "";
        }
        S.prevPieces[sq] = pc;
      }
      cell.classList.toggle("is-empty", !pc);
      cell.classList.toggle("selected", sq === S.selected);
      cell.classList.toggle("last", sq === lastFrom || sq === lastTo);
      cell.classList.toggle("check", sq === checkSq);

      let hint = "";
      if (S.targets.has(sq)) {
        const isCap = !!pc || (info.ep === sq && pc === "" && S.selected &&
          info.board[S.selected] && info.board[S.selected].toLowerCase() === "p");
        hint = isCap ? `<span class="mhint cap"></span>` : `<span class="mhint dot"></span>`;
      }
      cell.querySelector(".mhint-layer").innerHTML = hint;

      const desc = pc ? `${colorOf(pc) === "w" ? "White" : "Black"} ${PIECE_NAMES[pc.toLowerCase()]}` : "empty";
      cell.setAttribute("aria-label", `${sq}, ${desc}${hint ? ", legal move" : ""}`);
    }
  }

  function updateStrips() {
    const st = S.state;
    if (!st) return;
    const topColor = S.orientation === "w" ? "b" : "w";
    const bottomColor = S.orientation === "w" ? "w" : "b";
    fillStrip("Top", topColor);
    fillStrip("Bottom", bottomColor);
  }

  function fillStrip(which, color) {
    const st = S.state;
    const engineOwns = (c) => S.autoPlay || c !== S.playerColor;
    $("#name" + which).textContent = engineOwns(color) ? "BoardLens LM" : "You";
    $("#dot" + which).classList.toggle("black", color === "b");
    $("#strip" + which).classList.toggle("active", !st.over && st.turn === color);

    // pieces captured *by* this colour are the opponent's pieces
    const list = (st.captured && st.captured[color]) || [];
    const fenColor = color === "w" ? "b" : "w";
    const chars = list.map((p) => (fenColor === "w" ? p.toUpperCase() : p));
    $("#cap" + which).innerHTML = chars.map((ch) => pieceSvg(ch)).join("");

    const diff = st.material ? st.material.diff : 0; // white minus black
    const adv = color === "w" ? diff : -diff;
    $("#mat" + which).textContent = adv > 0 ? `+${adv}` : "";
  }

  function renderMoves() {
    const st = S.state;
    const body = $("#movesBody");
    if (!st || st.sans.length === 0) {
      body.innerHTML = `<tr><td class="empty" colspan="3">No moves yet — your turn.</td></tr>`;
      return;
    }
    const sans = st.sans;
    let html = "";
    for (let i = 0; i < sans.length; i += 2) {
      html += `<tr><td class="num">${i / 2 + 1}.</td>`;
      for (let j = i; j < Math.min(i + 2, sans.length); j++) {
        const latest = j === sans.length - 1;
        html += `<td class="ply-cell"><button type="button" class="move-btn ${latest ? "latest" : ""}" data-ply="${j + 1}" title="Rewind to before this move">${esc(sans[j])}</button></td>`;
      }
      if (i + 1 >= sans.length) html += `<td></td>`;
      html += `</tr>`;
    }
    body.innerHTML = html;
    body.querySelectorAll(".move-btn").forEach((btn) => {
      btn.addEventListener("click", () => rewindTo(Number(btn.dataset.ply)));
    });
    const scroll = $("#movesScroll");
    scroll.scrollTop = scroll.scrollHeight;
  }

  function resetEvalUI() {
    $("#segWhite").style.width = "50%";
    $("#segDraw").style.width = "20%";
    $("#segBlack").style.width = "30%";
    $("#pctWhite").textContent = "—";
    $("#pctDraw").textContent = "—";
    $("#pctBlack").textContent = "—";
    $("#evalNote").textContent = "The value head predicts the game result from the side to move.";
    $("#statusText").textContent = "White to move";
    $("#policyList").innerHTML = `<li class="empty">Waiting for model…</li>`;
    $("#legalCount").textContent = "";
    $("#evalBar").setAttribute("aria-label", "Model evaluation");
  }

  function renderEval(info) {
    const st = S.state;
    if (!st) return;
    let pw, pd, pb;
    const overInfo = st.over || info.terminal;
    if (overInfo) {
      if (st.result === "1-0") { pw = 1; pd = 0; pb = 0; }
      else if (st.result === "0-1") { pw = 0; pd = 0; pb = 1; }
      else { pw = 0; pd = 1; pb = 0; }
    } else if (info.value) {
      const v = info.value;
      const whiteToMove = info.turn === "w";
      pw = whiteToMove ? v.win : v.loss;
      pb = whiteToMove ? v.loss : v.win;
      pd = v.draw;
      const sum = pw + pd + pb || 1;
      pw /= sum; pd /= sum; pb /= sum;
    } else {
      return;
    }
    const total = pw + pd + pb || 1;
    pw /= total; pd /= total; pb /= total;

    $("#segWhite").style.width = (pw * 100).toFixed(2) + "%";
    $("#segDraw").style.width = (pd * 100).toFixed(2) + "%";
    $("#segBlack").style.width = (pb * 100).toFixed(2) + "%";

    let w = Math.round(pw * 100);
    let b = Math.round(pb * 100);
    let d = 100 - w - b;
    if (d < 0) { if (w >= b) w += d; else b += d; d = 0; }
    $("#pctWhite").textContent = w + "%";
    $("#pctDraw").textContent = d + "%";
    $("#pctBlack").textContent = b + "%";
    $("#evalBar").setAttribute("aria-label",
      `White ${w} percent, draw ${d} percent, Black ${b} percent`);

    if (overInfo) {
      $("#evalNote").textContent = "Game over — the result is decided.";
    } else if (info.value) {
      const side = info.turn === "w" ? "White" : "Black";
      $("#evalNote").textContent =
        `${side} to move — value head expected score ${info.value.expected.toFixed(2)} · ${info.legal_count} legal moves`;
    }
  }

  function renderPolicy(info) {
    const st = S.state;
    if (!st || info.fen !== st.fen) return;
    const list = $("#policyList");
    $("#legalCount").textContent = st.over ? "game over" : `${info.legal_count} legal moves`;
    if (!info.policy || info.policy.length === 0) {
      list.innerHTML = `<li class="empty">${st.over ? "No legal moves — the game is over." : "No policy output."}</li>`;
      return;
    }
    const top = info.policy[0].prob || 1;
    list.innerHTML = info.policy.map((p, i) => {
      const pct = (p.prob * 100).toFixed(1);
      const rel = Math.max(2, Math.min(100, (p.prob / top) * 100));
      return `<li>
        <span class="san ${i === 0 ? "best" : ""}">${esc(p.san)}</span>
        <span class="bar-track"><span class="bar-fill" style="width:${rel.toFixed(1)}%"></span></span>
        <span class="pct">${pct}%</span>
      </li>`;
    }).join("");
  }

  function updateDecision() {
    const el = $("#decision");
    const a = S.lastEngine;
    if (!a) { el.hidden = true; return; }
    el.hidden = false;
    const depthTxt = (a.depth_reached != null && a.depth) ? `depth ${a.depth_reached}/${a.depth} · ` : "";
    $("#decisionMeta").textContent = `${depthTxt}${a.nodes} node${a.nodes === 1 ? "" : "s"} · ${a.elapsed_ms} ms · ${a.mode}`;
    $("#decisionMeta").title = a.evals != null
      ? `${a.evals} network evals · ${a.cache_hits || 0} cache hits · ${a.qnodes || 0} quiescence nodes`
      : "";
    const list = $("#candidateList");
    if (a.candidates && a.candidates.length) {
      list.innerHTML = a.candidates.map((c) => {
        const pv = (c.pv_san || c.pv || []).filter(Boolean).join(" ");
        const bound = c.bound === "upper" ? "≤" : "";
        return `<li class="${c.chosen ? "chosen" : ""}" title="policy ${(c.prob * 100).toFixed(1)}% · depth ${a.depth_reached || a.depth} · q ${bound}${c.q.toFixed(3)} · score ${c.score.toFixed(3)}">
          <span class="mark">${c.chosen ? "●" : ""}</span>
          <span class="csan">${esc(c.san)}</span>
          <span class="cpv">${esc(pv || "—")}</span>
          <span class="cnum">p ${(c.prob * 100).toFixed(0)}% · q ${bound}${c.q.toFixed(2)}</span>
        </li>`;
      }).join("");
    } else {
      const temp = a.temperature > 0 ? `T ${a.temperature.toFixed(2)}` : "greedy";
      const topProb = a.policy && a.policy[0] ? ` · top ${esc(a.policy[0].san)} ${(a.policy[0].prob * 100).toFixed(0)}%` : "";
      list.innerHTML = `<li class="chosen">
        <span class="mark">●</span>
        <span class="csan">${esc(a.san)}</span>
        <span class="cpv">sampled from the policy · ${esc(temp)}${topProb}</span>
        <span class="cnum">exp ${a.value.expected.toFixed(2)}</span>
      </li>`;
    }
  }

  /* ---------------------------------------------------------- overlays */
  function showGameOver() {
    const st = S.state;
    if (!st || !st.over) return;
    const titles = {
      checkmate: "Checkmate",
      stalemate: "Stalemate",
      "draw-50": "Draw",
      "draw-material": "Draw",
      "draw-repetition": "Draw",
    };
    let title = titles[st.status] || "Game over";
    let detail = st.status_text;
    if (st.status === "checkmate") {
      const winner = st.result === "1-0" ? "White" : "Black";
      detail = `${winner} wins by checkmate · ${st.result}`;
    } else {
      detail = `${st.status_text} · ${st.result}`;
    }
    $("#gameoverTitle").textContent = title;
    $("#gameoverDetail").textContent = detail;
    $("#gameover").hidden = false;
  }

  function hideGameOver() {
    clearTimeout(S.overTimer);
    $("#gameover").hidden = true;
  }

  function onGameOver(gen) {
    clearTimeout(S.overTimer);
    S.overTimer = setTimeout(() => { if (gen === S.gen) showGameOver(); }, 750);
  }

  function openPromotion(toSq, ucis) {
    S.promo = { to: toSq, ucis };
    const colorChar = S.state.turn === "w" ? "Q" : "q";
    const order = ["q", "r", "b", "n"];
    const wrap = $("#promoOptions");
    wrap.innerHTML = "";
    for (const letter of order) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "promo-opt";
      btn.title = "Promote to " + PIECE_NAMES[letter];
      btn.innerHTML = pieceSvg(letter === "q" ? colorChar : (S.state.turn === "w" ? letter.toUpperCase() : letter));
      btn.addEventListener("click", () => {
        const chosen = ucis.find((u) => u[4] === letter);
        closePromotion();
        if (chosen) playUserMove(chosen);
      });
      wrap.appendChild(btn);
    }
    $("#promo").hidden = false;
  }

  function closePromotion() {
    S.promo = null;
    $("#promo").hidden = true;
  }

  /* ---------------------------------------------------------- game flow */
  function applyState(state) {
    S.state = state;
    S.moves = state.moves.slice();
    clearSelection();
    updateBoard();
    updateStrips();
    renderMoves();
    $("#statusText").textContent = state.status_text;
    syncControlUI();
    if (!state.over) hideGameOver();
  }

  async function refreshAnalysis(gen) {
    if (!S.meta || !S.meta.loaded || !S.state) return;
    const fen = S.state.fen;
    const reqId = ++S.analysisReq;
    try {
      const info = await api("/api/analyze", { moves: S.moves.slice(), top: 5 });
      if (gen !== S.gen || reqId !== S.analysisReq) return;
      if (!S.state || S.state.fen !== fen || info.fen !== S.state.fen) return;
      S.analysis = info;
      renderEval(info);
      renderPolicy(info);
    } catch (e) {
      if (gen === S.gen) console.warn("analysis failed", e);
    }
  }

  // Single driver: syncs state, asks for analysis, and lets the engine move
  // while it is the engine's turn (or while "Watch model" is on).
  async function pump(gen) {
    if (gen !== S.gen) return;
    try {
      let state = await api("/api/state", { moves: S.moves.slice() });
      if (gen !== S.gen) return;
      applyState(state);
      refreshAnalysis(gen);
      if (state.over) {
        renderTerminalEvaluation();
        onGameOver(gen);
        setThinking(false, "Ready");
        return;
      }
      while (shouldEngineMove()) {
        setThinking(true, S.autoPlay ? "Model is playing…" : "Model is thinking…");
        const res = await api("/api/engine", {
          moves: S.moves.slice(),
          mode: S.mode,
          temperature: engineTemperature(),
          depth: S.depth,
          width: S.width,
        });
        if (gen !== S.gen) return;
        S.lastEngine = res.analysis;
        S.moves = res.analysis.state.moves.slice();
        applyState(res.analysis.state);
        updateDecision();
        refreshAnalysis(gen);
        if (S.state.over) {
          renderTerminalEvaluation();
          setThinking(false, "Ready");
          onGameOver(gen);
          return;
        }
        if (!S.autoPlay) break;
        setThinking(true, "Model is playing…");
        await sleep(480);
        if (gen !== S.gen) return;
      }
      if (gen === S.gen) setThinking(false, "Ready");
    } catch (e) {
      if (gen === S.gen) {
        setThinking(false, "Error");
        showError(e);
      }
    }
  }

  function renderTerminalEvaluation() {
    const st = S.state;
    if (!st) return;
    renderEval({ terminal: true, value: null });
    $("#policyList").innerHTML = `<li class="empty">No legal moves — the game is over.</li>`;
    $("#legalCount").textContent = "game over";
  }

  function kick() {
    S.gen++;
    const gen = S.gen;
    pump(gen);
    return gen;
  }

  function onSquareClick(sq) {
    if (!S.state || S.state.over || S.promo) return;
    if (S.thinking || !isHumanTurn()) return;
    const info = parseFen(S.state.fen);

    if (S.selected && S.targets.has(sq)) {
      const ucis = S.targets.get(sq);
      if (ucis.length > 1) { openPromotion(sq, ucis); return; }
      playUserMove(ucis[0]);
      return;
    }
    const pc = info.board[sq];
    if (pc && colorOf(pc) === info.turn) {
      if (S.selected === sq) { clearSelection(); updateBoard(); return; }
      S.selected = sq;
      S.targets = new Map();
      for (const uci of S.state.legal) {
        if (uci.slice(0, 2) !== sq) continue;
        const to = uci.slice(2, 4);
        if (!S.targets.has(to)) S.targets.set(to, []);
        S.targets.get(to).push(uci);
      }
      updateBoard();
      return;
    }
    if (S.selected) { clearSelection(); updateBoard(); }
  }

  function playUserMove(uci) {
    clearSelection();
    S.moves.push(uci);
    S.lastEngine = null;
    updateDecision();
    updateBoard();
    kick();
  }

  function newGame(color) {
    S.gen++;
    S.autoPlay = false;
    S.playerColor = color;
    S.orientation = color === "b" ? "b" : "w";
    S.moves = [];
    S.state = null;
    S.lastEngine = null;
    S.analysis = null;
    clearSelection();
    closePromotion();
    hideGameOver();
    resetEvalUI();
    updateDecision();
    syncControlUI();
    setThinking(false, "Ready");
    buildBoard();
    kick();
  }

  function startAuto() {
    S.autoPlay = true;
    S.autoStop = false;
    S.lastEngine = null;
    if (!S.state || S.state.over) {
      S.gen++;
      S.playerColor = "w";
      S.orientation = "w";
      S.moves = [];
      S.state = null;
      S.analysis = null;
      clearSelection();
      closePromotion();
      hideGameOver();
      resetEvalUI();
      updateDecision();
      buildBoard();
    }
    syncControlUI();
    kick();
  }

  function stopAuto() {
    S.autoPlay = false;
    S.gen++;
    syncControlUI();
    kick();
  }

  function toggleAuto() {
    if (S.autoPlay) stopAuto(); else startAuto();
  }

  function undo() {
    if (!S.state || S.moves.length === 0) return;
    closePromotion();
    clearSelection();
    let n = 1;
    if (!S.autoPlay && S.state.turn === S.playerColor) n = 2;
    n = Math.min(n, S.moves.length);
    S.moves = S.moves.slice(0, S.moves.length - n);
    S.lastEngine = null;
    updateDecision();
    hideGameOver();
    kick();
  }

  function rewindTo(ply) {
    if (!S.state) return;
    if (ply >= S.moves.length) return;
    closePromotion();
    clearSelection();
    if (S.autoPlay) { S.autoPlay = false; syncControlUI(); }
    S.moves = S.moves.slice(0, ply);
    S.lastEngine = null;
    updateDecision();
    hideGameOver();
    resetEvalUI();
    kick();
  }

  function flip() {
    S.orientation = S.orientation === "w" ? "b" : "w";
    S.selected = null;
    S.targets = new Map();
    resetEvalUI();
    buildBoard();
    if (S.meta && S.meta.loaded && S.state) refreshAnalysis(S.gen);
  }

  /* --------------------------------------------------------------- UI sync */
  function syncControlUI() {
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      const active = btn.dataset.mode === S.mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    $("#temperature").value = String(S.temperature);
    $("#temperatureOut").textContent = Number(S.temperature).toFixed(2);
    $("#depth").value = String(S.depth);
    $("#depthOut").textContent = String(S.depth);
    $("#width").value = String(S.width);
    $("#widthOut").textContent = String(S.width);
    document.querySelector(".controls-card").classList.toggle("dimmed", S.mode === "lm");
    $("#modeNote").textContent = S.mode === "lm"
      ? "Pure language model: the probability distribution over legal moves is sampled directly — no search, no hand-written evaluation."
      : "The policy head proposes candidate moves; iterative-deepening alpha-beta search with a capture quiescence search scores them using the value head and material, within a 6 s budget.";
    const btnAuto = $("#btnAuto");
    btnAuto.textContent = S.autoPlay ? "Stop model" : "Watch model";
    btnAuto.classList.toggle("active", S.autoPlay);
    $("#btnUndo").disabled = !S.state || S.moves.length === 0;
    $("#engineTarget").textContent = S.autoPlay
      ? "plays both sides"
      : `plays ${S.playerColor === "w" ? "Black" : "White"}`;
  }

  function renderMeta(meta) {
    S.meta = meta;
    const chip = $("#modelChip");
    const chipText = $("#modelChipText");
    if (meta.loaded) {
      const p = meta.params_total || 0;
      const params = p >= 1e6 ? (p / 1e6).toFixed(2) + "M" : (p / 1e3).toFixed(0) + "K";
      const step = meta.training && meta.training.step ? ` · step ${Number(meta.training.step).toLocaleString()}` : "";
      chipText.textContent = `BoardLens LM · ${params} params${step}`;
      chip.title = `${meta.model_path}\n${meta.config.n_layer} layers · ${meta.config.n_head} heads · d_model ${meta.config.n_embd} · vocab ${meta.vocab.total}`;
      const ds = meta.datasets || {};
      const bits = [];
      if (ds.pretrain && ds.pretrain.games_ok) bits.push(`${Number(ds.pretrain.games_ok).toLocaleString()} broad games`);
      if (ds.finetune && ds.finetune.games_ok) bits.push(`${Number(ds.finetune.games_ok).toLocaleString()} elite (2500+) games`);
      const stat = bits.length ? ` Trained on ${bits.join(" + ")}.` : "";
      $("#footnote").textContent = `Rules, tokenizer, model and training pipeline are built from scratch in Python.${stat}`;
    } else {
      chip.classList.add("offline");
      chipText.textContent = "model not loaded";
      showBanner(`Model not loaded (${meta.load_error || "no checkpoint found"}). You can browse the board, but engine moves are disabled. Start the server with --model checkpoints/finetune/final.pt.`);
    }
    syncControlUI();
  }

  /* ---------------------------------------------------------------- events */
  function bindEvents() {
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.mode;
        if (mode === S.mode) return;
        S.mode = mode;
        S.temperature = mode === "lookahead" ? 0.0 : 0.7;
        syncControlUI();
      });
    });
    $("#temperature").addEventListener("input", (e) => {
      S.temperature = Number(e.target.value);
      $("#temperatureOut").textContent = S.temperature.toFixed(2);
    });
    $("#depth").addEventListener("input", (e) => {
      S.depth = Number(e.target.value);
      $("#depthOut").textContent = String(S.depth);
    });
    $("#width").addEventListener("input", (e) => {
      S.width = Number(e.target.value);
      $("#widthOut").textContent = String(S.width);
    });

    $("#btnNewWhite").addEventListener("click", () => newGame("w"));
    $("#btnNewBlack").addEventListener("click", () => newGame("b"));
    $("#btnUndo").addEventListener("click", undo);
    $("#btnFlip").addEventListener("click", flip);
    $("#btnAuto").addEventListener("click", toggleAuto);
    $("#btnRematch").addEventListener("click", () => newGame(S.playerColor === "b" ? "b" : "w"));
    $("#btnUndoOver").addEventListener("click", undo);
    $("#promo").addEventListener("click", (e) => { if (e.target.id === "promo") closePromotion(); });

    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "f" || e.key === "F") { e.preventDefault(); flip(); }
      else if (e.key === "u" || e.key === "U") { e.preventDefault(); undo(); }
      else if (e.key === "Escape") { closePromotion(); clearSelection(); updateBoard(); }
    });
  }

  /* ------------------------------------------------------------------ init */
  async function init() {
    bindEvents();
    buildBoard();
    resetEvalUI();
    syncControlUI();
    try {
      const meta = await api("/api/meta");
      renderMeta(meta);
    } catch (e) {
      showBanner("Could not load model metadata from the server.");
      console.error(e);
    }
    newGame("w");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
