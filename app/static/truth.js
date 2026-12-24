// Label page (issue #78): correct the drafted boxes, names and ball on a few short
// clips. Frames marked done become the ground truth tools/ground_truth.py scores with.
// Route: #/truth/<match_id>?clip=gt1&f=<frame>
// Every change saves the frame straight away (not done); Enter marks it done and moves on.

const SVGNS = 'http://www.w3.org/2000/svg';
const KEYS_HELP = [
  ['Click a box', 'select it, then type the shirt number + Enter'],
  ['t', 'switch team while typing'], ['o / u', 'official / not in the game (coach, ball boy)'],
  ['?', 'a player, but nobody can tell who'], ['x', 'delete the selected box'],
  ['b, then drag', 'draw a box round a missed player'], ['drag a corner', 'resize the selected box'],
  ['l, then click', 'put the ball there'], ['h', 'ball hidden or out of the picture'],
  ['z', 'zoom in where the pointer is / back out'], ['v', 'hide the boxes while held'],
  ['Enter', 'frame done, go to the next'], [', / .', 'previous / next frame'], ['n', 'next box with no name'],
  ['Esc', 'deselect / cancel'],
];
const svg = (tag, attrs) => {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  return el;
};

export async function viewTruth(view, parts, params, ui) {
  const { h, api, toast, renderTabs, setCrumb, onLeave } = ui;
  renderTabs('edit');
  const mid = encodeURIComponent(parts[1] || '');
  const say = (title, text) => view.replaceChildren(h('div', { class: 'placeholder' }, h('h1', {}, title), h('p', {}, text),
    h('a', { class: 'btn', href: '#/edit/' + mid + '?view=tracking' }, 'Back to Tracking')));
  let sum;
  try { setCrumb(await api('/matches/' + mid)); sum = await api(`/matches/${mid}/truth`); } catch (e) { say('Nothing to label', e.message); return; }

  const W = sum.width, H = sum.height;
  const st = { clip: null, i: 0, sel: null, typed: '', team: 'team_a', mode: null, drag: null, zoom: null, ptr: [W / 2, H / 2] };
  let saving = Promise.resolve();

  const img = h('img', { alt: 'Video frame', class: 'lines-img', draggable: 'false' });
  const overlay = svg('svg', { class: 'lines-svg trk-svg gt-svg', role: 'img', 'aria-label': 'People in this frame: click a box to name it' });
  const inner = h('div', { class: 'gt-zoom' }, img, overlay);
  const stage = h('div', { class: 'lines-stage', style: `aspect-ratio:${W}/${H}` }, inner);
  const btn = (label, aria, fn, cls) => h('button', { type: 'button', class: 'btn small ' + (cls || ''), 'aria-label': aria, onclick: fn }, label);
  const title = h('h1', { style: 'margin:0;font-size:14px' });
  const sub = h('span', { class: 'muted mono', style: 'font-size:12px' });
  const msg = h('div', { class: 'note', role: 'status', 'aria-live': 'polite', style: 'min-height:18px' });
  const drawBtn = btn('Draw box', 'Draw a box round a missed player (b)', () => setMode('draw'));
  const ballBtn = btn('Place ball', 'Click where the ball is (l)', () => setMode('ball'));
  const doneBtn = btn('Frame done (Enter)', 'Mark this frame done and go to the next', () => finish(), 'primary');
  const picker = h('div', { class: 'cal-picker', hidden: true });
  const dots = h('div', { class: 'gt-dots', role: 'group', 'aria-label': 'Frames in this clip' });
  const clipList = h('div', { class: 'scroll' });
  view.replaceChildren(h('div', { class: 'cols' },
    h('div', { class: 'col-main' }, h('section', { class: 'panel' }, h('div', { class: 'panel-head' }, title, sub),
      h('div', { class: 'panel-body', style: 'display:flex;flex-direction:column;gap:10px' }, stage,
        h('div', { class: 'lines-tools' }, btn('◀', 'Previous frame (,)', () => go(st.i - 1)), btn('▶', 'Next frame (.)', () => go(st.i + 1)),
          dots, drawBtn, ballBtn, btn('Ball hidden', 'The ball is hidden or out of the picture (h)', () => setBall({ state: 'hidden', by: 'hand' })),
          btn('Zoom', 'Zoom in on the pointer or the selected box (z)', () => zoom()), doneBtn), msg, picker))),
    h('div', { class: 'col-side' },
      h('section', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', {}, 'Clips'),
        h('span', { class: 'muted', style: 'font-size:12px' }, sum.split === 'heldout' ? 'Held-out match' : 'A frame every 0.4 s')), clipList,
        ...[['pose', 'Body joints'], ['pitch', 'Pitch markings']].filter(([k]) => sum[k].total > 0).map(([k, name]) =>
          h('a', { class: 'job-row cal-clip', href: `#/truth/${mid}?${k}=` }, h('span', { style: 'font-weight:600' }, name),
            h('span', { class: 'pill ' + (sum[k].done === sum[k].total ? 'done' : sum[k].done ? 'stale' : 'todo') }, `${sum[k].done}/${sum[k].total}`)))),
      h('section', { class: 'panel', style: 'padding:10px 14px;font-size:12px;line-height:1.5' },
        'The boxes are a draft from the tracker. Fix what\'s wrong, name the yellow ones, and look for players with no box: those are the easiest to miss. Naming a box names that track in the rest of the clip too.'),
      h('details', { class: 'panel', style: 'padding:10px 14px', open: true }, h('summary', {}, 'Keys'),
        h('dl', { class: 'kv', style: 'margin-top:8px' }, KEYS_HELP.flatMap(([k, v]) => [h('dt', {}, k), h('dd', {}, v)]))))));

  // ---------- state ----------
  const frame = () => st.clip.frames[st.i];
  const lab = () => st.clip.labels[String(frame())];
  const selected = () => lab().boxes.find((b) => b.id === st.sel) || null;
  // a dark kit colour can't be read on the picture: mix it with white
  const light = (hex) => {
    const m = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || '');
    if (!m) return hex;
    const c = m.slice(1).map((v) => parseInt(v, 16));
    return 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2] > 110 ? hex : `rgb(${c.map((v) => Math.round(v + (255 - v) * 0.6)).join(',')})`;
  };
  const color = (b) => b.cls == null ? '#FFD84D' : b.cls === 'official' ? '#C9CDD3' : b.cls === 'other' ? '#6B7280'
    : light(sum.lineups[b.team].color) || (b.team === 'team_a' ? '#4C8DF6' : '#F08C2E');
  const text = (b) => b.cls == null ? '?' : b.cls === 'official' ? 'ref' : b.cls === 'other' ? '–' : b.number == null ? 'who?' : String(b.number);

  function draw() {
    const c = st.clip, L = lab(), k = W / 1280;
    title.textContent = `${c.id} · ${c.why}`;
    const open = L.boxes.filter((b) => b.cls == null).length;
    sub.textContent = `frame ${frame()} · ${st.i + 1}/${c.frames.length} · ${L.boxes.length} boxes` + (open ? ` · ${open} to name` : '')
      + ' · ball ' + (!L.ball ? 'not marked' : L.ball.state === 'hidden' ? 'hidden' : 'marked') + (L.done ? ' · done' : '');
    overlay.replaceChildren();
    overlay.setAttribute('viewBox', `0 0 ${W} ${H}`);
    for (const b of L.boxes) {
      const [x1, y1, x2, y2] = b.box, on = b.id === st.sel;
      const g = svg('g', { 'data-id': b.id });
      g.append(svg('rect', { x: x1, y: y1, width: x2 - x1, height: y2 - y1, fill: 'transparent', stroke: on ? '#FFFFFF' : color(b),
        'stroke-width': (on ? 2.5 : 1.5) * k, 'stroke-dasharray': b.cls == null ? `${4 * k} ${3 * k}` : null }));
      const t = svg('text', { x: (x1 + x2) / 2, y: y1 - 3 * k, 'text-anchor': 'middle', 'font-size': 11 * k, class: 'gt-label', fill: on ? '#FFFFFF' : color(b) });
      t.textContent = text(b);
      g.append(t);
      overlay.append(g);
      if (on) [[x1, y1, 0, 1], [x2, y1, 2, 1], [x1, y2, 0, 3], [x2, y2, 2, 3]].forEach(([x, y, ix, iy]) =>
        overlay.append(svg('circle', { cx: x, cy: y, r: 3.5 * k, fill: '#FFFFFF', 'data-corner': `${ix},${iy}` })));
    }
    if (L.ball && L.ball.state === 'visible') {
      overlay.append(svg('circle', { cx: L.ball.xy[0], cy: L.ball.xy[1], r: 8 * k, fill: 'none', stroke: '#FF4FD8', 'stroke-width': 2 * k, 'pointer-events': 'none' }));
    }
    if (st.drag && st.drag.box) {
      const [x1, y1, x2, y2] = st.drag.box;
      overlay.append(svg('rect', { x: Math.min(x1, x2), y: Math.min(y1, y2), width: Math.abs(x2 - x1), height: Math.abs(y2 - y1), fill: 'none', stroke: '#FFFFFF', 'stroke-width': 1.5 * k }));
    }
    inner.style.transform = st.zoom ? `scale(3) translate(${(0.5 - st.zoom[0] / W) * 100}%, ${(0.5 - st.zoom[1] / H) * 100}%)` : '';
    dots.replaceChildren(...c.frames.map((f, i) => h('button', { type: 'button', class: 'gt-dot' + (c.labels[String(f)].done ? ' done' : '') + (i === st.i ? ' here' : ''),
      'aria-label': `Frame ${i + 1}${c.labels[String(f)].done ? ', done' : ''}`, 'aria-current': i === st.i ? 'true' : null, onclick: () => go(i) })));
    drawBtn.setAttribute('aria-pressed', String(st.mode === 'draw'));
    ballBtn.setAttribute('aria-pressed', String(st.mode === 'ball'));
    drawPicker();
    drawClips();
  }
  function drawClips() {
    clipList.replaceChildren(...sum.clips.map((c) => h('button', { type: 'button', class: 'job-row cal-clip' + (st.clip && c.id === st.clip.id ? ' sel' : ''), onclick: () => openClip(c.id) },
      h('span', { style: 'font-weight:600' }, `${c.id} · ${c.why}`),
      h('span', { class: 'pill ' + (c.done === c.total ? 'done' : c.done ? 'stale' : 'todo') }, `${c.done}/${c.total}`))));
  }
  function drawPicker() {
    const b = selected();
    picker.hidden = !b;
    if (!b) return;
    const used = new Set(lab().boxes.filter((q) => q !== b && q.cls === 'player' && q.team === st.team).map((q) => q.number));
    picker.replaceChildren(
      h('div', { class: 'cal-picker-head' }, h('div', { class: 'seg', role: 'group', 'aria-label': 'Team' }, ['team_a', 'team_b'].map((t) =>
        h('button', { type: 'button', class: 'btn small', 'aria-pressed': String(st.team === t), onclick: () => { st.team = t; drawPicker(); } }, sum.lineups[t].name))),
      btn('Official (o)', 'This is a referee or assistant', () => setWho({ cls: 'official' })), btn('Not in the game (u)', 'Coach, ball boy, photographer', () => setWho({ cls: 'other' })),
      btn('Can\'t tell who (?)', 'A player nobody can name', () => setWho({ cls: 'player', team: st.team, number: null })),
      btn('Delete box (x)', 'There is no person here', () => remove()), h('span', { class: 'mono' }, st.typed ? `No. ${st.typed}` : '')),
      h('div', { class: 'cal-grid' }, sum.lineups[st.team].players.map((p) => h('button', { type: 'button',
        class: 'cal-num' + (used.has(p.number) ? ' used' : '') + (b.cls === 'player' && b.team === st.team && b.number === p.number ? ' me' : ''),
        onclick: () => setWho({ cls: 'player', team: st.team, number: p.number }) }, h('b', {}, String(p.number)), h('span', {}, p.name || '')))));
  }

  // ---------- saving ----------
  // One save at a time, in order; a failed save reloads the clip so the page never shows what isn't on disk.
  function save(done) {
    const c = st.clip, f = frame(), L = c.labels[String(f)];
    const body = { boxes: structuredClone(L.boxes), ball: L.ball, done: !!done };
    saving = saving.then(async () => {
      try {
        const r = await api(`/matches/${mid}/truth/${c.id}/${f}`, { method: 'PUT', body });
        L.done = r.label.done;
        Object.assign(sum.clips.find((q) => q.id === c.id), { done: r.done });
        if (st.clip === c) draw();
        return true;
      } catch (e) {
        msg.textContent = e.message;
        if (!done) await reload(c.id);
        return false;
      }
    });
    return saving;
  }
  async function reload(id) {
    const fresh = await api(`/matches/${mid}/truth/${id}`);
    if (st.clip && st.clip.id === id) { st.clip = fresh; draw(); }
  }
  function change(fn) { fn(lab()); lab().done = false; msg.textContent = ''; draw(); return save(false); }

  async function setWho(w) {
    const b = selected();
    if (!b) return;
    if (w.cls === 'player' && w.number != null) {
      const other = lab().boxes.find((q) => q !== b && q.cls === 'player' && q.team === w.team && q.number === w.number);
      if (other) { other.cls = null; delete other.team; delete other.number; other.by = 'hand'; toast(`No. ${w.number} moved here. The box that had it needs a name now.`); }
    }
    const src = b.src, id = st.clip.id;
    st.typed = '';
    const ok = await change(() => { delete b.team; delete b.number; Object.assign(b, w, { by: 'hand' }); });
    if (!ok || !src) return;
    // the same track in the clip's other frames, so each person is named once per clip
    saving = saving.then(async () => {
      try {
        const r = await api(`/matches/${mid}/truth/${id}/who`, { method: 'POST', body: { src, ...w } });
        if (st.clip.id === id) { st.clip = r; draw(); }
        if (r.named > 1) msg.textContent = `Named in ${r.named} frame${r.named > 1 ? 's' : ''} of this clip.`;
      } catch (e) { msg.textContent = e.message; }
      return true;
    });
  }
  const remove = () => { const id = st.sel; if (id) { st.sel = null; change((L) => { L.boxes = L.boxes.filter((b) => b.id !== id); }); } };
  const setBall = (ball) => { st.mode = null; change((L) => { L.ball = ball; }); };
  async function finish() {
    st.sel = null;
    const at = st.i, c = st.clip;
    if (!await save(true)) return;
    msg.textContent = '';
    if (st.clip !== c || st.i !== at) return;
    const next = c.frames.findIndex((f, i) => i > at && !c.labels[String(f)].done);
    if (next >= 0) go(next); else { draw(); toast(c.frames.every((f) => c.labels[String(f)].done) ? 'Clip done.' : 'End of the clip: some earlier frames are still open.'); }
  }

  // ---------- moving about ----------
  function go(i) {
    if (i < 0 || i >= st.clip.frames.length) return;
    st.i = i; st.sel = null; st.typed = ''; st.drag = null;
    img.src = `/api/matches/${mid}/frame/${frame()}.jpg`;
    const next = st.clip.frames[i + 1];
    if (next != null) new Image().src = `/api/matches/${mid}/frame/${next}.jpg`;
    history.replaceState(null, '', `#/truth/${mid}?clip=${st.clip.id}&f=${frame()}`);
    draw();
  }
  async function openClip(id, f) {
    try { await saving; st.clip = await api(`/matches/${mid}/truth/${id}`); } catch (e) { toast(e.message); return; }
    msg.textContent = ''; st.zoom = null; st.mode = null;
    const at = st.clip.frames.indexOf(+f), open = st.clip.frames.findIndex((q) => !st.clip.labels[String(q)].done);
    go(at >= 0 ? at : Math.max(open, 0));
  }
  function setMode(m) { st.mode = st.mode === m ? null : m; st.sel = null; msg.textContent = st.mode === 'draw' ? 'Drag round the player.' : st.mode === 'ball' ? 'Click the ball.' : ''; draw(); }
  function select(b) { st.sel = b ? b.id : null; st.typed = ''; if (b && b.team) st.team = b.team; draw(); }
  function zoom() { const b = selected(); st.zoom = st.zoom ? null : b ? [(b.box[0] + b.box[2]) / 2, (b.box[1] + b.box[3]) / 2] : [...st.ptr]; draw(); }

  // ---------- pointer ----------
  const at = (e) => {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(overlay.getScreenCTM().inverse());
    return [Math.min(Math.max(p.x, 0), W), Math.min(Math.max(p.y, 0), H)];
  };
  overlay.addEventListener('pointerdown', (e) => {
    if (e.button) return;
    const p = at(e), corner = e.target.getAttribute('data-corner');
    if (st.mode === 'ball') { setBall({ state: 'visible', xy: p, by: 'hand' }); return; }
    if (st.mode === 'draw') st.drag = { box: [...p, ...p] };
    else if (corner) { const [ix, iy] = corner.split(',').map(Number); st.drag = { box: [...selected().box], ix, iy }; }
    else {
      // the smallest box under the pointer: players in front of others stay reachable
      const hit = lab().boxes.filter((b) => p[0] >= b.box[0] && p[0] <= b.box[2] && p[1] >= b.box[1] && p[1] <= b.box[3])
        .sort((a, b) => (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]) - (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]));
      select(hit[(hit.findIndex((b) => b.id === st.sel) + 1) % (hit.length || 1)] || null);
      return;
    }
    overlay.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  overlay.addEventListener('pointermove', (e) => {
    st.ptr = at(e);
    if (!st.drag) return;
    if (st.drag.ix == null) { st.drag.box[2] = st.ptr[0]; st.drag.box[3] = st.ptr[1]; } else { st.drag.box[st.drag.ix] = st.ptr[0]; st.drag.box[st.drag.iy] = st.ptr[1]; }
    draw();
  });
  overlay.addEventListener('pointercancel', () => { st.drag = null; draw(); });
  overlay.addEventListener('pointerup', () => {
    const d = st.drag;
    if (!d) return;
    st.drag = null;
    const [x1, y1, x2, y2] = d.box, box = [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)];
    if (box[2] - box[0] < 2 || box[3] - box[1] < 4) { draw(); return; }
    if (d.ix != null) { const b = selected(); change(() => { b.box = box; b.by = 'hand'; }); return; }
    const id = 'h' + Date.now().toString(36);
    st.mode = null;
    change((L) => { L.boxes.push({ id, box, cls: null, src: null, by: 'hand' }); });
    st.sel = id;
    draw();
  });

  // ---------- keys ----------
  function onKey(e) {
    if (e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName) || !st.clip) return;
    const b = selected(), k = e.key;
    if (b && /^\d$/.test(k)) { st.typed = (st.typed + k).slice(-2); drawPicker(); }
    else if (b && k === 'Backspace') { st.typed = st.typed.slice(0, -1); drawPicker(); }
    else if (k === 'Enter') { if (b && st.typed) setWho({ cls: 'player', team: st.team, number: +st.typed }); else finish(); }
    else if (b && k === 't') { st.team = st.team === 'team_a' ? 'team_b' : 'team_a'; drawPicker(); }
    else if (b && k === 'o') setWho({ cls: 'official' });
    else if (b && k === 'u') setWho({ cls: 'other' });
    else if (b && k === '?') setWho({ cls: 'player', team: st.team, number: null });
    else if (b && (k === 'x' || k === 'Delete')) remove();
    else if (k === 'b') setMode('draw');
    else if (k === 'l') setMode('ball');
    else if (k === 'h') setBall({ state: 'hidden', by: 'hand' });
    else if (k === 'z') zoom();
    else if (k === 'v') overlay.style.visibility = 'hidden';
    else if (k === ',') go(st.i - 1);
    else if (k === '.') go(st.i + 1);
    else if (k === 'n') { const open = lab().boxes.filter((q) => q.cls == null); if (open.length) select(open[(open.findIndex((q) => q.id === st.sel) + 1) % open.length]); }
    else if (k === 'Escape') { st.sel = null; st.mode = null; st.drag = null; st.typed = ''; draw(); }
    else return;
    e.preventDefault();
  }
  const onUp = (e) => { if (e.key === 'v') overlay.style.visibility = ''; };
  document.addEventListener('keydown', onKey);
  document.addEventListener('keyup', onUp);
  onLeave(() => { document.removeEventListener('keydown', onKey); document.removeEventListener('keyup', onUp); });

  const want = params.get('clip');
  await openClip(sum.clips.some((c) => c.id === want) ? want : (sum.clips.find((c) => c.done < c.total) || sum.clips[0]).id, params.get('f'));
}
