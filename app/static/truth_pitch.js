// Pitch markings for measuring the calibration's error (issue #78, tools/pitch_truth.py):
// click a painted corner twice, once roughly to zoom in, once exactly.
// Route: #/truth/<match_id>?pitch=pl1
// The page never shows where the calibration expects a marking: that would steer the click.

const SVGNS = 'http://www.w3.org/2000/svg';
const ZOOM = 8;
const KEYS_HELP = [
  ['Click', 'zoom in there, then click the exact spot'], ['Esc', 'zoom back out'], ['h', 'can\'t tell: covered or too blurred'],
  ['o', 'not in this picture at all'], ['Backspace', 'undo the last one'], ['Click one in the list', 'answer that one next'],
  ['Enter', 'done, go to the next frame'], ['s', 'skip this frame'], ['n / p', 'next / previous frame'],
];
const svg = (tag, attrs) => {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  return el;
};

export async function viewTruthPitch(view, parts, params, ui) {
  const { h, api, toast, renderTabs, setCrumb, onLeave } = ui;
  renderTabs('edit');
  const mid = encodeURIComponent(parts[1] || '');
  let D;
  try { setCrumb(await api('/matches/' + mid)); D = await api(`/matches/${mid}/truth-pitch`); } catch (e) {
    view.replaceChildren(h('div', { class: 'placeholder' }, h('h1', {}, 'Nothing to label'), h('p', {}, e.message),
      h('a', { class: 'btn', href: '#/truth/' + mid }, 'Back to the clips')));
    return;
  }
  const W = D.width, H = D.height;
  const st = { i: 0, next: null, zoom: null, order: [], busy: false };
  let saving = Promise.resolve();

  const btn = (label, aria, fn, cls) => h('button', { type: 'button', class: 'btn small ' + (cls || ''), 'aria-label': aria, onclick: fn }, label);
  const pic = svg('image', { x: 0, y: 0, width: W, height: H, preserveAspectRatio: 'none' });
  const marks = svg('g', { 'pointer-events': 'none' });
  const stage = svg('svg', { class: 'gt-pose', style: `aspect-ratio:${W}/${H}`, role: 'img', 'aria-label': 'The frame: click the marking asked for' });
  stage.append(pic, marks);
  const map = svg('svg', { class: 'gt-map', viewBox: `-3 -3 ${D.length_m + 6} ${D.width_m + 6}`, role: 'img', 'aria-label': 'Pitch map: the marking asked for is the yellow dot' });
  const title = h('h1', { style: 'margin:0;font-size:14px' });
  const sub = h('span', { class: 'muted mono', style: 'font-size:12px' });
  const ask = h('div', { class: 'gt-ask', role: 'status', 'aria-live': 'polite' });
  const msg = h('div', { class: 'note', style: 'min-height:18px' });
  const list = h('div', { class: 'gt-joints', style: 'grid-template-columns:1fr', role: 'group', 'aria-label': 'Markings' });
  const dots = h('div', { class: 'gt-dots', style: 'padding:10px 14px', role: 'group', 'aria-label': 'Frames' });
  const count = h('span', { class: 'pill' });
  view.replaceChildren(h('div', { class: 'cols' },
    h('div', { class: 'col-main' }, h('section', { class: 'panel' }, h('div', { class: 'panel-head' }, title, sub),
      h('div', { class: 'panel-body', style: 'display:flex;flex-direction:column;gap:10px' }, ask, stage,
        h('div', { class: 'lines-tools' }, btn('◀', 'Previous frame (p)', () => go(st.i - 1)), btn('▶', 'Next frame (n)', () => go(st.i + 1)),
          btn('Zoom out (Esc)', 'Show the whole frame', () => { st.zoom = null; draw(); }), btn('Can\'t tell (h)', 'Covered or too blurred', () => place(null)),
          btn('Not in picture (o)', 'This marking is not in the picture at all', () => place('absent')), btn('Undo', 'Undo the last one (Backspace)', () => undo()),
          btn('Skip frame (s)', 'Skip this frame', () => finish('skipped')), btn('Done (Enter)', 'Save this frame and go to the next', () => finish('done'), 'primary')), msg))),
    h('div', { class: 'col-side' },
      h('section', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', {}, 'Where it is')), h('div', { style: 'padding:10px 14px' }, map)),
      h('section', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', {}, 'Frames'), count), dots),
      h('section', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', {}, 'Markings')), list),
      h('section', { class: 'panel', style: 'padding:10px 14px;font-size:12px;line-height:1.5' },
        'Click the middle of the painted lines where they cross. Far is the top of the picture. If players cover a crossing but both lines are clear on either side, click where they must meet. ',
        h('a', { href: '#/truth/' + mid }, 'Back to the clips')),
      h('details', { class: 'panel', style: 'padding:10px 14px', open: true }, h('summary', {}, 'Keys'),
        h('dl', { class: 'kv', style: 'margin-top:8px' }, KEYS_HELP.flatMap(([k, v]) => [h('dt', {}, k), h('dd', {}, v)]))))));

  const cur = () => D.frames[st.i];
  const firstOpen = () => cur().ask.find((k) => !(k in cur().points)) || null;
  const src = (f) => `/api/matches/${mid}/frame/${f}.jpg`;

  function draw() {
    const c = cur(), z = st.zoom, k = W / 1280 / (z ? ZOOM : 1) * (z ? 2 : 1);
    title.textContent = `Frame ${st.i + 1} of ${D.frames.length}`;
    sub.textContent = `frame ${c.frame}` + (z ? ` · ${ZOOM}× zoom` : '') + (c.state === 'open' ? '' : ` · ${c.state}`);
    const vw = z ? W / ZOOM : W, vh = z ? H / ZOOM : H;
    const cl = (v, hi) => Math.min(Math.max(v, 0), hi);
    stage.setAttribute('viewBox', `${z ? cl(z[0] - vw / 2, W - vw) : 0} ${z ? cl(z[1] - vh / 2, H - vh) : 0} ${vw} ${vh}`);
    ask.replaceChildren(...(st.next ? [z ? 'Now exactly: ' : 'Click: ', h('b', { style: 'color:#FFD84D' }, D.markings[st.next].words)]
      : [c.state === 'skipped' ? 'Skipped.' : 'All answered. Enter to go on.']));
    marks.replaceChildren();
    for (const v of Object.values(c.points)) {
      if (!Array.isArray(v)) continue;
      const [x, y] = v, r = 7 * k;
      // a cross with an open middle: the painted corner stays visible
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) marks.append(svg('line', { x1: x + dx * r * 0.4, y1: y + dy * r * 0.4, x2: x + dx * r * 1.5, y2: y + dy * r * 1.5, stroke: '#FF4FD8', 'stroke-width': 1.5 * k }));
    }
    map.replaceChildren(...D.lines.map((l) => svg('polyline', { points: l.map((p) => p.join(',')).join(' '), fill: 'none', stroke: '#8A929C', 'stroke-width': 0.5 })),
      ...c.ask.map((a) => svg('circle', { cx: D.markings[a].xy[0], cy: D.markings[a].xy[1], r: a === st.next ? 2.6 : 1.3, fill: a === st.next ? '#FFD84D' : a in c.points ? '#FF4FD8' : '#8A929C' })));
    list.replaceChildren(...c.ask.map((a) => h('button', { type: 'button', class: 'btn small', style: 'text-align:left;height:auto;white-space:normal', 'aria-pressed': String(st.next === a), onclick: () => { st.next = a; st.zoom = null; draw(); } },
      h('span', {}, D.markings[a].words), h('span', { class: 'muted' }, !(a in c.points) ? '' : Array.isArray(c.points[a]) ? '✓' : c.points[a] === 'absent' ? 'not there' : '?'))));
    const n = D.frames.filter((q) => q.state !== 'open').length;
    count.textContent = `${n}/${D.frames.length}`;
    count.className = 'pill ' + (n === D.frames.length ? 'done' : n ? 'stale' : 'todo');
    dots.replaceChildren(...D.frames.map((q, i) => h('button', { type: 'button', class: 'gt-dot' + (q.state === 'done' ? ' done' : q.state === 'skipped' ? ' skipped' : '') + (i === st.i ? ' here' : ''),
      'aria-label': `Frame ${i + 1}, ${q.state}`, 'aria-current': i === st.i ? 'true' : null, onclick: () => go(i) })));
  }

  // One save at a time, in order. A refused or failed save says so and stays on the frame.
  function save(state) {
    const c = cur(), body = { points: structuredClone(c.points), state };
    saving = saving.then(async () => {
      try { c.state = (await api(`/matches/${mid}/truth-pitch/${c.id}`, { method: 'PUT', body })).state; msg.textContent = ''; draw(); return true; } catch (e) { msg.textContent = e.message; return false; }
    });
    return saving;
  }
  function place(v) {
    if (!st.next) return;
    const c = cur(), k = st.next;
    c.points[k] = v;
    c.state = 'open';
    st.order = st.order.filter((q) => q !== k).concat(k);
    st.zoom = null;
    st.next = firstOpen();
    draw();
    save('open');
  }
  function undo() {
    const c = cur(), k = st.order.pop() || [...c.ask].reverse().find((q) => q in c.points);
    if (!k) return;
    delete c.points[k];
    c.state = 'open';
    st.next = k; st.zoom = null;
    draw();
    save('open');
  }
  async function finish(state) {
    if (st.busy) return;
    st.busy = true;
    const i = st.i, ok = await save(state);
    st.busy = false;
    if (!ok || st.i !== i) return;
    const open = (q) => q.state === 'open', after = D.frames.findIndex((q, k) => k > i && open(q)), next = after >= 0 ? after : D.frames.findIndex(open);
    if (next >= 0) go(next); else toast('Every frame is labelled.');
  }
  function go(i) {
    if (i < 0 || i >= D.frames.length) return;
    st.i = i; st.order = []; st.zoom = null;
    st.next = cur().state === 'skipped' ? null : firstOpen();
    pic.setAttribute('href', src(cur().frame));
    if (D.frames[i + 1]) new Image().src = src(D.frames[i + 1].frame);
    history.replaceState(null, '', `#/truth/${mid}?pitch=${cur().id}`);
    msg.textContent = '';
    draw();
  }

  stage.addEventListener('pointerdown', (e) => {
    if (e.button || !st.next) return;
    e.preventDefault();
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(stage.getScreenCTM().inverse());
    const at = [Math.min(Math.max(p.x, 0), W), Math.min(Math.max(p.y, 0), H)];
    if (st.zoom) place(at); else { st.zoom = at; draw(); }
  });
  function onKey(e) {
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
    const k = e.key;
    if (k === 'Escape') { st.zoom = null; draw(); }
    else if (k === 'h') place(null);
    else if (k === 'o') place('absent');
    else if (k === 'Backspace') undo();
    else if (k === 'Enter') finish('done');
    else if (k === 's') finish('skipped');
    else if (k === 'n') go(st.i + 1);
    else if (k === 'p') go(st.i - 1);
    else return;
    e.preventDefault();
  }
  document.addEventListener('keydown', onKey);
  onLeave(() => document.removeEventListener('keydown', onKey));

  const want = D.frames.findIndex((c) => c.id === params.get('pitch'));
  go(want >= 0 ? want : Math.max(0, D.frames.findIndex((c) => c.state === 'open')));
}
