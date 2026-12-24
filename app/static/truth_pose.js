// Body joints for scoring pose estimation (issue #78, tools/pose_truth.py): one player at a
// time, twelve clicks. No drafted skeleton, so the labels aren't pulled towards a model.
// Route: #/truth/<match_id>?pose=kp1

const SVGNS = 'http://www.w3.org/2000/svg';
const COLOR = { left: '#4CC2FF', right: '#FF9F45', mid: '#E6E8EB' };
const BONES = ['shoulder-elbow', 'elbow-wrist', 'shoulder-hip', 'hip-knee', 'knee-ankle'].map((b) => b.split('-'));
const KEYS_HELP = [
  ['Click', 'place the joint asked for'], ['h', 'can\'t tell where this one is'], ['Drag a dot', 'move it'],
  ['Click a joint in the list', 'place that one next'], ['Backspace', 'undo the last joint'], ['hold , or .', 'see just before / after (helps with left and right)'],
  ['v', 'hide the dots while held'], ['Enter', 'done, go to the next player'], ['s', 'skip: not one clear person'], ['n / p', 'next / previous player'],
];
const svg = (tag, attrs) => {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  return el;
};

export async function viewTruthPose(view, parts, params, ui) {
  const { h, api, toast, renderTabs, setCrumb, onLeave } = ui;
  renderTabs('edit');
  const mid = encodeURIComponent(parts[1] || '');
  let D;
  try { setCrumb(await api('/matches/' + mid)); D = await api(`/matches/${mid}/truth-pose`); } catch (e) {
    view.replaceChildren(h('div', { class: 'placeholder' }, h('h1', {}, 'Nothing to label'), h('p', {}, e.message),
      h('a', { class: 'btn', href: '#/truth/' + mid }, 'Back to the clips')));
    return;
  }
  const words = (j) => j.replace('_', ' ');
  const st = { i: 0, next: null, drag: null, order: [], peek: 0, busy: false };
  let saving = Promise.resolve();

  const btn = (label, aria, fn, cls) => h('button', { type: 'button', class: 'btn small ' + (cls || ''), 'aria-label': aria, onclick: fn }, label);
  const pic = svg('image', { x: 0, y: 0, width: D.width, height: D.height, preserveAspectRatio: 'none' });
  const marks = svg('g');
  const stage = svg('svg', { class: 'gt-pose', role: 'img', 'aria-label': 'One player: click where the joint is' });
  stage.append(pic, marks);
  const title = h('h1', { style: 'margin:0;font-size:14px' });
  const sub = h('span', { class: 'muted mono', style: 'font-size:12px' });
  const ask = h('div', { class: 'gt-ask', role: 'status', 'aria-live': 'polite' });
  const msg = h('div', { class: 'note', style: 'min-height:18px' });
  const list = h('div', { class: 'gt-joints', role: 'group', 'aria-label': 'Joints' });
  const crops = h('div', { class: 'gt-dots', style: 'padding:10px 14px', role: 'group', 'aria-label': 'Players' });
  const count = h('span', { class: 'pill' });
  view.replaceChildren(h('div', { class: 'cols' },
    h('div', { class: 'col-main' }, h('section', { class: 'panel' }, h('div', { class: 'panel-head' }, title, sub),
      h('div', { class: 'panel-body', style: 'display:flex;flex-direction:column;gap:10px' }, ask, stage,
        h('div', { class: 'lines-tools' }, btn('◀', 'Previous player (p)', () => go(st.i - 1)), btn('▶', 'Next player (n)', () => go(st.i + 1)),
          btn('Can\'t tell (h)', 'Nobody could say where this joint is', () => place(null)), btn('Undo', 'Undo the last joint (Backspace)', () => undo()),
          btn('Skip player (s)', 'Not one clear person', () => finish('skipped')), btn('Done (Enter)', 'Save this player and go to the next', () => finish('done'), 'primary')), msg))),
    h('div', { class: 'col-side' },
      h('section', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', {}, 'Players'), count), crops),
      h('section', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', {}, 'Joints')), list),
      h('section', { class: 'panel', style: 'padding:10px 14px;font-size:12px;line-height:1.5' },
        'Left and right are the player\'s own, not the picture\'s. Label the player the dashed box is round. Place a hidden joint if the rest of the body shows where it must be, otherwise say you can\'t tell. ',
        h('a', { href: '#/truth/' + mid }, 'Back to the clips')),
      h('details', { class: 'panel', style: 'padding:10px 14px', open: true }, h('summary', {}, 'Keys'),
        h('dl', { class: 'kv', style: 'margin-top:8px' }, KEYS_HELP.flatMap(([k, v]) => [h('dt', {}, k), h('dd', {}, v)]))))));

  const crop = () => D.crops[st.i];
  const firstOpen = () => D.joints.find((j) => !(j in crop().joints)) || null;
  const src = (f) => `/api/matches/${mid}/frame/${f}.jpg`;

  function draw() {
    const c = crop(), [x1, y1, x2, y2] = c.box, H = y2 - y1, r = H / 60;
    title.textContent = `Player ${st.i + 1} of ${D.crops.length}`;
    sub.textContent = `${Math.round(H)} px tall${c.crossing ? ' · crossing somebody' : ''}` + (c.state === 'open' ? '' : ` · ${c.state}`);
    // a square round the box, so every player fills the stage whatever their size
    const side = Math.max(H, x2 - x1) * 1.5;
    stage.setAttribute('viewBox', `${(x1 + x2 - side) / 2} ${(y1 + y2 - side) / 2} ${side} ${side}`);
    const side1 = (j) => j.split('_')[0];
    ask.replaceChildren(...(st.next ? ['Click the ', h('b', { style: `color:${COLOR[side1(st.next)]}` }, words(st.next))]
      : [c.state === 'skipped' ? 'Skipped.' : 'All twelve answered. Enter to go on.']));
    marks.replaceChildren(svg('rect', { x: x1, y: y1, width: x2 - x1, height: H, fill: 'none', stroke: '#FFFFFF', 'stroke-opacity': 0.5, 'stroke-width': r / 3, 'stroke-dasharray': `${r} ${r}` }));
    const J = c.joints, line = (a, b, col) => { if (J[a] && J[b]) marks.append(svg('line', { x1: J[a][0], y1: J[a][1], x2: J[b][0], y2: J[b][1], stroke: col, 'stroke-width': r / 2, 'stroke-opacity': 0.8 })); };
    for (const s of ['left', 'right']) for (const [a, b] of BONES) line(`${s}_${a}`, `${s}_${b}`, COLOR[s]);
    line('left_shoulder', 'right_shoulder', COLOR.mid); line('left_hip', 'right_hip', COLOR.mid);
    for (const j of D.joints) if (J[j]) marks.append(svg('circle', { cx: J[j][0], cy: J[j][1], r: r * 1.1, fill: COLOR[side1(j)], stroke: '#0B0D10', 'stroke-width': r / 4, 'data-joint': j }));
    marks.style.visibility = st.peek ? 'hidden' : '';
    list.replaceChildren(...D.joints.map((j) => h('button', { type: 'button', class: 'btn small', 'aria-pressed': String(st.next === j), onclick: () => { st.next = j; draw(); } },
      h('span', { style: `color:${COLOR[side1(j)]}` }, words(j)), h('span', { class: 'muted' }, !(j in J) ? '' : J[j] ? '✓' : '?'))));
    const n = D.crops.filter((q) => q.state !== 'open').length;
    count.textContent = `${n}/${D.crops.length}`;
    count.className = 'pill ' + (n === D.crops.length ? 'done' : n ? 'stale' : 'todo');
    crops.replaceChildren(...D.crops.map((q, i) => h('button', { type: 'button', class: 'gt-dot' + (q.state === 'done' ? ' done' : q.state === 'skipped' ? ' skipped' : '') + (i === st.i ? ' here' : ''),
      'aria-label': `Player ${i + 1}, ${q.state}`, 'aria-current': i === st.i ? 'true' : null, onclick: () => go(i) })));
  }

  // One save at a time, in order. A refused or failed save says so and stays on the player.
  function save(state) {
    const c = crop(), body = { joints: structuredClone(c.joints), state };
    saving = saving.then(async () => {
      try { c.state = (await api(`/matches/${mid}/truth-pose/${c.id}`, { method: 'PUT', body })).state; msg.textContent = ''; draw(); return true; } catch (e) { msg.textContent = e.message; return false; }
    });
    return saving;
  }
  function place(xy) {
    if (!st.next) return;
    const c = crop(), j = st.next;
    c.joints[j] = xy;
    c.state = 'open';
    st.order = st.order.filter((q) => q !== j).concat(j);
    st.next = firstOpen();
    draw();
    save('open');
  }
  function undo() {
    const c = crop(), j = st.order.pop() || [...D.joints].reverse().find((q) => q in c.joints);
    if (!j) return;
    delete c.joints[j];
    c.state = 'open';
    st.next = j;
    draw();
    save('open');
  }
  async function finish(state) {
    if (st.busy) return;
    st.busy = true;
    const i = st.i, ok = await save(state);
    st.busy = false;
    if (!ok || st.i !== i) return;
    const open = (q) => q.state === 'open', after = D.crops.findIndex((q, k) => k > i && open(q)), next = after >= 0 ? after : D.crops.findIndex(open);
    if (next >= 0) go(next); else toast('Every player is labelled.');
  }
  function peek(d) {
    if (st.peek === d) return;
    st.peek = d;
    pic.setAttribute('href', src(Math.max(0, crop().frame + d * Math.round(D.fps * 0.12))));
    marks.style.visibility = d ? 'hidden' : '';
  }
  function go(i) {
    if (i < 0 || i >= D.crops.length) return;
    st.i = i; st.order = []; st.drag = null; st.peek = 0;
    st.next = crop().state === 'skipped' ? null : firstOpen();
    pic.setAttribute('href', src(crop().frame));
    if (D.crops[i + 1]) new Image().src = src(D.crops[i + 1].frame);
    history.replaceState(null, '', `#/truth/${mid}?pose=${crop().id}`);
    msg.textContent = '';
    draw();
  }

  // ---------- pointer ----------
  const at = (e) => {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(stage.getScreenCTM().inverse());
    return [Math.min(Math.max(p.x, 0), D.width), Math.min(Math.max(p.y, 0), D.height)];
  };
  stage.addEventListener('pointerdown', (e) => {
    if (e.button || st.peek) return;
    e.preventDefault();
    const j = e.target.getAttribute('data-joint');
    // while joints are still being asked for, a click on a dot places the next one there (they often overlap)
    if (st.next) { place(at(e)); return; }
    if (j) { st.drag = j; stage.setPointerCapture(e.pointerId); }
  });
  stage.addEventListener('pointermove', (e) => { if (st.drag) { crop().joints[st.drag] = at(e); draw(); } });
  stage.addEventListener('pointerup', () => { if (st.drag) { st.drag = null; crop().state = 'open'; draw(); save('open'); } });
  stage.addEventListener('pointercancel', () => { st.drag = null; draw(); });

  // ---------- keys ----------
  function onKey(e) {
    if (e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
    const k = e.key;
    if (k === ',') peek(-1);
    else if (k === '.') peek(1);
    else if (k === 'v') marks.style.visibility = 'hidden';
    else if (e.repeat) return;
    else if (k === 'h') place(null);
    else if (k === 'Backspace') undo();
    else if (k === 'Enter') finish('done');
    else if (k === 's') finish('skipped');
    else if (k === 'n') go(st.i + 1);
    else if (k === 'p') go(st.i - 1);
    else return;
    e.preventDefault();
  }
  const onUp = (e) => { if (e.key === ',' || e.key === '.') peek(0); else if (e.key === 'v') marks.style.visibility = ''; };
  document.addEventListener('keydown', onKey);
  document.addEventListener('keyup', onUp);
  onLeave(() => { document.removeEventListener('keydown', onKey); document.removeEventListener('keyup', onUp); });

  const want = D.crops.findIndex((c) => c.id === params.get('pose'));
  go(want >= 0 ? want : Math.max(0, D.crops.findIndex((c) => c.state === 'open')));
}
