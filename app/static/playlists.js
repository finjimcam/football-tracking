// Playlists panel in the Code tab (issue #12): ordered lists of tagged instances
// with a note per clip, played back to back by the Code tab's reel. Stored in
// config/<id>_playlists.json (app/playlists.py).
const LS_LIST = 'stopframe.code.playlist.';

export function createPlaylists({ h, api, toast, btn, fmt, matchId, play, playing, stopIf, show }) {
  const base = `/matches/${encodeURIComponent(matchId)}/playlists`;
  const st = { lists: [], cur: null };
  try { st.cur = localStorage.getItem(LS_LIST + matchId); } catch { /* private mode */ }
  const cur = () => st.lists.find((p) => p.id === st.cur) || null;
  const url = (p, item) => `${base}/${p.id}` + (item ? `/items/${item.id}` : '');

  const sel = h('select', { class: 'mini-select plist-select', 'aria-label': 'Playlist', onchange: () => { choose(sel.value); render(); } });
  const info = h('span', { class: 'muted mono', style: 'font-size:12px' });
  const playBtn = btn('▶ Play', 'Play this playlist back to back', () => play(cur(), 0), 'primary');
  const renameBtn = btn('Rename', 'Rename this playlist', () => rename());
  const delBtn = btn('Delete', 'Delete this playlist (the tagged instances stay)', () => removeList(), 'danger');
  const box = h('div', { class: 'scroll code-list', role: 'list' });
  const panel = h('section', { class: 'panel code-playlist-panel' },
    h('div', { class: 'panel-head plist-head' }, h('h2', {}, 'Playlists'), sel, info, h('div', { class: 'spacer' }),
      playBtn, btn('New…', 'New empty playlist', () => create([])), renameBtn, delBtn),
    box);

  function choose(id) {
    st.cur = id;
    try { localStorage.setItem(LS_LIST + matchId, id || ''); } catch { /* private mode */ }
  }

  // every change goes to the server, then the list is read back: one source of truth.
  // Changes run one after another, so quick clicks can't overtake each other.
  let queue = Promise.resolve();
  function change(fn) {
    queue = queue.then(async () => {
      try { await fn(); } catch (e) { toast(e.message, true); }
      await load();
    });
    return queue;
  }
  // from outside: queued too, so a late reply can't put an older list back
  const reload = () => change(async () => {});
  async function load() {
    try { st.lists = await api(base); } catch (e) { toast(e.message, true); return; }
    if (!cur()) st.cur = st.lists.length ? st.lists[0].id : null;
    render();
  }

  // a note is already on screen, so nothing is redrawn: that would swallow the click that ended the typing
  function saveNote(p, it, v) {
    it.note = v.trim();
    show();
    queue = queue.then(async () => {
      try { await api(url(p, it), { method: 'PATCH', body: { note: v } }); } catch (e) { toast(e.message, true); await load(); }
    });
  }

  function askName(old) {
    const name = prompt('Playlist name', old || '');
    return name && name.trim() ? name.trim() : null;
  }
  function create(ids) {
    const name = askName('');
    if (!name) return;
    change(async () => {
      const r = await api(base, { method: 'POST', body: { name, instances: ids } });
      choose(r.id);
      toast(`Made "${name}"${r.added ? ` with ${r.added} clip${r.added === 1 ? '' : 's'}` : ''}`);
    });
  }
  function rename() {
    const p = cur(), name = p && askName(p.name);
    if (name && name !== p.name) change(() => api(url(p), { method: 'PATCH', body: { name } }));
  }
  function removeList() {
    const p = cur();
    if (!p || !confirm(`Delete the playlist "${p.name}" and its notes? The tagged instances are kept.`)) return;
    stopIf(p.id);
    change(() => api(url(p), { method: 'DELETE' }));
  }
  // add instances to the chosen playlist; the first one asks for a name
  function add(ids) {
    if (!ids.length) return;
    const p = cur();
    if (!p) { create(ids); return; }
    change(async () => {
      const r = await api(`${url(p)}/items`, { method: 'POST', body: { instances: ids } });
      const skipped = ids.length - r.added;
      toast(r.added ? `Added ${r.added} to "${p.name}"${skipped ? ` (${skipped} already in it)` : ''}` : `Already in "${p.name}"`);
    });
  }
  // where(order, from) gives the new place, worked out from the list as it is when the move runs
  function move(id, where) {
    change(async () => {
      const p = cur();
      const order = p ? p.items.map((i) => i.id) : [];
      const from = order.indexOf(id), to = where(order, from);
      if (from < 0 || to < 0 || to >= order.length || from === to) return;
      order.splice(to, 0, order.splice(from, 1)[0]);
      await api(url(p), { method: 'PATCH', body: { order } });
    });
  }

  let drag = null;
  function row(p, it, k) {
    const name = `${it.code} at ${it.clock || fmt(it.t)}`;
    const note = h('input', {
      type: 'text', class: 'plist-note', maxlength: '500', value: it.note, placeholder: 'Note', 'aria-label': `Note for clip ${k + 1}, ${name}`,
      onchange: () => saveNote(p, it, note.value),
      onkeydown: (e) => { if (e.key === 'Enter') note.blur(); },
    });
    const grip = h('span', { class: 'plist-grip', draggable: 'true', title: 'Drag to reorder', 'aria-hidden': 'true' }, '⠿');
    const el = h('div', { class: 'code-row plist-row' + (playing() === it.id ? ' on' : ''), role: 'listitem', 'data-id': it.id },
      grip, h('span', { class: 'mono dim plist-num' }, String(k + 1)),
      h('div', { class: 'plist-body' },
        h('button', { type: 'button', class: 'code-row-main', 'aria-label': `Play from clip ${k + 1}, ${name}`, onclick: () => play(cur(), k) },
          h('span', { class: 'chip', style: `background:${it.color}` }),
          h('span', { class: 'code-row-code' }, it.code),
          h('span', { class: 'mono muted' }, it.clock || fmt(it.t)),
          h('span', { class: 'mono dim' }, `${(it.end - it.start).toFixed(0)}s`),
          it.deleted ? h('span', { class: 'tag', title: 'The tagged instance was deleted; the playlist keeps its own copy' }, 'tag deleted') : null,
          h('span', { class: 'code-row-labels' }, Object.entries(it.labels).map(([g, v]) => h('span', { class: 'tag', title: g }, v)))),
        note),
      btn('↑', `Move clip ${k + 1} up`, () => move(it.id, (_, from) => from - 1)),
      btn('↓', `Move clip ${k + 1} down`, () => move(it.id, (_, from) => from + 1)),
      btn('✕', `Take clip ${k + 1} out of the playlist`, () => change(() => api(url(p, it), { method: 'DELETE' })), 'danger'));
    grip.addEventListener('dragstart', (e) => { drag = it.id; e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData('text/plain', it.id); e.dataTransfer.setDragImage(el, 10, 10); });
    grip.addEventListener('dragend', () => { drag = null; box.querySelectorAll('.drop').forEach((x) => x.classList.remove('drop')); });
    el.addEventListener('dragover', (e) => { if (drag && drag !== it.id) { e.preventDefault(); el.classList.add('drop'); } });
    el.addEventListener('dragleave', () => el.classList.remove('drop'));
    el.addEventListener('drop', (e) => { if (drag) { e.preventDefault(); move(drag, (order) => order.indexOf(it.id)); } });
    return el;
  }

  function render() {
    // a re-render must not throw away a note being typed
    const a = document.activeElement;
    const typing = a && a.classList.contains('plist-note') && box.contains(a)
      ? { id: a.closest('.plist-row').dataset.id, v: a.value, s: a.selectionStart, e: a.selectionEnd } : null;
    const top = box.scrollTop;
    const p = cur();
    sel.replaceChildren(...(st.lists.length ? st.lists.map((x) => h('option', { value: x.id, selected: x.id === st.cur || null }, x.name))
      : [h('option', { value: '' }, 'none yet')]));
    const total = p ? p.items.reduce((s, i) => s + i.end - i.start, 0) : 0;
    info.textContent = p ? `${p.items.length} clip${p.items.length === 1 ? '' : 's'} · ${fmt(total)}` : '';
    playBtn.disabled = !p || !p.items.length;
    renameBtn.disabled = delBtn.disabled = !p;
    if (!p || !p.items.length) {
      box.replaceChildren(h('div', { class: 'empty' }, p ? 'Empty. Press + on an instance above, or "+ Add all" to add every one shown.'
        : 'No playlists yet. Press + on an instance above to start one, or search and press "+ Add all".'));
    } else box.replaceChildren(...p.items.map((it, k) => row(p, it, k)));
    box.scrollTop = top;
    if (typing) {
      const el = [...box.children].find((x) => x.dataset.id === typing.id)?.querySelector('.plist-note');
      if (el) { el.value = typing.v; el.focus({ preventScroll: true }); el.setSelectionRange(typing.s, typing.e); }
    }
    show();
  }
  // mark the clip being played without rebuilding the rows
  function mark() {
    for (const el of box.children) {
      const on = !!el.dataset.id && el.dataset.id === playing();
      if (on && !el.classList.contains('on')) box.scrollTop = el.offsetTop - box.offsetTop - 40;
      el.classList.toggle('on', on);
    }
  }
  const item = (pid, id) => { const p = st.lists.find((x) => x.id === pid); return (p && p.items.find((i) => i.id === id)) || null; };
  const order = (pid) => (st.lists.find((x) => x.id === pid)?.items || []).map((i) => i.id);
  return { panel, reload, add, mark, item, order };
}
