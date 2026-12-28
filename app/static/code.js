// Code tab (issue #3): a code window of tagging buttons beside the match video.
// Press a button (or its hotkey) while the video plays to make an instance
// covering [t - lead, t + lag]; label buttons then describe the selected
// instance (team, player, outcome, zone...). Layouts are templates saved in
// config/code_windows/, instances in config/<id>_instances.json (app/coding.py).
// Issue #11: a search box (boolean queries, app/instance_query.py) filters the
// list and the strip, a codes x labels matrix builds those queries by click,
// and "Play filtered" plays the matching clips back to back.
// Issue #12: playlists of instances, with notes (playlists.js), play through the same reel.

import { createPlaylists } from './playlists.js';

const KEYS_HELP = [
  ['Button key', 'tag an instance at the current time'],
  ['Label key', 'set / clear that label on the selected instance'],
  ['Space', 'play / pause'], ['← / →', '−/+ 2 s (Shift: 10 s)'], [', / .', '−/+ 1 frame'],
  ['[ / ]', 'selected clip starts / ends here'], ['Delete', 'delete the selected instance'],
  ['Ctrl+Z', 'undo the last delete'], ['Esc', 'deselect'],
];
const SPEEDS = [0.5, 1, 1.5, 2];
const LS_TEMPLATE = 'stopframe.code.template';
const LS_QUERY = 'stopframe.code.q.';
const QUERY_HELP = 'code:Shot AND Outcome:Success · (code:Pass OR code:Cross) NOT Zone:"Defensive third" · Team:"Man City" -Outcome:* · press';

// a value written so the query parser reads it back as one term (app/instance_query.quote)
function quoteTerm(v) {
  const s = String(v);
  if (s && !/[\s()":&|*!]/.test(s) && !/^(and|or|not)$/i.test(s) && !s.startsWith('-')) return s;
  return '"' + s.replace(/\\/g, '\\\\').replace(/"/g, '\\"') + '"';
}

function lsGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function lsSet(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } }

const pad = (n) => String(n).padStart(2, '0');
function fmt(t) {
  if (t == null || !isFinite(t)) return '--:--';
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${pad(m)}:${s.toFixed(1).padStart(4, '0')}`;
}
// readable text on a coloured button
function ink(hex) {
  const n = parseInt(hex.slice(1), 16);
  const r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
  return (0.299 * r + 0.587 * g + 0.114 * b) > 150 ? '#0E1013' : '#FFFFFF';
}

export async function viewCode(view, parts, params, ui) {
  const { h, api, toast, renderTabs, setCrumb, pill, onLeave } = ui;
  renderTabs('code');
  const matchId = parts[1];

  if (!matchId) {
    setCrumb(null);
    const data = await api('/matches');
    const ok = data.matches.filter((m) => m.video);
    view.replaceChildren(h('section', { class: 'panel' },
      h('div', { class: 'panel-head' }, h('h1', {}, 'Code'), h('span', { class: 'muted' }, 'Pick a match to tag')),
      ok.length ? h('div', {}, ok.map((m) => h('a', { class: 'match-row', href: '#/code/' + encodeURIComponent(m.match_id) },
        h('div', { class: 'match-title' }, `${m.team_a_name} v ${m.team_b_name}`),
        pill('ready', m.video_name || 'video'))))
        : h('div', { class: 'empty' }, 'No matches yet. Ingest a video from the Matches tab first.')));
    return;
  }

  let match, data, templates;
  try {
    [match, data, templates] = await Promise.all([
      api('/matches/' + encodeURIComponent(matchId)),
      api(`/matches/${encodeURIComponent(matchId)}/instances`),
      api('/code/templates'),
    ]);
  } catch (e) {
    view.replaceChildren(h('div', { class: 'placeholder' }, h('h1', {}, 'Match not found'), h('p', {}, e.message)));
    return;
  }
  setCrumb(match);
  const base = `/matches/${encodeURIComponent(matchId)}/instances`;
  const FPS = match.fps || 25;
  const ML = data.match_labels || { teams: [], lineup: [] };
  const st = {
    inst: data.instances || [], sel: null, tpl: null, editing: false, lastDeleted: null,
    q: lsGet(LS_QUERY + matchId) || '', applied: '', hits: null, matrix: null, reel: null,
  };
  const isHit = (i) => !st.hits || st.hits.has(i.id);

  // ---------- video + transport ----------
  // the small copy (issue #20, tools/make_proxy.py) when there is one; its version keeps the
  // browser from mixing it with an older one in its cache
  const videoUrl = (small) => `/api/matches/${encodeURIComponent(matchId)}/video` + (small ? `?proxy=${match.proxy}` : '');
  const video = h('video', {
    class: 'code-video', preload: 'metadata', playsinline: true,
    src: videoUrl(!!match.proxy), 'aria-label': 'Match video',
  });
  const timeLbl = h('span', { class: 'mono code-time' });
  const seek = h('input', { type: 'range', min: '0', max: String(match.duration_s || 0), step: '0.04', value: '0', class: 'code-seek', 'aria-label': 'Seek' });
  const btn = (label, aria, fn, cls) => h('button', { type: 'button', class: 'btn small ' + (cls || ''), 'aria-label': aria, title: aria, onclick: fn }, label);
  const playBtn = btn('▶', 'Play / pause (Space)', () => togglePlay());
  const speedSel = h('select', { class: 'mini-select', 'aria-label': 'Playback speed', onchange: () => { video.playbackRate = +speedSel.value; } },
    SPEEDS.map((s) => h('option', { value: s, selected: s === 1 || null }, `${s}×`)));
  const srcSel = match.proxy ? h('select', { class: 'mini-select', 'aria-label': 'Video quality', title: 'Smooth: a small copy that jumps quickly. Original: full quality.', onchange: () => switchSource(srcSel.value === 'smooth') },
    h('option', { value: 'smooth', selected: true }, 'Smooth'), h('option', { value: 'original' }, 'Original')) : null;
  // While a switched source loads, the browser reports time 0 and paused. `pending` holds where we
  // are until it's ready, so everything below asks now() / paused() and moves with goTo() / play().
  let pending = null;
  const now = () => (pending ? pending.t : video.currentTime);
  const paused = () => (pending ? !pending.playing : video.paused);
  function goTo(t) { if (pending) pending.t = t; else video.currentTime = t; }
  function play() { if (!pending) return video.play(); pending.playing = true; return Promise.resolve(); }
  function pause() { if (pending) pending.playing = false; else video.pause(); }
  function switchSource(small) {
    pending = { t: now(), playing: !paused() };
    video.src = videoUrl(small);
  }
  video.addEventListener('loadedmetadata', () => {
    if (!pending) return;
    const p = pending;
    pending = null;
    video.playbackRate = +speedSel.value;
    video.currentTime = p.t;
    if (p.playing) video.play().catch((e) => { if (e.name !== 'AbortError') toast(e.message, true); });
  });
  const transport = h('div', { class: 'lines-tools' },
    btn('−10s', 'Back 10 s', () => jump(-10)), btn('−2s', 'Back 2 s (←)', () => jump(-2)), btn('◂', 'Back 1 frame (,)', () => step(-1)),
    playBtn, btn('▸', 'Forward 1 frame (.)', () => step(1)), btn('+2s', 'Forward 2 s (→)', () => jump(2)), btn('+10s', 'Forward 10 s', () => jump(10)),
    speedSel, srcSel, timeLbl);
  const strip = h('canvas', { class: 'lines-strip code-strip', role: 'img', 'aria-label': 'Tagged instances along the match: click to seek' });

  function jump(d) { goTo(Math.max(0, Math.min((video.duration || match.duration_s || 0), now() + d))); }
  function step(n) { pause(); jump(n / FPS); }
  function togglePlay() { if (paused()) play().catch((e) => toast(e.message, true)); else pause(); }
  video.addEventListener('play', () => { playBtn.textContent = '❚❚'; });
  video.addEventListener('pause', () => { playBtn.textContent = '▶'; });
  video.addEventListener('error', () => toast('The browser could not play this video file (needs H.264 MP4).', true));
  let lastStripDraw = 0;
  video.addEventListener('timeupdate', () => {
    reelTick();
    timeLbl.textContent = `${fmt(now())} / ${fmt(video.duration || match.duration_s)}`;
    if (document.activeElement !== seek) seek.value = String(now());
    const ms = performance.now();
    if (ms - lastStripDraw > 250) { lastStripDraw = ms; drawStrip(); }
  });
  video.addEventListener('loadedmetadata', () => { seek.max = String(video.duration); drawStrip(); });
  seek.addEventListener('input', () => { goTo(+seek.value); });

  // ---------- template ----------
  const tplSel = h('select', { class: 'mini-select', 'aria-label': 'Code window template', onchange: () => loadTemplate(tplSel.value) });
  function fillTplSel(selected) {
    const opt = (t) => h('option', { value: t.name, selected: t.name === selected || null }, t.name);
    const [first, ...rest] = templates;  // Default leads the list
    const group = (label, ts) => ts.length ? [h('optgroup', { label }, ts.map(opt))] : [];
    tplSel.replaceChildren(opt(first), ...group('Saved', rest.filter((t) => t.saved)),
      ...group('Ready-made', rest.filter((t) => !t.saved)));
  }
  async function loadTemplate(name) {
    try { st.tpl = await api('/code/templates/' + encodeURIComponent(name)); } catch (e) { toast(e.message, true); return; }
    lsSet(LS_TEMPLATE, st.tpl.name);
    fillTplSel(st.tpl.name);
    st.editing = false;
    renderPad();
    refreshSearch();  // matrix columns follow the template
  }

  // Issue #24: a layout as a file, to share it or move it to another machine
  const fileIn = h('input', { type: 'file', accept: '.json,application/json', hidden: true, onchange: () => loadFile() });
  async function loadFile() {
    const f = fileIn.files[0];
    fileIn.value = '';  // so picking the same file again still counts as a change
    if (!f) return;
    try {
      if (f.size > 500000) throw new Error('That file is too big to be a layout');
      let body;
      try { body = JSON.parse(await f.text()); } catch { body = null; }
      if (!body || typeof body !== 'object' || Array.isArray(body)) throw new Error(`${f.name} is not a layout file`);
      const saved = await api('/code/templates', { method: 'POST', body });
      templates = await api('/code/templates');
      await loadTemplate(saved.name);
      toast(`Loaded layout "${saved.name}"`);
    } catch (e) { toast(e.message, true); }
  }

  // ---------- code window ----------
  const padBody = h('div', { class: 'panel-body code-pad' });
  const editBtn = btn('Edit layout', 'Edit this code window', () => { st.editing = !st.editing; renderPad(); });
  const csvLink = h('a', { class: 'btn small', href: `/api${base}.csv`, download: '' }, 'CSV');

  function groupLabels(g) {
    if (g.source === 'teams') return ML.teams.map((x) => ({ label: x.label, team: x.team }));
    if (g.source === 'lineup') return ML.lineup.map((x) => ({ label: x.label, team: x.team }));
    return g.labels || [];
  }
  // the team an instance is labelled with (picks which lineup to show)
  function instTeam(inst) {
    if (!inst || !st.tpl) return null;
    for (const g of st.tpl.label_groups) {
      if (g.source !== 'teams') continue;
      const v = inst.labels[g.name];
      const hit = ML.teams.find((x) => x.label === v);
      if (hit) return hit.team;
    }
    return null;
  }

  function renderPad() {
    if (!st.tpl) return;
    editBtn.textContent = st.editing ? 'Close editor' : 'Edit layout';
    if (st.editing) { padBody.replaceChildren(editor()); return; }
    const grid = h('div', { class: 'code-grid' }, st.tpl.buttons.map((b) => h('button', {
      type: 'button', class: 'code-btn', style: `--c:${b.color};color:${ink(b.color)}`,
      title: `${b.label}: ${b.lead_s}s before, ${b.lag_s}s after${b.key ? ` (key ${b.key})` : ''}`,
      onclick: () => tag(b),
    }, h('span', { class: 'code-btn-label' }, b.label),
    h('span', { class: 'code-btn-meta mono' }, `${b.key ? b.key.toUpperCase() + ' · ' : ''}−${b.lead_s}/+${b.lag_s}s`))));
    const inst = selected();
    const team = instTeam(inst);
    const groups = st.tpl.label_groups.map((g) => {
      let labels = groupLabels(g);
      if (g.source === 'lineup' && team) labels = labels.filter((l) => l.team === team);
      const cur = inst ? inst.labels[g.name] : null;
      return h('div', { class: 'code-group' },
        h('div', { class: 'section-label' }, g.name, g.source === 'lineup' && !labels.length ? h('span', { class: 'dim' }, ' · no lineup in config/<id>_reference.json') : null),
        h('div', { class: 'code-labels' }, labels.map((l) => h('button', {
          type: 'button', class: 'code-label' + (cur === l.label ? ' on' : ''), disabled: !inst || null,
          'aria-pressed': cur === l.label ? 'true' : 'false',
          onclick: () => setLabel(g.name, cur === l.label ? null : l.label),
        }, l.label, l.key ? h('span', { class: 'mono dim' }, ` ${l.key}`) : null))));
    });
    const selInfo = inst
      ? h('div', { class: 'code-sel' },
        h('span', { class: 'chip', style: `background:${inst.color}` }), h('b', {}, inst.code),
        h('span', { class: 'mono muted' }, `${inst.clock ? inst.clock + ' · ' : ''}${fmt(inst.start)}–${fmt(inst.end)}`),
        btn('Start here [', 'Clip starts at the current time', () => trim('start')),
        btn('End here ]', 'Clip ends at the current time', () => trim('end')),
        btn('Delete', 'Delete this instance (Delete)', () => del(inst), 'danger'))
      : h('div', { class: 'muted' }, 'Tag something, or pick an instance below, to label it.');
    padBody.replaceChildren(grid, h('div', { class: 'code-labels-head' }, h('span', { class: 'section-label' }, 'Labels for'), selInfo), ...groups,
      h('div', { class: 'code-file' }, h('span', { class: 'section-label' }, 'Layout file'),
        h('a', { class: 'btn small', href: `/api/code/templates/${encodeURIComponent(st.tpl.name)}/file`, download: '', title: 'Download this layout to share it' }, 'Download'),
        btn('Load…', 'Load a layout from a file', () => fileIn.click())));
  }

  // ---------- layout editor ----------
  function editor() {
    const t = JSON.parse(JSON.stringify(st.tpl));
    const nameIn = h('input', { type: 'text', value: t.name, maxlength: '60', 'aria-label': 'Template name' });
    const rows = h('div', { class: 'code-edit-rows' });
    const groupsBox = h('div', { class: 'code-edit-rows' });
    const err = h('div', { class: 'form-error', role: 'alert' });

    function btnRow(b) {
      const row = h('div', { class: 'code-edit-row' },
        h('input', { type: 'color', value: b.color || '#4C8DF6', 'aria-label': 'Colour', 'data-f': 'color' }),
        h('input', { type: 'text', value: b.label || '', placeholder: 'Label', maxlength: '40', 'aria-label': 'Label', 'data-f': 'label' }),
        h('input', { type: 'text', value: b.key || '', placeholder: 'key', maxlength: '1', class: 'mono', 'aria-label': 'Hotkey', 'data-f': 'key' }),
        h('input', { type: 'number', value: b.lead_s ?? 5, min: '0', max: '120', step: '0.5', 'aria-label': 'Seconds before', title: 'Seconds before', 'data-f': 'lead_s' }),
        h('input', { type: 'number', value: b.lag_s ?? 5, min: '0', max: '120', step: '0.5', 'aria-label': 'Seconds after', title: 'Seconds after', 'data-f': 'lag_s' }),
        h('button', { type: 'button', class: 'btn small', 'aria-label': 'Move up', onclick: () => { if (row.previousSibling) rows.insertBefore(row, row.previousSibling); } }, '↑'),
        h('button', { type: 'button', class: 'btn small danger', 'aria-label': 'Remove button', onclick: () => row.remove() }, '✕'));
      if (b.id) row.dataset.id = b.id;
      return row;
    }
    function groupRow(g) {
      const src = h('select', { class: 'mini-select', 'aria-label': 'Labels come from', 'data-f': 'source' },
        [['', 'Listed labels'], ['teams', 'The two teams'], ['lineup', 'Match lineup (players)']].map(([v, n]) =>
          h('option', { value: v, selected: (g.source || '') === v || null }, n)));
      const labelsIn = h('input', {
        type: 'text', 'data-f': 'labels', 'aria-label': 'Labels, comma separated (label=key)', placeholder: 'Success=1, Fail=2',
        value: (g.labels || []).map((l) => l.key ? `${l.label}=${l.key}` : l.label).join(', '),
      });
      const sync = () => { labelsIn.hidden = !!src.value; };
      src.addEventListener('change', sync);
      sync();
      const row = h('div', { class: 'code-edit-row group' },
        h('input', { type: 'text', value: g.name || '', placeholder: 'Group', maxlength: '30', 'aria-label': 'Group name', 'data-f': 'name' }),
        src, labelsIn,
        h('button', { type: 'button', class: 'btn small danger', 'aria-label': 'Remove group', onclick: () => row.remove() }, '✕'));
      if (g.id) row.dataset.id = g.id;
      return row;
    }
    t.buttons.forEach((b) => rows.append(btnRow(b)));
    t.label_groups.forEach((g) => groupsBox.append(groupRow(g)));

    const val = (row, f) => row.querySelector(`[data-f="${f}"]`).value;
    function collect(name) {
      return {
        name,
        buttons: [...rows.children].map((r) => ({
          id: r.dataset.id, label: val(r, 'label'), key: val(r, 'key'), color: val(r, 'color'),
          lead_s: +val(r, 'lead_s'), lag_s: +val(r, 'lag_s'),
        })),
        label_groups: [...groupsBox.children].map((r) => {
          const g = { id: r.dataset.id, name: val(r, 'name') };
          const s = val(r, 'source');
          if (s) g.source = s;
          else {
            g.labels = val(r, 'labels').split(',').map((x) => x.trim()).filter(Boolean).map((x) => {
              const m = x.match(/^(.*?)\s*=\s*(\S)$/);
              return m ? { label: m[1], key: m[2] } : { label: x };
            });
          }
          return g;
        }),
      };
    }
    async function save(asNew) {
      let name = nameIn.value.trim();
      if (asNew) {
        name = prompt('Name for the new template', name === st.tpl.name ? name + ' copy' : name);
        if (!name) return;
        name = name.trim();
      }
      err.textContent = '';
      try {
        const saved = await api('/code/templates/' + encodeURIComponent(name), { method: 'PUT', body: collect(name) });
        templates = await api('/code/templates');
        st.tpl = saved;
        lsSet(LS_TEMPLATE, saved.name);
        fillTplSel(saved.name);
        st.editing = false;
        renderPad();
        refreshSearch();
        toast(`Saved template "${saved.name}" to config/code_windows/`);
      } catch (e) { err.textContent = e.message; }
    }
    async function remove() {
      const name = st.tpl.name;
      if (!confirm(ready ? `Undo your changes to "${name}" and go back to the ready-made layout? Instances already tagged are kept.`
        : `Delete the saved template "${name}"? Instances already tagged are kept.`)) return;
      try {
        await api('/code/templates/' + encodeURIComponent(name), { method: 'DELETE' });
        templates = await api('/code/templates');
        await loadTemplate(ready ? name : templates[0].name);
        toast(ready ? `"${name}" is back to the ready-made layout` : 'Template deleted');
      } catch (e) { err.textContent = e.message; }
    }
    const { saved, built_in: ready } = templates.find((x) => x.name === st.tpl.name) || {};
    return h('div', { class: 'code-editor' },
      h('label', { class: 'field' }, 'Template name', nameIn),
      h('div', { class: 'section-label' }, 'Buttons ', h('span', { class: 'dim' }, '· colour, label, hotkey, seconds before, seconds after')),
      rows,
      h('div', {}, btn('+ Add button', 'Add a button', () => rows.append(btnRow({ color: '#4C8DF6', lead_s: 5, lag_s: 5 })))),
      h('div', { class: 'section-label' }, 'Label groups ', h('span', { class: 'dim' }, '· one label per group on each instance')),
      groupsBox,
      h('div', {}, btn('+ Add group', 'Add a label group', () => groupsBox.append(groupRow({ labels: [] })))),
      err,
      h('div', { class: 'form-actions' },
        btn('Save', 'Save this template', () => save(false), 'primary'),
        btn('Save as new…', 'Save as a new template', () => save(true)),
        btn('Cancel', 'Close without saving', () => { st.editing = false; renderPad(); }),
        saved ? btn(ready ? 'Back to ready-made' : 'Delete template', ready ? 'Undo your changes to this ready-made layout' : 'Delete this saved template', () => remove(), 'danger') : null),
      h('p', { class: 'muted', style: 'margin:0;font-size:12px' },
        'Hotkeys are single characters; Space, arrows, comma, full stop, [ ] and Delete belong to the player. ',
        'Changing a layout never changes instances you already tagged.'));
  }

  // ---------- instances ----------
  const list = h('div', { class: 'scroll code-list', role: 'list' });
  const countLbl = h('span', { class: 'muted mono', style: 'font-size:12px' });
  const selected = () => st.inst.find((i) => i.id === st.sel) || null;

  function select(id, seekTo) {
    st.sel = id;
    const i = selected();
    if (i && seekTo) goTo(i.start);
    renderList();
    renderPad();
    drawStrip();
  }

  function renderList() {
    const shown = st.inst.filter((i) => isHit(i) || i.id === st.sel);
    const n = st.inst.length, plural = n === 1 ? '' : 's';
    countLbl.textContent = st.hits ? `${st.hits.size} of ${n} instance${plural}` : `${n} instance${plural}`;
    playFilteredBtn.disabled = addAllBtn.disabled = !st.inst.some(isHit);
    addAllBtn.textContent = st.hits ? '+ Add filtered' : '+ Add all';
    csvLink.href = `/api${base}.csv` + (st.hits && st.applied ? '?q=' + encodeURIComponent(st.applied) : '');
    csvLink.textContent = st.hits ? 'CSV (filtered)' : 'CSV';
    if (!n) {
      list.replaceChildren(h('div', { class: 'empty' }, 'Nothing tagged yet. Play the video and press a code button (or its key).'));
      return;
    }
    if (!shown.length) {
      list.replaceChildren(h('div', { class: 'empty' }, 'No instance matches this search.'));
      return;
    }
    list.replaceChildren(...shown.map((i) => {
      const row = h('div', { class: 'code-row' + (i.id === st.sel ? ' on' : '') + (isHit(i) ? '' : ' miss'), role: 'listitem' },
        h('button', { type: 'button', class: 'code-row-main', 'aria-label': `${i.code} at ${i.clock || fmt(i.t)}: select and play from its start`, onclick: () => select(i.id, true) },
          h('span', { class: 'chip', style: `background:${i.color}` }),
          h('span', { class: 'code-row-code' }, i.code),
          h('span', { class: 'mono muted' }, i.clock ? `${i.clock}` : fmt(i.t)),
          h('span', { class: 'mono dim' }, `${(i.end - i.start).toFixed(0)}s`),
          h('span', { class: 'code-row-labels' }, Object.entries(i.labels).map(([g, v]) => h('span', { class: 'tag', title: g }, v)))),
        btn('+', `Add ${i.code} at ${i.clock || fmt(i.t)} to the playlist`, () => lists.add([i.id])),
        h('button', { type: 'button', class: 'btn small danger', 'aria-label': `Delete ${i.code} at ${i.clock || fmt(i.t)}`, onclick: () => del(i) }, '✕'));
      return row;
    }));
    const on = list.querySelector('.code-row.on');
    if (on) on.scrollIntoView({ block: 'nearest' });
  }

  function upsert(inst) {
    const k = st.inst.findIndex((x) => x.id === inst.id);
    if (k >= 0) st.inst[k] = inst; else st.inst.push(inst);
    st.inst.sort((a, b) => a.t - b.t || a.created - b.created);
  }

  async function tag(b) {
    const t = now();
    try {
      const inst = await api(base, {
        method: 'POST',
        body: { code: b.label, color: b.color, t, lead_s: b.lead_s, lag_s: b.lag_s, template: st.tpl.name },
      });
      upsert(inst);
      select(inst.id, false);
      flash(b);
      refreshSearch();
    } catch (e) { toast(e.message, true); }
  }
  function flash(b) {
    const el = [...padBody.querySelectorAll('.code-btn')].find((x) => x.firstChild.textContent === b.label);
    if (!el) return;
    el.classList.remove('hit'); void el.offsetWidth; el.classList.add('hit');
  }

  async function setLabel(group, label) {
    const i = selected();
    if (!i) { toast('Select an instance first'); return; }
    try {
      upsert(await api(`${base}/${i.id}`, { method: 'PATCH', body: { set_label: { group, label } } }));
      renderList(); renderPad();
      refreshSearch(); lists.reload();
    } catch (e) { toast(e.message, true); }
  }

  async function trim(which) {
    const i = selected();
    if (!i) return;
    const t = now();
    try {
      upsert(await api(`${base}/${i.id}`, { method: 'PATCH', body: { [which]: t } }));
      renderList(); renderPad(); drawStrip(); lists.reload();
    } catch (e) { toast(e.message, true); }
  }

  async function del(i) {
    try {
      await api(`${base}/${i.id}`, { method: 'DELETE' });
      st.inst = st.inst.filter((x) => x.id !== i.id);
      st.lastDeleted = i;
      if (st.sel === i.id) st.sel = null;
      renderList(); renderPad(); drawStrip();
      refreshSearch(); lists.reload();
      toast(`Deleted ${i.code} · Ctrl+Z to undo`);
    } catch (e) { toast(e.message, true); }
  }

  async function undo() {
    const i = st.lastDeleted;
    if (!i) return;
    st.lastDeleted = null;
    try {
      let inst = await api(base, { method: 'POST', body: { id: i.id, code: i.code, color: i.color, t: i.t, lead_s: 0, lag_s: 0, labels: i.labels } });
      inst = await api(`${base}/${inst.id}`, { method: 'PATCH', body: { start: i.start, end: i.end } });
      upsert(inst);
      select(inst.id, false);
      refreshSearch(); lists.reload();
      toast(`Restored ${i.code}`);
    } catch (e) { toast(e.message, true); }
  }

  // ---------- search + matrix (issue #11) ----------
  const qIn = h('input', {
    type: 'search', class: 'code-q mono', value: st.q, spellcheck: 'false', autocomplete: 'off',
    placeholder: 'Search: code:Shot AND Outcome:Success', 'aria-label': 'Search instances (AND / OR / NOT)', title: QUERY_HELP,
  });
  const qMsg = h('div', { class: 'code-q-msg', role: 'status' });
  const clearBtn = btn('✕', 'Clear the search', () => setQuery(''));
  const playFilteredBtn = btn('▶ Play filtered', 'Play every matching clip back to back', () => startReel());
  const addAllBtn = btn('+ Add all', 'Add every instance shown to the playlist', () => lists.add(st.inst.filter(isHit).map((i) => i.id)));
  const reelNote = h('div', { class: 'code-reel-note', hidden: true, role: 'status' });
  const reelBox = h('div', { class: 'code-reel', hidden: true });
  const matrixBody = h('div', { class: 'code-matrix-wrap' });
  const matrixPanel = h('details', { class: 'panel code-matrix-panel', open: true },
    h('summary', { class: 'panel-head', style: 'cursor:pointer' }, h('h2', {}, 'Matrix'),
      h('span', { class: 'muted', style: 'font-size:12px' }, 'click a count to filter · Shift+click adds it (OR)')),
    matrixBody);

  let qTimer = null, qSeq = 0;
  qIn.addEventListener('input', () => { clearTimeout(qTimer); qTimer = setTimeout(() => setQuery(qIn.value, true), 250); });
  qIn.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { clearTimeout(qTimer); setQuery(qIn.value, true); }
    if (e.key === 'Escape') { qIn.blur(); }
  });

  function setQuery(q, typed) {
    st.q = q;
    if (!typed) qIn.value = q;
    lsSet(LS_QUERY + matchId, q);
    refreshSearch();
  }
  // add (Shift: OR onto the current query) or replace
  function pick(term, e) {
    const cur = st.q.trim();
    setQuery(e && e.shiftKey && cur && term && cur !== term ? `(${cur}) OR (${term})` : term);
  }

  async function refreshSearch() {
    const seq = ++qSeq;
    const q = st.q.trim();
    let r;
    try {
      r = await api(`${base}/search?q=${encodeURIComponent(q)}&template=${encodeURIComponent(st.tpl ? st.tpl.name : '')}`);
    } catch (e) {
      if (seq !== qSeq) return;
      qIn.setAttribute('aria-invalid', 'true');
      qMsg.textContent = e.message;
      qMsg.className = 'code-q-msg bad';
      return;
    }
    if (seq !== qSeq) return;
    qIn.removeAttribute('aria-invalid');
    st.hits = q ? new Set(r.ids) : null;
    st.applied = q;
    st.matrix = r.matrix;
    qMsg.className = 'code-q-msg';
    qMsg.textContent = r.unknown_fields.length
      ? `No instance has a label group called ${r.unknown_fields.join(', ')}. Groups: ${r.matrix.groups.map((g) => g.name).join(', ') || 'none yet'}.`
      : '';
    clearBtn.hidden = !q;
    renderList(); drawStrip(); renderMatrix();
  }

  function renderMatrix() {
    const m = st.matrix;
    if (!m || !m.rows.length) {
      matrixBody.replaceChildren(h('div', { class: 'empty' }, 'Tag some instances and the matrix counts them here: codes down the side, labels across the top.'));
      return;
    }
    const filtered = !!st.hits;
    const count = (c, term, label) => {
      const n = c ? c.n : 0, hits = c ? c.hits : 0;
      if (!n) return h('td', { class: 'mx-cell zero' }, '·');
      return h('td', { class: 'mx-cell' + (filtered && !hits ? ' miss' : '') },
        h('button', {
          type: 'button', class: 'mx-btn', title: term, 'aria-label': `${label}: ${n}. Filter to these`,
          onclick: (e) => pick(term, e),
        }, filtered && hits !== n ? h('span', {}, h('b', {}, String(hits)), h('span', { class: 'dim' }, `/${n}`)) : String(n)));
    };
    const groupTerm = (g) => `${quoteTerm(g.name)}:`;
    const head1 = h('tr', {},
      h('th', { class: 'mx-corner', rowspan: '2', scope: 'col' }, 'Code'),
      h('th', { class: 'mx-total', rowspan: '2', scope: 'col' }, h('button', { type: 'button', class: 'mx-btn', onclick: () => setQuery('') }, 'All')),
      ...m.groups.map((g) => h('th', { class: 'mx-group', colspan: String(g.labels.length + 1), scope: 'colgroup' },
        h('button', { type: 'button', class: 'mx-btn', title: `${groupTerm(g)}*`, onclick: (e) => pick(`${groupTerm(g)}*`, e) }, g.name))));
    const head2 = h('tr', {}, ...m.groups.flatMap((g) => [
      ...g.labels.map((l) => h('th', { class: 'mx-label', scope: 'col' },
        h('button', { type: 'button', class: 'mx-btn', title: `${groupTerm(g)}${quoteTerm(l.label)}`, onclick: (e) => pick(`${groupTerm(g)}${quoteTerm(l.label)}`, e) }, l.label))),
      h('th', { class: 'mx-label none', scope: 'col', title: `No ${g.name} label` },
        h('button', { type: 'button', class: 'mx-btn', onclick: (e) => pick(`-${groupTerm(g)}*`, e) }, '—')),
    ]));
    const rows = m.rows.map((r) => {
      const codeTerm = `code:${quoteTerm(r.code)}`;
      return h('tr', { class: filtered && !r.hits ? 'miss' : null },
        h('th', { class: 'mx-code', scope: 'row' },
          h('button', { type: 'button', class: 'mx-btn', title: codeTerm, onclick: (e) => pick(codeTerm, e) },
            h('span', { class: 'chip', style: `background:${r.color || '#9AA1AB'}` }), r.code)),
        count({ n: r.total, hits: r.hits }, codeTerm, r.code),
        ...m.groups.flatMap((g) => {
          const cells = (r.cells[g.name] || { labels: {}, unlabelled: { n: 0, hits: 0 } });
          return [
            ...g.labels.map((l) => count(cells.labels[l.label], `${codeTerm} AND ${groupTerm(g)}${quoteTerm(l.label)}`, `${r.code}, ${l.label}`)),
            count(cells.unlabelled, `${codeTerm} AND -${groupTerm(g)}*`, `${r.code}, no ${g.name}`),
          ];
        }));
    });
    const totals = h('tr', { class: 'mx-foot' },
      h('th', { scope: 'row' }, 'Total'),
      count({ n: m.total, hits: filtered ? m.hits : m.total }, '', 'All instances'),
      ...m.groups.flatMap((g) => [
        ...g.labels.map((l) => count(l, `${groupTerm(g)}${quoteTerm(l.label)}`, l.label)),
        count(g.unlabelled, `-${groupTerm(g)}*`, `no ${g.name}`),
      ]));
    matrixBody.replaceChildren(h('table', { class: 'code-matrix' }, h('thead', {}, head1, head2), h('tbody', {}, ...rows, totals)));
  }

  // ---------- back-to-back playback: the filtered clips, or a playlist ----------
  // st.reel: ids to play in order, k the one playing (cur is its id); list is the playlist's id,
  // or null for the filtered instances.
  // A clip is looked up each time, so trims and deletes made while it plays count.
  function startReel() {
    const ids = st.inst.filter(isHit).sort((a, b) => a.start - b.start).map((i) => i.id);
    if (!ids.length) return;
    st.reel = { ids, k: -1, list: null };
    reelGo(0);
  }
  function startPlaylist(p, k) {
    if (!p || !p.items.length) return;
    st.reel = { ids: p.items.map((i) => i.id), k: -1, list: p.id, name: p.name };
    reelGo(k);
  }
  function reelClip(id) {
    return (st.reel.list ? lists.item(st.reel.list, id) : st.inst.find((i) => i.id === id)) || null;
  }
  function reelCur() { return st.reel && reelClip(st.reel.ids[st.reel.k]); }
  function reelGo(k, dir = 1) {
    if (!st.reel) return;
    while (k >= 0 && k < st.reel.ids.length && !reelClip(st.reel.ids[k])) k += dir;  // deleted meanwhile
    if (k < 0) return;
    if (k >= st.reel.ids.length) { stopReel(true); return; }
    st.reel.k = k;
    st.reel.cur = st.reel.ids[k];
    const i = reelCur();
    goTo(i.start);
    select(st.reel.list ? i.instance : i.id, false);
    play().catch((e) => { if (e.name !== 'AbortError') toast(e.message, true); });
    renderReel();
  }
  function stopReel(done) {
    if (!st.reel) return;
    const what = st.reel.list ? `Played "${st.reel.name}"` : 'Played every matching clip';
    st.reel = null;
    if (done) { pause(); toast(what); }
    renderReel();
  }
  function reelTick() {
    if (!st.reel || pending || paused() || video.seeking) return;
    const i = reelCur();
    if (!i) { reelGo(st.reel.k + 1); return; }                  // taken out while it played
    const t = now();
    if (t < i.start - 1 || t > i.end + 1) stopReel(false);      // seeked somewhere else: stop the reel
    else if (t >= i.end - 0.04) reelGo(st.reel.k + 1);
  }
  // the playlist or the tags changed: follow the new order; if the clip playing is gone, go on to
  // the next one, or stop when paused (else it would take over the next time you press play)
  function syncReel() {
    if (!st.reel) return;
    if (st.reel.list) {
      st.reel.ids = lists.order(st.reel.list);
      const k = st.reel.ids.indexOf(st.reel.cur);
      if (k >= 0) st.reel.k = k;
      else if (paused()) stopReel(false);
      else reelGo(st.reel.k);  // the next clip has moved into its place
    } else if (!reelCur()) {
      if (paused()) stopReel(false); else reelGo(st.reel.k + 1);
    }
    renderReel();
  }
  let reelShown = '';
  function renderReel() {
    const i = reelCur();
    reelBox.hidden = !i;
    reelNote.hidden = !(i && i.note);
    reelNote.textContent = (i && i.note) || '';
    lists.mark();
    // leave the bar alone when nothing on it changed, so a press on its buttons isn't lost
    const key = i ? JSON.stringify([st.reel.k, st.reel.ids.length, st.reel.name, i.code, i.clock, i.color]) : '';
    if (key === reelShown) return;
    reelShown = key;
    if (!i) { reelBox.replaceChildren(); return; }
    reelBox.replaceChildren(
      h('span', { class: 'chip', style: `background:${i.color}` }),
      h('b', {}, `Clip ${st.reel.k + 1} of ${st.reel.ids.length}`),
      h('span', { class: 'muted' }, `${st.reel.list ? st.reel.name + ' · ' : ''}${i.code}${i.clock ? ' · ' + i.clock : ''}`),
      h('div', { class: 'spacer' }),
      btn('⏮', 'Previous clip', () => reelGo(Math.max(0, st.reel.k - 1), -1)),
      btn('⏭', 'Next clip', () => reelGo(st.reel.k + 1)),
      btn('Stop', 'Stop playing back to back', () => { pause(); stopReel(false); }));
  }

  // ---------- playlists (issue #12) ----------
  const lists = createPlaylists({
    h, api, toast, btn, fmt, matchId,
    play: startPlaylist,
    playing: () => (st.reel && st.reel.list ? st.reel.ids[st.reel.k] : null),
    stopIf: (pid) => { if (st.reel && st.reel.list === pid) { pause(); stopReel(false); } },
    show: syncReel,
  });

  // ---------- overview strip ----------
  function drawStrip() {
    const dpr = window.devicePixelRatio || 1;
    const codes = [];
    (st.tpl ? st.tpl.buttons.map((b) => b.label) : []).concat(st.inst.map((i) => i.code))
      .forEach((c) => { if (!codes.includes(c) && st.inst.some((i) => i.code === c)) codes.push(c); });
    const ROW = 8, rowsN = Math.max(1, codes.length);
    const cssW = strip.clientWidth || 600, cssH = rowsN * ROW + 6;
    strip.style.height = cssH + 'px';
    strip.width = Math.round(cssW * dpr); strip.height = Math.round(cssH * dpr);
    const ctx = strip.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#0B0D10'; ctx.fillRect(0, 0, cssW, cssH);
    const D = video.duration || match.duration_s || 1;
    const x = (t) => (t / D) * cssW;
    for (const i of st.inst) {
      const r = codes.indexOf(i.code);
      ctx.fillStyle = i.color;
      ctx.globalAlpha = i.id === st.sel ? 1 : isHit(i) ? 0.75 : 0.12;
      ctx.fillRect(x(i.start), 3 + r * ROW, Math.max(2, x(i.end) - x(i.start)), ROW - 2);
    }
    ctx.globalAlpha = 1;
    const sel = selected();
    if (sel) { ctx.strokeStyle = '#FFD84D'; ctx.lineWidth = 1.5; ctx.strokeRect(x(sel.start) - 1, 1, Math.max(4, x(sel.end) - x(sel.start)) + 2, cssH - 2); }
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(x(now()) - 1, 0, 2, cssH);
  }
  strip.addEventListener('click', (e) => {
    const r = strip.getBoundingClientRect();
    const D = video.duration || match.duration_s || 0;
    goTo(Math.max(0, Math.min(D, ((e.clientX - r.left) / r.width) * D)));
    drawStrip();
  });

  // ---------- keyboard ----------
  function onKey(e) {
    if (e.target.closest && e.target.closest('input, select, textarea')) return;
    if (st.editing) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.length === 1 && /[a-z]/i.test(e.key) ? e.key.toLowerCase() : e.key;
    const handled = () => e.preventDefault();
    if (k === ' ') { handled(); togglePlay(); return; }
    if (k === 'ArrowLeft') { handled(); jump(e.shiftKey ? -10 : -2); return; }
    if (k === 'ArrowRight') { handled(); jump(e.shiftKey ? 10 : 2); return; }
    if (k === ',') { handled(); step(-1); return; }
    if (k === '.') { handled(); step(1); return; }
    if (k === '[') { handled(); trim('start'); return; }
    if (k === ']') { handled(); trim('end'); return; }
    if (k === 'Escape') { select(null); return; }
    if (k === 'Delete' || k === 'Backspace') { const i = selected(); if (i) { handled(); del(i); } return; }
    if (!st.tpl) return;
    const b = st.tpl.buttons.find((x) => x.key === k);
    if (b) { handled(); tag(b); return; }
    for (const g of st.tpl.label_groups) {
      const l = (g.labels || []).find((x) => x.key === k);
      if (l) {
        handled();
        const i = selected();
        setLabel(g.name, i && i.labels[g.name] === l.label ? null : l.label);
        return;
      }
    }
  }
  document.addEventListener('keydown', onKey);
  const onResize = () => drawStrip();
  window.addEventListener('resize', onResize);
  onLeave(() => {
    document.removeEventListener('keydown', onKey);
    window.removeEventListener('resize', onResize);
    pending = null;
    video.pause();
    video.removeAttribute('src');
    video.load();
  });

  // ---------- page ----------
  const help = h('details', { class: 'panel' },
    h('summary', { class: 'panel-head', style: 'cursor:pointer' }, h('h2', {}, 'Keys')),
    h('dl', { class: 'kv panel-body' }, KEYS_HELP.flatMap(([k, v]) => [h('dt', { class: 'mono' }, k), h('dd', {}, v)])));

  view.replaceChildren(h('div', { class: 'cols code-layout' },
    h('div', { class: 'col-main' },
      h('section', { class: 'panel code-video-panel' },
        h('div', { class: 'panel-head' }, h('h1', {}, `${match.team_a_name} v ${match.team_b_name}`),
          h('span', { class: 'muted mono', style: 'font-size:12px' }, match.video_name)),
        h('div', { class: 'panel-body code-player' }, video, reelNote, reelBox, seek, transport, strip)),
      matrixPanel,
      h('section', { class: 'panel code-list-panel' },
        h('div', { class: 'panel-head' }, h('h2', {}, 'Instances'), countLbl, h('div', { class: 'spacer' }), playFilteredBtn, addAllBtn, csvLink),
        h('div', { class: 'code-search' }, qIn, clearBtn), qMsg,
        list),
      lists.panel),
    h('div', { class: 'col-side code-side' },
      h('section', { class: 'panel' },
        h('div', { class: 'panel-head' }, h('h2', {}, 'Code window'), tplSel, h('div', { class: 'spacer' }), editBtn, fileIn),
        padBody),
      help)));

  fillTplSel(null);
  renderList();
  const want = data.template || lsGet(LS_TEMPLATE);
  await loadTemplate(templates.some((t) => t.name === want) ? want : templates[0].name);
  clearBtn.hidden = !st.q;
  await Promise.all([refreshSearch(), lists.reload()]);
  timeLbl.textContent = `${fmt(0)} / ${fmt(match.duration_s)}`;
  drawStrip();
}
