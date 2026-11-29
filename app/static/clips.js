import { editHref, editModes } from './edit.js';

// Edit tab, Clips mode (the default; issue #58): set pieces, shots & key chances and
// passes into the final third, found by tools/detect_clips.py. Watch each one,
// keep or drop it, trim it, and export a team's kept clips as a zip of MP4s
// (tools/export_clips.py), in folders per heading.
// Effects (issue #66): marks drawn on part of the clip only, pauses (hold a frame) and
// magnifiers (a circle showing what is under it bigger), all on an effects timeline under the
// video modelled on the Tracking tab's lanes. The preview plays them as the export will
// (tools/clip_marks.py has the same lens maths).

const KEYS_HELP = [
  ['k', 'play / pause'], ['a / d', '−/+ 0.5 s'], ['A / D', '−/+ 2 s'], [', / .', '−/+ 1 frame'],
  ['[ / ]', 'start / end the clip here'], ['+', 'add 5 s to the end'], ['e', 'keep / drop this clip'], ['m', 'drop this clip + next'], ['n / p', 'next / previous clip'],
  ['w / l / h', 'watch / lines / highlight mode (tap players to draw)'],
  ['f', 'pause here (hold this frame)'], ['z', 'magnifier: click a spot, or drag out from it for the size'],
  ['{ / }', 'selected effect starts / ends here'], ['Delete', 'remove the selected effect'], ['Esc', 'deselect'],
];
const LINE_NAME = { back: 'Back line', mid: 'Midfield', hl: 'Highlight' };
const FX_COL = { pause: '#B78CFF', lens: '#3FC1C9', hl: '#FFD84D', mid: '#FFFFFF' };
const MAGS = [1.5, 2, 2.5, 3, 4];
const LENS_R = 150;  // a clicked (not dragged) magnifier's radius, video pixels
const LABEL_W = 150, RULER_H = 26, ROW_H = 20;
const smoothstep = (t) => { t = Math.min(Math.max(t, 0), 1); return t * t * (3 - 2 * t); };
const HOW = {
  'stoppage, dead ball': 'play stopped, then the ball was kicked from still',
  'stoppage, players': 'play stopped; told from where the players stood',
  'dead ball': 'the ball was kicked from still',
};

const SVGNS = 'http://www.w3.org/2000/svg';
function svg(tag, attrs) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  return el;
}

export async function viewClips(view, matchId, match, team, params, ui) {
  const { h, api, toast, setCrumb, onLeave } = ui;
  setCrumb(match);
  const enc = encodeURIComponent(matchId);
  // Tracking opens on the frame on screen, with "Back to clip" to come back here
  // (st is declared further down: before that, e.g. on "No clips yet", there is no clip to return to)
  const trackingHere = () => { try { return st.clip ? { f: st.cur, back: 'clips:' + st.clip.id } : {}; } catch { return {}; } };
  const modeSeg = (cur) => editModes(h, matchId, team, cur, trackingHere);
  const queueDetect = async () => {
    try {
      const job = await api('/jobs', { method: 'POST', body: { stage: 'b_clips', match_id: matchId, params: {} } });
      toast('Detect clips queued (a few seconds once it starts)');
      location.hash = `#/match/${enc}?job=${job.id}`;
    } catch (e) { toast(e.message, true); }
  };

  let sum;
  try { sum = await api(`/matches/${enc}/clips?team=${team}`); } catch (e) {
    view.replaceChildren(h('div', { class: 'placeholder' }, modeSeg('clips'), h('h1', {}, 'No clips yet'), h('p', {}, e.message),
      h('div', { style: 'display:flex;gap:8px;justify-content:center' },
        h('button', { type: 'button', class: 'btn primary', onclick: queueDetect }, 'Detect clips'),
        h('a', { class: 'btn', href: '#/match/' + enc }, 'Open the pipeline'))));
    return;
  }

  const FPS = sum.fps;
  const W = sum.width || 1920, H = sum.height || 1080;
  const IMG_W = Math.min(W, 1280);
  const all = () => sum.groups.flatMap((g) => g.kinds.flatMap((k) => k.clips));
  const st = { clip: null, cur: 0, playing: false, mode: 'watch', detail: null, sel: null, hold: null, prevF: 0,
    centres: {}, ldrag: null };
  const open = new Set(JSON.parse(sessionStorageGet('clips-open') || '["set_pieces"]'));

  // ---------- layout ----------
  const teamSel = h('select', { 'aria-label': 'Team', class: 'mini-select', onchange: () => {
    location.hash = editHref(matchId, { view: 'clips', team: teamSel.value });
  } }, ['team_a', 'team_b'].map((t) => h('option', { value: t, selected: t === team || null },
    t === 'team_a' ? match.team_a_name : match.team_b_name)));
  const list = h('div', { class: 'scroll lines-list clips-list' });
  const total = h('span', { class: 'muted mono', style: 'font-size:11px' });
  const title = h('h1', { style: 'margin:0;font-size:14px' }, 'Pick a clip');
  const sub = h('span', { class: 'muted mono', style: 'font-size:12px' });
  // a small preview MP4 per clip plays in a <video> (smooth); lines / highlights are an SVG on top,
  // redrawn for the frame on screen. The JPEG <img> shows the first frame while the video is made.
  const img = h('img', { alt: '', class: 'lines-img', draggable: 'false' });
  const video = h('video', { class: 'lines-img', muted: true, playsinline: true, preload: 'auto', 'aria-label': 'Clip video' });
  video.muted = true;
  const overlay = svg('svg', { viewBox: `0 0 ${W} ${H}`, class: 'lines-svg', role: 'img', 'aria-label': 'Players, lines and highlights' });
  // magnifiers: the picture under each lens, drawn bigger on this canvas (the marks are an SVG copy on top)
  const lensCv = h('canvas', { class: 'lines-img clip-lens', width: W, height: H, 'aria-hidden': 'true' });
  const viewEl = h('div', { class: 'clip-view' }, img, video, lensCv, overlay);
  const holdChip = h('div', { class: 'trk-chip mono clip-chip', hidden: true });
  const stage = h('div', { class: 'lines-stage', style: `aspect-ratio:${W}/${H}` }, viewEl, holdChip);
  const fxc = h('canvas', { class: 'trk-lanes clip-fx', role: 'img',
    'aria-label': 'Effects timeline: the clip (trim and added time) on top, a lane per mark, pause and magnifier. Click to seek, drag a bar or its ends to change when it is on' });
  const btn = (label, aria, fn, cls) => h('button', { type: 'button', class: 'btn small ' + (cls || ''), 'aria-label': aria, title: aria, onclick: fn }, label);
  const playBtn = btn('▶', 'Play (k)', () => togglePlay());
  const transport = h('div', { class: 'lines-tools' },
    btn('|◀', 'Go to the clip start', () => { stopPlay(); seek(curEx().in); }),
    btn('−2s', 'Back 2 seconds', () => step(-2 * FPS)), btn('−½s', 'Back half a second', () => step(-FPS / 2)),
    btn('−1f', 'Previous frame', () => step(-1)), playBtn, btn('+1f', 'Next frame', () => step(1)),
    btn('+½s', 'Forward half a second', () => step(FPS / 2)), btn('+2s', 'Forward 2 seconds', () => step(2 * FPS)),
    h('div', { class: 'spacer' }),
    btn('Previous', 'Previous clip (p)', () => gotoIndex(idx() - 1)), btn('Next', 'Next clip (n)', () => gotoIndex(idx() + 1)));
  const keepBox = h('input', { type: 'checkbox', id: 'clip-keep', style: 'width:18px;height:18px;accent-color:var(--accent)',
    onchange: () => setExport(st.clip.id, { keep: keepBox.checked }) });
  const exportInfo = h('span', { class: 'mono', style: 'font-size:12px' });
  const clipTools = h('div', { class: 'lines-tools', role: 'group', 'aria-label': 'Export this clip' },
    h('label', { for: 'clip-keep', style: 'display:inline-flex;align-items:center;gap:6px;font-size:13px' }, keepBox, 'Keep this clip'),
    btn('Start here [', 'Start the exported clip at this frame ([)', () => setExport(st.clip.id, { trim_in: st.cur })),
    btn('End here ]', 'End the exported clip at this frame (])', () => setExport(st.clip.id, { trim_out: st.cur })),
    btn('+5 s', 'Add 5 seconds to the end of the clip (+)', () => setExport(st.clip.id, { add_s: 5 })),
    btn('Full clip', 'Undo the trim and any added time', () => setExport(st.clip.id, { reset_trim: true })),
    h('div', { class: 'spacer' }), exportInfo);
  const msg = h('div', { class: 'note', role: 'status', 'aria-live': 'polite', style: 'min-height:18px' });
  const fixTrackBtn = h('a', { class: 'btn small', href: editHref(matchId, { view: 'tracking', team }),
    title: 'Open Tracking on this frame to fix a player’s track; “Back to clip” brings you back here' }, 'Fix tracking here');
  fixTrackBtn.addEventListener('click', () => { fixTrackBtn.href = editHref(matchId, { view: 'tracking', team, ...trackingHere() }); });
  const MODE_HELP = {
    watch: '',
    line: 'Lines: tap a player to add him to the back line, again for the midfield line, again to take him off.',
    highlight: 'Highlight: tap a player to put a ring and his name on him for the whole clip; tap again to remove it.',
    relink: 'Re-link: a mark lost its player (red / amber)? Tap the player it should be on.',
    lens: 'Magnifier: click a spot (or drag out from it to set the size). Placed on a marked player, it follows him. It shows from this frame for 3 s: drag its bar on the timeline to change that.',
  };
  const modeBtns = {};
  const marksTools = h('div', { class: 'lines-tools', role: 'group', 'aria-label': 'Draw on this clip' },
    h('span', { class: 'section-label' }, 'Draw'),
    ...[['watch', 'Watch'], ['line', 'Lines'], ['highlight', 'Highlight'], ['relink', 'Re-link'], ['lens', 'Magnifier']].map(([k, label]) => {
      modeBtns[k] = h('button', { type: 'button', class: 'btn small' + (k === 'watch' ? ' primary' : ''),
        'aria-pressed': String(k === 'watch'), onclick: () => setMode(k) }, label);
      return modeBtns[k];
    }),
    btn('Pause here', 'Hold this frame in the export (f)', () => addPause()),
    btn('Clear all', 'Remove every line, highlight, pause and magnifier from this clip',
      () => { if (confirm('Remove every line, highlight, pause and magnifier from this clip?')) mark('clear'); }),
    h('div', { class: 'spacer' }), h('span', { class: 'muted', style: 'font-size:12px' }, 'Marks and effects are drawn into the export'));
  const selBar = h('div', { class: 'lines-tools clip-sel', role: 'group', 'aria-label': 'Selected effect', hidden: true });
  const fxLegend = h('div', { class: 'legend' },
    h('span', {}, h('i', { style: `background:${FX_COL.hl}` }), 'Highlight'),
    h('span', {}, h('i', { style: 'background:#6CABDD' }), 'Back line (team colour)'),
    h('span', {}, h('i', { style: `background:${FX_COL.mid}` }), 'Midfield'),
    h('span', {}, h('i', { style: `background:${FX_COL.pause};transform:rotate(45deg);width:8px` }), 'Pause'),
    h('span', {}, h('i', { style: `background:${FX_COL.lens};border-radius:50%;width:10px;height:10px` }), 'Magnifier'),
    h('span', {}, h('i', { style: 'background:repeating-linear-gradient(45deg,#4DA3FF 0 3px,#2A2F36 3px 6px)' }), 'Added time'));

  const exportSummary = h('span', { class: 'muted mono', style: 'font-size:11px' });
  const exportBtn = h('button', { type: 'button', class: 'btn small primary', onclick: async () => {
    const kept = all().filter((c) => c.export.keep).length;
    if (!kept) { toast('Every clip is dropped: tick at least one to export', true); return; }
    try {
      const job = await api('/jobs', { method: 'POST', body: { stage: 'b_clips_export', match_id: matchId, params: { team } } });
      toast(`Export of ${kept} clip${kept === 1 ? '' : 's'} queued: the zip appears on the match page when it's done`);
      location.hash = `#/match/${enc}?job=${job.id}`;
    } catch (e) { toast(e.message, true); }
  } }, 'Export clips (zip)');
  const zipLink = sum.zip_exists
    ? h('a', { class: 'btn small', href: `/api/matches/${enc}/files/event_clips_zip?team=${team}`, download: '' }, 'Download last zip')
    : null;

  view.replaceChildren(h('div', { class: 'cols' },
    h('div', { class: 'col-side lines-side' },
      h('section', { class: 'panel', 'aria-labelledby': 'h-clips' },
        h('div', { class: 'panel-head' }, h('h1', { id: 'h-clips' }, 'Clips'), total, h('div', { class: 'spacer' }), modeSeg('clips'), teamSel),
        list),
      h('section', { class: 'panel' }, h('div', { class: 'panel-body', style: 'display:flex;flex-direction:column;gap:10px' },
        h('div', { style: 'display:flex;align-items:center;gap:8px' }, h('span', { class: 'section-label' }, 'Export'), exportSummary),
        h('div', { style: 'display:flex;align-items:center;gap:8px;flex-wrap:wrap' }, exportBtn, zipLink,
          btn('Re-detect', 'Run Detect clips again (keeps your choices for clips it finds again)', queueDetect)),
        h('div', { class: 'muted', style: 'font-size:12px;line-height:1.4' },
          `Clips for ${sum.team_name}, found from the tracking (the ball is often lost, so some are missed or mislabelled: untick those). `,
          'Export makes one MP4 per kept clip, in folders per heading, in a zip you can drop into PowerPoint.'),
        h('details', {}, h('summary', { class: 'muted', style: 'cursor:pointer' }, 'Controls'),
          h('dl', { class: 'kv', style: 'margin-top:8px' }, KEYS_HELP.flatMap(([k, v]) => [h('dt', {}, k), h('dd', { style: 'font-family:var(--sans)' }, v)])))))),
    h('div', { class: 'col-main' },
      h('section', { class: 'panel' },
        h('div', { class: 'panel-head' }, title, sub, h('div', { class: 'spacer' }), fixTrackBtn),
        h('div', { class: 'panel-body', style: 'display:flex;flex-direction:column;gap:8px' },
          stage, fxc, fxLegend, transport, marksTools, selBar, clipTools, msg)))));

  // ---------- list ----------
  const fmtS = (f0, f1, extra) => `${((f1 - f0 + 1) / FPS + (extra || 0)).toFixed(0)}s`;
  const ALSO = { shot: 'shot', box_entry: 'box entry', pass: 'final-third pass', corner: 'corner', free_kick: 'free kick',
    throw_in: 'throw-in', goal_kick: 'goal kick', penalty: 'penalty' };
  function clipLabel(c) {
    const also = c.also && c.also.length ? `+ ${c.also.map((k) => ALSO[k] || k).join(', ')}` : null;
    return [clipLabel0(c), also].filter(Boolean).join(' · ');
  }
  function clipLabel0(c) {
    if (c.kind === 'pass') return [[c.player_name, c.to_player_name].filter(Boolean).join(' → '), c.entries > 1 ? `${c.entries} entries` : null].filter(Boolean).join(' · ');
    const p = c.published;
    if (p) return [p.type === 'goal' ? 'GOAL' : null, c.player_name, p.outcome && p.type !== 'goal' ? p.outcome : null, `${p.minute} published`]
      .filter(Boolean).join(' · ');
    return c.player_name || '';
  }
  function bulk(keep, group, kind) {
    return async (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      try {
        await api(`/matches/${enc}/clips/export`, { method: 'PUT', body: { team, keep, group, kind } });
        sum = await api(`/matches/${enc}/clips?team=${team}`);
        if (st.clip) st.clip = all().find((c) => c.id === st.clip.id) || st.clip;
        drawList();
        draw();
      } catch (e) { toast(e.message, true); }
    };
  }
  function drawList() {
    const clips = all();
    const kept = clips.filter((c) => c.export.keep);
    total.textContent = `${clips.length} found`;
    const secs = kept.reduce((a, c) => a + (c.export.out - c.export.in + 1) / FPS + (c.pause_s || 0), 0);
    exportSummary.textContent = `${kept.length}/${clips.length} kept · ${Math.floor(secs / 60)}:${String(Math.round(secs % 60)).padStart(2, '0')}`;
    list.replaceChildren(...sum.groups.map((g) => {
      const n = g.kinds.reduce((a, k) => a + k.clips.length, 0);
      const det = h('details', { class: 'clips-group', open: open.has(g.group) || null,
        ontoggle: () => { if (det.open) open.add(g.group); else open.delete(g.group); sessionStorageSet('clips-open', JSON.stringify([...open])); } },
        h('summary', { class: 'clips-head' }, h('span', {}, g.title), h('span', { class: 'muted mono' }, String(n)),
          h('span', { class: 'spacer' }),
          h('button', { type: 'button', class: 'btn tiny', onclick: bulk(true, g.group) }, 'Keep all'),
          h('button', { type: 'button', class: 'btn tiny', onclick: bulk(false, g.group) }, 'Drop all')),
        ...g.kinds.map((k) => h('div', { class: 'clips-kind' },
          h('div', { class: 'clips-subhead' }, h('span', {}, k.title), h('span', { class: 'muted mono' }, String(k.clips.length)),
            k.clips.length && g.kinds.length > 1 ? h('span', { class: 'spacer' }) : null,
            k.clips.length && g.kinds.length > 1 ? h('button', { type: 'button', class: 'btn tiny', onclick: bulk(true, g.group, k.kind) }, 'Keep') : null,
            k.clips.length && g.kinds.length > 1 ? h('button', { type: 'button', class: 'btn tiny', onclick: bulk(false, g.group, k.kind) }, 'Drop') : null),
          k.clips.length ? k.clips.map((c) => h('div', { class: 'lines-row' + (c.export.keep ? '' : ' dropped') },
            h('input', { type: 'checkbox', checked: c.export.keep, 'aria-label': `Keep ${k.title} at ${c.clock}`,
              onchange: (ev) => setExport(c.id, { keep: ev.target.checked }) }),
            h('button', { type: 'button', class: 'job-row', 'aria-current': st.clip && st.clip.id === c.id ? 'true' : null,
              onclick: () => gotoClip(c.id) },
            h('span', { style: 'font-weight:600' }, h('span', { class: 'mono' }, c.clock || `f${c.frame}`),
              h('span', { class: 'dim', style: 'font-weight:400;margin-left:6px' }, fmtS(c.export.in, c.export.out, c.pause_s))),
            h('span', { class: 'sub' }, [clipLabel(c), c.team ? null : 'team unknown', c.n_marks ? `${c.n_marks} mark${c.n_marks === 1 ? '' : 's'}` : null,
              c.n_effects ? `${c.n_effects} effect${c.n_effects === 1 ? '' : 's'}` : null, c.export.trimmed ? 'trimmed' : null].filter(Boolean).join(' · ') || ' '))))
            : h('div', { class: 'muted clips-none' }, 'None found'))));
      return det;
    }));
    const cur = list.querySelector('[aria-current="true"]');
    if (cur) cur.scrollIntoView({ block: 'nearest' });
  }

  // ---------- export ----------
  async function setExport(id, body) {
    try {
      const r = await api(`/matches/${enc}/clips/${encodeURIComponent(id)}/export`, { method: 'PUT', body: { team, ...body } });
      const c = all().find((q) => q.id === id);
      const grew = c && r.end != null && r.end !== c.end;
      if (c) { c.export = r; if (r.end != null) { c.end = r.end; c.added_f = r.added_f; } }
      if (st.clip && st.clip.id === id) st.clip.export = r;
      drawList();
      draw();
      if (grew && st.clip && st.clip.id === id) reloadVideo();  // the clip's preview video is longer / shorter now
    } catch (e) { toast(e.message, true); }
  }
  const curEx = () => (st.clip ? st.clip.export : { in: 0, out: 0 });

  // ---------- navigation ----------
  const idx = () => all().findIndex((c) => st.clip && c.id === st.clip.id);
  function gotoIndex(i) {
    const clips = all();
    if (i >= 0 && i < clips.length) gotoClip(clips[i].id);
  }
  let loadSeq = 0;
  async function gotoClip(id) {
    const c = all().find((q) => q.id === id);
    if (!c) return;
    stopPlay();
    st.clip = c;
    st.detail = null;
    st.sel = null;
    st.centres = {};
    const seq = ++loadSeq;
    const g = sum.groups.find((x) => x.group === c.group);
    if (g && !open.has(g.group)) { open.add(g.group); }
    st.cur = c.export.in;
    history.replaceState(null, '', editHref(matchId, { view: 'clips', team, clip: id }));
    const kind = (g && g.kinds.find((k) => k.kind === c.kind)) || { title: c.kind };
    title.textContent = `${c.published && c.published.type === 'goal' ? 'Goal' : kind.title.replace(/s$/, '')} · ${c.clock || 'f' + c.frame}`;
    describe(c);
    drawList();
    // first frame at once, then the video (made on first use: a few seconds) and the players
    img.hidden = false;
    img.src = `/api/matches/${enc}/frame/${c.export.in}.jpg?w=${IMG_W}`;
    video.hidden = true;
    const clips = all();
    const i = clips.findIndex((q) => q.id === id);
    const nxt = clips.slice(i + 1, i + 3).map((q) => encodeURIComponent(q.id)).join(',');
    video.src = `/api/matches/${enc}/clips/${encodeURIComponent(id)}/video.mp4?end=${c.end}&prefetch=${nxt}`;  // end: a new URL once time is added
    sub.textContent = 'preparing video…';
    draw();
    api(`/matches/${enc}/clips/${encodeURIComponent(id)}`).then((d) => {
      if (seq !== loadSeq) return;
      setDetail(d);
    }).catch((e) => toast(e.message, true));
  }
  function reloadVideo() {
    // after "+5 s": play on from 2 s before the old end, over the time just added
    const c = st.clip, seq = ++loadSeq;
    stopPlay();
    st.cur = Math.max(c.export.in, c.export.out - Math.round(7 * FPS));
    video.hidden = true;
    img.hidden = false;
    img.src = `/api/matches/${enc}/frame/${st.cur}.jpg?w=${IMG_W}`;
    video.src = `/api/matches/${enc}/clips/${encodeURIComponent(c.id)}/video.mp4?end=${c.end}`;
    sub.textContent = 'preparing video…';
    api(`/matches/${enc}/clips/${encodeURIComponent(c.id)}`).then((d) => {
      if (seq !== loadSeq) return;
      setDetail(d);
    }).catch((e) => toast(e.message, true));
  }
  function setDetail(d) {
    st.detail = d;
    d.pauses = d.pauses || [];
    d.lenses = d.lenses || [];
    d.effects = d.effects || EFFECTS0;
    computeCentres();
    draw();
  }
  function describe(c) {
    const how = c.how ? ` · ${HOW[c.how] || c.how}` : '';
    let t = c.kind === 'pass' && c.end_x != null
      ? `Pass from (${c.x}, ${c.y}) to (${c.end_x}, ${c.end_y}) m`
      : (c.how === 'stoppage, players' ? HOW[c.how] : c.x != null ? `Ball at (${c.x}, ${c.y}) m${how}` : how.replace(/^ · /, ''));
    if (c.published) {
      const p = c.published;
      t = [`${p.source || 'Published'}: ${p.minute}`, p.player, p.outcome, p.detail].filter(Boolean).join(' · ')
        + (c.how ? ` · ${HOW[c.how] || c.how}` : ' · matched to a detected moment');
    }
    for (const m of c.merged || []) {
      const p = m.published;
      const who = [m.player_name || (p && p.player), p && p.outcome].filter(Boolean).join(', ');
      t += ` · also ${ALSO[m.kind] || m.kind}${m.clock ? ' ' + m.clock : ''}${who ? ' (' + who + ')' : ''}`;
    }
    msg.textContent = st.mode === 'watch' ? t : MODE_HELP[st.mode];
  }
  video.addEventListener('loadeddata', () => {
    if (!st.clip) return;
    video.hidden = false;
    img.hidden = true;
    seekVideo(st.cur);
    togglePlay();
  });
  video.addEventListener('error', () => { if (st.clip) sub.textContent = 'video failed: showing still frames'; });

  // ---------- playback (the video drives the frame number) ----------
  const frameOfVideo = () => st.clip.start + Math.round(video.currentTime * FPS);
  function seekVideo(f) { video.currentTime = Math.max(0, (f - st.clip.start) / FPS + 0.001); }
  function onFrame() {
    if (!st.clip) return;
    if (st.hold) { draw(); return; }  // holding a paused frame: the video waits
    if (!video.hidden) st.cur = Math.max(st.clip.start, Math.min(st.clip.end, frameOfVideo()));
    if (st.playing && st.detail) {
      const ex = curEx();
      const p = st.detail.pauses.find((q) => q.at > st.prevF && q.at <= st.cur && q.at >= ex.in && q.at <= ex.out);
      if (p) { startHold(p); return; }
      st.prevF = st.cur;
    }
    if (st.playing && st.cur >= curEx().out) { stopPlay(); seek(curEx().out); }
    draw();
  }
  function startHold(p) {
    video.pause();
    st.cur = p.at;
    seekVideo(p.at);
    st.hold = { at: p.at, t0: performance.now(), ms: p.s * 1000 };
    const tick = () => {
      if (!st.hold || st.hold.at !== p.at) return;
      if (performance.now() - st.hold.t0 >= st.hold.ms) {
        st.hold = null;
        st.prevF = p.at;
        if (st.playing) video.play().catch(() => stopPlay());
        draw();
        return;
      }
      draw();
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
  if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
    const cb = () => { onFrame(); video.requestVideoFrameCallback(cb); };
    video.requestVideoFrameCallback(cb);
  } else {
    video.addEventListener('timeupdate', onFrame);
  }
  video.addEventListener('seeked', onFrame);
  video.addEventListener('ended', () => { stopPlay(); onFrame(); });
  function draw() {
    const c = st.clip;
    if (!c) return;
    sub.textContent = `frame ${st.cur} · ${((st.cur - c.start) / FPS).toFixed(1)} s`;
    const ex = c.export;
    keepBox.checked = ex.keep;
    exportInfo.textContent = ex.keep ? `${((ex.out - ex.in + 1) / FPS).toFixed(1)} s${ex.added_f ? ` · +${Math.round(ex.added_f / FPS)} s added` : ''}${ex.trimmed ? ' · trimmed' : ''}` : 'dropped';
    drawLanes();
    drawSel();
    drawOverlay();
    drawLensPicture();
    drawChips();
  }

  // ---------- effects: data ----------
  const EFFECTS0 = { ease_s: 0.5, reveal_s: 0.5, follow_half: 7, follow_lift: 60, min_r: 40, max_r: 400, min_mag: 1.25, max_mag: 4 };
  const E = () => (st.detail && st.detail.effects) || EFFECTS0;
  function laneRows() {
    const d = st.detail;
    if (!d) return [];
    return [...d.slots.map((_, i) => ({ type: 'slot', i })), ...d.pauses.map((_, i) => ({ type: 'pause', i })),
      ...d.lenses.map((_, i) => ({ type: 'lens', i }))];
  }
  const effOf = (r) => (r.type === 'slot' ? st.detail.slots : r.type === 'pause' ? st.detail.pauses : st.detail.lenses)[r.i];
  const sameSel = (r) => st.sel && r && st.sel.type === r.type && st.sel.i === r.i;
  function slotName(i) {
    const d = st.detail, sl = d.slots[i];
    const tid = sl.anchors[0][1];
    return d.names[String(tid)] || (d.chains[i] && d.chains[i].label) || `track ${tid}`;
  }
  function laneLabel(r) {
    const e = effOf(r);
    if (r.type === 'slot') return `${LINE_NAME[e.line]} · ${slotName(r.i)}`;
    if (r.type === 'pause') return `Pause · ${e.s} s`;
    return `Magnifier ${e.mag}×${e.follow != null ? ' · follow' : ''}`;
  }
  function laneColor(r) {
    const e = effOf(r);
    if (r.type === 'slot') return e.line === 'back' ? colorOf(e.anchors[0][1]) : FX_COL[e.line];
    return FX_COL[r.type];
  }
  function spanOf(r) {
    const e = effOf(r), c = st.clip;
    if (r.type === 'pause') return [e.at, e.at];
    if (r.type === 'lens') return [e.from, e.to];
    return [e.from != null ? e.from : c.start, e.to != null ? e.to : c.end];
  }
  function slotOn(sl, f) {
    if ((sl.from != null && f < sl.from) || (sl.to != null && f > sl.to)) return false;
    // a mark that starts on a paused frame appears a moment into the hold, as in the export
    if (st.hold && st.hold.at === f && sl.from === f) return performance.now() - st.hold.t0 >= E().reveal_s * 1000;
    return true;
  }
  // lens maths: the same as tools/clip_marks.py (fit_lens, follow_centres, lens_at)
  function fitLens(cx, cy, r) {
    r = Math.min(Math.max(r, E().min_r), E().max_r, Math.min(W, H) / 2);
    return [Math.min(Math.max(cx, 0), W), Math.min(Math.max(cy, 0), H), r];
  }
  function followCentres(ch, a, b, def) {
    const out = {}, half = E().follow_half, lift = E().follow_lift;
    let last = null;
    for (let f = a; f <= b; f++) {
      let sx = 0, sy = 0, n = 0;
      for (let g = f - half; g <= f + half; g++) {
        const p = ch && ch.pts[g];
        if (p) { sx += p[1]; sy += p[2]; n++; }
      }
      if (n) last = [sx / n, sy / n - lift];
      out[f] = last;
    }
    const first = Object.values(out).find(Boolean) || def;
    for (const f of Object.keys(out)) if (!out[f]) out[f] = first;
    return out;
  }
  function computeCentres() {
    st.centres = {};
    const d = st.detail;
    if (!d) return;
    d.lenses.forEach((z, i) => {
      if (z.follow != null && d.chains[z.follow]) st.centres[i] = followCentres(d.chains[z.follow], z.from, z.to, z.at);
    });
  }
  function lensAt(z, f, centre) {
    if (f < z.from || f > z.to) return null;
    const ease = Math.max(1, Math.min(E().ease_s * FPS, (z.to - z.from) / 2));
    const t = smoothstep(Math.min((f - z.from) / ease, (z.to - f) / ease));
    const [cx, cy, r] = fitLens(...(centre || z.at), z.r);
    return t > 0 ? [cx, cy, r * t, z.mag] : null;
  }
  function lensesAt(f) {
    const d = st.detail;
    if (!d || st.mode === 'lens') return [];  // placing a magnifier: the plain picture, with outlines
    return d.lenses.map((z, i) => lensAt(z, f, st.centres[i] && st.centres[i][f])).filter(Boolean);
  }
  function drawLensPicture() {
    const g = lensCv.getContext('2d');
    g.clearRect(0, 0, W, H);
    const open = lensesAt(st.cur);
    if (!open.length) return;
    const src = !video.hidden && video.readyState >= 2 ? video : img;
    const sw = src.videoWidth || src.naturalWidth;
    if (!sw) return;
    const k = sw / W;  // the preview video is smaller than the real one
    for (const [cx, cy, r, m] of open) {
      g.save();
      g.beginPath();
      g.arc(cx, cy, r, 0, 2 * Math.PI);
      g.clip();
      g.drawImage(src, (cx - r / m) * k, (cy - r / m) * k, ((2 * r) / m) * k, ((2 * r) / m) * k, cx - r, cy - r, 2 * r, 2 * r);
      g.restore();
    }
  }
  function drawChips() {
    const d = st.detail;
    if (st.hold) {
      holdChip.hidden = false;
      holdChip.textContent = `paused · ${Math.max(0, (st.hold.ms - (performance.now() - st.hold.t0)) / 1000).toFixed(1)} s`;
      return;
    }
    const p = d && d.pauses.find((q) => q.at === st.cur);
    holdChip.hidden = !p;
    if (p) holdChip.textContent = `pause here · ${p.s} s`;
  }

  // ---------- effects: saving ----------
  async function saveEffects(body, sel) {
    if (!st.clip || !st.detail) return;
    const id = st.clip.id;
    try {
      const r = await api(`/matches/${enc}/clips/${encodeURIComponent(id)}/marks`, { method: 'POST', body: { action: 'set', ...body } });
      if (!st.clip || st.clip.id !== id || !st.detail) return;
      takeMarks(r);
      if (sel !== undefined) st.sel = sel;
      if (st.sel && !laneRows().some(sameSel)) st.sel = null;
      draw();
    } catch (e) {
      toast(e.message, true);
      api(`/matches/${enc}/clips/${encodeURIComponent(id)}`).then((d) => { if (st.clip && st.clip.id === id) setDetail(d); });
    }
  }
  function takeMarks(r) {
    const d = st.detail;
    d.slots = r.slots;
    if (r.chains) d.chains = r.chains;  // null: only ranges / pauses / magnifiers changed
    if (r.pauses) d.pauses = r.pauses;
    if (r.lenses) d.lenses = r.lenses;
    computeCentres();
    const c = all().find((q) => q.id === st.clip.id);
    for (const x of [st.clip, c]) {
      if (!x) continue;
      x.n_marks = d.slots.length;
      x.n_effects = d.pauses.length + d.lenses.length + d.slots.filter((sl) => sl.from != null).length;
      x.pause_s = d.pauses.filter((p) => p.at >= x.export.in && p.at <= x.export.out).reduce((a, p) => a + p.s, 0);
    }
    drawList();
  }
  function addPause() {
    if (!st.clip || !st.detail) return;
    const d = st.detail;
    const at = st.cur;
    const i = d.pauses.findIndex((p) => p.at === at);
    if (i >= 0) { st.sel = { type: 'pause', i }; draw(); return; }
    const pauses = [...d.pauses, { at, s: 3 }].sort((a, b) => a.at - b.at);
    msg.textContent = 'Pause added: 3 s on this frame. Marks you set to start here appear half a second into it.';
    saveEffects({ pauses }, { type: 'pause', i: pauses.findIndex((p) => p.at === at) });
  }
  function setSelEdge(edge) {
    const r = st.sel;
    if (!r || !st.detail) return;
    const d = st.detail, f = st.cur, c = st.clip;
    if (r.type === 'pause') {
      const pauses = d.pauses.map((p, i) => (i === r.i ? { ...p, at: f } : p));
      saveEffects({ pauses }, null);
      return;
    }
    const [a, b] = spanOf(r);
    let na = a, nb = b;
    if (edge === 'from') { na = f; if (nb <= na) nb = Math.min(c.end, na + Math.round(3 * FPS)); }
    else { nb = f; if (nb <= na) na = Math.max(c.start, nb - Math.round(3 * FPS)); }
    if (r.type === 'slot') saveEffects({ slots: d.slots.map((sl, i) => (i === r.i ? { ...sl, from: na, to: nb } : sl)) });
    else saveEffects({ lenses: d.lenses.map((z, i) => (i === r.i ? { ...z, from: na, to: nb } : z)) });
  }
  function deleteSel() {
    const r = st.sel;
    if (!r || !st.detail) return;
    const d = st.detail;
    if (r.type === 'slot') {
      // magnifiers that followed this mark stop following; later marks move up one
      const lenses = d.lenses.map((z) => ({ ...z, follow: z.follow == null || z.follow === r.i ? null : z.follow > r.i ? z.follow - 1 : z.follow }));
      saveEffects({ slots: d.slots.filter((_, i) => i !== r.i), lenses }, null);
    } else if (r.type === 'pause') saveEffects({ pauses: d.pauses.filter((_, i) => i !== r.i) }, null);
    else saveEffects({ lenses: d.lenses.filter((_, i) => i !== r.i) }, null);
  }

  // ---------- effects: the selected one ----------
  function drawSel() {
    const r = st.sel, d = st.detail;
    if (!r || !d || !laneRows().some(sameSel)) { selBar.hidden = true; selBar.replaceChildren(); return; }
    const e = effOf(r);
    const kids = [h('span', { class: 'section-label', style: `color:${laneColor(r)}` }, laneLabel(r))];
    if (r.type === 'pause') {
      const inp = h('input', { type: 'number', min: 0.2, max: 30, step: 0.5, value: e.s, class: 'mini-select', style: 'width:70px',
        'aria-label': 'Pause length in seconds',
        onchange: () => saveEffects({ pauses: d.pauses.map((p, i) => (i === r.i ? { ...p, s: +inp.value } : p)) }) });
      kids.push(h('span', { class: 'muted mono', style: 'font-size:12px' }, `frame ${e.at}`), inp, h('span', { class: 'muted' }, 's'),
        btn('Move here', 'Move the pause to this frame', () => setSelEdge('from')));
    } else {
      const [a, b] = spanOf(r);
      kids.push(h('span', { class: 'muted mono', style: 'font-size:12px' }, `${((a - st.clip.start) / FPS).toFixed(1)}–${((b - st.clip.start) / FPS).toFixed(1)} s`),
        btn('Starts here {', 'This effect starts at this frame ({)', () => setSelEdge('from')),
        btn('Ends here }', 'This effect ends at this frame (})', () => setSelEdge('to')));
      if (r.type === 'slot' && e.from != null) {
        kids.push(btn('Whole clip', 'Draw this mark for the whole clip again',
          () => saveEffects({ slots: d.slots.map((sl, i) => (i === r.i ? { line: sl.line, anchors: sl.anchors } : sl)) })));
      }
      if (r.type === 'lens') {
        const setLens = (ch) => saveEffects({ lenses: d.lenses.map((z, i) => (i === r.i ? { ...z, ...ch } : z)) });
        const mag = h('select', { class: 'mini-select', 'aria-label': 'Magnification', onchange: () => setLens({ mag: +mag.value }) },
          ...MAGS.map((m) => h('option', { value: m, selected: Math.abs(e.mag - m) < 0.01 || null }, `${m}×`)));
        const fol = h('select', { class: 'mini-select', 'aria-label': 'Magnifier follows',
          onchange: () => setLens({ follow: fol.value === '' ? null : +fol.value }) },
        h('option', { value: '' }, 'Stays put'),
        ...d.slots.map((sl, i) => h('option', { value: i, selected: e.follow === i || null }, `Follows ${LINE_NAME[sl.line].toLowerCase()} · ${slotName(i)}`)));
        kids.push(mag, fol, btn('Move / resize', 'Click or drag on the video to move this magnifier (z)', () => setMode('lens')));
      }
    }
    kids.push(h('div', { class: 'spacer' }), btn('Delete', 'Remove this effect (Delete)', () => deleteSel(), 'danger'));
    selBar.hidden = false;
    selBar.replaceChildren(...kids);
  }

  // ---------- effects timeline ----------
  function laneGeom() {
    const c = st.clip, w = fxc.clientWidth || 700;
    const x0 = LABEL_W, x1 = w - 6, span = Math.max(c.end - c.start, 1);
    return { w, x0, x1, X: (f) => x0 + ((f - c.start) / span) * (x1 - x0),
      F: (x) => Math.round(c.start + ((Math.min(Math.max(x, x0), x1) - x0) / (x1 - x0)) * span) };
  }
  function drawLanes() {
    const c = st.clip;
    if (!c) return;
    const rows = laneRows();
    const height = RULER_H + Math.max(1, rows.length) * ROW_H + 4;
    const dpr = window.devicePixelRatio || 1;
    const { w, x0, x1, X } = laneGeom();
    fxc.style.height = height + 'px';
    fxc.width = Math.round(w * dpr);
    fxc.height = Math.round(height * dpr);
    const g = fxc.getContext('2d');
    g.scale(dpr, dpr);
    g.fillStyle = '#0B0D10';
    g.fillRect(0, 0, w, height);
    // ruler: the clip, the exported part, time added with "+5 s", the moment itself, seconds
    g.fillStyle = '#C9CED6';
    g.font = '600 10px Inter Tight, sans-serif';
    g.fillText('CLIP', 8, 16);
    g.fillStyle = '#2A2F36';
    g.fillRect(x0, 6, x1 - x0, 12);
    g.fillStyle = c.export.keep ? '#4DA3FF' : '#5A6068';
    g.fillRect(X(c.export.in), 6, Math.max(2, X(c.export.out) - X(c.export.in)), 12);
    if (c.added_f) {
      const a = X(c.end - c.added_f), b = X(c.end);
      g.save();
      g.beginPath();
      g.rect(a, 6, b - a, 12);
      g.clip();
      g.strokeStyle = '#0B0D10';
      g.lineWidth = 2;
      for (let x = a - 12; x < b; x += 6) { g.beginPath(); g.moveTo(x, 18); g.lineTo(x + 12, 6); g.stroke(); }
      g.restore();
    }
    g.fillStyle = '#FFD84D';
    g.fillRect(X(c.frame) - 1, 2, 2, 20);
    g.fillStyle = '#858D98';
    g.font = '500 9px JetBrains Mono, monospace';
    const n = Math.floor((c.end - c.start) / FPS);
    const every = n > 40 ? 10 : 5;
    for (let s = 0; s <= n; s++) {
      const x = X(c.start + s * FPS);
      g.fillRect(x, 20, 1, s % every === 0 ? 5 : 3);
      if (s % every === 0 && s) g.fillText(`${s}s`, Math.min(x + 2, w - 24), RULER_H - 1);
    }
    if (!rows.length) {
      g.fillStyle = '#5A6068';
      g.font = '400 11px Inter Tight, sans-serif';
      g.fillText('No marks or effects yet: Lines / Highlight to draw, Pause here (f), Magnifier (z)', x0, RULER_H + 14);
    }
    rows.forEach((r, k) => {
      const y = RULER_H + k * ROW_H;
      const sel = sameSel(r);
      if (sel) { g.fillStyle = '#20242A'; g.fillRect(0, y, w, ROW_H); }
      g.fillStyle = sel ? '#FFFFFF' : '#C9CED6';
      g.font = (sel ? '600 ' : '400 ') + '11px Inter Tight, sans-serif';
      g.fillText(laneLabel(r).slice(0, 24), 8, y + 14);
      g.fillStyle = '#1A1D22';
      g.fillRect(x0, y + 3, x1 - x0, ROW_H - 6);
      const col = laneColor(r);
      const [a, b] = spanOf(r);
      if (r.type === 'pause') {
        g.save();
        g.translate(X(a), y + ROW_H / 2);
        g.rotate(Math.PI / 4);
        g.fillStyle = col;
        g.fillRect(-5, -5, 10, 10);
        g.restore();
        return;
      }
      g.fillStyle = col;
      g.globalAlpha = r.type === 'slot' && effOf(r).from == null ? 0.55 : 0.9;  // whole clip: fainter
      g.fillRect(X(a), y + 4, Math.max(3, X(b) - X(a)), ROW_H - 8);
      g.globalAlpha = 1;
      if (sel) {  // drag handles
        g.fillStyle = '#FFFFFF';
        g.fillRect(X(a) - 1, y + 2, 3, ROW_H - 4);
        g.fillRect(X(b) - 2, y + 2, 3, ROW_H - 4);
      }
      if (r.type === 'lens') {  // opening / closing
        const e = Math.min(E().ease_s * FPS, (b - a) / 2);
        g.fillStyle = 'rgba(11,13,16,0.45)';
        g.fillRect(X(a), y + 4, X(a + e) - X(a), ROW_H - 8);
        g.fillRect(X(b - e), y + 4, X(b) - X(b - e), ROW_H - 8);
      }
    });
    g.fillStyle = '#FFFFFF';
    g.fillRect(X(st.cur) - 1, 0, 2, height);
  }
  function laneHit(ev) {
    const rc = fxc.getBoundingClientRect();
    const x = ev.clientX - rc.left, y = ev.clientY - rc.top;
    const rows = laneRows();
    const k = Math.floor((y - RULER_H) / ROW_H);
    return { x, y, r: y >= RULER_H && k >= 0 && k < rows.length ? rows[k] : null };
  }
  function grabOf(r, x) {
    const { X } = laneGeom();
    const [a, b] = spanOf(r);
    if (r.type === 'pause') return Math.abs(x - X(a)) < 9 ? 'at' : null;
    if (Math.abs(x - X(a)) < 7) return 'from';
    if (Math.abs(x - X(b)) < 7) return 'to';
    return x > X(a) && x < X(b) ? 'move' : null;
  }
  let ldrag = null;
  fxc.addEventListener('pointerdown', (ev) => {
    if (!st.clip) return;
    const { x, r } = laneHit(ev);
    const { F } = laneGeom();
    stopPlay();
    if (r) {
      st.sel = r;
      if (x < LABEL_W) { draw(); return; }
      const kind = grabOf(r, x);
      if (kind) {
        const [a, b] = spanOf(r);
        ldrag = { kind, r, f0: F(x), a, b, moved: false };
        fxc.setPointerCapture(ev.pointerId);
        draw();
        return;
      }
    }
    if (x >= LABEL_W) {
      seek(F(x));
      ldrag = { kind: 'seek' };
      fxc.setPointerCapture(ev.pointerId);
    }
  });
  fxc.addEventListener('pointermove', (ev) => {
    const { x, r } = laneHit(ev);
    if (!ldrag) {
      const k = r && x >= LABEL_W ? grabOf(r, x) : null;
      fxc.style.cursor = k === 'from' || k === 'to' || k === 'at' ? 'ew-resize' : k === 'move' ? 'grab' : 'pointer';
      return;
    }
    const { F } = laneGeom();
    const f = F(x), c = st.clip;
    if (ldrag.kind === 'seek') { seek(f); return; }
    const e = effOf(ldrag.r);
    const { a, b } = ldrag;
    if (ldrag.kind === 'at') e.at = f;
    else {
      let na = a, nb = b;
      if (ldrag.kind === 'from') na = Math.min(f, b - 2);
      else if (ldrag.kind === 'to') nb = Math.max(f, a + 2);
      else {
        const len = b - a;
        na = Math.min(Math.max(a + f - ldrag.f0, c.start), c.end - len);
        nb = na + len;
      }
      e.from = na;
      e.to = nb;
    }
    ldrag.moved = true;
    if (ldrag.r.type === 'lens') computeCentres();
    seek(ldrag.kind === 'to' ? e.to : ldrag.kind === 'at' ? e.at : e.from);
  });
  const endDrag = () => {
    const dr = ldrag;
    ldrag = null;
    if (!dr || !dr.moved || !st.detail) return;
    const d = st.detail;
    if (dr.r.type === 'slot') saveEffects({ slots: d.slots });
    else if (dr.r.type === 'pause') saveEffects({ pauses: d.pauses }, null);
    else saveEffects({ lenses: d.lenses });
  };
  fxc.addEventListener('pointerup', endDrag);
  fxc.addEventListener('pointercancel', endDrag);
  new ResizeObserver(() => drawLanes()).observe(fxc);
  function seek(f) {
    if (!st.clip) return;
    st.cur = Math.max(st.clip.start, Math.min(st.clip.end, Math.round(f)));
    if (!video.hidden) seekVideo(st.cur);
    else img.src = `/api/matches/${enc}/frame/${st.cur}.jpg?w=${IMG_W}`;
    draw();
  }
  function step(n) { stopPlay(); seek(st.cur + n); }
  function stopPlay() {
    st.playing = false;
    st.hold = null;
    if (!video.paused) video.pause();
    playBtn.textContent = '▶';
    playBtn.setAttribute('aria-label', 'Play (k)');
  }
  function togglePlay() {
    if (st.playing) { stopPlay(); return; }
    if (!st.clip || video.hidden) return;
    if (st.cur >= curEx().out) seek(curEx().in);
    st.playing = true;
    st.prevF = st.cur - 1;  // a pause on this very frame holds too
    video.play().catch(() => stopPlay());
    playBtn.textContent = '❚❚';
    playBtn.setAttribute('aria-label', 'Pause (k)');
  }

  // ---------- marks: lines and highlights ----------
  function setMode(mode) {
    st.mode = mode;
    for (const [k, b] of Object.entries(modeBtns)) {
      b.setAttribute('aria-pressed', String(k === mode));
      b.classList.toggle('primary', k === mode);
    }
    if (mode !== 'watch') stopPlay();
    overlay.style.cursor = mode === 'watch' ? 'default' : 'crosshair';
    if (st.clip) describe(st.clip);
    draw();
  }
  const colorOf = (tid) => {
    const team = st.detail && st.detail.teams[String(tid)];
    const cols = (st.detail && st.detail.colors) || {};
    return cols[team] || (team === 'team_b' ? '#F0F0F0' : '#6CABDD');
  };
  function drawOverlay() {
    overlay.replaceChildren();
    const d = st.detail;
    if (!d || !st.clip) return;
    const f = st.cur;
    const marks = svg('g', {});
    overlay.append(marks);
    drawMarks(marks, d, f);
    const open = lensesAt(f);
    if (open.length) {  // the marks under a lens are shown bigger in it, as the export does
      const defs = svg('defs', {});
      const mask = svg('mask', { id: 'lens-mask' });
      mask.append(svg('rect', { x: 0, y: 0, width: W, height: H, fill: 'white' }));
      open.forEach(([cx, cy, r, m], i) => {
        mask.append(svg('circle', { cx, cy, r, fill: 'black' }));
        const cp = svg('clipPath', { id: `lens-clip-${i}` });
        cp.append(svg('circle', { cx, cy, r }));
        defs.append(cp);
        const inner = svg('g', { 'clip-path': `url(#lens-clip-${i})` });
        const big = marks.cloneNode(true);
        big.setAttribute('transform', `translate(${cx} ${cy}) scale(${m}) translate(${-cx} ${-cy})`);
        inner.append(big);
        overlay.append(inner,
          svg('circle', { cx, cy, r: r + 2, fill: 'none', stroke: '#141414', 'stroke-width': 5 }),
          svg('circle', { cx, cy, r, fill: 'none', stroke: '#FFFFFF', 'stroke-width': 3 }));
      });
      defs.append(mask);
      overlay.prepend(defs);
      marks.setAttribute('mask', 'url(#lens-mask)');
    }
    if (st.mode === 'lens') {
      d.lenses.forEach((z, i) => {  // each magnifier's circle (where it is on this frame, when it follows a player)
        const c = st.centres[i] && st.centres[i][Math.min(Math.max(f, z.from), z.to)];
        const [cx, cy, r] = fitLens(...(c || z.at), z.r);
        const sel = sameSel({ type: 'lens', i }), live = f >= z.from && f <= z.to;
        overlay.append(svg('circle', { cx, cy, r, fill: 'none', stroke: FX_COL.lens, 'stroke-width': sel ? 3 : 2,
          'stroke-dasharray': live ? null : '8 6', opacity: sel || live ? 1 : 0.5 }));
      });
      if (st.ldrag) {
        const [cx, cy, r] = st.ldrag.lens;
        overlay.append(svg('circle', { cx, cy, r, fill: 'rgba(63,193,201,0.12)', stroke: '#FFFFFF', 'stroke-width': 2, 'stroke-dasharray': '6 4' }));
      }
    }
  }
  function drawMarks(overlay, d, f) {
    if (st.mode !== 'watch') {
      for (const [tid, x1, y1, x2, y2] of d.rows[f] || []) {
        overlay.append(svg('rect', { x: x1, y: y1, width: x2 - x1, height: y2 - y1, class: 'ov-box' }));
      }
    }
    const lines = {};
    d.chains.forEach((ch, i) => {
      const p = ch.pts[f];
      if (!p) return;
      const slot = d.slots[i];
      const on = !slot || slotOn(slot, f);
      if (!on && st.mode === 'watch') return;  // off on this frame: drawn faint only while editing
      const op = on ? 1 : 0.25;
      const [tid, fx, fy, py, code] = p;
      const dashed = code === 'f' || code === 'a';
      if (ch.line === 'hl') {
        overlay.append(svg('ellipse', { cx: fx, cy: fy, rx: 24, ry: 9, fill: 'none', stroke: '#FFD84D', 'stroke-width': 3, 'stroke-dasharray': dashed ? '6 4' : null, opacity: op }));
        if (ch.label) {
          const t = svg('text', { x: fx, y: fy - 95, class: 'ov-label', fill: '#FFD84D', opacity: op });
          t.textContent = ch.label;
          overlay.append(t);
        }
        return;
      }
      const col = ch.line === 'back' ? colorOf(slot ? slot.anchors[0][1] : tid) : '#FFFFFF';
      overlay.append(svg('ellipse', { cx: fx, cy: fy, rx: 16, ry: 6, fill: 'none', stroke: col, 'stroke-width': dashed ? 1.5 : 2.5, opacity: op }));
      const key = ch.line + col + (on ? '' : '-off');
      (lines[key] = lines[key] || { col, op, pts: [] }).pts.push([py, fx, fy]);
    });
    for (const { col, op, pts } of Object.values(lines)) {
      if (pts.length < 2) continue;
      pts.sort((a, b) => a[0] - b[0]);
      overlay.append(svg('polyline', { points: pts.map(([, x, y]) => `${x},${y}`).join(' '), fill: 'none', stroke: col, 'stroke-width': 4, 'stroke-linejoin': 'round', opacity: 0.9 * op }));
    }
  }
  function hitTest(x, y) {
    const rows = (st.detail && st.detail.rows[st.cur]) || [];
    let best = null, bd = 1e9;
    for (const r of rows) {
      const [tid, x1, y1, x2, y2, fx, fy] = r;
      const inside = x >= x1 - 6 && x <= x2 + 6 && y >= y1 - 6 && y <= y2 + 10;
      const d = Math.hypot(x - fx, y - fy) - (inside ? 1000 : 0);
      if (d < bd) { bd = d; best = tid; }
    }
    return bd < 60 ? best : null;
  }
  const toVideo = (ev) => {
    const r = overlay.getBoundingClientRect();
    return [((ev.clientX - r.left) / r.width) * W, ((ev.clientY - r.top) / r.height) * H];
  };
  function markedPlayerAt(x, y, reach) {
    // the marked player (line or highlight) whose body is nearest (x, y) on this frame, within reach
    const d = st.detail, f = st.cur, lift = E().follow_lift;
    let best = null;
    d.chains.forEach((ch, i) => {
      const p = ch.pts[f];
      if (!p || !d.slots[i]) return;
      const dist = Math.min(Math.hypot(p[1] - x, p[2] - lift - y), Math.hypot(p[1] - x, p[2] - y));
      if (dist <= reach && (!best || dist < best.dist)) best = { i, dist, at: [Math.round(p[1] * 10) / 10, Math.round((p[2] - lift) * 10) / 10], name: slotName(i) };
    });
    return best;
  }
  overlay.addEventListener('pointerdown', (ev) => {
    if (st.mode !== 'lens' || !st.detail) return;
    const p = toVideo(ev);
    st.ldrag = { a: p, lens: fitLens(p[0], p[1], LENS_R), moved: false };
    overlay.setPointerCapture(ev.pointerId);
    drawOverlay();
  });
  overlay.addEventListener('pointermove', (ev) => {
    if (!st.ldrag) return;
    const p = toVideo(ev), a = st.ldrag.a;
    const r = Math.hypot(p[0] - a[0], p[1] - a[1]);
    if (r > 20) { st.ldrag.lens = fitLens(a[0], a[1], r); st.ldrag.moved = true; }
    drawOverlay();
  });
  overlay.addEventListener('pointerup', () => {
    const ld = st.ldrag;
    st.ldrag = null;
    if (!ld) return;
    st.swallowClick = true;  // the click that ends this isn't a tap on the video
    const d = st.detail, c = st.clip, ex = c.export;
    const [cx, cy, r] = ld.lens.map((v) => Math.round(v * 10) / 10);
    // placed on a marked player: it follows him (centred on his body, as the export does)
    const fol = markedPlayerAt(cx, cy, Math.max(r * 0.8, 70));
    const at = fol ? fol.at : [cx, cy];
    const who = fol ? `, following ${fol.name}` : '';
    const hint = fol ? '' : ' To make one follow a player, put a Lines or Highlight mark on him and place it on him.';
    if (st.sel && st.sel.type === 'lens' && d.lenses[st.sel.i]) {  // move / resize the selected one
      const i = st.sel.i;
      msg.textContent = `Magnifier moved${who}.` + hint;
      saveEffects({ lenses: d.lenses.map((z, j) => (j === i ? { ...z, at, r: ld.moved ? r : z.r, follow: fol ? fol.i : null } : z)) });
    } else {
      // fully open on this frame (it opens over ease_s just before), on for 3 s
      let a = Math.max(ex.in, st.cur - Math.round(E().ease_s * FPS)), b = Math.min(ex.out, a + Math.round(3 * FPS));
      if (b - a < FPS) a = Math.max(ex.in, b - Math.round(3 * FPS));
      const lenses = [...d.lenses, { from: a, to: b, at, r, mag: 2, follow: fol ? fol.i : null }];
      msg.textContent = `Magnifier added (2×${who}): ${((b - a) / FPS).toFixed(1)} s from here. Drag its bar on the timeline to change when; set how big it magnifies below.` + hint;
      saveEffects({ lenses }, null).then(() => {
        const i = st.detail ? st.detail.lenses.findIndex((z) => z.from === a && z.to === b && z.at[0] === at[0]) : -1;
        if (i >= 0) { st.sel = { type: 'lens', i }; draw(); }
      });
    }
    setMode('watch');
  });
  overlay.addEventListener('click', (ev) => {
    if (st.swallowClick) { st.swallowClick = false; return; }
    if (st.mode === 'lens') return;
    if (st.mode === 'watch' || !st.detail) { togglePlay(); return; }
    const r = overlay.getBoundingClientRect();
    const x = ((ev.clientX - r.left) / r.width) * W, y = ((ev.clientY - r.top) / r.height) * H;
    const tid = hitTest(x, y);
    if (tid == null) { msg.textContent = 'No player there on this frame'; return; }
    mark(st.mode, st.cur, tid);
  });
  async function mark(action, frame, tid) {
    if (!st.clip) return;
    const id = st.clip.id;
    try {
      const r = await api(`/matches/${enc}/clips/${encodeURIComponent(id)}/marks`, { method: 'POST', body: { action, frame, tid } });
      if (!st.clip || st.clip.id !== id || !st.detail) return;
      takeMarks(r);
      if (action === 'clear') st.sel = null;
      if (st.sel && !laneRows().some(sameSel)) st.sel = null;
      if (r.msg) msg.textContent = r.msg;
      draw();
    } catch (e) { toast(e.message, true); }
  }

  // ---------- keys ----------
  function onKey(ev) {
    if (ev.target.closest && ev.target.closest('input, select, textarea')) return;
    if (!st.clip) return;
    const k = ev.key;
    const acts = {
      k: () => togglePlay(), a: () => step(-FPS / 2), d: () => step(FPS / 2), A: () => step(-2 * FPS), D: () => step(2 * FPS),
      ',': () => step(-1), '.': () => step(1), '[': () => setExport(st.clip.id, { trim_in: st.cur }),
      ']': () => setExport(st.clip.id, { trim_out: st.cur }), '+': () => setExport(st.clip.id, { add_s: 5 }), '=': () => setExport(st.clip.id, { add_s: 5 }), e: () => setExport(st.clip.id, { keep: !st.clip.export.keep }),
      m: async () => { const i = idx(); await setExport(st.clip.id, { keep: false }); gotoIndex(i + 1); },
      n: () => gotoIndex(idx() + 1), p: () => gotoIndex(idx() - 1),
      w: () => setMode('watch'), l: () => setMode('line'), h: () => setMode('highlight'),
      f: () => addPause(), z: () => setMode(st.mode === 'lens' ? 'watch' : 'lens'),
      '{': () => setSelEdge('from'), '}': () => setSelEdge('to'),
      Delete: () => deleteSel(), Backspace: () => deleteSel(),
      Escape: () => { st.sel = null; st.ldrag = null; if (st.mode !== 'watch') setMode('watch'); else draw(); },
    };
    if (acts[k]) { ev.preventDefault(); acts[k](); }
  }
  document.addEventListener('keydown', onKey);
  onLeave(() => { stopPlay(); video.removeAttribute('src'); video.load(); document.removeEventListener('keydown', onKey); });

  drawList();
  const want = params.get('clip');
  const first = (want && all().find((c) => c.id === want)) || null;
  if (first) gotoClip(first.id);
  else msg.textContent = all().length ? 'Pick a clip from the list.' : 'No clips found for this team.';
}

function sessionStorageGet(k) { try { return sessionStorage.getItem(k); } catch (e) { return null; } }
function sessionStorageSet(k, v) { try { sessionStorage.setItem(k, v); } catch (e) { /* private mode */ } }
