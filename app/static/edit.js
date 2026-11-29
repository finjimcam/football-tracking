// Edit tab: everything that edits the match video, one tab with three modes.
//   Clips    (default) set pieces, chances, final-third passes, effects  -> clips.js
//   Phases   back / midfield lines per out-of-possession phase            -> lines.js
//   Tracking fix player tracks by hand                                     -> tracking.js
// Route: #/edit/<match_id>?view=clips|phases|tracking&team=team_a|team_b
// Tracking takes &f=<frame> to open on a frame, and &back=<clips:id | phases:start>
// to show a "Back to …" button that returns to the clip or phase you came from.
// The old #/lines/… and #/tracking/… links still work (app.js redirects them).

export const EDIT_VIEWS = ['clips', 'phases', 'tracking'];

// #/edit/<id>?… ; leaves out empty values and the default view
export function editHref(matchId, q = {}) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(q)) {
    if (v == null || v === '' || (k === 'view' && v === 'clips')) continue;
    p.set(k, String(v));
  }
  const s = p.toString();
  return `#/edit/${encodeURIComponent(matchId)}${s ? '?' + s : ''}`;
}

// The Clips | Phases | Tracking switch. `trackingQuery` (optional) is called on
// click so the Tracking link opens on the frame on screen, with a way back.
export function editModes(h, matchId, team, cur, trackingQuery) {
  const link = (v, label) => {
    const a = h('a', { class: 'btn small', href: editHref(matchId, { view: v, team }), 'aria-pressed': String(cur === v) }, label);
    if (v === 'tracking' && trackingQuery) {
      a.addEventListener('click', () => { a.href = editHref(matchId, { view: 'tracking', team, ...trackingQuery() }); });
    }
    return a;
  };
  return h('div', { class: 'seg', role: 'group', 'aria-label': 'Edit mode' },
    link('clips', 'Clips'), link('phases', 'Phases'), link('tracking', 'Tracking'));
}

// Rewrites an old #/lines/… or #/tracking/… hash to the #/edit/… one (or null).
export function legacyEditHash(parts, params) {
  if (parts[0] !== 'lines' && parts[0] !== 'tracking') return null;
  if (!parts[1]) return '#/edit';
  const q = Object.fromEntries(params);
  if (parts[0] === 'tracking') q.view = 'tracking';
  else q.view = q.view === 'clips' ? 'clips' : 'phases';
  return editHref(parts[1], q);
}

export async function viewEdit(view, parts, params, ui) {
  const { h, api, renderTabs, setCrumb, pill } = ui;
  renderTabs('edit');
  const matchId = parts[1];

  if (!matchId) {
    setCrumb(null);
    const data = await api('/matches');
    const ok = data.matches.filter((m) => m.pipeline === 'broadcast');
    view.replaceChildren(h('section', { class: 'panel' },
      h('div', { class: 'panel-head' }, h('h1', {}, 'Edit'), h('span', { class: 'muted' }, 'Pick a match: clips, phase lines and tracking fixes')),
      ok.length ? h('div', {}, ok.map((m) => h('a', { class: 'match-row', href: editHref(m.match_id) },
        h('div', { class: 'match-title' }, `${m.team_a_name} v ${m.team_b_name}`),
        m.artifacts.possession.exists ? pill('ready', 'ready') : pill('blocked', 'needs tracking'))))
        : h('div', { class: 'empty' }, 'No broadcast matches yet. Ingest a video that has a config/<id>_match.json, then run its pipeline down to "Compute possession".')));
    return;
  }

  const mode = EDIT_VIEWS.includes(params.get('view')) ? params.get('view') : 'clips';
  if (mode === 'tracking') {
    const { viewTracking } = await import('./tracking.js');
    await viewTracking(view, parts, params, ui);
  } else {
    const { viewLines } = await import('./lines.js');
    const p = new URLSearchParams(params);
    p.set('view', mode);
    await viewLines(view, parts, p, ui);
  }
}
