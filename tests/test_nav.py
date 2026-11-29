"""Top-bar structure: Lines + Tracking are modes of one Edit tab (Clips by default),
Jobs opens from the activity chip, Library's match list lives on the match page, and
the unbuilt Review / Sorter / Matrix / Present placeholders are out of the top bar."""
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"


def _js(name):
    return (STATIC / name).read_text(encoding="utf-8")


def test_top_bar_tabs():
    js = _js("app.js")
    block = re.search(r"const TABS = \[(.*?)\];", js, re.S).group(1)
    assert re.findall(r"id: '(\w+)'", block) == ["matches", "edit", "code", "players", "library"]
    assert "issue:" not in block  # no placeholder tabs


def test_old_links_still_route():
    app = _js("app.js")
    assert "legacyEditHash(parts, params)" in app
    assert "parts[0] === 'edit'" in app and "parts[0] === 'jobs'" in app
    assert "parts[1] === 'matches'" in app  # #/library/matches -> match page
    edit = _js("edit.js")
    assert "parts[0] !== 'lines' && parts[0] !== 'tracking'" in edit


def test_edit_modes_default_to_clips():
    edit = _js("edit.js")
    assert "EDIT_VIEWS = ['clips', 'phases', 'tracking']" in edit
    assert ": 'clips';" in edit  # an unknown or missing view opens Clips
    for f in ("lines.js", "clips.js", "tracking.js", "app.js"):
        assert "#/lines/" not in _js(f).replace("#/lines/… and", "")
        assert "'#/tracking/'" not in _js(f)


def test_clips_and_phases_link_to_tracking_and_back():
    clips, lines, trk = _js("clips.js"), _js("lines.js"), _js("tracking.js")
    assert "'Fix tracking here'" in clips and "back: 'clips:' + st.clip.id" in clips
    assert "'phases:' + st.phaseStart" in lines
    assert "Back to clip" in trk and "Back to phase" in trk


def test_match_details_moved_from_library_to_match_page():
    lib, app = _js("library.js"), _js("app.js")
    assert "export async function matchDetails" in lib
    assert "drawMatches" not in lib
    assert "matchDetails(detailsPanel, matchId" in app
