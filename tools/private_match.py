"""Work on a match that must stay private, entirely outside this repo.

The tools read and write .tmp/, config/ and outputs/ in the folder they are run
from. For a private match that folder is a private workspace (readable only by
its owner), so nothing about the match is ever written to the public repo.

Usage:
    python tools/private_match.py init  --root DIR                  make the workspace
    python tools/private_match.py new   --root DIR --video match01.mp4   set-up file from the template
    python tools/private_match.py check --root DIR --match-id ID    is the set-up file complete?
    python tools/private_match.py run   --root DIR --match-id ID ingest_video.py -- --video videos/match01.mp4

`run` refuses until `check` passes, which includes club and parent permission.
Name the video neutrally (match01.mp4): its name becomes the match id.
See workflows/private_match.md.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from _common import compute_match_id, read_json, write_json
from private_guard import read_terms, term_hits

TOOLS = Path(__file__).resolve().parent
TEMPLATE = TOOLS.parent / "config" / "templates" / "private_match.json"
FOLDERS = ("videos", ".tmp", "config", "outputs", "runs")
# The match report's own steps. Not here: labellerr_annotate.py (uploads footage)
# and serve_app.py (works on the repo's folders).
ALLOWED = tuple(f"{name}.py" for name in (
    "ingest_video", "run_tracking", "stitch_tracks", "assign_teams", "calibrate_pitch", "estimate_camera_motion",
    "label_roster", "retrack_manual", "assign_identities", "render_tracking_video", "compute_possession", "compute_positions",
    "compute_physical", "export_stats", "build_report"))
TERMS = "private-terms.txt"
TERMS_HELP = """# Names that must never reach the public repo: one per line.
# Club and its short names, opponents, venue, every player and coach.
# Add a surname on its own too if it is unusual enough not to block ordinary words.
"""


def private_root(root, must_exist=True):
    """The workspace folder, refused if it is in a git repo or open to other users."""
    root = Path(root).expanduser().resolve()
    for d in (root, *root.parents):
        if (d / ".git").exists():
            raise SystemExit(f"{root} is inside a git repo; use a folder outside it")
    if must_exist and not (root / TERMS).exists():
        raise SystemExit(f"{root} isn't a private workspace yet; run init first")
    if root.exists() and root.stat().st_mode & 0o077:
        raise SystemExit(f"{root} is open to other users; run: chmod 700 {root}")
    return root


def init(root):
    root = private_root(root, must_exist=False)
    root.mkdir(parents=True, exist_ok=True)
    for name in FOLDERS:
        (root / name).mkdir(exist_ok=True)
    terms = root / TERMS
    if not terms.exists():
        terms.write_text(TERMS_HELP, encoding="utf-8")
    print(f"Workspace ready: {root}\nNext: add the names to {terms}, then\n"
          f"  python tools/private_guard.py install --terms {terms}")


def new(root, video):
    root = private_root(root)
    video = (root / "videos" / video).resolve()
    if not video.is_relative_to(root / "videos") or not video.is_file():
        raise SystemExit("Put the video in the workspace's videos/ folder and give its file name")
    if term_hits(video.stem, read_terms(root / TERMS)):
        raise SystemExit("The video's file name contains a private name; rename it to something like match01.mp4")
    match_id = compute_match_id(video)
    out = root / "config" / f"{match_id}_match.json"
    if out.exists():
        raise SystemExit(f"{out} already exists; edit it instead")
    write_json(out, read_json(TEMPLATE))
    print(f"match_id: {match_id}\nFill in {out}, then run check")


def problems(root, match_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", match_id):
        return ["that isn't a match id"]
    path = root / "config" / f"{match_id}_match.json"
    if not path.exists():
        return [f"no set-up file at {path}; run new first"]
    try:
        cfg = read_json(path)
    except json.JSONDecodeError as e:
        return [f"the set-up file isn't valid JSON (line {e.lineno})"]
    out = []
    if cfg.get("private") is not True:
        out.append('"private" must stay true')
    terms = read_terms(root / TERMS)
    if not terms:
        out.append(f"{TERMS} is empty: add the names first")
    for key in ("team_a_name", "team_b_name"):
        name = str(cfg.get(key) or "").strip()
        if not name:
            out.append(f"{key} is empty")
        elif terms and not term_hits(name, terms):
            out.append(f"{key} isn't covered by {TERMS}")
    if not re.match(r"\d{4}-\d{2}-\d{2}", str(cfg.get("kickoff") or "")):
        out.append("kickoff needs a date, such as 2027-01-16T11:00")
    for key, low, high in (("pitch_length", 40, 120), ("pitch_width", 25, 90)):
        if not isinstance(cfg.get(key), (int, float)) or not low <= cfg[key] <= high:
            out.append(f"{key} should be {low}-{high} metres")
    permission = cfg.get("permission") or {}
    for who in ("club", "parents"):
        if permission.get(who) is not True:
            out.append(f"{who} permission isn't confirmed")
    if not permission.get("confirmed_by") or not permission.get("date"):
        out.append("permission needs confirmed_by and date")
    return out


def option_values(rest, option):
    """Values given for an option, including argparse's short forms (--vid for --video)."""
    values = []
    for i, arg in enumerate(rest):
        name, eq, value = arg.partition("=")
        if len(name) > 2 and option.startswith(name):
            values.append(value if eq else rest[i + 1] if i + 1 < len(rest) else "")
    return values


def argument_problem(root, match_id, rest):
    """The permission belongs to one match, so the tool may only touch that one, inside the workspace."""
    ids, videos = option_values(rest, "--match-id"), option_values(rest, "--video")
    if not ids and not videos:
        return "give the tool its --match-id or --video"
    if any(i != match_id for i in ids):
        return "the tool's --match-id isn't the match that was checked"
    for arg in rest:
        value = arg.partition("=")[2] if arg.startswith("--") else arg
        try:
            inside = (root / value).resolve().is_relative_to(root)
        except (OSError, ValueError):
            inside = False
        if not inside:
            return "every path must be inside the workspace"
    for v in videos:
        path = root / v
        if not path.is_file() or compute_match_id(path) != match_id:
            return "the tool's --video isn't the match that was checked"
    return None


def run(root, match_id, tool, rest):
    found = problems(root, match_id)
    if found:
        raise SystemExit("Not ready:\n  " + "\n  ".join(found))
    if tool not in ALLOWED:
        raise SystemExit(f"{tool} can't be used on a private match. Allowed: {', '.join(ALLOWED)}")
    why = argument_problem(root, match_id, rest)
    if why:
        raise SystemExit(f"Refused: {why}")
    return subprocess.run([sys.executable, str(TOOLS / tool), *rest], cwd=root).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cmds = {name: sub.add_parser(name) for name in ("init", "new", "check", "run")}
    for p in cmds.values():
        p.add_argument("--root", required=True, help="Private workspace, outside any git repo")
    cmds["new"].add_argument("--video", required=True, help="File name inside the workspace's videos/")
    for name in ("check", "run"):
        cmds[name].add_argument("--match-id", required=True)
    cmds["run"].add_argument("tool", help="Script in tools/, e.g. run_tracking.py")
    cmds["run"].add_argument("rest", nargs="*", help="The tool's own arguments, after --")
    args = parser.parse_args()

    os.umask(0o077)
    if args.command == "init":
        return init(args.root)
    root = private_root(args.root)
    if args.command == "new":
        return new(root, args.video)
    if args.command == "check":
        found = problems(root, args.match_id)
        print("Not ready:\n  " + "\n  ".join(found) if found else "Ready")
        raise SystemExit(1 if found else 0)
    raise SystemExit(run(root, args.match_id, args.tool, args.rest))


if __name__ == "__main__":
    main()
