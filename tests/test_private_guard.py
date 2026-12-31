"""Private match guard and workspace. Every name here is made up."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import private_guard as guard
import private_match

TOOLS = Path(guard.__file__).resolve().parent
REPO = TOOLS.parent
PUBLIC = guard.PUBLIC_MATCHES[0]


def sh(cwd, *args, stdin=None):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, input=stdin)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A clone with the guard installed, a bare remote, and a made-up word list."""
    for k in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(k)
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "test@example.com")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    terms = tmp_path / "terms.txt"
    terms.write_text("# made up\nZorbury Rovers\nZébédée Quillfeather\nZRFC  # short\n", encoding="utf-8")
    sh(tmp_path, "git", "init", "-q", "--bare", "remote.git")
    r = tmp_path / "clone"
    sh(tmp_path, "git", "init", "-q", "-b", "master", "clone")
    sh(r, "git", "remote", "add", "origin", str(tmp_path / "remote.git"))
    done = sh(r, sys.executable, str(TOOLS / "private_guard.py"), "install", "--terms", str(terms))
    assert done.returncode == 0, done.stderr
    return r


def commit(repo, path, text="hello\n", message="Add a file", verify=True):
    f = repo / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8")
    sh(repo, "git", "add", "-f", "--", path)
    return sh(repo, "git", "commit", "-q", "-m", message, *([] if verify else ["--no-verify"]))


@pytest.mark.parametrize("path,text", [
    ("notes.md", "Report for Zorbury Rovers\n"),
    ("notes.md", "ZORBURY-ROVERS u15\n"),
    ("notes.md", "x = 'zorburyRoversReport'\n"),
    ("notes.md", "Zebedee Quillfeather, 7\n"),
    ("notes.md", "zrfc_match\n"),
    ("tools/zorbury_rovers.py", "x = 1\n"),
    ("config/Zorbury_Rovers_match.json", "{}\n"),
    ("roster.csv", "Quillfeather, Zebedee\n"),
    ("notes.md", "ZRFC15\n"),
    ("notes.md", "ZRFCMatch\n"),
    ("notes.md", "ZRFCvsTown\n"),
    ("notes.md", "a\nb\nFor Zorbury\nRovers only\nc\nd\n"),
    ("notes.md", "one\rZorbury Rovers\rtwo\n"),
    ("notes.md", "one\fZorbury Rovers\n"),
    ("notes.md", "++ Zorbury Rovers\n"),
    ("tools/Zébédée_Quillfeather.py", "x = 1\n"),
])
def test_blocks_private_names(repo, path, text):
    done = commit(repo, path, text)
    assert done.returncode != 0 and "BLOCKED" in done.stderr
    # the message must not repeat the name
    assert not guard.term_hits(done.stderr, [(1, " zorbury "), (2, " quillfeather "), (3, " zrfc ")])


@pytest.mark.parametrize("path", [
    "config/match01_0a1b2c3d_match.json", "config/match01_0a1b2c3d_roster.json",
    "outputs/stats/match01_0a1b2c3d_stats.csv", "outputs/reports/match01_0a1b2c3d_report.pdf",
    "benchmarks/match01_0a1b2c3d/score.json", ".tmp/meta.json", "clip.mp4", "deep/down/CLIP.MOV", "tracks.parquet", "frame.png",
    # a private file can't borrow a public match's id as a prefix
    f"config/{PUBLIC}x_roster.json",
])
def test_blocks_unknown_matches_and_footage(repo, path):
    assert "BLOCKED" in commit(repo, path).stderr


def test_blocks_a_config_marked_private(repo):
    assert "marked private" in commit(repo, f"config/{PUBLIC}_match.json", '{"private": true}\n').stderr


@pytest.mark.parametrize("path,text", [
    ("tools/new_tool.py", "print('Rovers')\n"),          # one word of a two-word name
    ("notes.md", "the zrfcs and azrfc\n"),               # short name only inside other words
    (f"config/{PUBLIC}_roster.json", "{}\n"),
    (f"outputs/verification/{PUBLIC}/event_checks.csv", "a,b\n"),
    ("docs/img/screen.png", "png\n"),
    ("config/templates/private_match.json", '{"private": true}\n'),
])
def test_allows_ordinary_work(repo, path, text):
    done = commit(repo, path, text)
    assert done.returncode == 0, done.stderr


def test_removing_a_name_is_allowed(repo):
    assert commit(repo, "a.md", "Zorbury Rovers\nkeep\n", verify=False).returncode == 0
    assert commit(repo, "a.md", "keep\n").returncode == 0


def test_blocks_name_in_commit_message(repo):
    assert "BLOCKED" in commit(repo, "a.md", message="Notes on Zorbury Rovers").stderr


def test_push_catches_what_skipped_the_commit_hook(repo):
    assert commit(repo, "a.md").returncode == 0
    assert sh(repo, "git", "push", "-q", "origin", "master").returncode == 0
    commit(repo, "b.md", "Zorbury Rovers\n", verify=False)
    commit(repo, "b.md", "gone again\n", verify=False)  # still in the history
    done = sh(repo, "git", "push", "-q", "origin", "master")
    assert done.returncode != 0 and "b.md" in done.stderr


def test_push_blocks_branch_name_and_bad_message(repo):
    commit(repo, "a.md")
    sh(repo, "git", "branch", "zorbury-rovers")
    assert "branch" in sh(repo, "git", "push", "-q", "origin", "zorbury-rovers").stderr
    commit(repo, "b.md", message="For ZRFC", verify=False)
    assert "message" in sh(repo, "git", "push", "-q", "origin", "master").stderr


def test_merge_is_checked(repo):
    commit(repo, "a.md")
    sh(repo, "git", "checkout", "-q", "-b", "side")
    commit(repo, "b.md", "Zorbury Rovers\n", verify=False)
    sh(repo, "git", "checkout", "-q", "master")
    commit(repo, "c.md")
    assert "BLOCKED" in sh(repo, "git", "merge", "-q", "--no-edit", "side").stderr


def test_other_worktrees_are_covered(repo, tmp_path):
    commit(repo, "a.md")
    sh(repo, "git", "worktree", "add", "-q", str(tmp_path / "wt"), "-b", "other")
    assert "BLOCKED" in commit(tmp_path / "wt", "b.md", "Zorbury Rovers\n").stderr


def test_missing_or_empty_list_blocks(repo, tmp_path):
    (tmp_path / "terms.txt").write_text("# nothing\n")
    assert commit(repo, "a.md").returncode != 0
    (tmp_path / "terms.txt").unlink()
    assert commit(repo, "a.md").returncode != 0


def test_text_check(repo):
    script = str(TOOLS / "private_guard.py")
    assert sh(repo, sys.executable, script, "text", stdin="Zorbury Rovers won").returncode == 1
    assert sh(repo, sys.executable, script, "text", stdin="They won").returncode == 0


def test_install_keeps_someone_elses_hook(repo):
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho mine\n")
    assert sh(repo, sys.executable, str(TOOLS / "private_guard.py"), "install").returncode != 0
    assert "mine" in hook.read_text()


def test_this_repo_is_clean():
    if not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    done = sh(REPO, sys.executable, str(TOOLS / "private_guard.py"), "tree")
    assert done.returncode == 0, done.stderr


def test_letters_that_do_not_decompose():
    terms = [(1, guard.normalise("Soren Lodzki"))]
    assert guard.term_hits("Søren Łodzki", terms) == [1]


def test_joined_names_inside_ordinary_words():
    terms = [(1, " al king "), (2, " chen kit ")]
    assert not guard.term_hits("He was walking to the kitchen", terms)
    assert guard.term_hits("alking and AlKing, kitchen", terms) == [1]


def test_distant_lines_are_not_one_name():
    terms = [(1, " zorbury rovers ")]
    old = b"start\nmiddle\nend\n"
    assert not guard.new_hits(b"start\nZorbury\nmiddle\nRovers\nend\n", [old], terms)
    assert not guard.new_hits(b"The Rovers\nstart\nmiddle\nend\nZorbury is a place\n", [old], terms)
    # an added line that completes a name on an unchanged one
    assert guard.new_hits(b"Zorbury\nRovers\n", [b"Zorbury\n"], terms) == [1]
    assert not guard.new_hits(b"Zorbury Rovers\nmore\n", [b"Zorbury Rovers\n"], terms)


def test_short_names_do_not_turn_up_in_encoded_data():
    assert not guard.term_hits("aGVsbG8xZRFC9" * 10, [(1, " zrfc ")])


@pytest.mark.parametrize("data", [
    "name\nZébédée Quillfeather\n".encode("utf-16"), "Zébédée Quillfeather\n".encode("cp1252"), b"\0\nZorbury Rovers\n"])
def test_other_encodings(repo, data):
    (repo / "roster.csv").write_bytes(data)
    sh(repo, "git", "add", "roster.csv")
    assert "BLOCKED" in sh(repo, "git", "commit", "-q", "-m", "x").stderr


@pytest.mark.parametrize("setting", ["color.ui=always", "diff.external=true", "diff.noprefix=true", "diff.relative=true"])
def test_git_settings_do_not_switch_it_off(repo, setting):
    sh(repo, "git", "config", *setting.split("="))
    (repo / ".gitattributes").write_text("*.md -diff\n")
    assert "BLOCKED" in commit(repo, "sub/notes.md", "Zorbury Rovers\n").stderr


def test_private_mark_in_any_json(repo):
    assert "marked private" in commit(repo, "roster.json", '{"private": true}\n').stderr


def test_push_reads_tags_authors_and_odd_refs(repo):
    commit(repo, "a.md")
    sh(repo, "git", "push", "-q", "origin", "master")
    sh(repo, "git", "tag", "-a", "v1", "-m", "Zorbury Rovers")
    assert "tag message" in sh(repo, "git", "push", "-q", "origin", "v1").stderr
    sh(repo, "git", "commit", "-q", "--allow-empty", "-m", "x", "--author", "Someone <zrfc@example.com>")
    assert "author" in sh(repo, "git", "push", "-q", "origin", "master").stderr
    assert "author" in sh(repo, "git", "push", "-q", "origin", "HEAD@{0 seconds ago}:refs/heads/x").stderr


def test_another_remote_does_not_count_as_public(repo, tmp_path):
    sh(tmp_path, "git", "init", "-q", "--bare", "backup.git")
    sh(repo, "git", "remote", "add", "backup", str(tmp_path / "backup.git"))
    commit(repo, "a.md", "Zorbury Rovers\n", verify=False)
    assert sh(repo, "git", "push", "-q", "--no-verify", "backup", "master").returncode == 0
    assert "BLOCKED" in sh(repo, "git", "push", "-q", "origin", "master").stderr


def test_editor_help_and_diff_are_not_the_message(repo):
    text = "Tidy up\n# Untracked: Zorbury Rovers.txt\n# ------------------------ >8 ------------------------\n-Zorbury Rovers\n"
    assert guard.typed_message(text) == "Tidy up"


def test_merging_what_is_already_public(repo):
    commit(repo, "a.md")
    sh(repo, "git", "push", "-q", "origin", "master")
    sh(repo, "git", "checkout", "-q", "-b", "side")
    commit(repo, "c.md")
    sh(repo, "git", "checkout", "-q", "master")
    commit(repo, "config/newly_public_match.json", "{}\n", verify=False)
    sh(repo, "git", "push", "-q", "--no-verify", "origin", "master")
    sh(repo, "git", "checkout", "-q", "side")
    merged = sh(repo, "git", "merge", "-q", "--no-edit", "origin/master")
    assert merged.returncode == 0, merged.stderr
    pushed = sh(repo, "git", "push", "-q", "origin", "side")
    assert pushed.returncode == 0, pushed.stderr


def test_merge_mixing_our_lines_with_public_ones(repo):
    text = [f"line {n}" for n in range(40)]
    commit(repo, "m.md", "\n".join(text) + "\n")
    sh(repo, "git", "push", "-q", "origin", "master")
    sh(repo, "git", "checkout", "-q", "-b", "side")
    commit(repo, "m.md", "\n".join(["ours", *text[1:]]) + "\n")
    sh(repo, "git", "checkout", "-q", "master")
    commit(repo, "m.md", "\n".join([*text[:-1], "Zorbury Rovers"]) + "\n", verify=False)
    sh(repo, "git", "push", "-q", "--no-verify", "origin", "master")
    sh(repo, "git", "checkout", "-q", "side")
    merged = sh(repo, "git", "merge", "-q", "--no-edit", "origin/master")
    assert merged.returncode == 0, merged.stderr
    assert sh(repo, "git", "push", "-q", "origin", "side").returncode == 0
    # adding the name anywhere new is still refused
    assert "BLOCKED" in commit(repo, "n.md", "Zorbury Rovers\n").stderr


def test_tree_from_a_subfolder(repo):
    commit(repo, "config/match01_0a1b2c3d_match.json", "{}\n", verify=False)
    script = str(TOOLS / "private_guard.py")
    assert sh(repo / "config", sys.executable, script, "tree").returncode == 1


def test_no_word_list_gives_a_warning(repo):
    sh(repo, "git", "config", "--unset", guard.TERMS_KEY)
    done = commit(repo, "a.md")
    assert done.returncode == 0 and "no private word list" in done.stderr


# --- the private workspace

@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "private"
    root.mkdir(mode=0o700)
    cli("init", "--root", str(root))
    (root / private_match.TERMS).write_text("Zorbury Rovers\nPlimshaw Town\n")
    (root / "videos" / "match01.mp4").write_bytes(b"not a real video")
    return root


def cli(*args):
    return sh(REPO, sys.executable, str(TOOLS / "private_match.py"), *args)


def fill(root, match_id, **changes):
    path = root / "config" / f"{match_id}_match.json"
    cfg = json.loads(path.read_text())
    cfg.update(team_a_name="Zorbury Rovers", team_b_name="Plimshaw Town", kickoff="2027-01-16T11:00",
               permission={"club": True, "parents": True, "confirmed_by": "Someone", "date": "2027-01-10"})
    cfg.update(changes)
    path.write_text(json.dumps(cfg))


def test_workspace_set_up(workspace):
    done = cli("new", "--root", str(workspace), "--video", "match01.mp4")
    assert done.returncode == 0, done.stderr
    match_id = done.stdout.split()[1]
    path = workspace / "config" / f"{match_id}_match.json"
    assert path.stat().st_mode & 0o077 == 0 and (workspace / "outputs").stat().st_mode & 0o077 == 0

    check = ("check", "--root", str(workspace), "--match-id", match_id)
    blank = cli(*check)
    assert blank.returncode == 1 and "club permission" in blank.stdout and "team_a_name is empty" in blank.stdout
    fill(workspace, match_id)
    assert cli(*check).returncode == 0
    fill(workspace, match_id, team_b_name="Unlisted United")
    assert "team_b_name isn't covered" in cli(*check).stdout
    fill(workspace, match_id, private=False)
    assert cli(*check).returncode == 1


def test_run_needs_permission_then_stays_in_the_workspace(workspace):
    cv2, np = pytest.importorskip("cv2"), pytest.importorskip("numpy")
    video = workspace / "videos" / "match01.avi"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for _ in range(5):
        out.write(np.zeros((48, 64, 3), np.uint8))
    out.release()
    match_id = cli("new", "--root", str(workspace), "--video", "match01.avi").stdout.split()[1]
    run = ("run", "--root", str(workspace), "--match-id", match_id, "ingest_video.py", "--", "--video", "videos/match01.avi")
    assert "parents permission" in cli(*run).stderr
    assert not (workspace / ".tmp" / match_id).exists()
    fill(workspace, match_id)
    done = cli(*run)
    assert done.returncode == 0, done.stderr
    meta = workspace / ".tmp" / match_id / "meta.json"
    assert meta.exists() and meta.stat().st_mode & 0o077 == 0
    assert not (REPO / ".tmp" / match_id).exists()


def test_workspace_refusals(tmp_path, workspace):
    (tmp_path / "r" / ".git").mkdir(parents=True)
    assert "inside a git repo" in cli("init", "--root", str(tmp_path / "r" / "x")).stderr
    (workspace / "videos" / "zorbury rovers.mp4").write_bytes(b"x")
    assert "file name" in cli("new", "--root", str(workspace), "--video", "zorbury rovers.mp4").stderr
    assert cli("new", "--root", str(workspace), "--video", "../private-terms.txt").returncode == 1
    workspace.chmod(0o755)
    assert "open to other users" in cli("new", "--root", str(workspace), "--video", "match01.mp4").stderr


def test_run_is_tied_to_the_checked_match(workspace):
    ids = []
    for name in ("match01.mp4", "match02.mp4"):
        (workspace / "videos" / name).write_bytes(name.encode())
        ids.append(cli("new", "--root", str(workspace), "--video", name).stdout.split()[1])
    fill(workspace, ids[0])

    def refused(tool, *rest):
        done = cli("run", "--root", str(workspace), "--match-id", ids[0], tool, "--", *rest)
        assert done.returncode == 1
        return done.stderr

    assert "isn't the match" in refused("ingest_video.py", "--video", "videos/match02.mp4")
    assert "isn't the match" in refused("ingest_video.py", "--vid=videos/match02.mp4")
    assert "isn't the match" in refused("stitch_tracks.py", "--match-id", ids[1])
    assert "inside the workspace" in refused("export_stats.py", "--match-id", ids[0], "--output", "/tmp/x.csv")
    assert "inside the workspace" in refused("export_stats.py", "--match-id", ids[0], "--output=../x.csv")
    assert "give the tool" in refused("export_stats.py")
    for tool in ("labellerr_annotate.py", "serve_app.py", "../x.py"):
        assert "can't be used" in refused(tool, "--match-id", ids[0])


def test_allowed_tools_exist():
    assert all((TOOLS / name).is_file() for name in private_match.ALLOWED)
