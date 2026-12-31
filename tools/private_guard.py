"""Keep private match data (names, rosters, footage, outputs) out of this public repo.

Two kinds of check:
  files  config/, outputs/ and benchmarks/ take only known files and the match
         ids in PUBLIC_MATCHES, so an unknown match is refused even when nobody
         listed its names. Video, tracking data and new pictures or documents
         are refused too, and so is anything marked "private": true.
  names  added lines, file names, commit messages, authors, tags and branch names
         are compared with a private word list that lives outside the repo.

The word list has one name per line (# for comments). Matching ignores case,
accents and punctuation, matches whole words (camelCase counts as words) and
finds a two-word name in either order. Its location is set per clone:
    git config stopframe.privateterms /path/to/private-terms.txt
Once set, a missing or empty list blocks every commit and push. What is already
on origin is public, so merging it in is never blocked. A problem is
reported by file and list line number; the name itself is never printed.

Usage:
    python tools/private_guard.py install [--terms FILE]   hooks for this clone and its worktrees
    python tools/private_guard.py staged | tree            check the index / every tracked file
    python tools/private_guard.py text < draft.txt         check an issue or PR text before posting it

It can't read names inside pictures or PDFs, and `git --no-verify` skips the
hooks. The files check also runs in the test suite, so CI repeats it.
Stdlib only: `install` copies this file next to the hooks, so worktrees on
older branches are covered as well.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

PUBLIC_MATCHES = (
    "Man_City_vs_Spurs_3725_1000MB_9b38498c",
    "Korea_vs_Czechia_WC26_03a40712",
    "testvideo_b95783a3",
    "synthetic_match_22f19355",
)
MATCH_DIRS = ("config", "outputs", "benchmarks")
SHARED_FILES = {"config/botsort_football.yaml", "config/library.json", "benchmarks/README.md"}
TEMPLATES = "config/templates/"
FOOTAGE = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mts", ".m2ts", ".ts", ".insv", ".360"}
DATA = {".parquet", ".npz", ".npy", ".pkl"}
PICTURES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".heic", ".pdf", ".xlsx", ".docx", ".zip"}
LOCAL_DIRS = (".tmp", "runs", "videos", "private")
PICTURE_DIRS = ("docs/img/", "app/static/")
PRIVATE_MARK = re.compile(r'"private"\s*:\s*true')
HOOKS = ("pre-commit", "pre-merge-commit", "commit-msg", "pre-push")
HOOK_MARK = "# installed by tools/private_guard.py"
TERMS_KEY = "stopframe.privateterms"


# letters that don't decompose into a plain letter plus an accent
PLAIN = str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ð": "d", "Ð": "D", "þ": "th",
                       "Þ": "Th", "æ": "ae", "Æ": "Ae", "œ": "oe", "Œ": "Oe", "ı": "i", "ħ": "h", "Ħ": "H"})


def git_bytes(*args, check=True):
    # core.quotepath=off: a file name with an accent must arrive as written
    out = subprocess.run(["git", "-c", "core.quotepath=off", *args], capture_output=True)
    if check and out.returncode:
        raise SystemExit(f"private guard: git {args[0]} failed (exit {out.returncode}); refusing to go on")
    return out.stdout


def git(*args, check=True):
    return git_bytes(*args, check=check).decode("utf-8", errors="replace")


def plain(text):
    text = unicodedata.normalize("NFKD", text.translate(PLAIN))
    return "".join(c for c in text if not unicodedata.combining(c))


def spaced(text):
    return " " + re.sub(r"[\W_]+", " ", text.casefold()).strip() + " "


def normalise(text):
    """Lower case, no accents, every run of punctuation or space as one space."""
    return spaced(plain(text))


CASE_STEPS = r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])|(?<=[a-z])(?=[A-Z])"


def split_words(text):
    """Two more readings: "samExample9" and "ABCMatch" as separate words, and
    "ABCvsTown" too. Long runs (base64) are left out."""
    words = [w for w in re.split(r"[\W_]+", plain(text)) if len(w) < 60]
    return [spaced(" ".join(re.sub(steps, " ", w) for w in words))
            for steps in (CASE_STEPS + r"|(?<=[A-Z])(?=[A-Z][a-z])", CASE_STEPS + r"|(?<=[A-Z]{2})(?=[a-z])")]


def read_terms(path):
    """[(line number, normalised name)] from the word list."""
    terms = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        word = normalise(line.split("#")[0])
        if word.strip():
            terms.append((n, word))
    return terms


def configured_terms():
    path = git("config", "--get", TERMS_KEY, check=False).strip()
    if not path:
        return []
    try:
        terms = read_terms(path)
    except OSError as e:
        raise SystemExit(f"private guard: can't read the private word list ({e.strerror}); refusing to go on")
    if not terms:
        raise SystemExit("private guard: the private word list is empty; refusing to go on")
    return terms


def term_hits(text, terms):
    """List line numbers of the names found in text."""
    if not terms:
        return []
    readings = [normalise(text), *split_words(text)]
    joined = {w for w in readings[0].split() if len(w) < 60}
    hits = []
    for n, term in terms:
        parts = term.split()
        forms = {term} | ({f" {parts[1]} {parts[0]} "} if len(parts) == 2 else set())
        squashed = {"".join(parts)} if len(parts) > 1 else set()
        # "samexample" as one word; inside a longer word only if long, or "Al King" would match "walking"
        if any(f in r for f in forms for r in readings) or squashed & joined or any(
                len(q) >= 10 and q in w for q in squashed for w in joined):
            hits.append(n)
    return hits


def path_problem(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext in FOOTAGE:
        return "video files are never committed"
    if ext in DATA:
        return "tracking data is never committed"
    if p.parts[0] in LOCAL_DIRS or p.name == "private-terms.txt":
        return "local files are never committed"
    if p.parts[0] in MATCH_DIRS and path not in SHARED_FILES and not path.startswith(TEMPLATES):
        if not any(part == m or part.startswith((m + "_", m + ".")) for part in p.parts[1:] for m in PUBLIC_MATCHES):
            return "not a file of a public match (PUBLIC_MATCHES in tools/private_guard.py)"
    elif ext in PICTURES and not path.startswith(PICTURE_DIRS):
        return "pictures and documents only go in " + " or ".join(PICTURE_DIRS)
    return None


def texts(blob):
    """The blob as text, in every encoding it could plausibly be."""
    out = [blob.decode("utf-8", errors="replace")]
    if "\ufffd" in out[0]:
        out.append(blob.decode("cp1252", errors="replace"))
    if b"\0" in blob:
        out += [blob.decode(enc, errors="replace") for enc in ("utf-16-le", "utf-16-be")]
        out.append(blob.replace(b"\0", b"").decode("utf-8", errors="replace"))
    return out


GAP = "\nzzunchangedzz\n"  # stands for lines left out, so the lines around them don't read as one name


def new_hits(new, olds, terms):
    """Names in new that weren't already there: on added lines, or completed by one."""
    before = [t for old in olds for t in texts(old)]
    known = {line for t in before for line in t.splitlines()}
    hits = set()
    for text in texts(new):
        added = "\n".join(GAP if line in known else line for line in text.splitlines())
        hits |= set(term_hits(added, terms)) | set(term_hits(text, terms)) - set(term_hits(GAP.join(before), terms))
    return sorted(hits)


def check_file(path, terms, new=b"", olds=(), path_is_public=False):
    """Problems with one file, given its new content and earlier versions. Never names a private name."""
    in_name = [] if path_is_public else term_hits(path, terms)
    shown = "a file (name hidden)" if in_name else path
    problems = [f"{shown}: its name contains private name(s) from list line {in_name}"] if in_name else []
    why = None if path_is_public else path_problem(path)
    if why:
        problems.append(f"{shown}: {why}")
    if Path(path).suffix.lower() in PICTURES:
        return problems  # compressed: nothing to read, and short names would turn up by chance
    if path.endswith(".json") and not path.startswith(TEMPLATES) and any(PRIVATE_MARK.search(t) for t in texts(new)):
        problems.append(f"{shown}: marked private")
    hits = new_hits(new, olds, terms)
    if hits:
        problems.append(f"{shown}: private name(s) from list line {hits}")
    return problems


def blob(sha):
    return git_bytes("cat-file", "blob", sha) if sha.strip("0") else b""


def on_origin(path):
    """Blob ids this path has on origin's branches (as last fetched)."""
    refs = git("for-each-ref", "--format=%(refname)", "refs/remotes/origin").split()
    return {git("rev-parse", "-q", "--verify", f"{ref}:{path}", check=False).strip() for ref in refs} - {""}


def check_raw(raw, terms):
    """Check `git diff-tree/diff-index --raw -z` output. Unlike a textual diff
    it doesn't depend on colour, textconv, attributes or external diff settings."""
    problems = []
    fields = raw.decode("utf-8", errors="replace").split("\0")
    for head, path in zip(fields[::2], fields[1::2]):
        old_mode, new_mode, old, new, status = head.lstrip(":").split()
        if status == "D":
            continue
        after, before = (b"" if mode == "160000" else blob(sha) for mode, sha in ((new_mode, new), (old_mode, old)))
        found = check_file(path, terms, after, [before])
        if found:
            public = on_origin(path)
            if new in public:
                continue  # merging in something that is already public
            # a merge can mix our lines with public ones, so public lines don't count either
            found = check_file(path, terms, after, [before, *map(blob, public)], path_is_public=bool(public))
        problems += found
    return problems


RAW = ("--raw", "-z", "--no-abbrev", "--no-renames")


def empty_tree():
    return git("hash-object", "-t", "tree", os.devnull).strip()


def check_staged(terms):
    head = git("rev-parse", "-q", "--verify", "HEAD", check=False).strip() or empty_tree()
    return check_raw(git_bytes("diff-index", "--cached", *RAW, head), terms)


def check_commit(sha, terms):
    problems = []
    if term_hits(git("log", "-1", "--no-show-signature", "--no-color", "--format=%an%n%ae%n%cn%n%ce%n%B", sha), terms):
        problems.append("its message or author contains a private name")
    # every parent of a merge: a file taken unchanged from one side was checked with that side's own commits
    parents = git("rev-list", "--parents", "-n", "1", sha).split()[1:] or [empty_tree()]
    raws = [git_bytes("diff-tree", "-r", *RAW, parent, sha) for parent in parents]
    if len(raws) == 1:
        problems += check_raw(raws[0], terms)
    else:
        changed = [set(raw.split(b"\0")[1::2]) for raw in raws]
        both = set.intersection(*changed)
        fields = raws[0].split(b"\0")
        kept = [part for head, path in zip(fields[::2], fields[1::2]) if path in both for part in (head, path)]
        problems += check_raw(b"\0".join(kept), terms) if kept else []
    return [f"commit {sha[:9]}: {p}" for p in problems]


def check_push(refs, terms, remote="origin"):
    if remote not in git("remote").split():
        remote = "origin"  # pushing to a URL
    problems = []
    for line in filter(str.strip, refs.splitlines()):
        parts = line.rsplit(None, 3)
        if len(parts) != 4:
            problems.append("couldn't read what is being pushed")
            continue
        local, sha, target, _ = parts
        if not sha.strip("0"):
            continue  # deleting a remote branch
        if term_hits(local + " " + target, terms):
            problems.append("a branch or tag name contains a private name")
        if git("cat-file", "-t", sha).strip() == "tag" and term_hits(git("cat-file", "tag", sha), terms):
            problems.append("a tag message contains a private name")
        for commit in git("rev-list", sha, "--not", f"--remotes={remote}").split():
            problems += check_commit(commit, terms)
    return problems


def typed_message(text):
    """The commit message without the diff and # help lines git adds in the editor."""
    text = re.split(r"(?m)^# -+ >8 -+$", text)[0]
    return "\n".join(line for line in text.splitlines() if not line.startswith("#"))


def check_tree():
    problems = []
    for path in filter(None, git("ls-files", "-z").split("\0")):
        f = Path(path)
        content = f.read_bytes() if f.suffix == ".json" and f.is_file() else b""
        problems += check_file(path, [], content)
    return problems


def install(terms):
    if terms:
        path = Path(terms).expanduser().resolve()
        if not read_terms(path):
            raise SystemExit("private guard: that word list is empty")
        git("config", TERMS_KEY, str(path))
    hooks = Path(git("rev-parse", "--path-format=absolute", "--git-path", "hooks").strip())
    hooks.mkdir(parents=True, exist_ok=True)
    for name in HOOKS:
        hook = hooks / name
        if hook.exists() and HOOK_MARK not in hook.read_text(encoding="utf-8", errors="replace"):
            raise SystemExit(f"private guard: {hook} already exists and isn't ours; add the guard to it by hand")
    shutil.copyfile(Path(__file__).resolve(), hooks / "private_guard.py")
    for name in HOOKS:
        hook = hooks / name
        hook.write_text(f'#!/bin/sh\n{HOOK_MARK}\n'
                        f'exec python3 "$(dirname "$0")/private_guard.py" hook {name} "$@"\n', encoding="utf-8")
        hook.chmod(0o755)
    print(f"Guard installed in {hooks}; word list: {'set' if git('config', '--get', TERMS_KEY, check=False).strip() else 'not set'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("install").add_argument("--terms", help="Private word list, outside the repo")
    for name in ("staged", "tree", "text"):
        sub.add_parser(name)
    hook = sub.add_parser("hook")
    hook.add_argument("name", choices=HOOKS)
    hook.add_argument("rest", nargs="*")
    args = parser.parse_args()

    if args.command == "install":
        return install(args.terms)
    top = git("rev-parse", "--show-toplevel").strip()
    if top and not os.path.samefile(top, "."):
        os.chdir(top)
    if args.command == "tree":
        problems = check_tree()
    else:
        terms = configured_terms()
        if not terms:
            print(f"private guard: no private word list set (git config {TERMS_KEY}), so names aren't checked",
                  file=sys.stderr)
        if args.command == "text":
            hits = term_hits(sys.stdin.read(), terms)
            problems = [f"private name(s) from list line {hits}"] if hits else []
        elif args.command == "hook" and args.name == "pre-push":
            problems = check_push(sys.stdin.read(), terms, *args.rest[:1])
        elif args.command == "hook" and args.name == "commit-msg":
            hits = term_hits(typed_message(Path(args.rest[0]).read_text(encoding="utf-8", errors="replace")), terms)
            problems = [f"the commit message contains private name(s) from list line {hits}"] if hits else []
        else:
            problems = check_staged(terms)
    if problems:
        print("BLOCKED by the private guard: this repo is public.", *("  " + p for p in problems), sep="\n", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
