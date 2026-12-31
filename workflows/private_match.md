# Private match

For any match whose footage, players or results must not be public, such as
youth football. **This repo is public.** Nothing about the match goes in its
files, commits, branch names, issues or PRs.

## Before any footage
1. Permission from the club, and from parents if players are under 18.
2. A private folder outside every git repo, share and media library, mode 700:
   `python tools/private_match.py init --root DIR`
3. Every name in `DIR/private-terms.txt`: club, opponents, venue, players, coaches.
4. `python tools/private_guard.py install --terms DIR/private-terms.txt`.
   This covers the clone and all its worktrees. Run it again when
   `tools/private_guard.py` changes. Every other clone needs its own install.

## Each match
1. Put the video in `DIR/videos/` with a neutral name (`match01.mp4`): the name
   becomes the match id. Don't send it through a shared folder.
2. `python tools/private_match.py new --root DIR --video match01.mp4`, then fill
   in the set-up file it names. Measure the pitch: youth pitches vary.
3. `python tools/private_match.py check --root DIR --match-id ID`
4. Run each step of [generate_match_report.md](generate_match_report.md) through
   the wrapper, so every file lands in `DIR`:
   `python tools/private_match.py run --root DIR --match-id ID run_tracking.py -- --video videos/match01.mp4`

## Limits
- The guard can't read names inside pictures or PDFs. It refuses new ones
  outside `docs/img/` and `app/static/`; look at any you add there.
- `git --no-verify` skips the hooks, and text typed on GitHub never passes
  through them. Check a draft with `python tools/private_guard.py text < draft.txt`.
- `run` allows only the match report's own steps, on the match that was checked.
  Every path must be inside `DIR`, so copy any model weights there first.
- Stopframe's web app can't open a private match: it works on the repo's folders.
- `calibrate_pitch.py`'s web page shows frames to anyone who can reach the port.
- To add a public match, add its id to `PUBLIC_MATCHES` in `tools/private_guard.py`.
