"""Playlists (issue #12): ordered lists of tagged instances, with a note per clip.

A match's playlists live in config/<id>_playlists.json, next to its instances:

    {"playlists": [{"id": "...", "name": "Half time", "created": 0,
                    "items": [{"id": "...", "instance": "<instance id>", "note": "",
                               "clip": {"code", "color", "t", "start", "end", "labels"}}]}]}

An item points at its instance, so a later trim or relabel in the Code tab shows
in the playlist too. "clip" is a copy, refreshed on every edit of the instance, so
one that is deleted (or replaced by a new event detection) stays playable.
"""
import threading
import time
import uuid
from pathlib import Path

from .coding import CodingError, _read_json, _write_json_atomic

NAME_MAX, NOTE_MAX = 60, 500
MAX_PLAYLISTS, MAX_ITEMS = 200, 2000
CLIP_KEYS = ("code", "color", "t", "start", "end", "labels")


def _copy(inst):
    return {k: inst[k] for k in CLIP_KEYS}


def _name(v):
    name = " ".join(str(v or "").split())
    if not name:
        raise CodingError("A playlist needs a name")
    if len(name) > NAME_MAX:
        raise CodingError(f"Playlist name: up to {NAME_MAX} characters")
    return name


class PlaylistStore:
    def __init__(self, root):
        self.cfg = Path(root) / "config"
        self._lock = threading.Lock()

    @staticmethod
    def _well_formed(d):
        try:
            return all(isinstance(p["id"], str) and isinstance(p["name"], str)
                       and all(isinstance(it["id"], str) and isinstance(it["instance"], str)
                               and set(CLIP_KEYS) <= set(it["clip"]) for it in p["items"])
                       for p in d["playlists"])
        except (KeyError, TypeError):
            return False

    def _path(self, match_id):
        return self.cfg / f"{match_id}_playlists.json"

    def _load(self, match_id):
        path = self._path(match_id)
        if not path.exists():
            return {"playlists": []}
        d = _read_json(path)
        if not self._well_formed(d):
            # hand-made work: never save over a file we can't read
            raise CodingError(f"{path.name} can't be read; fix or move it first")
        return d

    def _save(self, match_id, d):
        d["updated"] = time.time()
        _write_json_atomic(self._path(match_id), d)

    @staticmethod
    def _find(rows, rid):
        row = next((r for r in rows if r["id"] == rid), None)
        if row is None:
            raise KeyError(rid)
        return row

    @staticmethod
    def _append(playlist, ids, instances):
        """Add instances in the order given; ones already in the playlist are skipped."""
        by_id = {i["id"]: i for i in instances}
        have = {it["instance"] for it in playlist["items"]}
        added = 0
        for iid in ids:
            if iid not in by_id:
                raise KeyError(iid)
            if iid in have:
                continue
            have.add(iid)
            playlist["items"].append({"id": uuid.uuid4().hex[:10], "instance": iid, "note": "",
                                      "clip": _copy(by_id[iid])})
            added += 1
        if len(playlist["items"]) > MAX_ITEMS:
            raise CodingError(f"At most {MAX_ITEMS} clips in a playlist")
        return added

    def view(self, match_id, instances):
        """Playlists with each item's clip as it is now ("deleted": the instance is gone)."""
        by_id = {i["id"]: i for i in instances}
        out = []
        for p in self._load(match_id)["playlists"]:
            items = [{"id": it["id"], "instance": it["instance"], "note": it.get("note", ""),
                      "deleted": it["instance"] not in by_id,
                      **_copy(by_id.get(it["instance"]) or it["clip"])} for it in p["items"]]
            out.append({"id": p["id"], "name": p["name"], "items": items})
        return out

    def create(self, match_id, name, ids, instances):
        name = _name(name)
        with self._lock:
            d = self._load(match_id)
            if any(p["name"].lower() == name.lower() for p in d["playlists"]):
                raise CodingError(f"There is already a playlist called '{name}'")
            if len(d["playlists"]) >= MAX_PLAYLISTS:
                raise CodingError(f"At most {MAX_PLAYLISTS} playlists per match")
            p = {"id": uuid.uuid4().hex[:10], "name": name, "created": time.time(), "items": []}
            added = self._append(p, ids, instances)
            d["playlists"].append(p)
            self._save(match_id, d)
        return {"id": p["id"], "added": added}

    def add(self, match_id, pid, ids, instances):
        with self._lock:
            d = self._load(match_id)
            added = self._append(self._find(d["playlists"], pid), ids, instances)
            if added:
                self._save(match_id, d)
        return {"id": pid, "added": added}

    def update(self, match_id, pid, name=None, order=None):
        """Rename, and/or reorder: order lists every item id once."""
        with self._lock:
            d = self._load(match_id)
            p = self._find(d["playlists"], pid)
            if name is not None:
                name = _name(name)
                if any(q is not p and q["name"].lower() == name.lower() for q in d["playlists"]):
                    raise CodingError(f"There is already a playlist called '{name}'")
                p["name"] = name
            if order is not None:
                by_id = {it["id"]: it for it in p["items"]}
                if len(order) != len(by_id) or set(order) != set(by_id):
                    raise CodingError("The playlist changed somewhere else: reload and try again")
                p["items"] = [by_id[i] for i in order]
            self._save(match_id, d)

    def delete(self, match_id, pid):
        with self._lock:
            d = self._load(match_id)
            d["playlists"].remove(self._find(d["playlists"], pid))
            self._save(match_id, d)

    def set_note(self, match_id, pid, item_id, note):
        note = str(note or "").strip()
        if len(note) > NOTE_MAX:
            raise CodingError(f"Note: up to {NOTE_MAX} characters")
        with self._lock:
            d = self._load(match_id)
            self._find(self._find(d["playlists"], pid)["items"], item_id)["note"] = note
            self._save(match_id, d)

    def remove(self, match_id, pid, item_id):
        with self._lock:
            d = self._load(match_id)
            p = self._find(d["playlists"], pid)
            p["items"].remove(self._find(p["items"], item_id))
            self._save(match_id, d)

    def refresh_copy(self, match_id, inst):
        """After an instance is edited: items using it get its new trim and labels."""
        with self._lock:
            try:
                d = self._load(match_id)
            except CodingError:
                return  # unreadable playlists must not block tagging; opening them says so
            hits = [it for p in d["playlists"] for it in p["items"] if it["instance"] == inst["id"]]
            for it in hits:
                it["clip"] = _copy(inst)
            if hits:
                self._save(match_id, d)
