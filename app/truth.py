"""Label page back end (issue #78): hand-checked boxes, names and ball on the
clips tools/ground_truth.py picked. The labels are config/<id>_ground_truth.json;
validation and the file format live in the tool, so the CLI and the page agree.
Pose crops (tools/pose_truth.py) sit in the same file and get their joints here too.
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from _common import match_config  # noqa: E402
from ground_truth import (  # noqa: E402
    LOCK, TEAMS, TruthError, clean_ball, clean_boxes, load_truth, pid, save_truth)
from pose_truth import JOINTS, clean_joints  # noqa: E402

from app.lines import team_lineup  # noqa: E402

__all__ = ["Truth", "TruthError"]


class Truth:
    def __init__(self, root):
        self.root = Path(root)
        self.config_dir = self.root / "config"

    def _load(self, match_id):
        gt = load_truth(match_id, self.config_dir)
        if gt is None:
            raise KeyError(f"No clips picked yet. Run: python tools/ground_truth.py sample --match-id {match_id}")
        return gt

    @staticmethod
    def _clip(gt, clip_id):
        c = next((c for c in gt["clips"] if c["id"] == clip_id), None)
        if c is None:
            raise KeyError(f"No clip {clip_id}")
        return c

    @staticmethod
    def _progress(gt, c):
        fr = [gt["frames"][str(f)] for f in c["frames"]]
        return {**c, "done": sum(r["done"] for r in fr), "total": len(fr)}

    def summary(self, match_id):
        gt = self._load(match_id)
        cfg = match_config(match_id, self.root / ".tmp", self.config_dir) or {}
        colors = cfg.get("colors") or {}
        return {"match_id": match_id, "split": gt.get("split", "tune"), "width": gt["width"], "height": gt["height"],
                "fps": gt["fps"], "clips": [self._progress(gt, c) for c in gt["clips"]],
                "pose": {"done": sum(c["state"] != "open" for c in gt.get("pose") or []), "total": len(gt.get("pose") or [])},
                "lineups": {t: {"name": cfg.get(f"{t}_name") or t, "color": colors.get(t),
                                "players": team_lineup(self.config_dir, match_id, t)} for t in TEAMS}}

    def clip(self, match_id, clip_id):
        gt = self._load(match_id)
        c = self._clip(gt, clip_id)
        return {**self._progress(gt, c), "labels": {str(f): gt["frames"][str(f)] for f in c["frames"]}}

    def save(self, match_id, clip_id, frame, boxes, ball, done):
        with LOCK:
            gt = self._load(match_id)
            c = self._clip(gt, clip_id)
            if frame not in c["frames"]:
                raise KeyError(f"Frame {frame} isn't one of {clip_id}'s")
            rec = {"done": bool(done), "boxes": clean_boxes(boxes, gt["width"], gt["height"], done),
                   "ball": clean_ball(ball, gt["width"], gt["height"], done)}
            gt["frames"][str(frame)] = rec
            save_truth(gt, self.config_dir)
            return {**self._progress(gt, c), "label": rec}

    def who(self, match_id, clip_id, src, cls, team, number):
        """One answer for a whole track: every box from it in this clip's frames that aren't done. A
        frame where that player is already on another box is left alone."""
        with LOCK:
            gt = self._load(match_id)
            c = self._clip(gt, clip_id)
            n = 0
            for f in c["frames"]:
                rec = gt["frames"][str(f)]
                if rec["done"]:
                    continue
                new = [dict(b) for b in rec["boxes"]]
                for b in new:
                    if b.get("src") == src:
                        b.update(cls=cls, team=team, number=number, by="hand")
                if new == rec["boxes"]:
                    continue
                names = [pid(b) for b in new if b["cls"] == "player" and b.get("number") is not None]
                if len(names) != len(set(names)):
                    continue
                rec["boxes"] = clean_boxes(new, gt["width"], gt["height"], False)
                n += 1
            save_truth(gt, self.config_dir)
            return {"named": n, **self.clip(match_id, clip_id)}

    def poses(self, match_id):
        gt = self._load(match_id)
        if not gt.get("pose"):
            raise KeyError(f"No players picked yet. Run: python tools/pose_truth.py sample --match-id {match_id}")
        return {"width": gt["width"], "height": gt["height"], "fps": gt["fps"], "joints": JOINTS, "crops": gt["pose"]}

    def save_pose(self, match_id, crop_id, joints, state):
        with LOCK:
            gt = self._load(match_id)
            c = next((c for c in gt.get("pose") or [] if c["id"] == crop_id), None)
            if c is None:
                raise KeyError(f"No player {crop_id}")
            c.update(joints=clean_joints(joints, gt["width"], gt["height"], state), state=state)
            save_truth(gt, self.config_dir)
            return c
