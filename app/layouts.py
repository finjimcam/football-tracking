"""Ready-made code-window layouts (issue #24), offered beside the Default one.

Same shape as a saved template (see app/coding.py). They are built in: saving
an edited one writes config/code_windows/<name>.json, which then takes its
place, and deleting that file brings the ready-made one back.

Codes that Default also has (Shot, Corner, Goal...) keep the same name and
colour, so searches and playlists work across layouts. Buttons use letters and
labels use digits, so no hotkey is taken twice.
"""
import re


def _id(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _b(label, key, color, lead_s, lag_s):
    return {"id": _id(label), "label": label, "key": key, "color": color,
            "lead_s": lead_s, "lag_s": lag_s}


def _g(name, *labels, first_key=None):
    """A group of listed labels, on the digit keys from first_key up (None: no keys)."""
    return {"id": _id(name), "name": name, "labels": [
        {"label": lab, "key": None if first_key is None else str(first_key + i)} for i, lab in enumerate(labels)]}


TEAM = {"id": "team", "name": "Team", "source": "teams"}
PLAYER = {"id": "player", "name": "Player", "source": "lineup"}

SET_PIECES = {
    "name": "Set pieces",
    "buttons": [
        _b("Corner", "q", "#B98CF2", 4, 14),
        _b("Free kick", "w", "#D07AD6", 4, 12),
        _b("Throw-in", "e", "#4C8DF6", 3, 10),
        _b("Penalty", "r", "#EF5B5B", 6, 8),
        _b("Goal kick", "t", "#3FB8AF", 3, 12),
        _b("Kick-off", "y", "#9AA1AB", 2, 12),
        _b("Second ball", "a", "#FFD84D", 4, 8),
        _b("Counter after set piece", "s", "#E8A33A", 3, 15),
        _b("Shot", "d", "#EF5B5B", 8, 5),
        _b("Goal", "g", "#FFFFFF", 15, 10),
    ],
    "label_groups": [
        TEAM,
        {"id": "taker", "name": "Taker", "source": "lineup"},
        _g("Outcome", "Shot", "Goal", "Kept ball", "Cleared", first_key=1),
        _g("Delivery", "Inswinger", "Outswinger", "Straight", "Short", "Direct shot", first_key=5),
        _g("Target", "Near post", "Middle", "Far post", "Edge of box"),
        _g("Side", "Left", "Centre", "Right"),
        _g("Marking", "Zonal", "Man to man", "Mixed"),
    ],
}

TRAINING = {
    "name": "Training session",
    "buttons": [
        _b("Warm-up", "q", "#E8A33A", 2, 20),
        _b("Rondo", "w", "#4C8DF6", 2, 20),
        _b("Passing drill", "e", "#7FB0FF", 2, 15),
        _b("Finishing", "r", "#EF5B5B", 5, 6),
        _b("1v1", "t", "#F08C2E", 3, 8),
        _b("Small-sided game", "a", "#5DBB63", 2, 25),
        _b("Attack v defence", "s", "#3FB8AF", 2, 20),
        _b("Set piece practice", "d", "#B98CF2", 3, 12),
        _b("Goalkeeping", "f", "#9AA1AB", 4, 6),
        _b("Coaching point", "g", "#FFD84D", 10, 15),
    ],
    "label_groups": [
        PLAYER,
        _g("Quality", "Good example", "Needs work", first_key=1),
        _g("Focus", "Technique", "Decision", "Movement", "Communication", "Intensity", first_key=3),
        _g("Group", "Bibs", "Non-bibs", first_key=8),
    ],
}

RUGBY = {
    "name": "Rugby union",
    "buttons": [
        _b("Scrum", "q", "#4C8DF6", 5, 12),
        _b("Lineout", "w", "#B98CF2", 4, 12),
        _b("Ruck", "e", "#9AA1AB", 4, 5),
        _b("Maul", "r", "#3FB8AF", 4, 10),
        _b("Restart", "t", "#D07AD6", 2, 12),
        _b("Tackle", "a", "#E8A33A", 4, 4),
        _b("Carry", "s", "#5DBB63", 3, 5),
        _b("Kick", "d", "#7FB0FF", 3, 8),
        _b("Line break", "f", "#FFD84D", 5, 10),
        _b("Turnover", "z", "#E8A33A", 5, 6),
        _b("Penalty", "x", "#EF5B5B", 8, 5),
        _b("Try", "g", "#FFFFFF", 20, 8),
        _b("Kick at goal", "h", "#F08C2E", 4, 8),
    ],
    "label_groups": [
        TEAM, PLAYER,
        _g("Outcome", "Won", "Lost", first_key=1),
        _g("Zone", "Own 22", "Own half", "Opposition half", "Opposition 22", first_key=3),
    ],
}

BASKETBALL = {
    "name": "Basketball",
    "buttons": [
        _b("2-pointer", "q", "#4C8DF6", 8, 3),
        _b("3-pointer", "w", "#B98CF2", 8, 3),
        _b("Free throw", "e", "#7FB0FF", 3, 3),
        _b("Assist", "r", "#5DBB63", 6, 3),
        _b("Offensive rebound", "t", "#F08C2E", 3, 5),
        _b("Defensive rebound", "y", "#3FB8AF", 3, 5),
        _b("Turnover", "a", "#E8A33A", 5, 6),
        _b("Steal", "s", "#FFD84D", 4, 6),
        _b("Block", "d", "#EF5B5B", 4, 4),
        _b("Foul", "f", "#F08C2E", 5, 5),
        _b("Fast break", "g", "#FFFFFF", 3, 8),
        _b("Pick and roll", "h", "#D07AD6", 4, 8),
        _b("Timeout", "z", "#9AA1AB", 2, 5),
    ],
    "label_groups": [
        TEAM, PLAYER,
        _g("Outcome", "Made", "Missed", first_key=1),
        _g("Defence", "Man to man", "Zone", "Press", first_key=3),
        _g("Quarter", "Q1", "Q2", "Q3", "Q4", "Overtime"),
    ],
}

READY_MADE = [SET_PIECES, TRAINING, RUGBY, BASKETBALL]
