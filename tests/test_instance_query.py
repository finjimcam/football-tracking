"""Issue #11: boolean instance search and the codes x labels matrix."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.instance_query import QueryError, matrix, parse, quote, search  # noqa: E402

INST = [
    {"id": "a", "code": "Pass", "color": "#4C8DF6", "t": 1, "labels": {"Team": "Man City", "Outcome": "Success", "Zone": "Middle third"}},
    {"id": "b", "code": "Pass", "color": "#4C8DF6", "t": 2, "labels": {"Team": "Man City", "Outcome": "Fail"}},
    {"id": "c", "code": "Shot", "color": "#EF5B5B", "t": 3, "labels": {"Team": "Tottenham", "Outcome": "Success", "Player": "10 Kane"}},
    {"id": "d", "code": "Ball recovery", "color": "#5DBB63", "t": 4, "labels": {"Team": "Tottenham"}},
    {"id": "e", "code": "Shot", "color": "#EF5B5B", "t": 5, "labels": {}},
]


def ids(q):
    return [i["id"] for i in search(INST, q)[0]]


@pytest.mark.parametrize("q, want", [
    ("", list("abcde")),
    ("code:Pass", ["a", "b"]),
    ("CODE:pass", ["a", "b"]),                       # case doesn't matter
    ("code:Shot AND Outcome:Success", ["c"]),
    ("code:Shot Outcome:Success", ["c"]),             # side by side = AND
    ("code:Shot && Outcome:Success", ["c"]),
    ("code:Pass OR code:Shot", list("abce")),
    ("code:Pass || code:Shot", list("abce")),
    ("NOT code:Pass", list("cde")),
    ("-code:Pass", list("cde")),
    ("!code:Pass", list("cde")),
    ("code:Shot -Outcome:*", ["e"]),                 # has no Outcome label
    ("Outcome:*", list("abc")),
    ('Team:"Man City"', ["a", "b"]),
    ('team:"man city" not outcome:fail', ["a"]),
    ('code:"Ball recovery"', ["d"]),
    ("code:Ball*", ["d"]),                           # prefix
    ("tott", ["c", "d"]),                            # bare word: anywhere
    ('"ball rec"', ["d"]),
    ("(code:Pass OR code:Shot) AND Team:Tottenham", ["c"]),
    ("code:Pass OR code:Shot AND Team:Tottenham", ["a", "b", "c"]),  # AND binds tighter
    ("NOT (code:Pass OR Team:Tottenham)", ["e"]),
    ("Player:Kane", []),                             # exact, not substring
    ("Player:*Kane", []),                            # only a trailing * is a wildcard
    ("Player:10*", ["c"]),
    ("free-kick", []),                               # a dash inside a word isn't NOT
    ("(code:Pass OR code:Ball*) -Outcome:*", ["d"]),   # NOT right after a bracket
    ("code:Shot&&Outcome:Success", ["c"]),             # operators need no spaces
    ("code:Shot||code:Pass", list("abce")),
    ('Outcome:"*"', []),                               # quoted: a literal *, not "any"
])
def test_queries(q, want):
    assert ids(q) == want


@pytest.mark.parametrize("q, msg", [
    ("code:Pass AND", "ends too early"),
    ("(code:Pass", "never closed"),
    ("code:Pass)", "no matching"),
    ('Team:"Man City', "quote is never closed"),
    ("OR code:Pass", "both sides"),
    ("code:", "field:value"),
])
def test_bad_queries(q, msg):
    with pytest.raises(QueryError, match=msg):
        parse(q)


def test_unknown_fields_are_reported():
    assert search(INST, "Foot:Left OR code:Pass")[1] == ["Foot"]
    assert search(INST, "team:x")[1] == []           # case-insensitive


@pytest.mark.parametrize("text", ["Pass", "Man City", 'He said "hi"', "AND", "-1", "a:b", "x\\y", "(x)",
                                  "Goal*", "*", "R&D", "a|b", "Wow!"])
def test_quote_round_trips(text):
    node = parse("code:" + quote(text))
    assert node[:3] == ("term", "code", text)
    inst = [{"id": "x", "code": text, "labels": {}}, {"id": "y", "code": text + "zz", "labels": {}}]
    assert [i["id"] for i in search(inst, "code:" + quote(text))[0]] == ["x"]


def test_matrix_counts_and_hits():
    m = matrix(INST, "Team:Tottenham",
               group_labels={"Team": ["Man City", "Tottenham"], "Outcome": ["Success", "Fail", "Blocked"]},
               code_order=["Shot", "Pass"])
    assert (m["total"], m["hits"]) == (5, 2)
    assert [r["code"] for r in m["rows"]] == ["Shot", "Pass", "Ball recovery"]   # template order, then the rest
    assert [g["name"] for g in m["groups"]] == ["Team", "Outcome", "Zone", "Player"]
    outcome = m["groups"][1]
    assert [(c["label"], c["n"], c["hits"]) for c in outcome["labels"]] == [
        ("Success", 2, 1), ("Fail", 1, 0), ("Blocked", 0, 0)]               # listed labels show at 0
    assert outcome["unlabelled"] == {"n": 2, "hits": 1}
    shot = m["rows"][0]
    assert (shot["total"], shot["hits"], shot["color"]) == (2, 1, "#EF5B5B")
    assert shot["cells"]["Outcome"]["labels"] == {"Success": {"n": 1, "hits": 1}}
    assert shot["cells"]["Outcome"]["unlabelled"] == {"n": 1, "hits": 0}
    assert shot["cells"]["Zone"]["labels"] == {} and shot["cells"]["Zone"]["unlabelled"]["n"] == 2


def test_matrix_empty():
    m = matrix([], "")
    assert m == {"total": 0, "hits": 0, "groups": [], "rows": []}


# ---------- API ----------

@pytest.fixture
def client(tmp_path):
    from fastapi.testclient import TestClient
    from test_lines import MID, build_synthetic

    from app.jobs import JobRunner
    from app.server import create_app
    root = build_synthetic(tmp_path)
    (root / "config" / f"{MID}_instances.json").write_text(json.dumps({"instances": [
        dict(i, start=max(0, i["t"] - 1), end=i["t"] + 1, created=k) for k, i in enumerate(INST)]}))
    return TestClient(create_app(root, runner=JobRunner(root, nice_heavy=False))), MID


def test_search_endpoint(client):
    c, mid = client
    base = f"/api/matches/{mid}/instances"
    r = c.get(f"{base}/search", params={"q": "code:Pass OR Foot:Left", "template": "Default"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["ids"] == ["a", "b"] and d["unknown_fields"] == ["Foot"]
    m = d["matrix"]
    assert m["hits"] == 2 and m["rows"][0]["code"] == "Pass"          # Default template: Pass button first
    team = next(g for g in m["groups"] if g["name"] == "Team")
    assert [c["label"] for c in team["labels"]] == ["Man City", "Tottenham"]
    zone = next(g for g in m["groups"] if g["name"] == "Zone")
    assert [c["label"] for c in zone["labels"]] == ["Defensive third", "Middle third", "Attacking third"]
    assert c.get(f"{base}/search", params={"q": "(code:Pass"}).status_code == 400
    assert c.get(f"{base}/search", params={"template": "Nope"}).status_code == 200   # unknown template: plain matrix
    assert c.get("/api/matches/nope/instances/search").status_code == 404


def test_filtered_csv(client):
    c, mid = client
    r = c.get(f"/api/matches/{mid}/instances.csv", params={"q": "code:Shot"})
    assert r.status_code == 200 and "_filtered.csv" in r.headers["content-disposition"]
    rows = r.text.strip().splitlines()
    assert len(rows) == 3 and all(x.startswith("Shot,") for x in rows[1:])
    assert len(c.get(f"/api/matches/{mid}/instances.csv").text.strip().splitlines()) == 6
    assert c.get(f"/api/matches/{mid}/instances.csv", params={"q": "AND"}).status_code == 400
