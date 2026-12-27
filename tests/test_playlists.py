"""Issue #12: playlists of tagged instances: add, reorder, notes, and what happens when a tag changes."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from test_lines import MID, build_synthetic  # noqa: E402

INST = f"/api/matches/{MID}/instances"
PL = f"/api/matches/{MID}/playlists"


@pytest.fixture
def root(tmp_path):
    return build_synthetic(tmp_path)


@pytest.fixture
def client(root):
    from fastapi.testclient import TestClient

    from app.jobs import JobRunner
    from app.server import create_app
    return TestClient(create_app(root, runner=JobRunner(root, nice_heavy=False)))


@pytest.fixture
def tags(client):
    return [client.post(INST, json={"code": c, "t": t, "lead_s": 1, "lag_s": 1}).json()["id"]
            for c, t in (("Pass", 1.0), ("Shot", 2.0), ("Foul", 3.0))]


def codes(client, k=0):
    return [i["code"] for i in client.get(PL).json()[k]["items"]]


def test_create_add_reorder_note_remove(client, root, tags):
    assert client.get(PL).json() == []
    r = client.post(PL, json={"name": " Half  time ", "instances": [tags[1], tags[0]]})
    assert r.status_code == 201 and r.json()["added"] == 2
    url = f"{PL}/{r.json()['id']}"
    assert codes(client) == ["Shot", "Pass"]  # the order given, not match order
    assert client.post(f"{url}/items", json={"instances": [tags[0], tags[2]]}).json()["added"] == 1  # Pass is in it
    p = client.get(PL).json()[0]
    assert p["name"] == "Half time" and p["items"][0]["clock"] == "00:02"
    ids = [i["id"] for i in p["items"]]

    assert client.patch(url, json={"order": ids[::-1]}).status_code == 204
    assert codes(client) == ["Foul", "Pass", "Shot"]
    for bad in (ids[:2], ids + ["x"], [ids[0]] * 3):  # never drops or repeats a clip
        assert client.patch(url, json={"order": bad}).status_code == 400
    assert client.patch(f"{url}/items/{ids[0]}", json={"note": " Look at the run "}).status_code == 204
    assert client.get(PL).json()[0]["items"][2]["note"] == "Look at the run"
    assert client.patch(f"{url}/items/{ids[0]}", json={"note": "x" * 501}).status_code == 400
    assert client.delete(f"{url}/items/{ids[1]}").status_code == 204
    assert codes(client) == ["Foul", "Shot"]
    assert len(client.get(INST).json()["instances"]) == 3  # the tags are untouched
    assert (root / "config" / f"{MID}_playlists.json").exists()


def test_names_and_missing_things(client, tags):
    a = client.post(PL, json={"name": "A"}).json()["id"]
    b = client.post(PL, json={"name": "B"}).json()["id"]
    assert client.post(PL, json={"name": "a"}).status_code == 400
    assert client.post(PL, json={"name": "  "}).status_code == 400
    assert client.post(PL, json={"name": "C", "instances": ["nope"]}).status_code == 404
    assert client.patch(f"{PL}/{b}", json={"name": "A"}).status_code == 400
    assert client.patch(f"{PL}/{a}", json={"name": "a"}).status_code == 204  # its own name, new case
    assert client.delete(f"{PL}/{a}").status_code == 204
    assert client.delete(f"{PL}/{a}").status_code == 404
    assert [p["name"] for p in client.get(PL).json()] == ["B"]
    assert client.get("/api/matches/nope/playlists").status_code == 404


def test_follows_trims_and_survives_a_deleted_tag(client, tags):
    pid = client.post(PL, json={"name": "A", "instances": tags[:1]}).json()["id"]
    client.patch(f"{INST}/{tags[0]}", json={"start": 0.5, "end": 1.5, "set_label": {"group": "Team", "label": "Man City"}})
    it = client.get(PL).json()[0]["items"][0]
    assert (it["start"], it["end"], it["labels"], it["deleted"]) == (0.5, 1.5, {"Team": "Man City"}, False)
    assert client.delete(f"{INST}/{tags[0]}").status_code == 204
    it = client.get(PL).json()[0]["items"][0]
    assert (it["start"], it["end"], it["labels"], it["deleted"]) == (0.5, 1.5, {"Team": "Man City"}, True)
    assert client.post(f"{PL}/{pid}/items", json={"instances": [tags[0]]}).status_code == 404
    back = {"id": tags[0], "code": "Pass", "t": 1.0, "lead_s": 0, "lag_s": 1}  # undo: same id, linked again
    assert client.post(INST, json=back).json()["id"] == tags[0]
    assert client.get(PL).json()[0]["items"][0]["deleted"] is False
    assert client.post(INST, json=back).status_code == 400  # never two with one id
    assert client.post(INST, json=dict(back, id="../x")).status_code == 400


def test_unreadable_file_is_never_overwritten(client, root, tags):
    path = root / "config" / f"{MID}_playlists.json"
    for text in ("{broken", '{"playlists": [1]}', '{"playlists": [{"id": "a", "name": "A", "items": [{"id": "b"}]}]}'):
        path.write_text(text)
        assert client.get(PL).status_code == 400
        assert client.post(PL, json={"name": "A"}).status_code == 400
        assert client.patch(f"{INST}/{tags[0]}", json={"end": 1.5}).status_code == 200  # tagging still works
        assert path.read_text() == text
    assert client.delete(f"{INST}/{tags[0]}").status_code == 204


def test_playlists_are_wired_into_the_code_tab():
    js = (ROOT / "app" / "static" / "code.js").read_text()
    assert "from './playlists.js'" in js and "lists.panel" in js
