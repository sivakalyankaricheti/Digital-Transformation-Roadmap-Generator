from fastapi.testclient import TestClient
import api.main as m


def test_api(tmp_pipeline, case_text):
    m._pipeline = tmp_pipeline
    c = TestClient(m.app)
    assert c.get("/health").json()["status"] == "ok"
    assert set(c.get("/model-info").json()) == {"gemini-flash", "gemini-pro", "llama-local"}
    a = c.post("/analyze", json={"case": case_text, "options": {"depth": "standard"}})
    assert a.status_code == 200 and "roadmap" not in a.json() or a.json().get("roadmap") is None
    g = c.post("/generate-roadmap", json={"run_id": a.json()["run_id"]})
    assert g.status_code == 200 and g.json()["roadmap"]["initiatives"]
    rid = g.json()["run_id"]
    assert "Initiative" in c.get(f"/runs/{rid}/export", params={"fmt": "csv"}).json()["content"]
    assert c.post("/run", json={"case": "short"}).status_code == 422
    assert c.get("/runs/unknown").status_code == 404
    assert c.post("/run", json={"case": case_text, "options": {"depth": "bogus"}}).status_code == 422
    assert c.post("/retrieve", json={"query": "digitization piano", "k": 3}).json()["hits"]
