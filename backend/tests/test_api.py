from fastapi.testclient import TestClient

from claimgraph.api.main import app

client = TestClient(app)


def test_health_reports_database() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["database"] is True
    assert "Qwen2.5-0.5B-Instruct" in body["model"]


def test_list_cases_hides_ground_truth() -> None:
    response = client.get("/api/cases?split=test")
    assert response.status_code == 200
    cases = response.json()["cases"]
    assert len(cases) >= 10
    assert "ground_truth_label" not in cases[0]


def test_get_case_and_graph() -> None:
    case = client.get("/api/cases/C001")
    assert case.status_code == 200
    graph = client.get("/api/cases/C001/graph")
    assert graph.status_code == 200
    assert "nodes" in graph.json()
