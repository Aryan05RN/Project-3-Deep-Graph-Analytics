import pytest
from fastapi.testclient import TestClient
from src.api import app, engine

client = TestClient(app)


@pytest.fixture(scope="module")
def sample_account_id():
    """Fetches a real scored account ID from the active graph dataset."""
    assert len(engine.preds_df) > 0, "Prediction dataset must not be empty"
    return str(engine.preds_df.iloc[0]["account_id"])


def test_serve_command_center_html():
    """1. Verifies root route serves the AEGIS GRAPH Command Center UI."""
    response = client.get("/")
    assert response.status_code == 200
    assert "AEGIS GRAPH" in response.text
    assert "cytoscape" in response.text.lower()


def test_overview_telemetry_endpoint():
    """2. Verifies global KPI metrics, threshold, and top XGBoost feature importances."""
    response = client.get("/api/overview")
    assert response.status_code == 200
    payload = response.json()

    assert "kpis" in payload
    assert "decision_threshold" in payload
    assert "top_features" in payload
    assert payload["kpis"]["total_accounts"] == len(engine.preds_df)
    assert 0.0 < payload["decision_threshold"] < 1.0
    assert len(payload["top_features"]) > 0


def test_accounts_triage_queue_and_filters(sample_account_id):
    """3. Verifies suspect queue pagination, risk-tier filtering, and ID substring search."""
    # Default listing
    res_all = client.get("/api/accounts?limit=15")
    assert res_all.status_code == 200
    data_all = res_all.json()
    assert data_all["total_matched"] == len(engine.preds_df)
    assert len(data_all["accounts"]) <= 15

    # Substring search for known account
    res_search = client.get(f"/api/accounts?search={sample_account_id}")
    assert res_search.status_code == 200
    matched_ids = [row["account_id"] for row in res_search.json()["accounts"]]
    assert sample_account_id in matched_ids

    # Risk tier filter validation
    res_tier = client.get("/api/accounts?tier=CRITICAL&limit=50")
    assert res_tier.status_code == 200
    for row in res_tier.json()["accounts"]:
        assert row["risk_tier"] == "CRITICAL"


def test_syndicate_subgraphs_cytoscape_schema():
    """4. Verifies Cytoscape.js nodes/edges structure for overview and laundering rings."""
    response = client.get("/api/subgraphs")
    assert response.status_code == 200
    payload = response.json()

    overview = payload["overview_subgraph"]
    assert "nodes" in overview and "edges" in overview
    assert len(overview["nodes"]) > 0

    # Check Cytoscape data wrapper format on first node
    first_node = overview["nodes"][0]
    assert "data" in first_node
    assert "id" in first_node["data"]
    assert "node_type" in first_node["data"]


def test_account_neighborhood_ego_forensics(sample_account_id):
    """5. Verifies 1-hop multi-partite ego-network extraction and explainable risk drivers."""
    response = client.get(f"/api/account/{sample_account_id}/neighborhood")
    assert response.status_code == 200
    payload = response.json()

    assert payload["account_id"] == sample_account_id
    assert "summary" in payload
    assert "risk_drivers" in payload
    assert len(payload["risk_drivers"]) >= 1

    elements = payload["elements"]
    node_ids = {n["data"]["id"] for n in elements["nodes"]}
    assert sample_account_id in node_ids

    # Verify 404 handling for nonexistent entity
    bad_res = client.get("/api/account/ACC_DOES_NOT_EXIST_9999/neighborhood")
    assert bad_res.status_code == 404


def test_live_xgboost_what_if_simulation(sample_account_id):
    """6. Verifies real-time XGBoost inference under simulated laundering stress."""
    request_body = {
        "account_id": sample_account_id,
        "added_cycles": 6,
        "shared_device_users": 8,
        "shared_ip_users": 7,
        "additional_outflow": 75000.0,
        "fraud_ppr_multiplier": 3.5,
    }
    response = client.post("/api/score/simulate", json=request_body)
    assert response.status_code == 200
    result = response.json()

    assert result["account_id"] == sample_account_id
    assert 0.0 <= result["baseline_probability"] <= 1.0
    assert 0.0 <= result["simulated_probability"] <= 1.0
    assert result["simulated_tier"] in {"CRITICAL", "HIGH", "MEDIUM", "LOW"}
    assert isinstance(result["flagged_for_sar"], bool)

    # Verify Pydantic input validation rejects out-of-range parameters
    invalid_res = client.post(
        "/api/score/simulate",
        json={"account_id": sample_account_id, "added_cycles": 999},
    )
    assert invalid_res.status_code == 422


def test_regulatory_sar_brief_generation(sample_account_id):
    """7. Verifies automated Suspicious Activity Report (SAR) compliance dossier."""
    response = client.get(f"/api/account/{sample_account_id}/sar-brief")
    assert response.status_code == 200
    sar = response.json()

    assert sar["subject_account"] == sample_account_id
    assert sar["report_id"].startswith(f"SAR-{sample_account_id}-")
    assert "financial_exposure" in sar
    assert "forensic_findings" in sar
    assert sar["recommended_action"] in {
        "IMMEDIATE FREEZE & REGULATORY SAR FILING",
        "ENHANCED TRANSACTION MONITORING",
    }