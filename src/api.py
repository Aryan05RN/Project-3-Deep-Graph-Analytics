import json
import os
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from xgboost import XGBClassifier


class RiskSimulationRequest(BaseModel):
    account_id: str
    added_cycles: int = Field(default=0, ge=0, le=25)
    shared_device_users: Optional[int] = Field(default=None, ge=1, le=50)
    shared_ip_users: Optional[int] = Field(default=None, ge=1, le=50)
    additional_outflow: float = Field(default=0.0, ge=0.0)
    fraud_ppr_multiplier: float = Field(default=1.0, ge=0.5, le=10.0)


class GraphFraudIntelligenceEngine:
    def __init__(self, data_dir="data", model_dir="models"):
        self.data_dir = data_dir
        self.model_dir = model_dir

        # Load XGBoost model & feature schema
        self.model = XGBClassifier()
        self.model.load_model(os.path.join(self.model_dir, "xgboost_fraud_model.json"))

        with open(os.path.join(self.model_dir, "feature_metadata.json"), "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.feature_cols = self.metadata["feature_columns"]
        self.threshold = float(self.metadata.get("decision_threshold", 0.50))

        # Load scored predictions & full feature matrix
        self.preds_df = pd.read_csv(os.path.join(self.data_dir, "account_risk_predictions.csv"))
        self.preds_df["account_id"] = self.preds_df["account_id"].astype(str).str.strip()

        self.features_df = pd.read_csv(os.path.join(self.data_dir, "graph_ml_features.csv"))
        self.features_df["account_id"] = self.features_df["account_id"].astype(str).str.strip()

        # Load precomputed Cytoscape syndicate subgraphs
        with open(os.path.join(self.data_dir, "syndicate_subgraphs.json"), "r", encoding="utf-8") as f:
            self.subgraphs_payload = json.load(f)

        # Load relational tables for on-demand ego-network inspection
        self.tx_df = pd.read_csv(os.path.join(self.data_dir, "transactions.csv"))
        self.tx_df["sender_account"] = self.tx_df["sender_account"].astype(str).str.strip()
        self.tx_df["receiver_account"] = self.tx_df["receiver_account"].astype(str).str.strip()
        amt_col = self._find_col(self.tx_df, "amount", None)
        self.tx_df["tx_amount"] = (
            pd.to_numeric(self.tx_df[amt_col], errors="coerce").fillna(0.0) if amt_col else 0.0
        )

        acc_df = pd.read_csv(os.path.join(self.data_dir, "user_accounts.csv"))
        dev_df = pd.read_csv(os.path.join(self.data_dir, "user_devices.csv"))
        ip_df = pd.read_csv(os.path.join(self.data_dir, "user_ips.csv"))

        acc_u = self._find_col(acc_df, "user", 0)
        acc_a = self._find_col(acc_df, "account", 1)
        user_to_accs = (
            acc_df.assign(u=acc_df[acc_u].astype(str).str.strip(), a=acc_df[acc_a].astype(str).str.strip())
            .groupby("u")["a"]
            .apply(list)
            .to_dict()
        )

        self.acc_to_devices = {}
        dev_u = self._find_col(dev_df, "user", 0)
        dev_d = [c for c in dev_df.columns if c != dev_u][0]
        for _, row in dev_df.iterrows():
            u_id, d_id = str(row[dev_u]).strip(), str(row[dev_d]).strip()
            for a_id in user_to_accs.get(u_id, []):
                self.acc_to_devices.setdefault(a_id, set()).add(d_id)

        self.acc_to_ips = {}
        ip_u = self._find_col(ip_df, "user", 0)
        ip_i = [c for c in ip_df.columns if c != ip_u][0]
        for _, row in ip_df.iterrows():
            u_id, ip_val = str(row[ip_u]).strip(), str(row[ip_i]).strip()
            for a_id in user_to_accs.get(u_id, []):
                self.acc_to_ips.setdefault(a_id, set()).add(ip_val)

        self.risk_lookup = self.preds_df.set_index("account_id").to_dict(orient="index")
        self.feature_lookup = self.features_df.set_index("account_id").to_dict(orient="index")

    @staticmethod
    def _find_col(df, keyword, fallback_idx=0):
        matches = [c for c in df.columns if keyword.lower() in c.lower()]
        if matches:
            return matches[0]
        return df.columns[fallback_idx] if fallback_idx is not None else None

    @staticmethod
    def assign_risk_tier(prob: float) -> str:
        if prob >= 0.85:
            return "CRITICAL"
        if prob >= 0.60:
            return "HIGH"
        if prob >= 0.30:
            return "MEDIUM"
        return "LOW"

    def explain_account_risk(self, account_id: str) -> list:
        """Generates human-readable forensic risk drivers for an investigated account."""
        feat = self.feature_lookup.get(account_id)
        if not feat:
            return []

        drivers = []
        cycles = int(feat.get("cycle_count", 0))
        if cycles > 0:
            drivers.append({
                "signal": "Circular Laundering Loop",
                "severity": "CRITICAL",
                "detail": f"Participates in {cycles} closed-loop transaction cycle(s) (min hop length: {int(feat.get('min_cycle_length', 0))}).",
            })

        shared_dev = int(feat.get("max_shared_device_users", 1))
        if shared_dev >= 2:
            drivers.append({
                "signal": "Device Fingerprint Collision",
                "severity": "HIGH",
                "detail": f"Hardware device shared across {shared_dev} distinct user identities.",
            })

        shared_ip = int(feat.get("max_shared_ip_users", 1))
        if shared_ip >= 2:
            drivers.append({
                "signal": "Shared IP Subnet Cluster",
                "severity": "HIGH",
                "detail": f"Login IP address shared across {shared_ip} user profiles.",
            })

        pass_through = float(feat.get("flow_pass_through_ratio", 0.0))
        total_out = float(feat.get("total_outflow", 0.0))
        if pass_through >= 0.70 and total_out > 0:
            drivers.append({
                "signal": "Money-Mule Pass-Through Velocity",
                "severity": "HIGH",
                "detail": f"Pass-through ratio of {pass_through:.2f} with ${total_out:,.2f} outbound volume.",
            })

        net_risk = float(feat.get("net_risk_index", 0.0))
        if net_risk > 0.15:
            drivers.append({
                "signal": "Fraud-Seeded PageRank Contagion",
                "severity": "MEDIUM",
                "detail": f"Elevated net contagion index ({net_risk:.4f}) relative to TrustRank baseline.",
            })

        if not drivers:
            drivers.append({
                "signal": "Normal Structural Baseline",
                "severity": "LOW",
                "detail": "No circular loops, shared device collisions, or abnormal flow velocity detected.",
            })
        return drivers

    def build_ego_network(self, account_id: str) -> dict:
        """Builds a 1-hop multi-partite Cytoscape.js ego-network around a target account."""
        if account_id not in self.risk_lookup:
            raise KeyError(f"Account '{account_id}' not found.")

        rel_tx = self.tx_df[
            (self.tx_df["sender_account"] == account_id) | (self.tx_df["receiver_account"] == account_id)
        ]
        neighbors = set(rel_tx["sender_account"]).union(set(rel_tx["receiver_account"]))
        neighbors.add(account_id)

        # Cap displayed neighborhood to top 35 most active accounts for clean visual layout
        if len(neighbors) > 35:
            peer_counts = pd.concat([rel_tx["sender_account"], rel_tx["receiver_account"]]).value_counts()
            top_peers = set(peer_counts.head(34).index)
            top_peers.add(account_id)
            neighbors = top_peers

        nodes = {}
        edges = []
        seen_edges = set()

        for acc in neighbors:
            info = self.risk_lookup.get(acc, {})
            feat = self.feature_lookup.get(acc, {})
            nodes[acc] = {
                "data": {
                    "id": acc,
                    "label": acc,
                    "node_type": "Account",
                    "is_focal": acc == account_id,
                    "fraud_probability": round(float(info.get("fraud_probability", 0.0)), 4),
                    "risk_tier": str(info.get("risk_tier", "LOW")),
                    "community_size": int(info.get("community_size", 1)),
                    "cycle_count": int(info.get("cycle_count", 0)),
                    "net_risk_index": round(float(info.get("net_risk_index", 0.0)), 4),
                    "total_inflow": round(float(feat.get("total_inflow", 0.0)), 2),
                    "total_outflow": round(float(feat.get("total_outflow", 0.0)), 2),
                    "shared_devices": int(info.get("max_shared_device_users", 1)),
                    "shared_ips": int(info.get("max_shared_ip_users", 1)),
                }
            }

        sub_tx = self.tx_df[
            self.tx_df["sender_account"].isin(neighbors) & self.tx_df["receiver_account"].isin(neighbors)
        ]
        grouped = (
            sub_tx.groupby(["sender_account", "receiver_account"])
            .agg(tx_count=("tx_amount", "count"), total_amount=("tx_amount", "sum"))
            .reset_index()
        )
        for _, row in grouped.iterrows():
            src, dst = row["sender_account"], row["receiver_account"]
            eid = f"TX_{src}_{dst}"
            if eid not in seen_edges:
                seen_edges.add(eid)
                edges.append({
                    "data": {
                        "id": eid,
                        "source": src,
                        "target": dst,
                        "edge_type": "SENT_FUNDS",
                        "tx_count": int(row["tx_count"]),
                        "amount": round(float(row["total_amount"]), 2),
                        "label": f"${row['total_amount']:,.0f}",
                    }
                })

        # Attach focal account's devices & IPs + any neighbor accounts sharing them
        for dev_id in self.acc_to_devices.get(account_id, set()):
            node_key = f"DEV:{dev_id}"
            linked = [a for a in neighbors if dev_id in self.acc_to_devices.get(a, set())]
            nodes[node_key] = {
                "data": {
                    "id": node_key,
                    "label": dev_id,
                    "node_type": "Device",
                    "risk_tier": "INFRASTRUCTURE",
                    "linked_accounts": len(linked),
                }
            }
            for acc in linked:
                eid = f"DEVLINK_{acc}_{dev_id}"
                if eid not in seen_edges:
                    seen_edges.add(eid)
                    edges.append({
                        "data": {
                            "id": eid,
                            "source": acc,
                            "target": node_key,
                            "edge_type": "USES_DEVICE",
                            "label": "Device",
                        }
                    })

        for ip_val in self.acc_to_ips.get(account_id, set()):
            node_key = f"IP:{ip_val}"
            linked = [a for a in neighbors if ip_val in self.acc_to_ips.get(a, set())]
            nodes[node_key] = {
                "data": {
                    "id": node_key,
                    "label": ip_val,
                    "node_type": "IP",
                    "risk_tier": "INFRASTRUCTURE",
                    "linked_accounts": len(linked),
                }
            }
            for acc in linked:
                eid = f"IPLINK_{acc}_{ip_val}"
                if eid not in seen_edges:
                    seen_edges.add(eid)
                    edges.append({
                        "data": {
                            "id": eid,
                            "source": acc,
                            "target": node_key,
                            "edge_type": "USES_IP",
                            "label": "IP",
                        }
                    })

        return {
            "account_id": account_id,
            "summary": self.risk_lookup[account_id],
            "metrics": self.feature_lookup.get(account_id, {}),
            "risk_drivers": self.explain_account_risk(account_id),
            "elements": {"nodes": list(nodes.values()), "edges": edges},
        }

    def simulate_risk(self, req: RiskSimulationRequest) -> dict:
        """Runs live XGBoost inference under simulated behavioral/topological stress."""
        if req.account_id not in self.feature_lookup:
            raise KeyError(f"Account '{req.account_id}' not found.")

        base_row = dict(self.feature_lookup[req.account_id])
        sim_row = dict(base_row)

        if req.added_cycles > 0:
            sim_row["cycle_count"] = float(sim_row.get("cycle_count", 0)) + req.added_cycles
            sim_row["in_scc_ring"] = 1.0
            if sim_row.get("min_cycle_length", 0) == 0:
                sim_row["min_cycle_length"] = 3.0

        if req.shared_device_users is not None:
            sim_row["max_shared_device_users"] = float(req.shared_device_users)

        if req.shared_ip_users is not None:
            sim_row["max_shared_ip_users"] = float(req.shared_ip_users)

        if req.additional_outflow > 0:
            sim_row["total_outflow"] = float(sim_row.get("total_outflow", 0.0)) + req.additional_outflow
            inflow = float(sim_row.get("total_inflow", 0.0))
            outflow = sim_row["total_outflow"]
            sim_row["net_flow_imbalance"] = inflow - outflow
            max_side = max(inflow, outflow)
            sim_row["flow_pass_through_ratio"] = (min(inflow, outflow) / max_side) if max_side > 0 else 0.0

        if req.fraud_ppr_multiplier != 1.0:
            sim_row["fraud_ppr_score"] = float(sim_row.get("fraud_ppr_score", 0.0)) * req.fraud_ppr_multiplier
            sim_row["fraud_to_trust_ratio"] = sim_row["fraud_ppr_score"] / (
                float(sim_row.get("trustrank_score", 0.0)) + 1e-6
            )

        X_base = pd.DataFrame([[float(base_row.get(c, 0.0)) for c in self.feature_cols]], columns=self.feature_cols)
        X_sim = pd.DataFrame([[float(sim_row.get(c, 0.0)) for c in self.feature_cols]], columns=self.feature_cols)

        base_prob = float(self.model.predict_proba(X_base)[0, 1])
        sim_prob = float(self.model.predict_proba(X_sim)[0, 1])

        return {
            "account_id": req.account_id,
            "baseline_probability": round(base_prob, 4),
            "baseline_tier": self.assign_risk_tier(base_prob),
            "simulated_probability": round(sim_prob, 4),
            "simulated_tier": self.assign_risk_tier(sim_prob),
            "probability_delta": round(sim_prob - base_prob, 4),
            "flagged_for_sar": sim_prob >= self.threshold,
        }


app = FastAPI(
    title="Syndicated Fraud Graph Intelligence API",
    description="Real-time XGBoost & Neo4j GDS Graph Forensics Engine",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = GraphFraudIntelligenceEngine()

if os.path.isdir("dashboard"):
    app.mount("/static", StaticFiles(directory="dashboard"), name="static")


@app.get("/")
def serve_command_center():
    index_path = os.path.join("dashboard", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({
        "service": "Syndicated Fraud Graph Intelligence API",
        "status": "ONLINE",
        "docs_url": "/docs",
        "note": "Frontend dashboard/index.html will be mounted in Commit 17.",
    })


@app.get("/api/overview")
def get_overview():
    return {
        "kpis": engine.subgraphs_payload.get("kpis", {}),
        "decision_threshold": engine.threshold,
        "top_features": engine.metadata.get("top_features", {}),
    }


@app.get("/api/accounts")
def list_accounts(
    tier: Optional[str] = Query(default=None, description="Filter by CRITICAL, HIGH, MEDIUM, or LOW"),
    search: Optional[str] = Query(default=None, description="Substring search on account_id"),
    limit: int = Query(default=60, ge=1, le=500),
):
    df = engine.preds_df.copy()
    if tier and tier.upper() != "ALL":
        df = df[df["risk_tier"].str.upper() == tier.upper()]
    if search:
        df = df[df["account_id"].str.contains(search.strip(), case=False, na=False)]
    return {
        "total_matched": int(len(df)),
        "accounts": df.head(limit).to_dict(orient="records"),
    }


@app.get("/api/subgraphs")
def get_syndicate_subgraphs():
    return {
        "overview_subgraph": engine.subgraphs_payload.get("overview_subgraph", {"nodes": [], "edges": []}),
        "syndicate_rings": engine.subgraphs_payload.get("syndicate_rings", []),
    }


@app.get("/api/account/{account_id}/neighborhood")
def get_account_neighborhood(account_id: str):
    try:
        return engine.build_ego_network(account_id.strip())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/score/simulate")
def simulate_account_risk(payload: RiskSimulationRequest):
    try:
        return engine.simulate_risk(payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/account/{account_id}/sar-brief")
def generate_sar_brief(account_id: str):
    acc = account_id.strip()
    if acc not in engine.risk_lookup:
        raise HTTPException(status_code=404, detail=f"Account '{acc}' not found.")

    summary = engine.risk_lookup[acc]
    feat = engine.feature_lookup.get(acc, {})
    drivers = engine.explain_account_risk(acc)

    return {
        "report_id": f"SAR-{acc}-{datetime.now(timezone.utc).strftime('%Y%m%d')}",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "subject_account": acc,
        "risk_tier": summary["risk_tier"],
        "fraud_probability": summary["fraud_probability"],
        "financial_exposure": {
            "total_inflow": round(float(feat.get("total_inflow", 0.0)), 2),
            "total_outflow": round(float(feat.get("total_outflow", 0.0)), 2),
            "pass_through_ratio": round(float(feat.get("flow_pass_through_ratio", 0.0)), 4),
            "louvain_community_size": int(summary.get("community_size", 1)),
            "circular_loops_detected": int(summary.get("cycle_count", 0)),
        },
        "forensic_findings": drivers,
        "recommended_action": (
            "IMMEDIATE FREEZE & REGULATORY SAR FILING"
            if summary["risk_tier"] in ("CRITICAL", "HIGH")
            else "ENHANCED TRANSACTION MONITORING"
        ),
    }