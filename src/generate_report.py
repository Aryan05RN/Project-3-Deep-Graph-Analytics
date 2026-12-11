import json
import os
from datetime import datetime, timezone
import pandas as pd


class FraudTaxonomyReportGenerator:
    def __init__(
        self,
        predictions_csv="data/account_risk_predictions.csv",
        subgraphs_json="data/syndicate_subgraphs.json",
        metadata_json="models/feature_metadata.json",
        output_md="reports/syndicated_fraud_taxonomy_report.md",
    ):
        self.predictions_csv = predictions_csv
        self.subgraphs_json = subgraphs_json
        self.metadata_json = metadata_json
        self.output_md = output_md
        os.makedirs(os.path.dirname(self.output_md), exist_ok=True)

    def generate(self):
        preds_df = pd.read_csv(self.predictions_csv)
        preds_df["account_id"] = preds_df["account_id"].astype(str).str.strip()

        with open(self.subgraphs_json, "r", encoding="utf-8") as f:
            subgraphs = json.load(f)

        with open(self.metadata_json, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        kpis = subgraphs.get("kpis", {})
        rings = subgraphs.get("syndicate_rings", [])
        metrics = metadata.get("metrics", {})
        top_features = metadata.get("top_features", {})
        threshold = float(metadata.get("decision_threshold", 0.50))

        total_acc = int(kpis.get("total_accounts", len(preds_df)))
        crit_cnt = int(kpis.get("critical_risk_accounts", (preds_df["risk_tier"] == "CRITICAL").sum()))
        high_cnt = int(kpis.get("high_risk_accounts", (preds_df["risk_tier"] == "HIGH").sum()))
        med_cnt = int(kpis.get("medium_risk_accounts", (preds_df["risk_tier"] == "MEDIUM").sum()))
        low_cnt = int(kpis.get("low_risk_accounts", (preds_df["risk_tier"] == "LOW").sum()))
        ring_cnt = int(kpis.get("isolated_laundering_rings", len(rings)))

        # Empirical typology counts
        cycle_accounts = int((preds_df["cycle_count"] > 0).sum())
        shared_dev_accounts = int((preds_df["max_shared_device_users"] >= 2).sum())
        shared_ip_accounts = int((preds_df["max_shared_ip_users"] >= 2).sum())
        high_contagion_accounts = int((preds_df["net_risk_index"] > 0.15).sum())

        generated_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        lines = [
            "# Syndicated Network Fraud Taxonomy & Graph Intelligence Report",
            "",
            f"**Generated:** {generated_date} | **System:** AEGIS GRAPH Forensics Engine | **Model:** Calibrated Graph XGBoost",
            "",
            "---",
            "",
            "## 1. Executive Summary & Network Risk Posture",
            "",
            (
                f"Across **{total_acc:,} monitored accounts** in the Neo4j property graph, our multi-stage Graph Data Science (GDS) "
                f"and machine learning pipeline isolated **{crit_cnt + high_cnt:,} elevated-risk accounts** "
                f"({crit_cnt:,} `CRITICAL`, {high_cnt:,} `HIGH`) and **{ring_cnt:,} closed-loop circular laundering rings**. "
                f"By combining structural Node2Vec embeddings, Louvain community density, fraud-seeded Personalized PageRank, "
                f"TrustRank reputation scoring, and Tarjan Strongly Connected Component (SCC) cycle detection, the production "
                f"**XGBoost** classifier achieved a holdout **ROC-AUC of {metrics.get('roc_auc', 0):.4f}** and "
                f"**PR-AUC of {metrics.get('pr_auc', 0):.4f}** at a calibrated decision threshold of `{threshold:.4f}`."
            ),
            "",
            "| Risk Tier | Probability Band | Account Count | Network Share | Operational SLA |",
            "| :--- | :---: | :---: | :---: | :--- |",
            f"| **CRITICAL** | $\\ge 0.85$ | {crit_cnt:,} | {(crit_cnt / max(total_acc, 1)) * 100:.1f}% | Immediate Account Freeze & Regulatory SAR Filing |",
            f"| **HIGH** | $0.60 - 0.84$ | {high_cnt:,} | {(high_cnt / max(total_acc, 1)) * 100:.1f}% | Priority L2 Investigator Triage (< 4 Hours) |",
            f"| **MEDIUM** | $0.30 - 0.59$ | {med_cnt:,} | {(med_cnt / max(total_acc, 1)) * 100:.1f}% | Automated Step-Up Authentication & Velocity Watch |",
            f"| **LOW** | $< 0.30$ | {low_cnt:,} | {(low_cnt / max(total_acc, 1)) * 100:.1f}% | Standard Baseline Monitoring |",
            "",
            "---",
            "",
            "## 2. Multi-Partite Graph Architecture & Feature Pipeline",
            "",
            "1. **Heterogeneous Property Graph (`Neo4j`):** Models `User`, `Account`, `Transaction`, `Device`, and `IP` entities to expose hidden non-transactional bridges across ostensibly independent accounts.",
            "2. **Macro-Cluster & Structural Embeddings (`Neo4j GDS`):** Extracts macro-level **Louvain** communities alongside **16-dimensional Node2Vec** random-walk embeddings capturing local neighborhood equivalence.",
            "3. **Contagion vs. Reputation Scoring (`PageRank & TrustRank`):** Propagates risk outward from known fraud seeds (`fraud_ppr_score`) while contrasting against verified high-volume legitimate hubs (`trustrank_score`) to compute a net contagion index.",
            "4. **Circular Flow Forensics (`NetworkX`):** Decomposes directed payment corridors via Tarjan SCCs to isolate 3-to-6-hop circular laundering loops, bottleneck max-flow capacities, and pass-through mule ratios.",
            "",
            "![Mid-Project Diagnostics](mid_project_diagnostics.png)",
            "",
            "---",
            "",
            "## 3. Observed Syndicated Fraud Taxonomy",
            "",
            "| Typology ID | Fraud Pattern | Graph Signature | Flagged Accounts | Primary Forensic Control |",
            "| :--- | :--- | :--- | :---: | :--- |",
            f"| **TYP-01** | **Circular Laundering Rings** | Closed-loop 3–6 hop `SENT -> RECEIVED_BY` cycles within non-trivial SCCs | {cycle_accounts:,} | Tarjan SCC Cycle Enumeration & Bottleneck Flow |",
            f"| **TYP-02** | **Device Fingerprint Collisions** | Multiple distinct user identities authenticating from identical hardware IDs | {shared_dev_accounts:,} | Multi-Partite `USES_DEVICE` Degree Centrality |",
            f"| **TYP-03** | **Shared IP Subnet Farms** | Coordinated account clusters operating behind shared proxy/residential IPs | {shared_ip_accounts:,} | `USES_IP` Infrastructure Density & Louvain Clustering |",
            f"| **TYP-04** | **Contagion Mule Bridges** | Low-TrustRank accounts receiving high-velocity transfers from fraud seeds | {high_contagion_accounts:,} | Fraud-Seeded Personalized PageRank vs. TrustRank Ratio |",
            "",
            "### Top Isolated Circular Laundering Syndicates",
            "",
        ]

        if rings:
            lines.extend([
                "| Ring ID | Hop Length | Total Laundered Volume | Avg Fraud Probability | Participating Accounts |",
                "| :--- | :---: | :---: | :---: | :--- |",
            ])
            for ring in rings[:5]:
                accs_preview = ", ".join(ring.get("accounts", [])[:6])
                if len(ring.get("accounts", [])) > 6:
                    accs_preview += ", ..."
                lines.append(
                    f"| **{ring['ring_id']}** | {ring['hop_length']} hops | ${float(ring['total_volume']):,.2f} | "
                    f"{float(ring['avg_fraud_probability']) * 100:.1f}% | `{accs_preview}` |"
                )
        else:
            lines.append("_No closed-loop laundering rings exceeded the minimum SCC threshold._")

        lines.extend([
            "",
            "---",
            "",
            "## 4. XGBoost Classification & Feature Attribution",
            "",
            "![Week 3 Model Diagnostics](week3_model_diagnostics.png)",
            "",
            "### Validation Metrics",
            "",
            "| Evaluation Metric | Holdout Test Score | Cross-Validation Mean |",
            "| :--- | :---: | :---: |",
            f"| **ROC-AUC** | `{metrics.get('roc_auc', 0):.4f}` | `{metrics.get('cv_roc_auc_mean', 0):.4f}` |",
            f"| **PR-AUC (Average Precision)** | `{metrics.get('pr_auc', 0):.4f}` | `{metrics.get('cv_pr_auc_mean', 0):.4f}` |",
            f"| **Precision** | `{metrics.get('precision', 0):.4f}` | — |",
            f"| **Recall** | `{metrics.get('recall', 0):.4f}` | — |",
            f"| **F1-Score** | `{metrics.get('f1_score', 0):.4f}` | — |",
            "",
            "### Top 10 Predictive Graph Signals (Gain Importance)",
            "",
            "| Rank | Feature Name | Gain Importance | Signal Category |",
            "| :---: | :--- | :---: | :--- |",
        ])

        for idx, (feat, imp) in enumerate(list(top_features.items())[:10], start=1):
            if feat.startswith("emb_"):
                cat = "Node2Vec Structural Embedding"
            elif "pagerank" in feat or "ppr" in feat or "trust" in feat or "risk" in feat:
                cat = "PageRank / TrustRank Contagion"
            elif "cycle" in feat or "flow" in feat or "scc" in feat:
                cat = "Circular Flow & Velocity"
            else:
                cat = "Relational / Infrastructure Sharing"
            lines.append(f"| {idx} | `{feat}` | `{float(imp):.4f}` | {cat} |")

        lines.extend([
            "",
            "---",
            "",
            "## 5. Top 10 High-Priority Investigation Targets",
            "",
            "| Rank | Account ID | Fraud Probability | Risk Tier | Cycles | Louvain Cluster | Shared Devices | Shared IPs |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])

        for idx, row in preds_df.head(10).iterrows():
            lines.append(
                f"| {idx + 1} | `{row['account_id']}` | **{float(row['fraud_probability']) * 100:.2f}%** | "
                f"`{row['risk_tier']}` | {int(row['cycle_count'])} | {int(row['community_size'])} | "
                f"{int(row['max_shared_device_users'])} | {int(row['max_shared_ip_users'])} |"
            )

        lines.extend([
            "",
            "---",
            "",
            "## 6. Operational Deployment & Compliance Workflow",
            "",
            "* **Real-Time Inference API (`src/api.py`):** Serves sub-50ms XGBoost risk scoring, 1-hop multi-partite ego-network extraction, and counterfactual behavioral stress simulations (`/api/score/simulate`).",
            "* **Interactive Investigator Command Center (`dashboard/`):** Enables L2 analysts to triage `CRITICAL`/`HIGH` queues, inspect shared device/IP collisions via **Cytoscape.js**, and export structured **Suspicious Activity Report (SAR)** JSON dossiers (`/api/account/{id}/sar-brief`).",
            "* **Automated Regression Guardrails (`tests/test_api.py`):** Validates schema integrity, graph traversal endpoints, and Pydantic payload constraints prior to deployment.",
            "",
        ])

        with open(self.output_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        print(f"[SUCCESS] Generated Syndicated Network Fraud Taxonomy Report -> {self.output_md}")


if __name__ == "__main__":
    print("Compiling Syndicated Network Fraud Taxonomy & Architecture Report...\n")
    generator = FraudTaxonomyReportGenerator()
    generator.generate()