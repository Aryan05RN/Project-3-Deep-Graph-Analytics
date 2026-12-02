import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve


class Week3DiagnosticsAndSubgraphExporter:
    def __init__(self, data_dir="data", model_dir="models", report_dir="reports"):
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.report_dir = report_dir
        os.makedirs(self.report_dir, exist_ok=True)

    @staticmethod
    def _find_col(df, keyword, fallback_idx=0):
        matches = [c for c in df.columns if keyword.lower() in c.lower()]
        if matches:
            return matches[0]
        return df.columns[fallback_idx] if fallback_idx is not None else None

    def generate_model_diagnostics(
        self,
        predictions_csv="data/account_risk_predictions.csv",
        metadata_json="models/feature_metadata.json",
        output_png="reports/week3_model_diagnostics.png",
    ):
        """Generates a 3-panel XGBoost evaluation & feature importance diagnostic figure."""
        preds_df = pd.read_csv(predictions_csv)
        with open(metadata_json, "r", encoding="utf-8") as f:
            meta = json.load(f)

        y_true = preds_df["actual_is_fraud"].astype(int).values
        y_prob = preds_df["fraud_probability"].astype(float).values
        threshold = float(meta.get("decision_threshold", 0.50))
        metrics = meta.get("metrics", {})
        top_features = meta.get("top_features", {})

        plt.style.use("dark_background")
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
        fig.patch.set_facecolor("#0F172A")
        for ax in axes:
            ax.set_facecolor("#1E293B")
            ax.grid(True, alpha=0.18, color="#94A3B8")

        # Panel 1: ROC & Precision-Recall Curves
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        axes[0].plot(fpr, tpr, color="#38BDF8", lw=2.2, label=f"ROC Curve (AUC = {metrics.get('roc_auc', 0):.3f})")
        axes[0].plot(rec, prec, color="#F59E0B", lw=2.2, linestyle="--", label=f"PR Curve (AUC = {metrics.get('pr_auc', 0):.3f})")
        axes[0].set_title("XGBoost ROC & Precision-Recall Curves", fontsize=11, fontweight="bold", color="#F8FAFC")
        axes[0].set_xlabel("False Positive Rate / Recall", color="#CBD5E1")
        axes[0].set_ylabel("True Positive Rate / Precision", color="#CBD5E1")
        axes[0].legend(loc="lower left", facecolor="#0F172A", edgecolor="#334155")

        # Panel 2: Top 10 Graph Feature Importances
        feat_items = list(top_features.items())[:10][::-1]
        feat_names = [k for k, _ in feat_items]
        feat_vals = [v for _, v in feat_items]
        axes[1].barh(feat_names, feat_vals, color="#2DD4BF", edgecolor="#0F172A")
        axes[1].set_title("Top 10 Predictive Graph Features", fontsize=11, fontweight="bold", color="#F8FAFC")
        axes[1].set_xlabel("Gain Importance", color="#CBD5E1")
        axes[1].tick_params(axis="y", labelsize=8.5)

        # Panel 3: Calibrated Fraud Probability Separation
        legit_probs = y_prob[y_true == 0]
        fraud_probs = y_prob[y_true == 1]
        bins = np.linspace(0, 1, 22)
        axes[2].hist(legit_probs, bins=bins, alpha=0.75, color="#3B82F6", label="Legitimate Accounts")
        axes[2].hist(fraud_probs, bins=bins, alpha=0.85, color="#EF4444", label="Syndicated Fraud Accounts")
        axes[2].axvline(threshold, color="#FACC15", linestyle="--", lw=1.8, label=f"Decision Threshold ({threshold:.2f})")
        axes[2].set_yscale("log")
        axes[2].set_title("Node Fraud Probability Separation (Log Scale)", fontsize=11, fontweight="bold", color="#F8FAFC")
        axes[2].set_xlabel("Predicted Fraud Probability", color="#CBD5E1")
        axes[2].set_ylabel("Account Count (Log)", color="#CBD5E1")
        axes[2].legend(loc="upper center", facecolor="#0F172A", edgecolor="#334155", fontsize=8.5)

        plt.tight_layout()
        plt.savefig(output_png, dpi=160, facecolor=fig.get_facecolor())
        plt.close()
        print(f"[SUCCESS] Saved Week 3 model diagnostic visual -> {output_png}")
        return preds_df, meta

    def export_cytoscape_subgraphs(
        self,
        preds_df,
        meta,
        cycles_json="data/detected_cycles.json",
        output_json="data/syndicate_subgraphs.json",
    ):
        """Builds Cytoscape.js-ready multi-partite subgraphs (Accounts, Transactions, Devices, IPs)."""
        preds_df["account_id"] = preds_df["account_id"].astype(str).str.strip()
        risk_lookup = preds_df.set_index("account_id").to_dict(orient="index")

        # Load transactional corridors and shared infrastructure tables
        tx_df = pd.read_csv(os.path.join(self.data_dir, "transactions.csv"))
        tx_df["sender_account"] = tx_df["sender_account"].astype(str).str.strip()
        tx_df["receiver_account"] = tx_df["receiver_account"].astype(str).str.strip()
        amt_col = self._find_col(tx_df, "amount", None)
        tx_df["tx_amount"] = pd.to_numeric(tx_df[amt_col], errors="coerce").fillna(0.0) if amt_col else 0.0

        acc_df = pd.read_csv(os.path.join(self.data_dir, "user_accounts.csv"))
        dev_df = pd.read_csv(os.path.join(self.data_dir, "user_devices.csv"))
        ip_df = pd.read_csv(os.path.join(self.data_dir, "user_ips.csv"))

        acc_u = self._find_col(acc_df, "user", 0)
        acc_a = self._find_col(acc_df, "account", 1)
        user_to_accounts = (
            acc_df.assign(u=acc_df[acc_u].astype(str).str.strip(), a=acc_df[acc_a].astype(str).str.strip())
            .groupby("u")["a"]
            .apply(list)
            .to_dict()
        )

        dev_u = self._find_col(dev_df, "user", 0)
        dev_d = [c for c in dev_df.columns if c != dev_u][0]
        acc_to_devices = {}
        for _, row in dev_df.iterrows():
            u_id = str(row[dev_u]).strip()
            d_id = str(row[dev_d]).strip()
            for a_id in user_to_accounts.get(u_id, []):
                acc_to_devices.setdefault(a_id, set()).add(d_id)

        ip_u = self._find_col(ip_df, "user", 0)
        ip_i = [c for c in ip_df.columns if c != ip_u][0]
        acc_to_ips = {}
        for _, row in ip_df.iterrows():
            u_id = str(row[ip_u]).strip()
            ip_val = str(row[ip_i]).strip()
            for a_id in user_to_accounts.get(u_id, []):
                acc_to_ips.setdefault(a_id, set()).add(ip_val)

        def build_cytoscape_elements(seed_accounts, include_infrastructure=True):
            nodes = {}
            edges = []
            seen_edges = set()
            seed_set = set(seed_accounts)

            for acc in seed_set:
                info = risk_lookup.get(acc, {})
                prob = float(info.get("fraud_probability", 0.0))
                tier = str(info.get("risk_tier", "LOW"))
                nodes[acc] = {
                    "data": {
                        "id": acc,
                        "label": acc,
                        "node_type": "Account",
                        "fraud_probability": round(prob, 4),
                        "risk_tier": tier,
                        "community_size": int(info.get("community_size", 1)),
                        "cycle_count": int(info.get("cycle_count", 0)),
                        "net_risk_index": round(float(info.get("net_risk_index", 0.0)), 4),
                        "shared_devices": int(info.get("max_shared_device_users", 1)),
                        "shared_ips": int(info.get("max_shared_ip_users", 1)),
                    }
                }

            # Add directed transaction edges among seed accounts
            sub_tx = tx_df[
                tx_df["sender_account"].isin(seed_set) & tx_df["receiver_account"].isin(seed_set)
            ]
            grouped_tx = (
                sub_tx.groupby(["sender_account", "receiver_account"])
                .agg(tx_count=("tx_amount", "count"), total_amount=("tx_amount", "sum"))
                .reset_index()
            )
            for _, row in grouped_tx.iterrows():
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
                            "label": f"${row['total_amount']:,.0f} ({int(row['tx_count'])}x)",
                        }
                    })

            # Attach shared Device & IP nodes bridging multiple suspect accounts
            if include_infrastructure:
                device_usage = {}
                ip_usage = {}
                for acc in seed_set:
                    for d in acc_to_devices.get(acc, set()):
                        device_usage.setdefault(d, []).append(acc)
                    for ip in acc_to_ips.get(acc, set()):
                        ip_usage.setdefault(ip, []).append(acc)

                for dev_id, linked_accs in device_usage.items():
                    if len(linked_accs) >= 2:
                        node_key = f"DEV:{dev_id}"
                        nodes[node_key] = {
                            "data": {
                                "id": node_key,
                                "label": dev_id,
                                "node_type": "Device",
                                "risk_tier": "INFRASTRUCTURE",
                                "linked_accounts": len(linked_accs),
                            }
                        }
                        for acc in linked_accs:
                            eid = f"DEVLINK_{acc}_{dev_id}"
                            if eid not in seen_edges:
                                seen_edges.add(eid)
                                edges.append({
                                    "data": {
                                        "id": eid,
                                        "source": acc,
                                        "target": node_key,
                                        "edge_type": "USES_DEVICE",
                                        "label": "Shared Device",
                                    }
                                })

                for ip_val, linked_accs in ip_usage.items():
                    if len(linked_accs) >= 2:
                        node_key = f"IP:{ip_val}"
                        nodes[node_key] = {
                            "data": {
                                "id": node_key,
                                "label": ip_val,
                                "node_type": "IP",
                                "risk_tier": "INFRASTRUCTURE",
                                "linked_accounts": len(linked_accs),
                            }
                        }
                        for acc in linked_accs:
                            eid = f"IPLINK_{acc}_{ip_val}"
                            if eid not in seen_edges:
                                seen_edges.add(eid)
                                edges.append({
                                    "data": {
                                        "id": eid,
                                        "source": acc,
                                        "target": node_key,
                                        "edge_type": "USES_IP",
                                        "label": "Shared IP",
                                    }
                                })

            return {"nodes": list(nodes.values()), "edges": edges}

        # 1. Global High-Risk Syndicate Subgraph (Top 40 highest-risk accounts + shared infrastructure)
        flagged_df = preds_df[preds_df["risk_tier"].isin(["CRITICAL", "HIGH"])]
        if len(flagged_df) < 15:
            flagged_df = preds_df.head(35)
        else:
            flagged_df = flagged_df.head(45)

        overview_elements = build_cytoscape_elements(flagged_df["account_id"].tolist(), include_infrastructure=True)

        # 2. Enrich top circular laundering rings for drill-down investigation
        rings_raw = []
        if os.path.exists(cycles_json):
            with open(cycles_json, "r", encoding="utf-8") as f:
                rings_raw = json.load(f)

        enriched_rings = []
        for ring in rings_raw[:15]:
            ring_accs = [str(a) for a in ring.get("accounts", [])]
            avg_prob = float(
                np.mean([risk_lookup.get(a, {}).get("fraud_probability", 0.0) for a in ring_accs])
            ) if ring_accs else 0.0
            enriched_rings.append({
                "ring_id": ring["ring_id"],
                "hop_length": ring["hop_length"],
                "total_volume": ring["total_volume"],
                "avg_fraud_probability": round(avg_prob, 4),
                "accounts": ring_accs,
                "elements": build_cytoscape_elements(ring_accs, include_infrastructure=True),
            })

        tier_counts = preds_df["risk_tier"].value_counts().to_dict()
        payload = {
            "kpis": {
                "total_accounts": int(len(preds_df)),
                "critical_risk_accounts": int(tier_counts.get("CRITICAL", 0)),
                "high_risk_accounts": int(tier_counts.get("HIGH", 0)),
                "medium_risk_accounts": int(tier_counts.get("MEDIUM", 0)),
                "low_risk_accounts": int(tier_counts.get("LOW", 0)),
                "isolated_laundering_rings": int(len(rings_raw)),
                "model_metrics": meta.get("metrics", {}),
            },
            "overview_subgraph": overview_elements,
            "syndicate_rings": enriched_rings,
        }

        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        print(f"[SUCCESS] Exported Cytoscape-ready syndicate subgraphs -> {output_json}")
        print(
            f"  Overview Subgraph: {len(overview_elements['nodes'])} nodes | {len(overview_elements['edges'])} edges"
        )
        print(f"  Enriched Laundering Rings Packaged: {len(enriched_rings)}")


if __name__ == "__main__":
    print("Running Week 3 Diagnostic & Syndicate Sub-Graph Export Pipeline...\n")
    exporter = Week3DiagnosticsAndSubgraphExporter()
    preds, metadata = exporter.generate_model_diagnostics()
    exporter.export_cytoscape_subgraphs(preds, metadata)