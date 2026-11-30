import os
import numpy as np
import pandas as pd


class GraphFeatureEngineer:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir

    def _path(self, filename):
        return os.path.join(self.data_dir, filename)

    @staticmethod
    def _find_col(df, keyword, fallback_idx=0):
        matches = [c for c in df.columns if keyword.lower() in c.lower()]
        return matches[0] if matches else df.columns[fallback_idx]

    def _build_relational_sharing_features(self):
        """Computes shared device, shared IP, and multi-account exposure per account."""
        accounts_df = pd.read_csv(self._path("user_accounts.csv"))
        devices_df = pd.read_csv(self._path("user_devices.csv"))
        ips_df = pd.read_csv(self._path("user_ips.csv"))

        acc_user_col = self._find_col(accounts_df, "user", 0)
        acc_id_col = self._find_col(accounts_df, "account", 1)
        accounts_df = accounts_df[[acc_user_col, acc_id_col]].copy()
        accounts_df.columns = ["user_id", "account_id"]
        accounts_df["user_id"] = accounts_df["user_id"].astype(str).str.strip()
        accounts_df["account_id"] = accounts_df["account_id"].astype(str).str.strip()

        # Accounts owned per user
        user_acc_counts = (
            accounts_df.groupby("user_id")["account_id"]
            .nunique()
            .rename("user_account_count")
            .reset_index()
        )

        # Shared device density per user
        dev_user_col = self._find_col(devices_df, "user", 0)
        dev_id_col = [c for c in devices_df.columns if c != dev_user_col][0]
        devices_df = devices_df[[dev_user_col, dev_id_col]].copy()
        devices_df.columns = ["user_id", "device_id"]
        devices_df["user_id"] = devices_df["user_id"].astype(str).str.strip()
        devices_df["device_id"] = devices_df["device_id"].astype(str).str.strip()

        users_per_device = devices_df.groupby("device_id")["user_id"].transform("nunique")
        devices_df["shared_device_users"] = users_per_device
        user_device_risk = (
            devices_df.groupby("user_id")["shared_device_users"]
            .max()
            .rename("max_shared_device_users")
            .reset_index()
        )

        # Shared IP density per user
        ip_user_col = self._find_col(ips_df, "user", 0)
        ip_id_col = [c for c in ips_df.columns if c != ip_user_col][0]
        ips_df = ips_df[[ip_user_col, ip_id_col]].copy()
        ips_df.columns = ["user_id", "ip_address"]
        ips_df["user_id"] = ips_df["user_id"].astype(str).str.strip()
        ips_df["ip_address"] = ips_df["ip_address"].astype(str).str.strip()

        users_per_ip = ips_df.groupby("ip_address")["user_id"].transform("nunique")
        ips_df["shared_ip_users"] = users_per_ip
        user_ip_risk = (
            ips_df.groupby("user_id")["shared_ip_users"]
            .max()
            .rename("max_shared_ip_users")
            .reset_index()
        )

        rel_df = (
            accounts_df.merge(user_acc_counts, on="user_id", how="left")
            .merge(user_device_risk, on="user_id", how="left")
            .merge(user_ip_risk, on="user_id", how="left")
            .drop(columns=["user_id"])
            .drop_duplicates(subset=["account_id"])
        )
        return rel_df

    def _build_transaction_labels_and_velocity(self):
        """Extracts transaction velocity and ground-truth synthetic fraud labels per account."""
        tx_df = pd.read_csv(self._path("transactions.csv"))
        tx_df["sender_account"] = tx_df["sender_account"].astype(str).str.strip()
        tx_df["receiver_account"] = tx_df["receiver_account"].astype(str).str.strip()

        sent_counts = tx_df["sender_account"].value_counts().rename("sent_tx_count")
        recv_counts = tx_df["receiver_account"].value_counts().rename("received_tx_count")

        all_tx_accounts = sorted(
            set(tx_df["sender_account"]).union(set(tx_df["receiver_account"]))
        )
        vel_df = pd.DataFrame({"account_id": all_tx_accounts})
        vel_df["sent_tx_count"] = vel_df["account_id"].map(sent_counts).fillna(0).astype(int)
        vel_df["received_tx_count"] = vel_df["account_id"].map(recv_counts).fillna(0).astype(int)
        vel_df["total_tx_count"] = vel_df["sent_tx_count"] + vel_df["received_tx_count"]

        fraud_mask = tx_df["is_synthetic_fraud"].astype(str).str.lower().isin(["1", "true"])
        fraud_tx = tx_df[fraud_mask]
        fraud_accounts = set(fraud_tx["sender_account"]).union(set(fraud_tx["receiver_account"]))
        vel_df["is_fraud"] = vel_df["account_id"].isin(fraud_accounts).astype(int)

        return vel_df

    def build_feature_matrix(self, output_filename="graph_ml_features.csv"):
        """Merges Node2Vec, Louvain, TrustRank, Cycle/Flow, and Relational features."""
        print("Loading upstream graph algorithm artifacts...")
        emb_df = pd.read_csv(self._path("node_embeddings.csv"))
        louvain_df = pd.read_csv(self._path("louvain_communities.csv"))
        trust_df = pd.read_csv(self._path("trustrank_scores.csv"))
        flow_df = pd.read_csv(self._path("network_flow_features.csv"))

        for df in (emb_df, louvain_df, trust_df, flow_df):
            df["account_id"] = df["account_id"].astype(str).str.strip()

        # Keep community_size as structural cluster feature (drop raw arbitrary communityId)
        louvain_clean = louvain_df[["account_id", "community_size"]].drop_duplicates("account_id")
        trust_clean = trust_df.drop_duplicates("account_id")
        flow_clean = flow_df.drop_duplicates("account_id")

        rel_df = self._build_relational_sharing_features()
        vel_df = self._build_transaction_labels_and_velocity()

        print("Merging structural embeddings, centrality, cycle flow, and relational features...")
        master_df = (
            emb_df.merge(louvain_clean, on="account_id", how="left")
            .merge(trust_clean, on="account_id", how="left")
            .merge(flow_clean, on="account_id", how="left")
            .merge(rel_df, on="account_id", how="left")
            .merge(vel_df, on="account_id", how="left")
        )

        # Fill missing values cleanly
        master_df["is_fraud"] = master_df["is_fraud"].fillna(0).astype(int)
        numeric_cols = [c for c in master_df.columns if c not in ("account_id", "is_fraud")]
        master_df[numeric_cols] = master_df[numeric_cols].fillna(0.0)

        # Derived interaction features for tree-based splitting
        master_df["net_flow_imbalance"] = (
            master_df["total_inflow"] - master_df["total_outflow"]
        ).round(2)
        master_df["fraud_to_trust_ratio"] = (
            master_df["fraud_ppr_score"] / (master_df["trustrank_score"] + 1e-6)
        ).round(6)

        output_path = self._path(output_filename)
        master_df.to_csv(output_path, index=False)

        fraud_count = int(master_df["is_fraud"].sum())
        fraud_pct = (fraud_count / len(master_df)) * 100 if len(master_df) else 0.0

        print(f"\n[SUCCESS] Consolidated Graph ML Feature Matrix -> {output_path}")
        print(f"  Total Accounts: {len(master_df):,}")
        print(f"  Total Features: {len(master_df.columns) - 2} (16 Node2Vec + {len(master_df.columns) - 18} Topological/Flow/Relational)")
        print(f"  Fraud Ring Accounts (Target = 1): {fraud_count:,} ({fraud_pct:.2f}%)")

        # Show top non-embedding features correlated with syndicated fraud
        non_emb_cols = [
            c for c in master_df.columns
            if not c.startswith("emb_") and c not in ("account_id", "is_fraud")
        ]
        corrs = (
            master_df[non_emb_cols]
            .corrwith(master_df["is_fraud"])
            .abs()
            .sort_values(ascending=False)
            .head(8)
        )
        print("\n--- Top Topological & Relational Signals Correlated with Fraud ---")
        for feat, val in corrs.items():
            print(f"  {feat:<28} |r| = {val:.4f}")


if __name__ == "__main__":
    print("Initiating Graph Feature Engineering Pipeline...\n")
    engineer = GraphFeatureEngineer(data_dir="data")
    engineer.build_feature_matrix()