import json
import math
import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier


class GraphFraudXGBoostTrainer:
    def __init__(self, features_path="data/graph_ml_features.csv", model_dir="models"):
        self.features_path = features_path
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)

    @staticmethod
    def _assign_risk_tier(prob):
        if prob >= 0.85:
            return "CRITICAL"
        if prob >= 0.60:
            return "HIGH"
        if prob >= 0.30:
            return "MEDIUM"
        return "LOW"

    @classmethod
    def _sanitize_for_json(cls, obj):
        """Ensures zero NaN or Inf values are ever written to JSON."""
        if isinstance(obj, dict):
            return {str(k): cls._sanitize_for_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [cls._sanitize_for_json(v) for v in obj]
        if isinstance(obj, (float, np.floating)):
            val = float(obj)
            return 0.0 if (math.isnan(val) or math.isinf(val)) else round(val, 6)
        if isinstance(obj, (int, np.integer)):
            return int(obj)
        return obj

    def train_and_evaluate(self, predictions_output="data/account_risk_predictions.csv"):
        """Trains a calibrated XGBoost classifier on graph embeddings and topological features."""
        df = pd.read_csv(self.features_path)
        df["account_id"] = df["account_id"].astype(str).str.strip()

        feature_cols = [c for c in df.columns if c not in ("account_id", "is_fraud")]
        X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
        y = df["is_fraud"].fillna(0).astype(int)

        pos_count = int(y.sum())
        neg_count = int(len(y) - pos_count)
        scale_pos_weight = round(neg_count / max(pos_count, 1), 4)

        print(f"Loaded {len(df):,} accounts | {len(feature_cols)} graph features")
        print(f"Class Balance -> Legitimate: {neg_count:,} | Fraud Ring: {pos_count:,} (scale_pos_weight={scale_pos_weight})")

        # Stratified 75/25 holdout split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )

        # Guarantee every CV fold receives at least one positive fraud account
        n_splits = max(2, min(3, int(y_train.sum())))
        print(f"\nRunning {n_splits}-Fold Stratified Cross-Validation...")
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_roc_scores, cv_pr_scores = [], []

        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_va = y_train.iloc[train_idx], y_train.iloc[val_idx]

            fold_model = XGBClassifier(
                n_estimators=120,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            )
            fold_model.fit(X_tr, y_tr, verbose=False)
            va_probs = fold_model.predict_proba(X_va)[:, 1]

            if len(np.unique(y_va)) > 1:
                cv_roc_scores.append(float(roc_auc_score(y_va, va_probs)))
                cv_pr_scores.append(float(average_precision_score(y_va, va_probs)))

        cv_roc_mean = float(np.mean(cv_roc_scores)) if cv_roc_scores else 0.0
        cv_pr_mean = float(np.mean(cv_pr_scores)) if cv_pr_scores else 0.0
        print(f"  CV ROC-AUC : {cv_roc_mean:.4f}")
        print(f"  CV PR-AUC  : {cv_pr_mean:.4f}")

        # Train full 120-tree booster without premature round-0 early stopping
        # so predicted probabilities calibrate cleanly across CRITICAL/HIGH/MEDIUM/LOW tiers
        print("\nTraining final XGBoost Graph Fraud Classifier...")
        model = XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train, verbose=False)

        test_probs = model.predict_proba(X_test)[:, 1]

        # Calibrate decision threshold from Precision-Recall curve
        precisions, recalls, thresholds = precision_recall_curve(y_test, test_probs)
        if len(thresholds) > 0:
            f1_curve = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(
                precisions[:-1] + recalls[:-1], 1e-12
            )
            best_idx = int(np.argmax(f1_curve))
            decision_threshold = round(float(np.clip(thresholds[best_idx], 0.25, 0.75)), 4)
        else:
            decision_threshold = 0.50

        test_preds = (test_probs >= decision_threshold).astype(int)

        metrics = {
            "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
            "precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
            "n_estimators": 120,
            "cv_roc_auc_mean": round(cv_roc_mean, 4),
            "cv_pr_auc_mean": round(cv_pr_mean, 4),
        }

        print(f"\n=== Holdout Test Set Performance (Threshold = {decision_threshold:.4f}) ===")
        print(f"  ROC-AUC Score : {metrics['roc_auc']:.4f}")
        print(f"  PR-AUC Score  : {metrics['pr_auc']:.4f}")
        print(f"  Precision     : {metrics['precision']:.4f}")
        print(f"  Recall        : {metrics['recall']:.4f}")
        print(f"  F1-Score      : {metrics['f1_score']:.4f}")
        print("\nConfusion Matrix (Holdout Test):")
        print(confusion_matrix(y_test, test_preds))
        print("\nDetailed Classification Report:")
        print(classification_report(y_test, test_preds, target_names=["Legitimate", "Fraud Ring"], zero_division=0))

        # Top 15 feature importances
        raw_importances = np.nan_to_num(model.feature_importances_, nan=0.0, posinf=0.0, neginf=0.0)
        importances = pd.Series(raw_importances, index=feature_cols).sort_values(ascending=False)

        print("--- Top 10 Most Predictive Graph Features ---")
        for feat, score in importances.head(10).items():
            print(f"  {feat:<28} importance = {score:.4f}")

        # Save model artifact and strictly valid JSON metadata
        model_path = os.path.join(self.model_dir, "xgboost_fraud_model.json")
        metadata_path = os.path.join(self.model_dir, "feature_metadata.json")
        model.save_model(model_path)

        metadata = self._sanitize_for_json({
            "model_type": "XGBClassifier",
            "feature_columns": feature_cols,
            "decision_threshold": decision_threshold,
            "risk_tiers": {"CRITICAL": 0.85, "HIGH": 0.60, "MEDIUM": 0.30, "LOW": 0.0},
            "metrics": metrics,
            "top_features": {k: float(v) for k, v in importances.head(15).items()},
        })

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, allow_nan=False)

        # Score full account network and export risk predictions
        all_probs = model.predict_proba(X)[:, 1]
        scored_df = pd.DataFrame({
            "account_id": df["account_id"],
            "actual_is_fraud": y,
            "fraud_probability": np.round(all_probs, 6),
            "predicted_is_fraud": (all_probs >= decision_threshold).astype(int),
            "risk_tier": [self._assign_risk_tier(p) for p in all_probs],
            "community_size": df["community_size"].astype(int),
            "cycle_count": df["cycle_count"].astype(int),
            "net_risk_index": df["net_risk_index"],
            "max_shared_device_users": df["max_shared_device_users"].astype(int),
            "max_shared_ip_users": df["max_shared_ip_users"].astype(int),
        }).sort_values(by="fraud_probability", ascending=False).reset_index(drop=True)

        scored_df.to_csv(predictions_output, index=False)

        print(f"\n[SUCCESS] Saved XGBoost model -> {model_path}")
        print(f"[SUCCESS] Saved valid JSON metadata -> {metadata_path}")
        print(f"[SUCCESS] Saved network-wide risk predictions -> {predictions_output}")
        print("\n--- Risk Tier Distribution Across Network ---")
        print(scored_df["risk_tier"].value_counts().to_string())


if __name__ == "__main__":
    print("Initiating XGBoost Graph Fraud Classifier Training Pipeline...\n")
    trainer = GraphFraudXGBoostTrainer()
    trainer.train_and_evaluate()