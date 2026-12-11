# Syndicated Network Fraud Taxonomy & Graph Intelligence Report

**Generated:** 2026-12-11 18:08 UTC | **System:** AEGIS GRAPH Forensics Engine | **Model:** Calibrated Graph XGBoost

---

## 1. Executive Summary & Network Risk Posture

Across **329 monitored accounts** in the Neo4j property graph, our multi-stage Graph Data Science (GDS) and machine learning pipeline isolated **6 elevated-risk accounts** (6 `CRITICAL`, 0 `HIGH`) and **20 closed-loop circular laundering rings**. By combining structural Node2Vec embeddings, Louvain community density, fraud-seeded Personalized PageRank, TrustRank reputation scoring, and Tarjan Strongly Connected Component (SCC) cycle detection, the production **XGBoost** classifier achieved a holdout **ROC-AUC of 1.0000** and **PR-AUC of 1.0000** at a calibrated decision threshold of `0.7500`.

| Risk Tier | Probability Band | Account Count | Network Share | Operational SLA |
| :--- | :---: | :---: | :---: | :--- |
| **CRITICAL** | $\ge 0.85$ | 6 | 1.8% | Immediate Account Freeze & Regulatory SAR Filing |
| **HIGH** | $0.60 - 0.84$ | 0 | 0.0% | Priority L2 Investigator Triage (< 4 Hours) |
| **MEDIUM** | $0.30 - 0.59$ | 0 | 0.0% | Automated Step-Up Authentication & Velocity Watch |
| **LOW** | $< 0.30$ | 323 | 98.2% | Standard Baseline Monitoring |

---

## 2. Multi-Partite Graph Architecture & Feature Pipeline

1. **Heterogeneous Property Graph (`Neo4j`):** Models `User`, `Account`, `Transaction`, `Device`, and `IP` entities to expose hidden non-transactional bridges across ostensibly independent accounts.
2. **Macro-Cluster & Structural Embeddings (`Neo4j GDS`):** Extracts macro-level **Louvain** communities alongside **16-dimensional Node2Vec** random-walk embeddings capturing local neighborhood equivalence.
3. **Contagion vs. Reputation Scoring (`PageRank & TrustRank`):** Propagates risk outward from known fraud seeds (`fraud_ppr_score`) while contrasting against verified high-volume legitimate hubs (`trustrank_score`) to compute a net contagion index.
4. **Circular Flow Forensics (`NetworkX`):** Decomposes directed payment corridors via Tarjan SCCs to isolate 3-to-6-hop circular laundering loops, bottleneck max-flow capacities, and pass-through mule ratios.

![Mid-Project Diagnostics](mid_project_diagnostics.png)

---

## 3. Observed Syndicated Fraud Taxonomy

| Typology ID | Fraud Pattern | Graph Signature | Flagged Accounts | Primary Forensic Control |
| :--- | :--- | :--- | :---: | :--- |
| **TYP-01** | **Circular Laundering Rings** | Closed-loop 3–6 hop `SENT -> RECEIVED_BY` cycles within non-trivial SCCs | 74 | Tarjan SCC Cycle Enumeration & Bottleneck Flow |
| **TYP-02** | **Device Fingerprint Collisions** | Multiple distinct user identities authenticating from identical hardware IDs | 294 | Multi-Partite `USES_DEVICE` Degree Centrality |
| **TYP-03** | **Shared IP Subnet Farms** | Coordinated account clusters operating behind shared proxy/residential IPs | 312 | `USES_IP` Infrastructure Density & Louvain Clustering |
| **TYP-04** | **Contagion Mule Bridges** | Low-TrustRank accounts receiving high-velocity transfers from fraud seeds | 4 | Fraud-Seeded Personalized PageRank vs. TrustRank Ratio |

### Top Isolated Circular Laundering Syndicates

| Ring ID | Hop Length | Total Laundered Volume | Avg Fraud Probability | Participating Accounts |
| :--- | :---: | :---: | :---: | :--- |
| **RING-006** | 4 hops | $98,866.00 | 99.5% | `ACC_0001, ACC_0002, ACC_0003, ACC_0004` |
| **RING-013** | 6 hops | $2,490.07 | 0.4% | `ACC_0031, ACC_0570, ACC_0564, ACC_0388, ACC_0360, ACC_0225` |
| **RING-004** | 5 hops | $2,224.99 | 0.4% | `ACC_0332, ACC_0591, ACC_0391, ACC_0359, ACC_0564` |
| **RING-010** | 6 hops | $2,017.59 | 0.4% | `ACC_0056, ACC_0247, ACC_0340, ACC_0215, ACC_0216, ACC_0354` |
| **RING-008** | 6 hops | $1,889.30 | 0.4% | `ACC_0031, ACC_0068, ACC_0320, ACC_0342, ACC_0360, ACC_0225` |

---

## 4. XGBoost Classification & Feature Attribution

![Week 3 Model Diagnostics](week3_model_diagnostics.png)

### Validation Metrics

| Evaluation Metric | Holdout Test Score | Cross-Validation Mean |
| :--- | :---: | :---: |
| **ROC-AUC** | `1.0000` | `1.0000` |
| **PR-AUC (Average Precision)** | `1.0000` | `1.0000` |
| **Precision** | `0.3333` | — |
| **Recall** | `1.0000` | — |
| **F1-Score** | `0.5000` | — |

### Top 10 Predictive Graph Signals (Gain Importance)

| Rank | Feature Name | Gain Importance | Signal Category |
| :---: | :--- | :---: | :--- |
| 1 | `emb_4` | `0.5734` | Node2Vec Structural Embedding |
| 2 | `emb_3` | `0.3166` | Node2Vec Structural Embedding |
| 3 | `fraud_ppr_score` | `0.1005` | PageRank / TrustRank Contagion |
| 4 | `emb_1` | `0.0065` | Node2Vec Structural Embedding |
| 5 | `emb_15` | `0.0009` | Node2Vec Structural Embedding |
| 6 | `emb_7` | `0.0008` | Node2Vec Structural Embedding |
| 7 | `max_shared_device_users` | `0.0008` | Relational / Infrastructure Sharing |
| 8 | `emb_11` | `0.0007` | Node2Vec Structural Embedding |
| 9 | `emb_0` | `0.0000` | Node2Vec Structural Embedding |
| 10 | `emb_2` | `0.0000` | Node2Vec Structural Embedding |

---

## 5. Top 10 High-Priority Investigation Targets

| Rank | Account ID | Fraud Probability | Risk Tier | Cycles | Louvain Cluster | Shared Devices | Shared IPs |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `ACC_0003` | **99.55%** | `CRITICAL` | 1 | 19 | 2 | 2 |
| 2 | `ACC_0004` | **99.52%** | `CRITICAL` | 1 | 19 | 44 | 4 |
| 3 | `ACC_0001` | **99.51%** | `CRITICAL` | 1 | 19 | 2 | 2 |
| 4 | `ACC_0002` | **99.35%** | `CRITICAL` | 1 | 19 | 3 | 4 |
| 5 | `ACC_0307` | **93.93%** | `CRITICAL` | 0 | 27 | 44 | 4 |
| 6 | `ACC_0489` | **93.82%** | `CRITICAL` | 1 | 27 | 3 | 1 |
| 7 | `ACC_0261` | **1.47%** | `LOW` | 0 | 28 | 3 | 3 |
| 8 | `ACC_0585` | **0.63%** | `LOW` | 0 | 27 | 2 | 5 |
| 9 | `ACC_0138` | **0.63%** | `LOW` | 2 | 43 | 3 | 5 |
| 10 | `ACC_0153` | **0.62%** | `LOW` | 0 | 19 | 44 | 62 |

---

## 6. Operational Deployment & Compliance Workflow

* **Real-Time Inference API (`src/api.py`):** Serves sub-50ms XGBoost risk scoring, 1-hop multi-partite ego-network extraction, and counterfactual behavioral stress simulations (`/api/score/simulate`).
* **Interactive Investigator Command Center (`dashboard/`):** Enables L2 analysts to triage `CRITICAL`/`HIGH` queues, inspect shared device/IP collisions via **Cytoscape.js**, and export structured **Suspicious Activity Report (SAR)** JSON dossiers (`/api/account/{id}/sar-brief`).
* **Automated Regression Guardrails (`tests/test_api.py`):** Validates schema integrity, graph traversal endpoints, and Pydantic payload constraints prior to deployment.
