# AEGIS GRAPH: Deep Graph Network Analytics for Syndicated Fraud Detection

An end-to-end graph intelligence, machine learning, and forensic investigation platform engineered to uncover organized money-laundering rings, synthetic identity clusters, and shared-infrastructure fraud syndicates across multi-partite financial networks.

---

## System Architecture

```text
+-----------------------+     +----------------------------------------+     +------------------------------+
|  Multi-Partite Graph  |     |     Neo4j GDS & NetworkX Forensics     |     |   Calibrated ML & Forensics  |
|       (Neo4j)         |---->|  - Louvain Community Clustering        |---->|  - Unified Feature Matrix    |
|  - Users & Accounts   |     |  - 16D Node2Vec Structural Embeddings  |     |  - Imbalance-Aware XGBoost   |
|  - Transactions       |     |  - Fraud Personalized PageRank &       |     |  - Probability Calibration   |
|  - Devices & IPs      |     |    TrustRank Reputation Scoring        |     |  - Cytoscape Sub-Graph JSON  |
+-----------------------+     |  - Tarjan SCC Circular Cycle Detection |     +--------------+---------------+
                              +----------------------------------------+                    |
                                                                                            v
+----------------------------------------------------------------------------------------------------------+
|                         AEGIS GRAPH Investigator Command Center (FastAPI + Cytoscape.js)                  |
|  - Live Suspect Triage Queue & Tier Filtering      - Interactive Multi-Partite Ego-Network Canvas        |
|  - Circular Laundering Loop Drill-Down             - Real-Time XGBoost "What-If" Stress Simulator        |
|  - Automated Explainable Risk Drivers              - Regulatory SAR (Suspicious Activity Report) Export  |
+----------------------------------------------------------------------------------------------------------+
```

---

## Core Analytical & Engineering Capabilities

* **Heterogeneous Property Graph (`Neo4j`):** Models `User`, `Account`, `Transaction`, `Device`, and `IP` nodes to expose non-transactional infrastructure collisions hidden from traditional tabular rule engines.
* **Unsupervised Structural Representation (`Neo4j GDS`):** Captures macro-level fraud clusters via **Louvain Community Detection** and encodes topological neighborhood roles via **16-dimensional Node2Vec** random-walk embeddings.
* **Contagion vs. Reputation Scoring (`PageRank & TrustRank`):** Contrasts fraud-seeded **Personalized PageRank** (`fraud_ppr_score`) against verified legitimate hub **TrustRank** (`trustrank_score`) to quantify guilt-by-association exposure.
* **Circular Laundering & Mule Flow Forensics (`NetworkX`):** Isolates 3-to-6-hop closed-loop payment cycles inside **Tarjan Strongly Connected Components (SCCs)**, computing bottleneck max-flow capacities and pass-through velocity ratios.
* **Calibrated Graph Classification (`XGBoost`):** Trains a stratified, imbalance-aware gradient-boosted classifier on combined embeddings, centrality scores, cycle metrics, and relational sharing signals.
* **Interactive Forensics Command Center (`FastAPI` + `Cytoscape.js`):** Serves sub-50ms risk scoring, 1-hop neighborhood exploration, live "What-If" behavioral simulations, and automated **SAR** compliance briefs.

---

## Diagnostic Visuals & Executive Report

* **Full Forensic Findings:** Read the generated [Syndicated Network Fraud Taxonomy & Graph Intelligence Report](reports/syndicated_fraud_taxonomy_report.md).

### Mid-Project Graph Topology & Embedding Validation
![Mid-Project Review Diagnostics](reports/mid_project_diagnostics.png)

### Week 3 XGBoost Evaluation & Probability Calibration
![Week 3 Model Diagnostics](reports/week3_model_diagnostics.png)

---

## Repository Structure

```text
Project 3/
├── dashboard/                         # Interactive Cytoscape.js Command Center UI
│   ├── index.html                     # Three-pane forensic triage & investigation layout
│   ├── styles.css                     # Enterprise dark-slate theme & risk tier styling
│   └── app.js                         # Graph rendering, filtering, SAR modal & simulator logic
├── data/                              # Graph datasets, extracted features & subgraph exports
│   ├── detected_cycles.json           # Top isolated circular laundering loop topologies
│   └── syndicate_subgraphs.json       # Cytoscape.js-ready multi-partite subgraphs & KPIs
├── models/                            # Trained ML model artifacts & schema metadata
│   ├── xgboost_fraud_model.json       # Serialized XGBoost fraud classification model
│   └── feature_metadata.json          # Feature schema, calibrated threshold & validation metrics
├── notebooks/                         # Exploratory graph analytics & prototyping
│   └── 01_exploratory_graph_analytics.ipynb
├── reports/                           # Diagnostic charts & executive taxonomy report
│   ├── mid_project_diagnostics.png
│   ├── week3_model_diagnostics.png
│   └── syndicated_fraud_taxonomy_report.md
├── src/                               # End-to-end data, graph, ML & API pipeline
│   ├── generate_fraud_data.py         # Synthetic multi-partite fraud ring generator
│   ├── graph_schema.py                # Neo4j constraints & index initialization
│   ├── neo4j_ingest.py                # Batch property graph ingestion pipeline
│   ├── verify_graph.py                # Property graph integrity checks
│   ├── graph_metrics.py               # Baseline degree & transaction flow metrics
│   ├── community_detection.py         # Neo4j GDS Louvain clustering
│   ├── node_embeddings.py             # Neo4j GDS 16D Node2Vec generation
│   ├── mid_project_review.py          # Week 2 verification & PCA diagnostic pipeline
│   ├── trustrank.py                   # Global PageRank, Fraud PPR & TrustRank scoring
│   ├── cycle_detection.py             # Tarjan SCC cycle detection & NetworkX max-flow
│   ├── feature_engineering.py         # Unified graph ML feature matrix builder
│   ├── train_xgboost.py               # Stratified CV, XGBoost training & calibration
│   ├── week3_diagnostics_and_subgraphs.py
│   ├── api.py                         # FastAPI real-time inference & forensics backend
│   └── generate_report.py             # Automated Markdown taxonomy report generator
├── tests/                             # Automated integration test suite
│   └── test_api.py                    # Pytest FastAPI & XGBoost endpoint verification
├── requirements.txt                   # Pinned Python dependencies
└── README.md
```

---

## Quickstart & Execution Guide

### 1. Environment Setup
Ensure **Neo4j Desktop** (with the **Graph Data Science (GDS)** plugin enabled) is running on `bolt://127.0.0.1:7687`, then activate your virtual environment and install dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Graph Analytics & ML Pipeline
Execute the stages sequentially to ingest the property graph, compute GDS algorithms, train the XGBoost classifier, and export subgraphs:

```powershell
python src/generate_fraud_data.py
python src/neo4j_ingest.py
python src/node_embeddings.py
python src/mid_project_review.py
python src/trustrank.py
python src/cycle_detection.py
python src/feature_engineering.py
python src/train_xgboost.py
python src/week3_diagnostics_and_subgraphs.py
python src/generate_report.py
```

### 3. Launch the Investigator Command Center
Start the FastAPI server and open **`http://127.0.0.1:8000`** in your browser:

```powershell
uvicorn src.api:app --reload
```

### 4. Run Automated Integration Tests
```powershell
python -m pytest -v
```

---

## FastAPI Forensics Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive **AEGIS GRAPH** Cytoscape.js Command Center UI |
| `GET` | `/api/overview` | Returns global KPI counts, decision threshold, and top XGBoost feature importances |
| `GET` | `/api/accounts` | Filters and searches scored accounts by `tier` (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) |
| `GET` | `/api/subgraphs` | Returns the high-risk multi-partite overview subgraph and top laundering loops |
| `GET` | `/api/account/{account_id}/neighborhood` | Extracts a 1-hop ego-network (`Account`, `Device`, `IP`) and explainable risk drivers |
| `POST` | `/api/score/simulate` | Runs live XGBoost inference under simulated laundering cycles, velocity, or device sharing |
| `GET` | `/api/account/{account_id}/sar-brief` | Generates a structured regulatory **Suspicious Activity Report (SAR)** JSON brief |
