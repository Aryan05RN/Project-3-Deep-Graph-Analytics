const TIER_COLORS = {
  CRITICAL: "#ef4444",
  HIGH: "#f97316",
  MEDIUM: "#eab308",
  LOW: "#10b981",
  INFRASTRUCTURE: "#a855f7",
};

const state = {
  cy: null,
  overviewData: null,
  subgraphsData: null,
  selectedTier: "ALL",
  searchQuery: "",
  selectedAccountId: null,
  currentSarPayload: null,
};

document.addEventListener("DOMContentLoaded", async () => {
  initTabs();
  initGraphCanvas();
  bindControls();

  await Promise.all([
    loadOverviewTelemetry(),
    loadSuspectQueue(),
    loadSyndicateSubgraphs(),
  ]);
});

function initTabs() {
  document.querySelectorAll("[data-left-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-left-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.leftTab;
      document.getElementById("leftTabTriage").classList.toggle("active", target === "triage");
      document.getElementById("leftTabRings").classList.toggle("active", target === "rings");
    });
  });

  document.querySelectorAll("[data-right-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-right-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.rightTab;
      document.getElementById("rightTabForensics").classList.toggle("active", target === "forensics");
      document.getElementById("rightTabSimulator").classList.toggle("active", target === "simulator");
    });
  });
}

function initGraphCanvas() {
  state.cy = cytoscape({
    container: document.getElementById("cy"),
    wheelSensitivity: 0.25,
    style: [
      {
        selector: "node[node_type='Account']",
        style: {
          "background-color": (ele) => TIER_COLORS[ele.data("risk_tier")] || "#38bdf8",
          "width": (ele) => 22 + (ele.data("fraud_probability") || 0) * 24,
          "height": (ele) => 22 + (ele.data("fraud_probability") || 0) * 24,
          "label": "data(label)",
          "color": "#f8fafc",
          "font-family": "JetBrains Mono, monospace",
          "font-size": "9px",
          "text-valign": "bottom",
          "text-margin-y": 4,
          "border-width": (ele) => (ele.data("is_focal") ? 3.5 : 1.5),
          "border-color": (ele) => (ele.data("is_focal") ? "#38bdf8" : "#0f172a"),
        },
      },
      {
        selector: "node[node_type='Device']",
        style: {
          "shape": "diamond",
          "background-color": "#a855f7",
          "width": 24,
          "height": 24,
          "label": "data(label)",
          "color": "#e9d5ff",
          "font-family": "JetBrains Mono, monospace",
          "font-size": "8.5px",
          "text-valign": "bottom",
          "text-margin-y": 4,
          "border-width": 1.5,
          "border-color": "#3b0764",
        },
      },
      {
        selector: "node[node_type='IP']",
        style: {
          "shape": "hexagon",
          "background-color": "#06b6d4",
          "width": 23,
          "height": 23,
          "label": "data(label)",
          "color": "#cffafe",
          "font-family": "JetBrains Mono, monospace",
          "font-size": "8.5px",
          "text-valign": "bottom",
          "text-margin-y": 4,
          "border-width": 1.5,
          "border-color": "#083344",
        },
      },
      {
        selector: "edge[edge_type='SENT_FUNDS']",
        style: {
          "width": (ele) => Math.min(5.5, 1.4 + Math.log10((ele.data("amount") || 1) + 1)),
          "line-color": "#475569",
          "target-arrow-color": "#94a3b8",
          "target-arrow-shape": "triangle",
          "curve-style": "bezier",
          "label": "data(label)",
          "font-family": "JetBrains Mono, monospace",
          "font-size": "8px",
          "color": "#94a3b8",
          "text-rotation": "autorotate",
          "text-background-color": "#070b14",
          "text-background-opacity": 0.75,
          "text-background-padding": "2px",
        },
      },
      {
        selector: "edge[edge_type='USES_DEVICE']",
        style: {
          "width": 1.4,
          "line-style": "dashed",
          "line-color": "#a855f7",
          "curve-style": "bezier",
          "opacity": 0.75,
        },
      },
      {
        selector: "edge[edge_type='USES_IP']",
        style: {
          "width": 1.4,
          "line-style": "dotted",
          "line-color": "#06b6d4",
          "curve-style": "bezier",
          "opacity": 0.75,
        },
      },
      {
        selector: ":selected",
        style: {
          "border-width": 3.5,
          "border-color": "#38bdf8",
        },
      },
    ],
  });

  // Node click -> drill down into Account ego-network
  state.cy.on("tap", "node", (evt) => {
    const data = evt.target.data();
    if (data.node_type === "Account") {
      inspectAccount(data.id);
    }
  });

  // Hover telemetry tooltip
  const tooltip = document.getElementById("hoverTooltip");
  state.cy.on("mouseover", "node, edge", (evt) => {
    const d = evt.target.data();
    let html = "";
    if (d.node_type === "Account") {
      html = `<strong>${d.id}</strong> [${d.risk_tier}]<br/>Fraud Prob: ${(d.fraud_probability * 100).toFixed(1)}% &bull; Cycles: ${d.cycle_count} &bull; Cluster: ${d.community_size}`;
    } else if (d.node_type === "Device" || d.node_type === "IP") {
      html = `<strong>${d.node_type}: ${d.label}</strong><br/>Shared across ${d.linked_accounts} account(s)`;
    } else if (d.edge_type === "SENT_FUNDS") {
      html = `<strong>${d.source} &rarr; ${d.target}</strong><br/>Volume: $${Number(d.amount).toLocaleString()} (${d.tx_count} tx)`;
    } else {
      html = `<strong>${d.edge_type}</strong>: ${d.source} &harr; ${d.target}`;
    }
    tooltip.innerHTML = html;
    tooltip.classList.remove("hidden");
  });

  state.cy.on("mouseout", "node, edge", () => {
    tooltip.classList.add("hidden");
  });
}

function bindControls() {
  // Tier filter pills
  document.getElementById("tierPills").addEventListener("click", (e) => {
    if (!e.target.classList.contains("pill")) return;
    document.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
    e.target.classList.add("active");
    state.selectedTier = e.target.dataset.tier;
    loadSuspectQueue();
  });

  // Debounced search input
  let debounceTimer;
  document.getElementById("accountSearchInput").addEventListener("input", (e) => {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => {
      state.searchQuery = e.target.value.trim();
      loadSuspectQueue();
    }, 220);
  });

  // Overview reset
  document.getElementById("btnResetOverview").addEventListener("click", () => {
    if (!state.subgraphsData) return;
    document.querySelectorAll(".suspect-item, .ring-item").forEach((el) => el.classList.remove("selected"));
    renderGraphElements(
      state.subgraphsData.overview_subgraph,
      "SYNDICATE OVERVIEW",
      "High-Risk Multi-Partite Network & Shared Infrastructure"
    );
  });

  // Layout switcher
  document.getElementById("layoutSelector").addEventListener("change", () => {
    runGraphLayout();
  });

  // Toggle Devices/IPs visibility
  document.getElementById("toggleInfra").addEventListener("change", (e) => {
    const show = e.target.checked;
    const infraEles = state.cy.elements("node[node_type='Device'], node[node_type='IP'], edge[edge_type='USES_DEVICE'], edge[edge_type='USES_IP']");
    infraEles.style("display", show ? "element" : "none");
  });

  // Toggle edge labels
  document.getElementById("toggleEdgeLabels").addEventListener("change", (e) => {
    const show = e.target.checked;
    state.cy.edges("[edge_type='SENT_FUNDS']").style("label", show ? (ele) => ele.data("label") : "");
  });

  // Fit & Export PNG
  document.getElementById("btnFitGraph").addEventListener("click", () => {
    state.cy.fit(undefined, 32);
  });

  document.getElementById("btnExportPng").addEventListener("click", () => {
    const pngUri = state.cy.png({ bg: "#070b14", full: true, scale: 2 });
    const a = document.createElement("a");
    a.href = pngUri;
    a.download = `aegis_graph_${state.selectedAccountId || "syndicate_overview"}.png`;
    a.click();
  });

  // Simulator sliders
  const bindSlider = (id, labelId, fmt) => {
    const el = document.getElementById(id);
    el.addEventListener("input", () => {
      document.getElementById(labelId).textContent = fmt(el.value);
    });
  };
  bindSlider("simCycles", "valAddedCycles", (v) => `+${v}`);
  bindSlider("simDevices", "valSharedDevices", (v) => `${v}`);
  bindSlider("simIps", "valSharedIps", (v) => `${v}`);
  bindSlider("simOutflow", "valAddOutflow", (v) => `$${Number(v).toLocaleString()}`);
  bindSlider("simPprMult", "valPprMult", (v) => `${Number(v).toFixed(2)}x`);

  document.getElementById("btnRunSim").addEventListener("click", runRiskSimulation);
  document.getElementById("btnResetSim").addEventListener("click", () => {
    document.getElementById("simCycles").value = 0;
    document.getElementById("valAddedCycles").textContent = "+0";
    document.getElementById("simOutflow").value = 0;
    document.getElementById("valAddOutflow").textContent = "$0";
    document.getElementById("simPprMult").value = 1.0;
    document.getElementById("valPprMult").textContent = "1.00x";
    document.getElementById("simResultBox").classList.add("hidden");
  });

  // SAR Modal controls
  document.getElementById("btnOpenSar").addEventListener("click", openSarModal);
  document.getElementById("btnCloseSar").addEventListener("click", () => {
    document.getElementById("sarModal").classList.add("hidden");
  });
  document.getElementById("btnCopySar").addEventListener("click", () => {
    if (!state.currentSarPayload) return;
    navigator.clipboard.writeText(JSON.stringify(state.currentSarPayload, null, 2));
    document.getElementById("btnCopySar").textContent = "Copied!";
    setTimeout(() => (document.getElementById("btnCopySar").textContent = "Copy Report JSON"), 1500);
  });
  document.getElementById("btnDownloadSar").addEventListener("click", () => {
    if (!state.currentSarPayload) return;
    const blob = new Blob([JSON.stringify(state.currentSarPayload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${state.currentSarPayload.report_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });
}

async function loadOverviewTelemetry() {
  const res = await fetch("/api/overview");
  const data = await res.json();
  state.overviewData = data;

  const kpis = data.kpis || {};
  const metrics = kpis.model_metrics || {};

  document.getElementById("hdrRocAuc").textContent = (metrics.roc_auc ?? 0).toFixed(3);
  document.getElementById("hdrPrAuc").textContent = (metrics.pr_auc ?? 0).toFixed(3);
  document.getElementById("hdrThreshold").textContent = (data.decision_threshold ?? 0.5).toFixed(2);

  document.getElementById("kpiTotalAccounts").textContent = (kpis.total_accounts ?? 0).toLocaleString();
  document.getElementById("kpiCritical").textContent = (kpis.critical_risk_accounts ?? 0).toLocaleString();
  document.getElementById("kpiHigh").textContent = (kpis.high_risk_accounts ?? 0).toLocaleString();
  document.getElementById("kpiRings").textContent = (kpis.isolated_laundering_rings ?? 0).toLocaleString();
  document.getElementById("kpiModelScore").textContent = `${(metrics.f1_score ?? 0).toFixed(2)} / ${(metrics.pr_auc ?? 0).toFixed(2)}`;
}

async function loadSuspectQueue() {
  const params = new URLSearchParams({
    tier: state.selectedTier,
    search: state.searchQuery,
    limit: "100",
  });
  const res = await fetch(`/api/accounts?${params.toString()}`);
  const data = await res.json();

  document.getElementById("queueCountLabel").textContent = `${data.total_matched} Account(s)`;
  const container = document.getElementById("suspectList");
  container.innerHTML = "";

  data.accounts.forEach((acc) => {
    const card = document.createElement("div");
    card.className = `suspect-item ${state.selectedAccountId === acc.account_id ? "selected" : ""}`;
    card.dataset.accountId = acc.account_id;
    card.innerHTML = `
      <div class="item-top">
        <span class="item-id">${acc.account_id}</span>
        <span class="risk-badge badge-${acc.risk_tier}">${acc.risk_tier} ${(acc.fraud_probability * 100).toFixed(1)}%</span>
      </div>
      <div class="item-tags">
        <span class="mini-tag">Cycles: ${acc.cycle_count}</span>
        <span class="mini-tag">Dev: ${acc.max_shared_device_users}u</span>
        <span class="mini-tag">IP: ${acc.max_shared_ip_users}u</span>
      </div>
    `;
    card.addEventListener("click", () => inspectAccount(acc.account_id));
    container.appendChild(card);
  });
}

async function loadSyndicateSubgraphs() {
  const res = await fetch("/api/subgraphs");
  const data = await res.json();
  state.subgraphsData = data;

  renderGraphElements(
    data.overview_subgraph,
    "SYNDICATE OVERVIEW",
    "High-Risk Multi-Partite Network & Shared Infrastructure"
  );

  const rings = data.syndicate_rings || [];
  document.getElementById("ringCountLabel").textContent = `${rings.length} Circular Rings`;
  const ringList = document.getElementById("ringList");
  ringList.innerHTML = "";

  rings.forEach((ring) => {
    const card = document.createElement("div");
    card.className = "ring-item";
    card.innerHTML = `
      <div class="item-top">
        <span class="item-id">${ring.ring_id} (${ring.hop_length}-Hop Loop)</span>
        <span class="risk-badge badge-${ring.avg_fraud_probability >= 0.6 ? "CRITICAL" : "HIGH"}">
          Avg ${(ring.avg_fraud_probability * 100).toFixed(0)}%
        </span>
      </div>
      <div class="item-tags">
        <span class="mini-tag">Vol: $${Number(ring.total_volume).toLocaleString()}</span>
        <span class="mini-tag">${ring.accounts.length} Accounts</span>
      </div>
    `;
    card.addEventListener("click", () => {
      document.querySelectorAll(".ring-item").forEach((el) => el.classList.remove("selected"));
      card.classList.add("selected");
      renderGraphElements(
        ring.elements,
        ring.ring_id,
        `Circular Laundering Ring (${ring.hop_length} Hops | $${Number(ring.total_volume).toLocaleString()})`
      );
    });
    ringList.appendChild(card);
  });
}

function renderGraphElements(elements, badgeText, titleText) {
  document.getElementById("graphModeBadge").textContent = badgeText;
  document.getElementById("graphContextTitle").textContent = titleText;

  state.cy.elements().remove();
  state.cy.add([...(elements.nodes || []), ...(elements.edges || [])]);

  const showInfra = document.getElementById("toggleInfra").checked;
  if (!showInfra) {
    state.cy.elements("node[node_type='Device'], node[node_type='IP'], edge[edge_type='USES_DEVICE'], edge[edge_type='USES_IP']").style("display", "none");
  }

  runGraphLayout();
}

function runGraphLayout() {
  const layoutName = document.getElementById("layoutSelector").value;
  const options = {
    name: layoutName,
    animate: true,
    animationDuration: 350,
    padding: 36,
  };

  if (layoutName === "cose") {
    options.nodeRepulsion = 8500;
    options.idealEdgeLength = 95;
  } else if (layoutName === "concentric") {
    options.concentric = (node) => (node.data("fraud_probability") || 0.1) * 100;
    options.levelWidth = () => 25;
  }

  state.cy.layout(options).run();
}

async function inspectAccount(accountId) {
  state.selectedAccountId = accountId;
  document.querySelectorAll(".suspect-item").forEach((el) => {
    el.classList.toggle("selected", el.dataset.accountId === accountId);
  });

  const res = await fetch(`/api/account/${encodeURIComponent(accountId)}/neighborhood`);
  if (!res.ok) return;
  const data = await res.json();

  renderGraphElements(
    data.elements,
    "1-HOP EGO FORENSICS",
    `Account ${accountId} Neighborhood & Shared Infrastructure`
  );

  // Populate Right Inspector
  document.getElementById("inspectorEmpty").classList.add("hidden");
  document.getElementById("inspectorContent").classList.remove("hidden");

  const summary = data.summary || {};
  const metrics = data.metrics || {};
  const prob = Number(summary.fraud_probability || 0);
  const tier = summary.risk_tier || "LOW";

  document.getElementById("inspAccountId").textContent = accountId;
  document.getElementById("inspCommunityMeta").textContent = `Louvain Cluster Size: ${summary.community_size || 1} accounts`;

  const badge = document.getElementById("inspRiskBadge");
  badge.textContent = tier;
  badge.className = `risk-badge badge-${tier}`;

  document.getElementById("inspProbValue").textContent = `${(prob * 100).toFixed(2)}%`;
  const bar = document.getElementById("inspProbBar");
  bar.style.width = `${Math.min(100, prob * 100)}%`;
  bar.style.backgroundColor = TIER_COLORS[tier] || "#38bdf8";

  document.getElementById("inspInflow").textContent = `$${Number(metrics.total_inflow || 0).toLocaleString()}`;
  document.getElementById("inspOutflow").textContent = `$${Number(metrics.total_outflow || 0).toLocaleString()}`;
  document.getElementById("inspPassThrough").textContent = Number(metrics.flow_pass_through_ratio || 0).toFixed(2);
  document.getElementById("inspCycles").textContent = summary.cycle_count ?? 0;
  document.getElementById("inspDevices").textContent = `${summary.max_shared_device_users ?? 1} users`;
  document.getElementById("inspIps").textContent = `${summary.max_shared_ip_users ?? 1} users`;

  const driversList = document.getElementById("riskDriversList");
  driversList.innerHTML = "";
  (data.risk_drivers || []).forEach((drv) => {
    const div = document.createElement("div");
    div.className = `driver-card ${drv.severity}`;
    div.innerHTML = `
      <div class="driver-title">[${drv.severity}] ${drv.signal}</div>
      <div class="driver-detail">${drv.detail}</div>
    `;
    driversList.appendChild(div);
  });

  // Sync simulator defaults to selected account
  document.getElementById("simTargetLabel").textContent = `Target Entity: ${accountId}`;
  const devUsers = Math.min(15, Math.max(1, Number(summary.max_shared_device_users || 1)));
  const ipUsers = Math.min(15, Math.max(1, Number(summary.max_shared_ip_users || 1)));
  document.getElementById("simDevices").value = devUsers;
  document.getElementById("valSharedDevices").textContent = `${devUsers}`;
  document.getElementById("simIps").value = ipUsers;
  document.getElementById("valSharedIps").textContent = `${ipUsers}`;
  document.getElementById("simResultBox").classList.add("hidden");
}

async function runRiskSimulation() {
  if (!state.selectedAccountId) {
    alert("Select an Account from the Suspect Queue or Graph first.");
    return;
  }

  const payload = {
    account_id: state.selectedAccountId,
    added_cycles: Number(document.getElementById("simCycles").value),
    shared_device_users: Number(document.getElementById("simDevices").value),
    shared_ip_users: Number(document.getElementById("simIps").value),
    additional_outflow: Number(document.getElementById("simOutflow").value),
    fraud_ppr_multiplier: Number(document.getElementById("simPprMult").value),
  };

  const res = await fetch("/api/score/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) return;
  const data = await res.json();

  document.getElementById("simResultBox").classList.remove("hidden");
  document.getElementById("simBaseScore").textContent = `${(data.baseline_probability * 100).toFixed(1)}%`;
  const baseTier = document.getElementById("simBaseTier");
  baseTier.textContent = data.baseline_tier;
  baseTier.className = `risk-badge badge-${data.baseline_tier}`;

  document.getElementById("simNewScore").textContent = `${(data.simulated_probability * 100).toFixed(1)}%`;
  const newTier = document.getElementById("simNewTier");
  newTier.textContent = data.simulated_tier;
  newTier.className = `risk-badge badge-${data.simulated_tier}`;

  const deltaPct = (data.probability_delta * 100).toFixed(1);
  const sign = data.probability_delta >= 0 ? "+" : "";
  document.getElementById("simDeltaText").textContent =
    `Risk Shift: ${sign}${deltaPct}% | SAR Trigger: ${data.flagged_for_sar ? "YES" : "NO"}`;
}

async function openSarModal() {
  if (!state.selectedAccountId) return;
  const res = await fetch(`/api/account/${encodeURIComponent(state.selectedAccountId)}/sar-brief`);
  if (!res.ok) return;
  const sar = await res.json();
  state.currentSarPayload = sar;

  document.getElementById("sarModalTitle").textContent = `SAR DOSSIER // ${sar.report_id}`;
  document.getElementById("sarModalSub").textContent = `Subject: ${sar.subject_account} | Action: ${sar.recommended_action}`;
  document.getElementById("sarJsonContent").textContent = JSON.stringify(sar, null, 2);
  document.getElementById("sarModal").classList.remove("hidden");
}