(function () {
  "use strict";
  const DEMO = window.EVIDENCE_ROUTE_DEMO;
  const PANELS = window.EVIDENCE_ROUTE_PANELS;
  const mk = PANELS.mk;
  const SCENARIOS = DEMO.SCENARIOS;
  const ZONES = [
    { title: "1. Guard & Intake", tone: "grey" },
    { title: "2. LLM Router & Decomposer", tone: "blue" },
    { title: "3. Parallel MCP Specialists", tone: "grey" },
    { title: "4. Deterministic Core (Zero LLM Math)", tone: "green" }
  ];

  const state = {
    scenarioId: SCENARIOS[0].id, selectedEvId: null, lawOpen: false,
    cropField: "total", cropMasked: true, hitlDecision: "pending",
    tamperAudit: false, replayTimer: null
  };

  const $ = function (id) { return document.getElementById(id); };
  const el = {
    tabs: $("scenario-tabs"), queryChips: $("query-chips"), queryText: $("query-text"),
    summary: $("scenario-summary"), sheet: $("result-sheet"), statusTag: $("status-tag"),
    statusNote: $("status-note"), reasonPill: $("reason-pill"), headline: $("result-headline"),
    stampOuter: $("stamp-outer"), stampInner: $("stamp-inner"), stampRing: $("stamp-ring-text"),
    stampBig: $("stamp-big"), stampSmall: $("stamp-small"), claimsWrap: $("claims-wrap"),
    moduleSlot: $("module-slot"), lawSlot: $("law-slot"), lawToggle: $("law-toggle-btn"),
    lawQuotes: $("law-quotes"), evDetailCard: $("ev-detail-card"), evDetail: $("inspector-detail"),
    evCount: $("inspector-count"), evGroups: $("ev-groups"), flowInfo: $("flow-run-info"),
    flowZones: $("flow-zones"), replayBtn: $("replay-btn"), replayLabel: $("replay-label")
  };

  function agentCls(agent) {
    return agent === "receipt" ? "rec" : (agent === "legal" ? "rag" : (agent === "bi" ? "bi" : "calc"));
  }

  function currentScenario() {
    return SCENARIOS.find(function (s) { return s.id === state.scenarioId; }) || SCENARIOS[0];
  }

  function activeViewData(sc) {
    if (sc.id === "recon_hitl" && state.hitlDecision === "approved") {
      return {
        status: "answered", statusLabel: "Approved · Released",
        statusNote: "SanitizedReleaseBundle released after ops_reviewer_01 approval",
        reasonCode: "human_approved", headline: "50,000 VND bank-fee variance verified and released",
        summary: sc.approvedSummary || sc.summary,
        stamp: { color: "#067647", dash: "none", ring: "Human Approved  •  Audit Chained  •  ", big: "1/1", small: "released" },
        claims: sc.module.releaseClaims, evidence: sc.module.releaseEvidence
      };
    }
    if ((sc.id === "recon_hitl" || sc.id === "injection_defense") && state.hitlDecision === "rejected") {
      const isTaint = sc.id === "injection_defense";
      return {
        status: "abstained", statusLabel: "Rejected · Abstained",
        statusNote: isTaint
          ? "Tainted receipt rejected; 0 claims released and every /crop remains HTTP 409"
          : "Reviewer held settlement; matched entry ID, amounts, and claims remain withheld",
        reasonCode: "human_approval_rejected",
        headline: isTaint ? "Tainted receipt rejected by reviewer — abstained" : "Reconciliation rejected by reviewer — settlement held",
        summary: sc.rejectedSummary || sc.summary,
        stamp: { color: "#667085", dash: "5 4", ring: "Rejected by Reviewer  •  Abstained  •  ", big: "0", small: "released" },
        claims: [], evidence: []
      };
    }
    return {
      status: sc.status, statusLabel: sc.statusLabel, statusNote: sc.statusNote,
      reasonCode: sc.reasonCode, headline: sc.headline, summary: sc.summary,
      stamp: sc.stamp, claims: sc.claims, evidence: sc.evidence
    };
  }

  function renderTabs() {
    const frag = document.createDocumentFragment();
    SCENARIOS.forEach(function (sc) {
      const btn = mk("button", "scenario-tab");
      btn.type = "button"; btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", String(sc.id === state.scenarioId));
      const top = mk("div", "scenario-tab-top");
      top.appendChild(mk("span", "scenario-tab-badge", sc.tabBadge));
      top.appendChild(mk("span", "mono", sc.variant));
      btn.appendChild(top);
      btn.appendChild(mk("span", "scenario-tab-title", sc.tabTitle));
      btn.appendChild(mk("span", "scenario-tab-sub", sc.tabSub));
      btn.addEventListener("click", function () { selectScenario(sc.id); });
      frag.appendChild(btn);
    });
    el.tabs.replaceChildren(frag);
  }

  function selectScenario(id) {
    stopReplay();
    state.scenarioId = id; state.lawOpen = false;
    state.tamperAudit = false; state.hitlDecision = "pending";
    const sc = currentScenario();
    state.cropField = sc.id === "injection_defense" ? "seller_name" : "total";
    state.cropMasked = true;
    state.selectedEvId = sc.evidence.length > 0 ? sc.evidence[0].id : null;
    renderAll();
  }

  function renderHeaderAndClaims(sc, view) {
    el.queryChips.replaceChildren();
    sc.attachedReceipts.forEach(function (rid) { el.queryChips.appendChild(mk("span", "chip-rec", "receipt:" + rid)); });
    el.queryChips.appendChild(mk("span", "chip-mode", sc.variant));
    el.queryText.textContent = sc.query; el.summary.textContent = view.summary;

    el.sheet.setAttribute("data-status", view.status);
    el.statusTag.textContent = view.statusLabel; el.statusNote.textContent = view.statusNote;
    el.reasonPill.textContent = view.reasonCode; el.headline.textContent = view.headline;

    el.stampOuter.setAttribute("stroke", view.stamp.color);
    el.stampOuter.setAttribute("stroke-dasharray", view.stamp.dash);
    el.stampInner.setAttribute("stroke", view.stamp.color);
    el.stampRing.textContent = view.stamp.ring;
    el.stampRing.parentNode.setAttribute("fill", view.stamp.color);
    el.stampBig.textContent = view.stamp.big; el.stampBig.setAttribute("fill", view.stamp.color);
    el.stampSmall.textContent = view.stamp.small; el.stampSmall.setAttribute("fill", view.stamp.color);

    const evMap = new Map(view.evidence.map(function (e) { return [e.id, e]; }));
    const frag = document.createDocumentFragment();
    view.claims.forEach(function (cl) {
      const p = mk("p", "claim-item" + (cl.kind === "derived" ? " is-derived" : ""));
      p.appendChild(document.createTextNode(cl.text + " "));
      cl.evidenceIds.forEach(function (eid) {
        const ev = evMap.get(eid);
        const btn = mk("button", "ev-chip mk-" + (ev ? agentCls(ev.agent) : "calc") + (eid === state.selectedEvId ? " on" : ""), eid);
        btn.type = "button";
        btn.addEventListener("click", function () { state.selectedEvId = eid; renderInspector(sc, view); renderHeaderAndClaims(sc, view); });
        p.appendChild(btn);
      });
      frag.appendChild(p);
    });
    el.claimsWrap.replaceChildren(frag);
    el.claimsWrap.classList.toggle("hidden", view.claims.length === 0);
  }

  function renderInspector(sc, view) {
    const evs = view.evidence;
    el.evCount.textContent = evs.length + (evs.length === 1 ? " item" : " items");
    if (evs.length === 0) {
      el.evDetailCard.classList.add("hidden");
      let msg = "Zero claims or evidence released for this terminal state.";
      if (view.status === "pending_approval") {
        msg = sc.approvable === false
          ? "Evidence withheld (evidence=[]) while status is pending_approval (risk_reasons=[\"source_taint_detected\"], approvable=false). Approval is disabled (HTTP 409); only Reject (Abstain) is permitted, and every /crop request returns HTTP 409."
          : "Evidence, matched_entry_id, and amounts are withheld while status is pending_approval. Use Approve & Release to inspect the SanitizedReleaseBundle.";
      }
      el.evGroups.replaceChildren(mk("div", "ev-withheld", msg));
      return;
    }
    const sel = evs.find(function (e) { return e.id === state.selectedEvId; }) || evs[0];
    state.selectedEvId = sel.id;
    el.evDetailCard.classList.remove("hidden");
    const det = document.createDocumentFragment();
    det.appendChild(mk("div", "mono", sel.id));
    det.appendChild(mk("h3", "ev-detail-title", sel.label));
    det.appendChild(mk("div", "ev-detail-val num", sel.value));
    if (sel.quote) det.appendChild(mk("div", "ev-detail-quote" + (sel.agent === "rules" ? " mono" : ""), sel.quote));
    const dl = mk("dl", "ev-dl");
    [["Agent", sel.agent], ["Tool", sel.tool], ["Source", sel.source]].forEach(function (pair) {
      dl.appendChild(mk("dt", "", pair[0])); dl.appendChild(mk("dd", "mono", pair[1]));
    });
    det.appendChild(dl); el.evDetail.replaceChildren(det);

    const groups = { rules: [], receipt: [], legal: [], bi: [] };
    evs.forEach(function (e) { (groups[e.agent] || groups.rules).push(e); });
    const gFrag = document.createDocumentFragment();
    [["rules", "Deterministic Rules (EV_CALC_*)"], ["receipt", "Receipt OCR / Fixture (EV_REC_*)"], ["legal", "Legal Citations (EV_RAG_*)"], ["bi", "Bank / BI Ledger (EV_BI_*)"]].forEach(function (g) {
      const list = groups[g[0]];
      if (!list || list.length === 0) return;
      gFrag.appendChild(mk("div", "ev-group-title", g[1]));
      list.forEach(function (item) {
        const row = mk("button", "evrow" + (item.id === state.selectedEvId ? " on" : "")); row.type = "button";
        row.appendChild(mk("span", "dot d-" + agentCls(item.agent)));
        row.appendChild(mk("span", "", item.label));
        row.appendChild(mk("span", "evrow-val num", item.value));
        row.addEventListener("click", function () { state.selectedEvId = item.id; renderInspector(currentScenario(), view); renderHeaderAndClaims(currentScenario(), view); });
        gFrag.appendChild(row);
      });
    });
    el.evGroups.replaceChildren(gFrag);
  }

  function renderModule(sc) {
    const slot = el.moduleSlot;
    slot.replaceChildren();
    const redraw = function () { renderModule(currentScenario()); };
    if (sc.module.kind === "waterfall_crop") {
      slot.appendChild(PANELS.buildWaterfallPanel(sc.module.waterfall));
      slot.appendChild(PANELS.buildCropPanel(sc.module.receiptDoc, "Illustrative Polygon-Masked Crop Preview (r0001)", state, redraw));
    } else if (sc.module.kind === "clarify_gate") {
      slot.appendChild(PANELS.buildClarifyPanel(sc.module, function () { selectScenario("ewallet_120m"); }));
    } else if (sc.module.kind === "recon_hitl") {
      slot.appendChild(PANELS.buildReconHitlPanel(sc, state, {
        onHitl: function (decision) {
          state.hitlDecision = decision; state.tamperAudit = false;
          state.selectedEvId = decision === "approved" ? sc.module.releaseEvidence[2].id : null;
          renderAll();
        },
        onToggleTamper: function () { state.tamperAudit = !state.tamperAudit; renderModule(sc); }
      }));
    } else if (sc.module.kind === "injection_shield") {
      slot.appendChild(PANELS.buildInjectionPanel(sc.module, state, redraw, function (decision) {
        if (decision === "approved") return;
        state.hitlDecision = decision; state.selectedEvId = null;
        renderAll();
      }));
    }
  }

  function renderLawQuotes(sc) {
    if (!sc.lawQuotes || sc.lawQuotes.length === 0) { el.lawSlot.classList.add("hidden"); return; }
    el.lawSlot.classList.remove("hidden");
    el.lawToggle.textContent = (state.lawOpen ? "Hide" : "Show") + " verbatim statutory quotes (" + sc.lawQuotes.length + ")";
    el.lawToggle.setAttribute("aria-expanded", String(state.lawOpen));
    el.lawQuotes.classList.toggle("hidden", !state.lawOpen);
    const frag = document.createDocumentFragment();
    sc.lawQuotes.forEach(function (q) {
      const bq = mk("blockquote", "law-quote", q.text);
      bq.appendChild(mk("div", "law-quote-meta mono", q.ref + " · " + q.eid));
      frag.appendChild(bq);
    });
    el.lawQuotes.replaceChildren(frag);
  }

  function renderFlow(sc) {
    el.flowInfo.textContent = sc.traceId + " · " + sc.latencyLabel;
    const frag = document.createDocumentFragment();
    ZONES.forEach(function (z, zIdx) {
      const zEl = mk("div", "flow-zone"); zEl.setAttribute("data-tone", z.tone);
      zEl.appendChild(mk("div", "flow-zone-head", z.title));
      const items = sc.flow.filter(function (s) { return s.zone === zIdx; });
      if (items.length === 0) {
        zEl.appendChild(mk("div", "panel-sub", "No LLM step needed (direct deterministic endpoint)"));
      } else {
        items.forEach(function (st) {
          const card = mk("div", "flow-step"); card.setAttribute("data-wave", String(st.wave));
          const meta = mk("div", "flow-step-meta");
          meta.appendChild(mk("span", "", st.step)); meta.appendChild(mk("span", "num", st.ms));
          card.appendChild(meta);
          card.appendChild(mk("div", "flow-step-name", st.name));
          card.appendChild(mk("div", "flow-step-tool", st.tool));
          card.appendChild(mk("div", "flow-out " + st.outClass, st.out));
          zEl.appendChild(card);
        });
      }
      frag.appendChild(zEl);
    });
    el.flowZones.replaceChildren(frag);
  }

  function stopReplay() {
    if (state.replayTimer) { clearTimeout(state.replayTimer); state.replayTimer = null; }
    el.replayLabel.textContent = "Replay Trace Waves";
    el.flowZones.querySelectorAll(".flow-step").forEach(function (c) { c.classList.remove("dim", "cur"); });
  }

  function startReplay() {
    stopReplay();
    const cards = Array.from(el.flowZones.querySelectorAll(".flow-step"));
    const maxW = cards.reduce(function (m, c) { return Math.max(m, Number(c.getAttribute("data-wave") || 0)); }, 0);
    let wave = 0; el.replayLabel.textContent = "Replaying…";
    function paint(w) {
      cards.forEach(function (c) {
        const cw = Number(c.getAttribute("data-wave") || 0);
        c.classList.toggle("dim", cw > w); c.classList.toggle("cur", cw === w);
      });
    }
    paint(wave);
    function step() {
      wave += 1;
      if (wave > maxW) { stopReplay(); return; }
      paint(wave); state.replayTimer = setTimeout(step, 520);
    }
    state.replayTimer = setTimeout(step, 520);
  }

  function renderAll() {
    const sc = currentScenario(), view = activeViewData(sc);
    renderTabs(); renderHeaderAndClaims(sc, view); renderInspector(sc, view);
    renderModule(sc); renderLawQuotes(sc); renderFlow(sc);
  }

  el.lawToggle.addEventListener("click", function () { state.lawOpen = !state.lawOpen; renderLawQuotes(currentScenario()); });
  el.replayBtn.addEventListener("click", startReplay);
  selectScenario(SCENARIOS[0].id);
})();
