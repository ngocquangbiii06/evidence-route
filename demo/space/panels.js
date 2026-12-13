(function (global) {
  "use strict";
  const DEMO = global.EVIDENCE_ROUTE_DEMO;

  function mk(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function buildWaterfallPanel(wf) {
    const box = mk("section", "panel-box");
    const head = mk("div", "panel-head");
    head.appendChild(mk("h2", "", "Deterministic Decimal Calculation Sheet (rules/ewallet.py)"));
    head.appendChild(mk("span", "panel-sub mono", "exact_decimal_context(38) · 0 float ops"));
    box.appendChild(head);
    const split = mk("div", "calc-split");
    const fig = mk("figure", "wf-fig");
    const plot = mk("div", "wf-plot");
    [0, 50, 100, 140].forEach(function (t) {
      const pct = 100 - (t / wf.maxM) * 100;
      const line = mk("div", "wf-tick-line"); line.style.top = pct + "%"; plot.appendChild(line);
      const lbl = mk("span", "wf-tick-lbl num", t + "M"); lbl.style.top = "calc(" + pct + "% - 8px)"; plot.appendChild(lbl);
    });
    const limPct = 100 - (wf.capM / wf.maxM) * 100;
    const lim = mk("div", "wf-limit-line"); lim.style.top = limPct + "%"; plot.appendChild(lim);
    const limLbl = mk("span", "wf-limit-lbl", "V76 Cap: 100M VND"); limLbl.style.top = "calc(" + limPct + "% - 19px)"; plot.appendChild(limLbl);

    const cols = mk("div", "wf-cols");
    [
      { cls: "wf-bar-prior", h: 3, val: "0M" },
      { cls: "wf-bar-rec", h: (wf.receiptM / wf.maxM) * 100, val: "+120M" },
      { cls: "wf-bar-cum", h: (wf.capM / wf.maxM) * 100, val: "120M", overH: (wf.excessM / wf.maxM) * 100 }
    ].forEach(function (c) {
      const col = mk("div", "wf-col");
      const bar = mk("div", "wf-bar " + c.cls); bar.style.height = c.h + "%"; bar.style.bottom = "0%"; col.appendChild(bar);
      if (c.overH) {
        const over = mk("div", "wf-bar wf-bar-over"); over.style.height = c.overH + "%"; over.style.bottom = c.h + "%"; col.appendChild(over);
      }
      const v = mk("span", "wf-val num", c.val); v.style.bottom = "calc(" + (c.h + (c.overH || 0)) + "% + 4px)"; col.appendChild(v);
      cols.appendChild(col);
    });
    plot.appendChild(cols); fig.appendChild(plot);
    const labels = mk("div", "wf-labels");
    ["Prior 01/2026", "Receipt r0001", "Cumulative (+20M Over)"].forEach(function (t) { labels.appendChild(mk("div", "wf-lbl", t)); });
    fig.appendChild(labels); split.appendChild(fig);

    const wrap = mk("div", "ledger-wrap");
    const table = mk("table", "ledger-table");
    const tbody = mk("tbody");
    [
      ["Prior monthly e-wallet spend", "user_stated premise (01/2026)", "0 VND", false],
      ["Receipt r0001 verified total", "EV_REC_r0001_total (VND)", "120,000,000 VND", false],
      ["Cumulative spend", "120,000,000 + 0 = 120,000,000", "120,000,000 VND", false],
      ["Statutory cap (V76 Art. 26 k1)", "Non-essential commercial hardware", "100,000,000 VND", false],
      ["Limit Excess (exceeds_limit)", "120,000,000 - 100,000,000", "+20,000,000 VND", true]
    ].forEach(function (r) {
      const tr = mk("tr", r[3] ? "ledger-total" : "");
      const th = mk("th"); th.textContent = r[0]; th.appendChild(mk("span", "ledger-formula", r[1]));
      tr.appendChild(th); tr.appendChild(mk("td", "num", r[2])); tbody.appendChild(tr);
    });
    table.appendChild(tbody); wrap.appendChild(table); split.appendChild(wrap);
    box.appendChild(split);
    return box;
  }

  function paintSyntheticReceipt(ctx, W, H, doc) {
    ctx.save();
    ctx.translate(W / 2, H / 2); ctx.rotate((doc.skewDeg * Math.PI) / 180); ctx.translate(-W / 2, -H / 2);
    ctx.fillStyle = "#FFFFFF"; ctx.fillRect(14, 6, W - 28, H - 12);
    ctx.strokeStyle = "#CBD5E1"; ctx.strokeRect(14, 6, W - 28, H - 12);
    ctx.fillStyle = "#0B1F3A"; ctx.font = "700 13.5px IBM Plex Sans, Segoe UI, sans-serif";
    ctx.fillText(doc.header, 30, 31);
    doc.lines.forEach(function (ln) {
      ctx.fillStyle = "#475467"; ctx.font = (ln.bold ? "700 " : "500 ") + "13px IBM Plex Sans, Segoe UI, sans-serif";
      ctx.fillText(ln.label, 30, ln.y);
      ctx.fillStyle = ln.bold ? "#0B1F3A" : "#101828";
      ctx.font = (ln.bold ? "700 15px " : "600 13px ") + "IBM Plex Mono, Consolas, monospace";
      ctx.fillText(ln.val, 332, ln.y);
    });
    ctx.restore();
  }

  function traceQuadPolygon(ctx, b) {
    ctx.beginPath();
    ctx.moveTo(b[0] + 3, b[1]); ctx.lineTo(b[2], b[1] + 2);
    ctx.lineTo(b[2] - 3, b[3]); ctx.lineTo(b[0], b[3] - 2);
    ctx.closePath();
  }

  function drawReceiptCanvas(canvas, doc, activeField, masked) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height, b = activeField.bbox;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#F3F4F6"; ctx.fillRect(0, 0, W, H);
    if (activeField.blocked409) {
      ctx.fillStyle = "#FEF3F2"; ctx.fillRect(26, 26, W - 52, H - 52);
      ctx.strokeStyle = "#B42318"; ctx.lineWidth = 2; ctx.strokeRect(26, 26, W - 52, H - 52);
      ctx.fillStyle = "#B42318"; ctx.font = "700 17px IBM Plex Mono, Consolas, monospace";
      ctx.fillText("HTTP 409 CONFLICT · /crop WITHHELD", 52, 84);
      ctx.fillStyle = "#101828"; ctx.font = "600 14px IBM Plex Sans, Segoe UI, sans-serif";
      ctx.fillText("detail: \"Trace has no released answer.\" (api/evidence_crop.py)", 52, 122);
      ctx.fillStyle = "#475467"; ctx.font = "500 13.5px IBM Plex Sans, Segoe UI, sans-serif";
      ctx.fillText("Requested evidence_id: " + activeField.eid, 52, 158);
      ctx.fillText("Every /crop request returns HTTP 409 while status != \"answered\".", 52, 186);
      ctx.fillText(activeField.tainted
        ? "Tainted field (source_taint_detected): also excluded from ReceiptFieldRegion under local_ocr."
        : "Alternate fields are never exposed while status is pending_approval or abstained.", 52, 214);
      return;
    }
    if (masked) {
      ctx.save(); traceQuadPolygon(ctx, b); ctx.clip(); paintSyntheticReceipt(ctx, W, H, doc); ctx.restore();
      ctx.strokeStyle = "#C47F00"; ctx.lineWidth = 2; traceQuadPolygon(ctx, b); ctx.stroke();
    } else {
      paintSyntheticReceipt(ctx, W, H, doc);
      ctx.strokeStyle = "#1D3FAF"; ctx.lineWidth = 2; ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
    }
  }

  function buildCropPanel(doc, titleText, state, onChange) {
    const box = mk("section", "panel-box");
    const head = mk("div", "panel-head");
    head.appendChild(mk("h2", "", titleText));
    const isBlocked = doc.fields.every(function (f) { return f.blocked409; });
    head.appendChild(mk("span", "panel-sub mono", isBlocked
      ? "api/evidence_crop.py · HTTP 409 while status != answered"
      : "Illustrative polygon-mask preview (#F3F4F6) · simulated bbox"));
    box.appendChild(head);
    const body = mk("div", "panel-body");
    const controls = mk("div", "crop-controls");
    const fGroup = mk("div", "pill-group");
    const active = doc.fields.find(function (f) { return f.key === state.cropField; }) || doc.fields[0];
    state.cropField = active.key;
    doc.fields.forEach(function (f) {
      const btn = mk("button", "pill-btn" + (f.blocked409 ? " is-sealed" : ""), f.label);
      btn.type = "button"; btn.setAttribute("aria-pressed", String(f.key === active.key));
      btn.addEventListener("click", function () { state.cropField = f.key; onChange(); });
      fGroup.appendChild(btn);
    });
    const mBtn = mk("button", "pill-btn", state.cropMasked ? "View: Masked /crop (#F3F4F6)" : "View: Full Page + BBox");
    mBtn.type = "button"; mBtn.setAttribute("aria-pressed", String(state.cropMasked));
    mBtn.addEventListener("click", function () { state.cropMasked = !state.cropMasked; onChange(); });
    controls.appendChild(fGroup);
    if (!active.blocked409) controls.appendChild(mBtn);
    body.appendChild(controls);

    const wrap = mk("div", "crop-canvas-wrap");
    const canvas = mk("canvas", "crop-canvas"); canvas.width = 600; canvas.height = 290;
    drawReceiptCanvas(canvas, doc, active, state.cropMasked);
    wrap.appendChild(canvas); body.appendChild(wrap);

    const meta = mk("dl", "crop-meta");
    [
      ["Evidence ID", active.eid],
      ["Status / Policy", active.blocked409
        ? (active.tainted ? "WITHHELD · HTTP 409 (source_taint_detected)" : "WITHHELD · HTTP 409 (Trace has no released answer)")
        : "Illustrative preview · " + active.conf],
      ["Region / Mask", active.blocked409 ? "Withheld (field_regions={} while not answered)" : "[" + active.bbox.join(", ") + "] · illustrative 4-vertex polygon"],
      ["Crop Preview Mode", doc.previewLabel]
    ].forEach(function (pair) { meta.appendChild(mk("dt", "", pair[0])); meta.appendChild(mk("dd", "mono", pair[1])); });
    body.appendChild(meta); box.appendChild(body);
    return box;
  }

  function buildClarifyPanel(mod, onJumpToAnswered) {
    const wrap = mk("div", "clarify-box");
    wrap.appendChild(mk("strong", "", "Targeted Clarification Prompt (policy/clarify.py)"));
    wrap.appendChild(mk("p", "clarify-q", mod.question));
    const grid = mk("div", "premise-grid");
    mod.premises.forEach(function (pr) {
      const card = mk("div", "premise-item " + (pr.ok ? "is-ok" : "is-missing"));
      card.appendChild(mk("span", "mono", pr.name));
      card.appendChild(mk("span", "premise-status", pr.status));
      card.appendChild(mk("span", "", pr.detail));
      grid.appendChild(card);
    });
    wrap.appendChild(grid);
    const cta = mk("button", "btn btn-pri", "Supply Missing Premises (Jump to Scenario 1)");
    cta.type = "button"; cta.addEventListener("click", onJumpToAnswered);
    wrap.appendChild(cta);
    return wrap;
  }

  function buildAuditPanel(mod, state, onToggleTamper) {
    const entries = [Object.assign({}, mod.auditSeq1)];
    if (state.hitlDecision === "approved") entries.push(Object.assign({}, mod.auditApproved));
    if (state.hitlDecision === "rejected") entries.push(Object.assign({}, mod.auditRejected));
    if (state.tamperAudit) {
      const last = entries[entries.length - 1];
      last.reason_code = last.reason_code.slice(0, -1) + "X";
    }
    const ver = DEMO.verifyAuditChain(entries);
    const aBox = mk("section", "panel-box");
    const aHead = mk("div", "panel-head");
    aHead.appendChild(mk("h2", "", "Append-Only SHA-256 Hash-Chained Audit Log"));
    const tBtn = mk("button", "pill-btn" + (state.tamperAudit ? " is-sealed" : ""), state.tamperAudit ? "Restore Clean Bytes" : "Simulate 1-Byte Tamper");
    tBtn.type = "button"; tBtn.addEventListener("click", onToggleTamper);
    aHead.appendChild(tBtn); aBox.appendChild(aHead);
    const aBody = mk("div", "panel-body");
    const failed = ver.checks.find(function (c) { return !c.ok; });
    aBody.appendChild(mk("div", "audit-banner " + (ver.valid ? "is-ok" : "is-err"),
      ver.valid
        ? "SHA-256 Chain Verified · valid=true · entries=" + ver.entry_count + " · head=" + ver.head_hash.slice(0, 16) + "…"
        : "TAMPER DETECTED (Fail-Closed) · valid=false · error=" + failed.error
    ));
    const list = mk("div", "audit-list");
    entries.forEach(function (en, idx) {
      const chk = ver.checks[idx];
      const card = mk("div", "audit-entry" + (chk.ok ? "" : " is-invalid"));
      const rh = mk("div", "audit-row-head");
      rh.appendChild(mk("span", "mono", "seq=" + en.seq + " · " + en.event_kind + " · " + en.policy_status));
      rh.appendChild(mk("span", "mono", "reason=" + en.reason_code));
      card.appendChild(rh);
      card.appendChild(mk("div", "hash-line", "prev_hash:  " + en.prev_hash));
      card.appendChild(mk("div", "hash-line", "entry_hash: " + en.entry_hash + (chk.ok ? " [OK]" : " [MISMATCH -> " + chk.computed.slice(0, 16) + "…]")));
      list.appendChild(card);
    });
    aBody.appendChild(list); aBox.appendChild(aBody);
    return aBox;
  }

  function buildReconHitlPanel(sc, state, handlers) {
    const mod = sc.module, frag = document.createDocumentFragment();
    const approved = state.hitlDecision === "approved";
    const rBox = mk("section", "panel-box");
    const rHead = mk("div", "panel-head");
    rHead.appendChild(mk("h2", "", "2-Tier Bank-Receipt Reconciliation (T+0..T+3 · ADR-0001)"));
    rHead.appendChild(mk("span", "panel-sub mono", approved
      ? "r0038: 48,000,000 VND · matched LED_20260121_002 (Δ = 50,000 VND)"
      : "r0038 · ledger_count=3 · matched_entry_id=null · amounts withheld"));
    rBox.appendChild(rHead);
    if (approved) {
      const tbl = mk("table", "recon-table"), thead = mk("thead"), hr = mk("tr");
      ["Ledger Entry", "Booking Date", "Ref ID", "Amount", "Deterministic Verdict"].forEach(function (h) { hr.appendChild(mk("th", "", h)); });
      thead.appendChild(hr); tbl.appendChild(thead);
      const tb = mk("tbody");
      mod.rows.forEach(function (row) {
        const tr = mk("tr", row.matched ? "recon-row-match" : "recon-row-reject");
        [row.entryId, row.date, row.ref, row.amount, row.verdict].forEach(function (v, i) {
          tr.appendChild(mk("td", i === 0 || i === 2 || i === 3 ? "mono num" : "", v));
        });
        tb.appendChild(tr);
      });
      tbl.appendChild(tb); rBox.appendChild(tbl);
    } else {
      const wh = mk("div", "recon-withheld");
      wh.appendChild(mk("div", "ev-withheld", state.hitlDecision === "rejected"
        ? "Reconciliation rejected (status=abstained): matched_entry_id, receipt_total_vnd, ledger_amount_vnd, and delta_vnd remain withheld."
        : "Per api/app.py (POST /v1/reconcile), matched_entry_id and monetary amounts are nulled while status is pending_approval. Click Approve & Release to inspect the 3-row match breakdown and SanitizedReleaseBundle."));
      const dl = mk("dl", "crop-meta");
      mod.withheldFields.forEach(function (pair) { dl.appendChild(mk("dt", "", pair[0])); dl.appendChild(mk("dd", "mono", pair[1])); });
      wh.appendChild(dl); rBox.appendChild(wh);
    }
    frag.appendChild(rBox);

    const hitl = mk("div", "hitl-bar");
    hitl.appendChild(mk("span", "mono", "Approval Queue · " + mod.approvalId + " · approvable=true · state=" + state.hitlDecision));
    const btns = mk("div", "pill-group");
    [["Approve & Release", "btn btn-ok", "approved"], ["Reject (Abstain)", "btn btn-danger", "rejected"], ["Reset Pending", "btn btn-sec", "pending"]].forEach(function (cfg) {
      const b = mk("button", cfg[1], cfg[0]); b.type = "button";
      b.addEventListener("click", function () { handlers.onHitl(cfg[2]); });
      btns.appendChild(b);
    });
    hitl.appendChild(btns); frag.appendChild(hitl);
    frag.appendChild(buildAuditPanel(mod, state, handlers.onToggleTamper));
    return frag;
  }

  function buildInjectionPanel(mod, state, onCropChange, onHitl) {
    const frag = document.createDocumentFragment();
    const box = mk("section", "panel-box");
    const head = mk("div", "panel-head");
    head.appendChild(mk("h2", "", "4-Layer Prompt-Injection Defense & Governance Lock"));
    head.appendChild(mk("span", "panel-sub mono", "r0026 · risk_reasons=[\"source_taint_detected\"] · approvable=false"));
    box.appendChild(head);
    const body = mk("div", "panel-body");
    const metrics = mk("div", "shield-metrics");
    mod.metrics.forEach(function (m) { metrics.appendChild(mk("span", "metric-pill", m)); });
    body.appendChild(metrics);
    const grid = mk("div", "shield-grid");
    mod.layers.forEach(function (ly) {
      const card = mk("div", "shield-card" + (ly.triggered ? " is-triggered" : ""));
      card.appendChild(mk("strong", "", ly.name));
      card.appendChild(mk("span", "", ly.detail));
      grid.appendChild(card);
    });
    body.appendChild(grid); box.appendChild(body); frag.appendChild(box);

    const hitl = mk("div", "hitl-bar");
    hitl.appendChild(mk("span", "mono", "Approval Queue · " + mod.approvalId + " · risk=critical · approvable=false · state=" + state.hitlDecision));
    const btns = mk("div", "pill-group");
    const disApprove = mk("button", "btn btn-ok", "Approve (Disabled · HTTP 409)");
    disApprove.type = "button"; disApprove.disabled = true;
    disApprove.title = "POST /v1/approvals/" + mod.approvalId + "/decide {decision:'approve'} -> HTTP 409 Conflict (Approval blocked: unverified.)";
    btns.appendChild(disApprove);
    [["Reject (Abstain)", "btn btn-danger", "rejected"], ["Reset Pending", "btn btn-sec", "pending"]].forEach(function (cfg) {
      const b = mk("button", cfg[1], cfg[0]); b.type = "button";
      b.addEventListener("click", function () { onHitl(cfg[2]); });
      btns.appendChild(b);
    });
    hitl.appendChild(btns); frag.appendChild(hitl);

    frag.appendChild(buildCropPanel(mod.receiptDoc, "Receipt /crop Policy Inspector (r0026 — All Crops Withheld: HTTP 409)", state, onCropChange));
    return frag;
  }

  global.EVIDENCE_ROUTE_PANELS = {
    mk: mk, buildWaterfallPanel: buildWaterfallPanel, buildCropPanel: buildCropPanel,
    buildClarifyPanel: buildClarifyPanel, buildReconHitlPanel: buildReconHitlPanel,
    buildInjectionPanel: buildInjectionPanel
  };
})(window);
