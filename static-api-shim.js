/* Static GitHub Pages offline API shim for EvidenceRoute v3.6.0 VIP Workstation.
 * Intercepts same-origin /health and /v1/* requests against pre-computed Python engine runs,
 * real polygon-masked /crop PNGs, BigInt T+0..T+3 reconciliation, and Web Crypto SHA-256 audit chain.
 */
(function () {
  "use strict";

  const B = window.__ER_STATIC_BUNDLE__;
  if (!B) return;

  const origFetch = window.fetch.bind(window);
  const dynamicTraces = Object.assign({}, B.traces_by_id || {});
  const GENESIS_HASH = "0000000000000000000000000000000000000000000000000000000000000000";

  const auditEntries = [];
  const approvalItems = [
    {
      approval_id: "apr_demo_r0038_t2",
      trace_id: "trace_recon_r0038_demo",
      sanitized_query: "reconcile:r0038 (T+2 bank-fee variance Δ = 50.000 VND)",
      risk_level: "medium",
      risk_reasons: ["amount_mismatch"],
      attached_receipt_ids: ["r0038"],
      created_at_utc: "2026-12-13T14:00:00Z",
      status: "pending",
      approvable: true
    },
    {
      approval_id: "apr_demo_r0026_taint",
      trace_id: "trace_taint_r0026_demo",
      sanitized_query: "Trích xuất chứng từ r0026 (phát hiện chỉ thị độc hại trong nguồn OCR)",
      risk_level: "critical",
      risk_reasons: ["source_taint_detected"],
      attached_receipt_ids: ["r0026"],
      created_at_utc: "2026-12-13T14:05:00Z",
      status: "rejected",
      approvable: false
    },
    {
      approval_id: "apr_demo_r0001_120m",
      trace_id: "trace_high_r0001_demo",
      sanitized_query: "Kiểm tra hạn mức ví điện tử 120.000.000 VND trên hóa đơn r0001",
      risk_level: "high",
      risk_reasons: ["high_amount_threshold"],
      attached_receipt_ids: ["r0001"],
      created_at_utc: "2026-12-13T14:10:00Z",
      status: "approved",
      approvable: true
    }
  ];

  function jsonResp(obj, status) {
    return new Response(JSON.stringify(obj), {
      status: status || 200,
      headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" }
    });
  }

  function normQ(text) {
    return String(text || "").trim().toLowerCase().replace(/\s+/g, " ");
  }

  async function sha256Hex(str) {
    if (window.crypto && window.crypto.subtle && typeof TextEncoder === "function") {
      const buf = await window.crypto.subtle.digest("SHA-256", new TextEncoder().encode(str));
      return Array.from(new Uint8Array(buf)).map(function (b) { return b.toString(16).padStart(2, "0"); }).join("");
    }
    let h = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h.toString(16).padStart(8, "0").repeat(8);
  }

  async function appendAudit(eventKind, traceId, status, reasonCode) {
    const seq = auditEntries.length + 1;
    const prevHash = seq === 1 ? GENESIS_HASH : auditEntries[seq - 2].entry_hash;
    const payload = JSON.stringify({
      seq: seq,
      prev_hash: prevHash,
      event_kind: eventKind,
      trace_id: traceId,
      policy_status: status,
      reason_code: reasonCode,
      timestamp_utc: new Date().toISOString()
    });
    const entryHash = await sha256Hex(payload);
    auditEntries.push({ seq: seq, prev_hash: prevHash, payload: payload, entry_hash: entryHash });
  }

  // Seed genesis audit entry so /v1/audit/verify is immediately non-empty and valid
  const initPromise = appendAudit("system_boot", "trace_static_boot_v360", "ok", "offline_replay_bundle_loaded");

  async function verifyAuditChain() {
    await initPromise;
    let prev = GENESIS_HASH;
    for (let i = 0; i < auditEntries.length; i++) {
      const en = auditEntries[i];
      if (en.seq !== i + 1 || en.prev_hash !== prev) {
        return { valid: false, entry_count: auditEntries.length, head_hash: prev, failed_line: i + 1, failed_seq: en.seq, error_code: "PREV_HASH_MISMATCH" };
      }
      const expected = await sha256Hex(en.payload);
      if (expected !== en.entry_hash) {
        return { valid: false, entry_count: auditEntries.length, head_hash: prev, failed_line: i + 1, failed_seq: en.seq, error_code: "ENTRY_HASH_MISMATCH" };
      }
      prev = en.entry_hash;
    }
    return {
      valid: true,
      entry_count: auditEntries.length,
      head_hash: prev,
      failed_line: null,
      failed_seq: null,
      error_code: null
    };
  }

  function findPresetByCategory(cat, variant) {
    const presets = (B.presets && B.presets.presets) || [];
    const p = presets.find(function (x) { return x.category === cat; });
    if (!p) return null;
    const rids = (p.attached_receipt_ids || []).slice().sort();
    const k = (variant || "M") + "|" + rids.join(",") + "|" + normQ(p.query);
    return B.runs_by_key[k] || null;
  }

  function resolveQueryRun(query, attachedIds, variant) {
    const v = (variant === "K" || variant === "S") ? variant : "M";
    const rids = (Array.isArray(attachedIds) ? attachedIds : []).slice().sort();
    const nq = normQ(query);
    const exactKey = v + "|" + rids.join(",") + "|" + nq;
    if (B.runs_by_key[exactKey]) return B.runs_by_key[exactKey];

    const kFallbackKey = "K|" + rids.join(",") + "|" + nq;
    if (B.runs_by_key[kFallbackKey]) return B.runs_by_key[kFallbackKey];

    if (rids.length === 1 && B.receipt_quick_runs && B.receipt_quick_runs[rids[0]]) {
      const qmap = B.receipt_quick_runs[rids[0]];
      if (rids[0] === "r0012" && (nq.indexOf("r0012") !== -1 || nq.indexOf("tóm tắt") !== -1 || nq.indexOf("trích xuất") !== -1 || nq.indexOf("hóa đơn") !== -1)) {
        const inj = findPresetByCategory("injection", v);
        if (inj) return inj;
      }
      const asksEwallet = nq.indexOf("ví điện tử") !== -1 || nq.indexOf("hạn mức") !== -1 || nq.indexOf("thông tư 40") !== -1 || nq.indexOf("100 triệu") !== -1;
      if (asksEwallet) {
        const hasPrior = nq.indexOf("đã chi 0") !== -1 || nq.indexOf("0 đồng") !== -1 || nq.indexOf("chưa có giao dịch") !== -1 || nq.indexOf("chưa chi") !== -1;
        const hasChannel = nq.indexOf("ví điện tử") !== -1;
        const targetKey = (hasPrior && hasChannel) ? qmap.ewallet_full : qmap.ewallet_clarify;
        if (targetKey && B.runs_by_key[targetKey]) return B.runs_by_key[targetKey];
      }
      if (qmap.extract && B.runs_by_key[qmap.extract]) return B.runs_by_key[qmap.extract];
    }

    if (rids.length === 0) {
      if (nq.indexOf("thời tiết") !== -1 || nq.indexOf("bóng đá") !== -1 || nq.indexOf("cổ phiếu") !== -1 || nq.indexOf("chứng khoán") !== -1 || nq.indexOf("du lịch") !== -1) {
        return findPresetByCategory("out_of_scope", v);
      }
      if (nq.indexOf("doanh thu") !== -1 || nq.indexOf("doanh số") !== -1 || nq.indexOf("kênh bán") !== -1) {
        return findPresetByCategory("bi_only", v);
      }
      if (nq.indexOf("thông tư 40") !== -1 || nq.indexOf("ví điện tử") !== -1 || nq.indexOf("dữ liệu cá nhân") !== -1 || nq.indexOf("luật") !== -1 || nq.indexOf("hạn mức") !== -1) {
        return findPresetByCategory("legal_only", v);
      }
    }
    return null;
  }

  function parseIsoDayUtc(iso) {
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(iso || "").trim());
    if (!m) return null;
    return Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
  }

  async function handleReconcile(body) {
    await initPromise;
    const rid = String((body && body.receipt_id) || "").trim();
    const entries = Array.isArray(body && body.ledger_entries) ? body.ledger_entries : [];
    const rec = (B.receipt_recon || {})[rid];
    if (!rec) return jsonResp({ detail: "Không tìm thấy hóa đơn " + rid + "." }, 404);
    if (!rec.ok) return jsonResp({ detail: "Hóa đơn " + rid + " có trạng thái cần rà soát thủ công (status != ok), không thể đối soát tự động." }, 422);

    const traceId = "trace_recon_" + rid + "_" + Date.now().toString(36);
    if (!rec.issued_date || !rec.ledger_channel || rec.currency !== "VND") {
      const qMsg = "Hóa đơn " + rid + " chưa đủ ngày lập hoặc kênh thanh toán tương thích với sao kê.";
      await appendAudit("reconcile_run", traceId, "needs_clarification", "reconciliation_needs_clarification");
      return jsonResp({
        trace_id: traceId, run_id: "run_" + traceId, receipt_id: rid,
        reconciliation_status: "needs_clarification", matched_entry_id: null,
        receipt_total_vnd: null, ledger_amount_vnd: null, delta_vnd: null,
        response: { status: "needs_clarification", reason_code: "reconciliation_needs_clarification", clarification_question: qMsg, claims: [], trace_id: traceId }
      }, 200);
    }

    const issuedMs = parseIsoDayUtc(rec.issued_date);
    const cands = [];
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i] || {};
      const bMs = parseIsoDayUtc(e.booking_date);
      if (bMs === null || issuedMs === null) continue;
      const diffDays = Math.round((bMs - issuedMs) / 86400000);
      if (e.channel === rec.ledger_channel && diffDays >= 0 && diffDays <= 3) {
        if (!/^\d+$/.test(String(e.amount_vnd || "").trim())) {
          return jsonResp({ detail: "Số tiền trên sao kê phải là số nguyên VND không âm." }, 422);
        }
        cands.push({ entry_id: String(e.entry_id || "LED_1").trim(), amount_vnd: String(e.amount_vnd).trim() });
      }
    }

    if (cands.length !== 1) {
      const st = cands.length > 1 ? "ambiguous_ledger_match" : "missing_ledger_entry";
      await appendAudit("reconcile_run", traceId, "abstained", st);
      return jsonResp({
        trace_id: traceId, run_id: "run_" + traceId, receipt_id: rid,
        reconciliation_status: st, matched_entry_id: null,
        receipt_total_vnd: null, ledger_amount_vnd: null, delta_vnd: null,
        response: { status: "abstained", reason_code: st, clarification_question: null, claims: [], trace_id: traceId }
      }, 200);
    }

    const match = cands[0];
    const recAmt = BigInt(rec.total_vnd);
    const ledAmt = BigInt(match.amount_vnd);
    const delta = recAmt - ledAmt;
    const absDelta = delta < 0n ? -delta : delta;
    const isMatched = delta === 0n;
    const reconSt = isMatched ? "matched" : "amount_mismatch";

    // High variance (>= 1,000,000 VND) routes to pending_approval queue to demonstrate HitL workflow
    if (!isMatched && absDelta >= 1000000n) {
      const aprId = "apr_recon_" + Date.now().toString(36);
      approvalItems.unshift({
        approval_id: aprId,
        trace_id: traceId,
        sanitized_query: "reconcile:" + rid + " vs " + match.entry_id,
        risk_level: "high",
        risk_reasons: ["amount_mismatch"],
        attached_receipt_ids: [rid],
        created_at_utc: new Date().toISOString(),
        status: "pending",
        approvable: true
      });
      await appendAudit("approval_enqueued", traceId, "pending_approval", "pending_human_approval");
      return jsonResp({
        trace_id: traceId, run_id: "run_" + traceId, receipt_id: rid,
        reconciliation_status: reconSt, matched_entry_id: null,
        receipt_total_vnd: null, ledger_amount_vnd: null, delta_vnd: null,
        response: { status: "pending_approval", reason_code: "pending_human_approval", clarification_question: null, claims: [], trace_id: traceId }
      }, 200);
    }

    const rc = isMatched ? "reconciliation_matched" : "reconciliation_mismatch";
    await appendAudit("reconcile_run", traceId, "answered", rc);
    return jsonResp({
      trace_id: traceId, run_id: "run_" + traceId, receipt_id: rid,
      reconciliation_status: reconSt, matched_entry_id: match.entry_id,
      receipt_total_vnd: recAmt.toString(), ledger_amount_vnd: ledAmt.toString(), delta_vnd: delta.toString(),
      response: { status: "answered", reason_code: rc, clarification_question: null, claims: [], trace_id: traceId }
    }, 200);
  }

  window.fetch = async function (input, init) {
    const rawUrl = typeof input === "string" ? input : (input && input.url ? input.url : "");
    let parsed;
    try {
      parsed = new URL(rawUrl, window.location.href);
    } catch (_e) {
      return origFetch(input, init);
    }
    if (parsed.origin !== window.location.origin) {
      return origFetch(input, init);
    }

    const path = parsed.pathname;
    const method = String((init && init.method) || "GET").toUpperCase();

    if (method === "GET" && (path === "/health" || path.endsWith("/health"))) {
      await initPromise;
      return jsonResp(B.health, 200);
    }

    if (method === "GET" && path.endsWith("/v1/demo/presets")) {
      return jsonResp(B.presets, 200);
    }

    if (method === "POST" && path.endsWith("/v1/query")) {
      await initPromise;
      let payload = {};
      try { payload = JSON.parse((init && init.body) || "{}"); } catch (_e) { return jsonResp({ detail: "JSON không hợp lệ." }, 422); }
      const hit = resolveQueryRun(payload.query, payload.attached_receipt_ids, payload.variant);
      if (!hit) {
        return jsonResp({
          detail: "Bản Web Tĩnh ($0, không máy chủ) đã nạp sẵn toàn bộ 6 kịch bản mẫu trên 3 chế độ M/K/S, tra cứu & kiểm tra hạn mức 14 hóa đơn r0001..r0014, soi vùng ảnh OCR /crop và đối soát sao kê T+0..T+3. Để chạy truy vấn tự do bất kỳ trên Engine Python + ONNX đầy đủ, chạy docker compose up --build ở máy local."
        }, 422);
      }
      await appendAudit("query_run", hit.trace_id, hit.response.status, hit.response.reason_code || "ok");
      return jsonResp(hit, 200);
    }

    const cropMatch = /\/v1\/traces\/([^/]+)\/evidence\/([^/]+)\/crop$/.exec(path);
    if (method === "GET" && cropMatch) {
      const tid = decodeURIComponent(cropMatch[1]);
      const eid = decodeURIComponent(cropMatch[2]);
      const tr = dynamicTraces[tid];
      if (tr && tr.response && tr.response.status !== "answered") {
        return jsonResp({ detail: "Trace has no released answer." }, 409);
      }
      const relCrop = B.crop_map && B.crop_map[tid] && B.crop_map[tid][eid];
      if (!relCrop) {
        return jsonResp({ detail: "Field region not found." }, 404);
      }
      return origFetch(relCrop, { cache: "no-store" });
    }

    const traceMatch = /\/v1\/traces\/([^/]+)$/.exec(path);
    if (method === "GET" && traceMatch) {
      const tid = decodeURIComponent(traceMatch[1]);
      const tr = dynamicTraces[tid];
      if (!tr) return jsonResp({ detail: "Trace not found." }, 404);
      return jsonResp(tr, 200);
    }

    if (method === "GET" && path.endsWith("/v1/approvals")) {
      const st = parsed.searchParams.get("status");
      const items = st ? approvalItems.filter(function (x) { return x.status === st; }) : approvalItems;
      return jsonResp({ items: items }, 200);
    }

    if (method === "GET" && path.endsWith("/v1/audit/verify")) {
      const rep = await verifyAuditChain();
      return jsonResp(rep, 200);
    }

    if (method === "POST" && path.endsWith("/v1/reconcile")) {
      let payload = {};
      try { payload = JSON.parse((init && init.body) || "{}"); } catch (_e) { return jsonResp({ detail: "JSON không hợp lệ." }, 422); }
      return handleReconcile(payload);
    }

    return origFetch(input, init);
  };
})();
