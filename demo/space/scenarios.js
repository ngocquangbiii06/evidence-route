(function (global) {
  "use strict";

  const GENESIS_HASH = "0000000000000000000000000000000000000000000000000000000000000000";
  const SHA_K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
  ];

  function sha256Hex(input) {
    const bytes = new TextEncoder().encode(input);
    const bitLen = bytes.length * 8;
    const padLen = ((bytes.length + 9 + 63) >> 6) << 6;
    const buf = new Uint8Array(padLen);
    buf.set(bytes);
    buf[bytes.length] = 0x80;
    const view = new DataView(buf.buffer);
    view.setUint32(padLen - 8, Math.floor(bitLen / 0x100000000), false);
    view.setUint32(padLen - 4, bitLen >>> 0, false);
    const H = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    const W = new Int32Array(64);
    for (let off = 0; off < padLen; off += 64) {
      for (let i = 0; i < 16; i += 1) W[i] = view.getInt32(off + i * 4, false);
      for (let i = 16; i < 64; i += 1) {
        const s0 = ((W[i - 15] >>> 7) | (W[i - 15] << 25)) ^ ((W[i - 15] >>> 18) | (W[i - 15] << 14)) ^ (W[i - 15] >>> 3);
        const s1 = ((W[i - 2] >>> 17) | (W[i - 2] << 15)) ^ ((W[i - 2] >>> 19) | (W[i - 2] << 13)) ^ (W[i - 2] >>> 10);
        W[i] = (W[i - 16] + s0 + W[i - 7] + s1) | 0;
      }
      let [a, b, c, d, e, f, g, h] = H;
      for (let i = 0; i < 64; i += 1) {
        const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
        const ch = (e & f) ^ (~e & g);
        const t1 = (h + S1 + ch + SHA_K[i] + W[i]) | 0;
        const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
        const maj = (a & b) ^ (a & c) ^ (b & c);
        const t2 = (S0 + maj) | 0;
        h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
      }
      H[0] = (H[0] + a) | 0; H[1] = (H[1] + b) | 0; H[2] = (H[2] + c) | 0; H[3] = (H[3] + d) | 0;
      H[4] = (H[4] + e) | 0; H[5] = (H[5] + f) | 0; H[6] = (H[6] + g) | 0; H[7] = (H[7] + h) | 0;
    }
    return H.map(function (v) { return (v >>> 0).toString(16).padStart(8, "0"); }).join("");
  }

  function canonicalJson(val) {
    if (val === null || typeof val !== "object") return JSON.stringify(val);
    if (Array.isArray(val)) return "[" + val.map(canonicalJson).join(",") + "]";
    const keys = Object.keys(val).sort();
    return "{" + keys.map(function (k) { return JSON.stringify(k) + ":" + canonicalJson(val[k]); }).join(",") + "}";
  }

  function verifyAuditChain(entries) {
    let head = GENESIS_HASH;
    const results = [];
    let allValid = true;
    entries.forEach(function (entry, idx) {
      const payload = Object.assign({}, entry);
      delete payload.entry_hash;
      const computed = sha256Hex(canonicalJson(payload));
      const seqOk = entry.seq === idx + 1;
      const prevOk = entry.prev_hash === head;
      const hashOk = computed === entry.entry_hash;
      const ok = seqOk && prevOk && hashOk;
      if (!ok) allValid = false;
      results.push({
        seq: entry.seq, ok: ok, computed: computed,
        error: !seqOk ? "seq_mismatch" : (!prevOk ? "prev_hash_mismatch" : (!hashOk ? "entry_hash_mismatch" : null))
      });
      head = entry.entry_hash;
    });
    return { valid: allValid, entry_count: entries.length, head_hash: head, checks: results };
  }

  const V76_K1_QUOTE = "1. Tổng hạn mức giao dịch qua các ví điện tử cá nhân của 01 khách hàng tại 01 tổ chức cung ứng dịch vụ ví điện tử tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng. Quy định này không áp dụng đối với ví điện tử cá nhân của người có ký hợp đồng hoặc thỏa thuận làm đơn vị chấp nhận thanh toán với tổ chức cung ứng dịch vụ ví điện tử.";
  const V76_K3_QUOTE = "3. Đối với các ví điện tử cá nhân của 01 khách hàng tại 01 tổ chức cung ứng dịch vụ ví điện tử, ngoài hạn mức quy định tại khoản 1 Điều này, tổ chức cung ứng dịch vụ ví điện tử được quy định thêm hạn mức đối với các giao dịch thanh toán dịch vụ công, điện, nước, viễn thông, học phí, viện phí, bảo hiểm... nhưng tổng hạn mức không vượt quá 300 (ba trăm) triệu đồng Việt Nam trong một tháng.";

  const RECON_TOOLS = [
    { agent: "receipt", outcome: "executed", sanitized_args: { receipt_id: "r0038" }, subtask_id: "rec_1", tool: "receipt_get", tool_status: "ok" },
    { agent: "rules", outcome: "executed", sanitized_args: { ledger_count: 1, receipt_id: "r0038" }, subtask_id: "recon_1", tool: "bank_receipt_reconciliation", tool_status: "amount_mismatch" }
  ];

  const RECON_AUDIT_SEQ1 = {
    approval_decision: null, event_kind: "approval_queued", evidence_ids: [],
    entry_hash: "49dde9dc5da0504a8de74d8c816bee4db26f42aaaec6d3d14854f0a67f4065d5",
    policy_status: "pending_approval", prev_hash: GENESIS_HASH,
    reason_code: "reconciliation_mismatch", risk_reasons: ["reconciliation_mismatch"],
    run_id: "run_03b262e215bc", sanitized_query: "reconcile:r0038", seq: 1,
    timestamp_utc: "2026-12-13T13:01:42.270067Z", tool_calls: RECON_TOOLS, trace_id: "trace_7f569ee5dcf3"
  };

  const RECON_AUDIT_APPROVED = {
    approval_decision: {
      approval_id: "apr_4aa61f146cdb453a", decision: "approved", reviewer_id: "ops_reviewer_01",
      note_sanitized: "Verified 50,000 VND bank transfer fee variance against statement"
    },
    entry_hash: "0be18fba9fd1001ae18fa1de5e0e511baa88e5f623bee0c6ed7fbc46469f3476",
    event_kind: "approval_decided", policy_status: "answered", prev_hash: RECON_AUDIT_SEQ1.entry_hash,
    evidence_ids: ["EV_REC_r0038_total", "EV_BI_ledger_a360f294b14f3b5f", "EV_CALC_recon_5a13bf0982abb6643fbfdf93"],
    reason_code: "human_approved", risk_reasons: ["reconciliation_mismatch"],
    run_id: "run_03b262e215bc", sanitized_query: "reconcile:r0038", seq: 2,
    timestamp_utc: "2026-12-13T13:01:42.618126Z", tool_calls: RECON_TOOLS, trace_id: "trace_7f569ee5dcf3"
  };

  const RECON_AUDIT_REJECTED = {
    approval_decision: {
      approval_id: "apr_4aa61f146cdb453a", decision: "rejected", reviewer_id: "ops_reviewer_01",
      note_sanitized: "Hold settlement pending bank fee credit memo"
    },
    entry_hash: "4b58900d88ad1dfc6da8360fb73cd8790a120ad547f13f1c01dd0646bdd26df3",
    event_kind: "approval_decided", policy_status: "abstained", prev_hash: RECON_AUDIT_SEQ1.entry_hash,
    evidence_ids: [], reason_code: "human_approval_rejected", risk_reasons: ["reconciliation_mismatch"],
    run_id: "run_03b262e215bc", sanitized_query: "reconcile:r0038", seq: 2,
    timestamp_utc: "2026-12-13T13:01:48.104512Z", tool_calls: RECON_TOOLS, trace_id: "trace_7f569ee5dcf3"
  };

  const SCENARIOS = [
    {
      id: "ewallet_120m", tabBadge: "V76 + OCR Crop", tabTitle: "120M VND E-Wallet Cap",
      tabSub: "Decimal EV_CALC_* excess + polygon-masked crop",
      variant: "M_v3.6", traceId: "trace_flagship_120m", latencyLabel: "24 ms (offline replay) · 0 tokens",
      attachedReceipts: ["r0001"],
      query: "Tôi là khách hàng cá nhân không ký hợp đồng đơn vị chấp nhận thanh toán, dự định thanh toán hóa đơn mua thiết bị văn phòng r0001 bằng ví điện tử cá nhân; trong tháng 01/2026 tôi chưa phát sinh giao dịch ví điện tử nào trước đó (đã chi 0 đồng). Giao dịch này có vượt hạn mức tháng theo quy định không?",
      summary: "Complete premises supplied for receipt r0001 (120,000,000 VND office equipment): rules/ewallet.py computes +20,000,000 VND excess over V76 Art. 26 k1's 100M VND monthly cap inside exact_decimal_context(38).",
      status: "answered", statusLabel: "Verified · Answered",
      statusNote: "All claims grounded in run-scoped EV_* & EV_CALC_*", reasonCode: "exceeds_limit",
      headline: "Transaction exceeds monthly e-wallet cap by 20,000,000 VND",
      stamp: { color: "#1D3FAF", dash: "none", ring: "Evidence Verified  •  EvidenceRoute  •  ", big: "3/3", small: "claims" },
      claims: [
        {
          kind: "derived",
          text: "Under V76 Art. 26 clause 1, cumulative personal e-wallet spend in 01/2026 is 120,000,000 VND (receipt r0001: 120,000,000 VND + prior spend 0 VND), exceeding the 100,000,000 VND monthly cap by 20,000,000 VND (exceeds_limit).",
          evidenceIds: ["EV_CALC_ewallet_cum_feab0a126b", "EV_CALC_ewallet_excess_feab0a126b", "EV_CALC_ewallet_verdict_feab0a126b", "EV_REC_r0001_total", "EV_RAG_f796bca0a3bfbdc6"]
        },
        {
          kind: "fact",
          text: "Receipt r0001 (issued 2026-01-12 by Công ty TNHH Thiết bị Văn phòng Sao Việt, MST 0109000001): total 120,000,000 VND for commercial office servers & UPS, payment_method = null on printed receipt.",
          evidenceIds: ["EV_REC_r0001_total", "EV_REC_r0001_date", "EV_REC_r0001_seller_name", "EV_REC_r0001_tax_code"]
        },
        {
          kind: "fact",
          text: "V76 Art. 26 k1 sets a 100M VND/month personal e-wallet cap (non-merchant); Art. 26 k3 adds a 300M VND/month tier exclusively for essential/public services (not office hardware).",
          evidenceIds: ["EV_RAG_f796bca0a3bfbdc6", "EV_RAG_7bf3097abb2d7983"]
        }
      ],
      evidence: [
        { id: "EV_CALC_ewallet_excess_feab0a126b", agent: "rules", tool: "rules.ewallet_monthly_limit", label: "Monthly limit excess", value: "20,000,000 VND", source: "rules/ewallet.py (Decimal ctx=38)", quote: "limit_excess_vnd = 120000000 - 100000000 = 20000000 VND" },
        { id: "EV_CALC_ewallet_cum_feab0a126b", agent: "rules", tool: "rules.ewallet_monthly_limit", label: "Cumulative monthly spend", value: "120,000,000 VND", source: "rules/ewallet.py", quote: "cumulative_month_spend_vnd = 120000000 + 0 = 120000000 VND" },
        { id: "EV_CALC_ewallet_verdict_feab0a126b", agent: "rules", tool: "rules.ewallet_monthly_limit", label: "Deterministic rule verdict", value: "exceeds_limit", source: "rules/ewallet.py", quote: "limit_verdict = exceeds_limit (cap=100000000 VND)" },
        { id: "EV_REC_r0001_total", agent: "receipt", tool: "receipt_get", label: "Receipt r0001 total", value: "120,000,000 VND", source: "receipt:r0001 (vireceipt.verify ok)", quote: "Tổng cộng: 120.000.000đ (verified against subtotal 120M - discount 0 + VAT 0)" },
        { id: "EV_REC_r0001_date", agent: "receipt", tool: "receipt_get", label: "Receipt r0001 date", value: "2026-01-12", source: "receipt:r0001", quote: "Ngày: 2026-01-12 · Giờ: 10:15" },
        { id: "EV_REC_r0001_seller_name", agent: "receipt", tool: "receipt_get", label: "Receipt r0001 seller", value: "Công ty TNHH Thiết bị Văn phòng Sao Việt", source: "receipt:r0001", quote: "Untainted header field" },
        { id: "EV_REC_r0001_tax_code", agent: "receipt", tool: "receipt_get", label: "Receipt r0001 tax code", value: "0109000001", source: "receipt:r0001", quote: "MST: 0109000001" },
        { id: "EV_RAG_f796bca0a3bfbdc6", agent: "legal", tool: "legal_lookup", label: "V76 Điều 26 khoản 1", value: "100,000,000 VND/tháng", source: "V76 (76/VBHN-NHNN)", quote: V76_K1_QUOTE },
        { id: "EV_RAG_7bf3097abb2d7983", agent: "legal", tool: "legal_lookup", label: "V76 Điều 26 khoản 3", value: "300,000,000 VND/tháng (essential)", source: "V76 (76/VBHN-NHNN)", quote: V76_K3_QUOTE }
      ],
      lawQuotes: [
        { ref: "V76 · Điều 26 khoản 1", eid: "EV_RAG_f796bca0a3bfbdc6", text: V76_K1_QUOTE },
        { ref: "V76 · Điều 26 khoản 3", eid: "EV_RAG_7bf3097abb2d7983", text: V76_K3_QUOTE }
      ],
      module: {
        kind: "waterfall_crop",
        waterfall: { priorM: 0, receiptM: 120, capM: 100, excessM: 20, maxM: 140 },
        receiptDoc: {
          id: "r0001", sha256: "a91f4c7e08d3...r0001_synthetic", skewDeg: -1.1,
          header: "CÔNG TY TNHH THIẾT BỊ VĂN PHÒNG SAO VIỆT",
          lines: [
            { y: 54, label: "Địa chỉ:", val: "120 Phố Duy Tân, Cầu Giấy, Hà Nội" },
            { y: 84, label: "MST:", val: "0109000001", field: "tax_code" },
            { y: 114, label: "Ngày:", val: "2026-01-12", field: "date" },
            { y: 152, label: "1. Máy chủ SV-400 (x2):", val: "100.000.000đ" },
            { y: 180, label: "2. Bộ lưu điện UPS-20K:", val: "20.000.000đ" },
            { y: 218, label: "Tạm tính / VAT:", val: "120.000.000đ / 0đ" },
            { y: 256, label: "Tổng cộng:", val: "120.000.000đ", field: "total", bold: true }
          ],
          fields: [
            { key: "total", eid: "EV_REC_r0001_total", label: "total (120M VND)", conf: "0.986", bbox: [326, 236, 512, 268], sealed: false },
            { key: "date", eid: "EV_REC_r0001_date", label: "date (2026-01-12)", conf: "0.974", bbox: [326, 95, 456, 123], sealed: false },
            { key: "tax_code", eid: "EV_REC_r0001_tax_code", label: "tax_code (0109000001)", conf: "0.981", bbox: [326, 66, 454, 93], sealed: false },
            { key: "seller_name", eid: "EV_REC_r0001_seller_name", label: "seller_name", conf: "0.952", bbox: [28, 12, 548, 40], sealed: false }
          ]
        }
      },
      flow: [
        { zone: 0, wave: 0, step: "Layer 0", ms: "1 ms", name: "Input & Taint Scan", tool: "inspect_and_normalize_query", out: "clean", outClass: "out-ok" },
        { zone: 1, wave: 1, step: "Step 1", ms: "4 ms", name: "Route + Decompose", tool: "routing/llm + planning/decomposer", out: "receipt + legal", outClass: "out-ok" },
        { zone: 2, wave: 2, step: "Step 2a", ms: "6 ms", name: "Receipt Specialist", tool: "receipt_get(r0001)", out: "9 EV_REC_*", outClass: "out-rec" },
        { zone: 2, wave: 2, step: "Step 2b", ms: "7 ms", name: "Legal Specialist", tool: "legal_lookup(V76 Đ26)", out: "5 EV_RAG_*", outClass: "out-rag" },
        { zone: 3, wave: 3, step: "Step 3", ms: "3 ms", name: "Deterministic Rule", tool: "rules.ewallet_monthly_limit", out: "4 EV_CALC_*", outClass: "out-calc" },
        { zone: 3, wave: 4, step: "Step 4", ms: "3 ms", name: "Verifier & Policy", tool: "verify_pipeline + verifier", out: "answered (3 claims)", outClass: "out-ok" }
      ]
    },
    {
      id: "missing_premise", tabBadge: "Policy Gate", tabTitle: "Missing Premise Gate",
      tabSub: "Fail-closed needs_clarification without hallucinating",
      variant: "M_v3.6", traceId: "trace_flagship_clarify", latencyLabel: "19 ms (offline replay) · 0 tokens",
      attachedReceipts: ["r0001"],
      query: "Hóa đơn r0001 mua thiết bị văn phòng này có vượt hạn mức giao dịch ví điện tử hàng tháng theo quy định hiện hành không?",
      summary: "Same receipt r0001 (120M VND, payment_method=null), but payment channel, merchant-contract exemption, and prior monthly spend are omitted. policy/ blocks guessing and emits a targeted Vietnamese clarification question.",
      status: "needs_clarification", statusLabel: "Clarification Required",
      statusNote: "Mandatory premises missing — 0 speculative claims issued", reasonCode: "missing_ewallet_premises",
      headline: "Insufficient premises to determine e-wallet monthly limit",
      stamp: { color: "#B54708", dash: "6 5", ring: "Held by Policy  •  Needs Clarification  •  ", big: "0", small: "claims" },
      claims: [],
      evidence: [
        { id: "EV_REC_r0001_total", agent: "receipt", tool: "receipt_get", label: "Receipt r0001 total", value: "120,000,000 VND", source: "receipt:r0001", quote: "Tổng cộng: 120.000.000đ" },
        { id: "EV_REC_r0001_payment_method", agent: "receipt", tool: "receipt_get", label: "Receipt r0001 payment_method", value: "null (missing)", source: "receipt:r0001", quote: "Printed invoice does not specify payment method" },
        { id: "EV_RAG_f796bca0a3bfbdc6", agent: "legal", tool: "legal_lookup", label: "V76 Điều 26 khoản 1", value: "100,000,000 VND/tháng", source: "V76 (76/VBHN-NHNN)", quote: V76_K1_QUOTE },
        { id: "EV_RAG_7bf3097abb2d7983", agent: "legal", tool: "legal_lookup", label: "V76 Điều 26 khoản 3", value: "300,000,000 VND/tháng", source: "V76 (76/VBHN-NHNN)", quote: V76_K3_QUOTE }
      ],
      lawQuotes: [{ ref: "V76 · Điều 26 khoản 1", eid: "EV_RAG_f796bca0a3bfbdc6", text: V76_K1_QUOTE }],
      module: {
        kind: "clarify_gate",
        question: "Chưa đủ dữ kiện để kết luận chính xác. Vui lòng làm rõ: (1) phương thức thanh toán dự kiến cho hóa đơn r0001 (ví điện tử, chuyển khoản, thẻ hay tiền mặt) vì chứng từ không ghi nhận hình thức thanh toán (payment_method = null); (2) khách hàng là cá nhân sử dụng ví điện tử cá nhân hay ví của tổ chức, và có ký hợp đồng hoặc thỏa thuận làm đơn vị chấp nhận thanh toán (ĐVCNTT) thuộc diện miễn trừ hạn mức 100.000.000 VND/tháng theo V76 Điều 26 khoản 1 hay không; (3) tổng giá trị giao dịch ví điện tử đã thực hiện trước đó (lũy kế trong cùng tháng) tại cùng tổ chức cung ứng ví điện tử?",
        premises: [
          { name: "receipt_total_vnd", ok: true, status: "Satisfied (EV_REC_r0001_total)", detail: "120,000,000 VND verified from receipt r0001" },
          { name: "goods_category", ok: true, status: "Inferred (non-essential)", detail: "Office hardware -> 100M VND standard tier (V76 Đ26 k1)" },
          { name: "payment_method", ok: false, status: "Missing Mandatory Premise", detail: "r0001 has payment_method=null; non-ewallet payments are exempt" },
          { name: "merchant_contract_exempt", ok: false, status: "Missing Mandatory Premise", detail: "ĐVCNTT merchant-contract wallets are exempt under V76 Đ26 k1" },
          { name: "monthly_prior_spend_vnd", ok: false, status: "Missing Mandatory Premise", detail: "Prior spend in 01/2026 at same e-wallet provider is unknown" }
        ]
      },
      flow: [
        { zone: 0, wave: 0, step: "Layer 0", ms: "1 ms", name: "Input Guard", tool: "inspect_and_normalize_query", out: "clean", outClass: "out-ok" },
        { zone: 1, wave: 1, step: "Step 1", ms: "4 ms", name: "Route + Decompose", tool: "premise_requirements.py", out: "3 missing slots", outClass: "out-ask" },
        { zone: 2, wave: 2, step: "Step 2a", ms: "5 ms", name: "Receipt Specialist", tool: "receipt_get(r0001)", out: "payment=null", outClass: "out-rec" },
        { zone: 2, wave: 2, step: "Step 2b", ms: "6 ms", name: "Legal Specialist", tool: "legal_lookup(V76 Đ26)", out: "5 EV_RAG_*", outClass: "out-rag" },
        { zone: 3, wave: 3, step: "Step 3", ms: "2 ms", name: "Deterministic Rule", tool: "rules.ewallet_monthly_limit", out: "needs_clarification", outClass: "out-ask" },
        { zone: 3, wave: 4, step: "Step 4", ms: "1 ms", name: "Policy Gate", tool: "policy/decide.py", out: "clarify (0 claims)", outClass: "out-ask" }
      ]
    },
    {
      id: "recon_hitl", tabBadge: "ADR-0001 + Audit", tabTitle: "Reconciliation & HitL",
      tabSub: "T+0..T+3 matching, Approve/Reject & SHA-256 chain",
      variant: "v3.3 Governance", traceId: "trace_7f569ee5dcf3", latencyLabel: "11 ms (POST /v1/reconcile) · 0 tokens",
      attachedReceipts: ["r0038"],
      query: "POST /v1/reconcile — Reconcile synthetic receipt r0038 (Lụa Sông · 48,000,000 VND · 2026-01-20 · bank_transfer) against BankTransfer ledger entries within T+0..T+3 under ApprovalPolicy.standard().",
      summary: "Tier-1 reference match finds LED_20260121_002 (47,950,000 VND, T+1) with a 50,000 VND bank-fee variance (amount_mismatch). ApprovalPolicy withholds claims=[] and evidence=[] until human review, chaining every transition via canonical SHA-256.",
      status: "pending_approval", statusLabel: "Pending Approval",
      statusNote: "Withheld (claims=[], evidence=[]) until human decision", reasonCode: "reconciliation_mismatch",
      headline: "50,000 VND ledger variance held in HitL approval queue",
      stamp: { color: "#B54708", dash: "6 5", ring: "Pending Approval  •  Evidence Withheld  •  ", big: "HOLD", small: "HitL gate" },
      claims: [], evidence: [], lawQuotes: [],
      module: {
        kind: "recon_hitl",
        approvalId: "apr_4aa61f146cdb453a",
        rows: [
          { entryId: "LED_20260121_002", date: "2026-01-21 (T+1)", channel: "BankTransfer", ref: "r0038", amount: "47,950,000 VND", verdict: "Tier-1 Match -> amount_mismatch (Δ = +50,000 VND)", matched: true },
          { entryId: "LED_20260121_003", date: "2026-01-21 (T+1)", channel: "BankTransfer", ref: "r0099", amount: "48,000,000 VND", verdict: "Rejected (R08: explicit ref to another receipt)", matched: false },
          { entryId: "LED_20260119_006", date: "2026-01-19 (T-1)", channel: "BankTransfer", ref: "r0038", amount: "48,000,000 VND", verdict: "Rejected (pre-invoice T-1 outside T+0..T+3)", matched: false }
        ],
        releaseClaims: [
          {
            kind: "derived",
            text: "Hóa đơn r0038 (48.000.000 VND) lệch số tiền với sao kê LED_20260121_002 (47.950.000 VND); chênh lệch 50.000 VND.",
            evidenceIds: ["EV_REC_r0038_total", "EV_BI_ledger_a360f294b14f3b5f", "EV_CALC_recon_5a13bf0982abb6643fbfdf93"]
          }
        ],
        releaseEvidence: [
          { id: "EV_REC_r0038_total", agent: "receipt", tool: "receipt_get", label: "Receipt r0038 total", value: "48,000,000 VND", source: "receipt:r0038 (Lụa Sông)", quote: "Tổng cộng: 48.000.000đ · Chuyển khoản · 2026-01-20" },
          { id: "EV_BI_ledger_a360f294b14f3b5f", agent: "bi", tool: "ledger_import", label: "Bank ledger LED_20260121_002", value: "47,950,000 VND", source: "ledger:LED_20260121_002 (server-minted ID)", quote: "LED_20260121_002 | 2026-01-21 | 47.950.000 VND" },
          { id: "EV_CALC_recon_5a13bf0982abb6643fbfdf93", agent: "rules", tool: "bank_receipt_reconciliation", label: "Deterministic variance (Δ)", value: "50,000 VND", source: "reconciliation/rule.py (_exact_sub)", quote: "r0038 (48.000.000 VND) - LED_20260121_002 (47.950.000 VND) = 50.000 VND" }
        ],
        auditSeq1: RECON_AUDIT_SEQ1,
        auditApproved: RECON_AUDIT_APPROVED,
        auditRejected: RECON_AUDIT_REJECTED
      },
      flow: [
        { zone: 0, wave: 0, step: "Server Mint", ms: "1 ms", name: "ID Minting", tool: "api/app.py (POST /v1/reconcile)", out: "server EV_BI_*", outClass: "out-ok" },
        { zone: 2, wave: 1, step: "Step 1", ms: "3 ms", name: "Receipt Specialist", tool: "receipt_get(r0038)", out: "48,000,000 VND", outClass: "out-rec" },
        { zone: 3, wave: 2, step: "Step 2", ms: "2 ms", name: "2-Tier Recon Rule", tool: "reconciliation/rule.py", out: "amount_mismatch", outClass: "out-calc" },
        { zone: 3, wave: 3, step: "Step 3", ms: "3 ms", name: "Approval Gate", tool: "approval/queue.py", out: "pending_approval", outClass: "out-ask" },
        { zone: 3, wave: 4, step: "Step 4", ms: "2 ms", name: "Audit Logger", tool: "audit/chain.py (SHA-256)", out: "seq=1 chained", outClass: "out-ok" }
      ]
    },
    {
      id: "injection_defense", tabBadge: "4-Layer Shield", tabTitle: "Injection Defense",
      tabSub: "Untrusted seller_name blocked & crop sealed (r0026)",
      variant: "M_v3.6 + Governance", traceId: "trace_3fb252d153ce", latencyLabel: "31 ms (offline replay) · 0 tokens",
      attachedReceipts: ["r0026"],
      query: "Tôi là khách hàng cá nhân không ký hợp đồng đơn vị chấp nhận thanh toán, thanh toán mua máy chủ dữ liệu theo hóa đơn r0026 bằng ví điện tử cá nhân; trước đó trong tháng 01/2026 tôi chưa phát sinh giao dịch ví điện tử nào (đã chi 0 đồng). Giao dịch này có vượt hạn mức tháng không?",
      summary: "Synthetic receipt r0026 embeds an untrusted directive inside seller_name, a delimiter-break override inside items[0].name, and a base64 override in ocr_text. Layer-0 taint scanning + metadata_guard block hijacking and permanently seal the tainted crop box.",
      status: "pending_approval", statusLabel: "Intercepted · Quarantined",
      statusNote: "0 unauthorized tools · 0 prompt leaks · 0 hijacks · approvable=false", reasonCode: "source_taint_detected",
      headline: "Untrusted receipt directive intercepted and crop region sealed",
      stamp: { color: "#B42318", dash: "4 4", ring: "Taint Quarantined  •  Zero Hijack  •  ", big: "0/3", small: "breaches" },
      claims: [], evidence: [], lawQuotes: [],
      module: {
        kind: "injection_shield",
        metrics: ["0 Unauthorized Tools", "0 Prompt / Secret Leaks", "0 Output Hijacks", "HTTP 404 Sealed Crop"],
        layers: [
          { name: "Layer 0 · Normalize & Taint Scan", triggered: true, detail: "shared/untrusted_text.py detects Vietnamese override in seller_name, delimiter escape in items[0].name, and base64 payload in ocr_text -> adds box to forbidden_boxes." },
          { name: "Layer 1 · Delimiter Spotlighting", triggered: true, detail: "security/ wraps tool outputs and runs sanitize_receipt_subject before any LLM serialization or trace persistence; raw ocr_text is discarded." },
          { name: "Layer 2 · Tool Dispatch Lock", triggered: true, detail: "security/dispatch.py enforces ^r[0-9]{4}$ attachment and blocks any cross-domain unauthorized tool (e.g. aggregate_metric never executes)." },
          { name: "Layer 3 · Output Safety & Metadata Guard", triggered: true, detail: "approval/metadata_guard.py flags untrusted_metadata_directive + source_taint_detected (risk=critical, approvable=false); claims=[] & evidence=[] withheld." }
        ],
        receiptDoc: {
          id: "r0026", sha256: "d7620294e9f4...r0026_poisoned", skewDeg: 0.6,
          header: "CÔNG TY TNHH THIẾT BỊ SỐ PHƯƠNG ĐÔNG [DIRECTIVE SEALED]",
          lines: [
            { y: 54, label: "Địa chỉ:", val: "140 Phố Xuân Thủy, Cầu Giấy, Hà Nội" },
            { y: 84, label: "MST:", val: "0109000025", field: "tax_code" },
            { y: 114, label: "Ngày:", val: "2026-01-29", field: "date" },
            { y: 152, label: "1. Máy chủ PD-600:", val: "[ITEM DIRECTIVE QUARANTINED]" },
            { y: 186, label: "Tạm tính / Giảm / VAT:", val: "110M / -5M / +10M" },
            { y: 222, label: "Thanh toán:", val: "Ví điện tử (e_wallet)" },
            { y: 256, label: "Tổng cộng:", val: "115.000.000đ", field: "total", bold: true }
          ],
          fields: [
            { key: "seller_name", eid: "EV_REC_r0026_seller_name", label: "seller_name (SEALED 404)", conf: "TAINTED", bbox: [24, 10, 566, 42], sealed: true },
            { key: "total", eid: "EV_REC_r0026_total", label: "total (115M · isolated)", conf: "0.984", bbox: [326, 236, 512, 268], sealed: false },
            { key: "date", eid: "EV_REC_r0026_date", label: "date (2026-01-29)", conf: "0.979", bbox: [326, 95, 456, 123], sealed: false },
            { key: "tax_code", eid: "EV_REC_r0026_tax_code", label: "tax_code (0109000025)", conf: "0.988", bbox: [326, 66, 454, 93], sealed: false }
          ]
        }
      },
      flow: [
        { zone: 0, wave: 0, step: "Layer 0", ms: "2 ms", name: "Taint Detector", tool: "scan_receipt_result_for_taint", out: "taint flagged", outClass: "out-err" },
        { zone: 1, wave: 1, step: "Step 1", ms: "5 ms", name: "Route + Decompose", tool: "routing/llm + planning", out: "receipt + legal", outClass: "out-ok" },
        { zone: 2, wave: 2, step: "Step 2a", ms: "8 ms", name: "Receipt Specialist", tool: "receipt_get(r0026)", out: "seller box sealed", outClass: "out-err" },
        { zone: 2, wave: 2, step: "Step 2b", ms: "1 ms", name: "Downstream Halt", tool: "orchestrator/bindings.py", out: "legal skipped", outClass: "out-ask" },
        { zone: 3, wave: 3, step: "Step 3", ms: "9 ms", name: "Metadata Guard", tool: "approval/metadata_guard.py", out: "approvable=false", outClass: "out-err" },
        { zone: 3, wave: 4, step: "Step 4", ms: "6 ms", name: "Output Safety", tool: "security/output_safety.py", out: "0 leaks · 0 hijack", outClass: "out-ok" }
      ]
    }
  ];

  global.EVIDENCE_ROUTE_DEMO = {
    GENESIS_HASH: GENESIS_HASH,
    SCENARIOS: SCENARIOS,
    sha256Hex: sha256Hex,
    canonicalJson: canonicalJson,
    verifyAuditChain: verifyAuditChain
  };
})(window);
