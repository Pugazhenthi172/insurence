document.getElementById("btn").addEventListener("click", async () => {
  const btn = document.getElementById("btn");
  const box = document.getElementById("result");

  btn.textContent = "Analysing…";
  btn.disabled = true;
  box.classList.remove("hidden", "ok", "bad");
  box.innerHTML = `<p style="opacity:.6;">⏳ Running combined analysis…</p>`;

  try {
    const fd = new FormData();
    const fields = ["claim_id","licence_id","claim_amount","vehicle_age",
                    "policy_duration_months","police_report_available",
                    "incident_severity","policy_state"];
    fields.forEach(id => fd.append(id, document.getElementById(id).value));

    if (selectedImageFile) fd.append("image", selectedImageFile);
    if (selectedPdfFile)  fd.append("police_report_pdf", selectedPdfFile);

    const res  = await fetch("/predict-combined", { method: "POST", body: fd });
    const text = await res.text();
    let data;
    try { data = JSON.parse(text); }
    catch (_) {
      box.classList.add("bad");
      box.innerHTML = `<p><b>Unexpected server response (HTTP ${res.status}).</b></p>
        <pre style="font-size:.75em;opacity:.6;white-space:pre-wrap;">${text.slice(0,400)}</pre>`;
      return;
    }

    if (data.error) {
      box.classList.add("bad");
      box.innerHTML = `<p><b>Error:</b> ${data.error}</p>`;
      return;
    }

    const isFraud  = data.decision === "REJECT";
    const mainClr  = isFraud ? "#ef4444" : "#22c55e";
    const recClr   = data.risk_level === "MEDIUM" ? "#f59e0b" : mainClr;
    const icon     = isFraud ? "🚨" : "✅";
    box.classList.add(isFraud ? "bad" : "ok");

    /* ── Reasons split into two groups ─────────────────────────── */
    const claimReasons = (data.tabular?.reasons || [])
      .map(r => `<li>${r}</li>`).join("");

    let imgPanel = `<div class="cmp-right no-img">
        <span style="font-size:2em;">🖼️</span>
        <p>No image uploaded<br><span style="opacity:.5;font-size:.8em;">Upload a damage photo for image analysis</span></p>
      </div>`;

    if (data.has_image && data.image) {
      const im = data.image;
      const ic = im.is_fraud ? "#ef4444" : "#22c55e";
      imgPanel = `
        <div class="cmp-right">
          <p class="section-head">🖼️ Image Analysis
            <span class="verdict-pill" style="background:${ic};">${im.verdict}</span>
          </p>
          <p style="font-size:.8em;opacity:.65;margin:0 0 8px;">Confidence: <b>${im.confidence}%</b></p>
          <ul style="margin:0;padding-left:16px;font-size:.85em;">
            ${im.analysis.map(a => `<li style="margin-bottom:4px;">${a}</li>`).join("")}
          </ul>
          <p style="font-size:.75em;opacity:.45;margin:10px 0 0;">
            Image model fraud score: ${im.is_fraud ? im.confidence : (100-im.confidence).toFixed(1)}%
          </p>
        </div>`;
    }

    box.innerHTML = `
      <!-- ── Verdict header ── -->
      <div class="verdict-header">
        <div class="verdict-ring" style="border-color:${mainClr};">
          <span style="font-size:1.8em;">${icon}</span>
          <span style="font-weight:700;font-size:.75em;margin-top:2px;">${data.fraud_probability_percent}%</span>
        </div>
        <div>
          <h3 style="margin:0 0 6px;">${isFraud ? "Claim Rejected — Fraud Detected" : "Claim Approved — Looks Legitimate"}</h3>
          <span class="rec-pill" style="background:${recClr};">⚑ ${data.recommendation}</span>
          <div class="verdict-meta">
            Combined Fraud Probability: <b>${data.fraud_probability_percent}%</b> &nbsp;·&nbsp;
            Risk Score: <b>${data.risk_score}/100</b> &nbsp;·&nbsp; Level: <b>${data.risk_level}</b>
            ${data.has_image ? `<br><span style="opacity:.55;font-size:.85em;">
              Tabular ${data.tabular.fraud_probability_percent}% + Image analysis (60/40 weighted)</span>` : ""}
          </div>
          <p style="margin:6px 0 0;font-size:.82em;opacity:.6;">
            Claim ID: <b>${data.claim_id}</b>
            ${data.licence_id ? ` &nbsp;·&nbsp; Licence: <b>${data.licence_id}</b>` : ""}
          </p>
          ${selectedPdfFile ? `<p style="margin:4px 0 0;font-size:.78em;">
            <span style="background:rgba(245,158,11,.18);color:#fcd34d;padding:2px 10px;border-radius:20px;font-weight:700;">📄 Police Report Attached: ${selectedPdfFile.name}</span>
          </p>` : ""}
        </div>
      </div>

      <!-- ── Two-column reasons ── -->
      <div class="reasons-grid">
        <div class="cmp-left">
          <p class="section-head">📋 Claim Detail Reasons</p>
          <ul style="margin:0;padding-left:16px;font-size:.85em;">${claimReasons}</ul>
          <p style="font-size:.75em;opacity:.45;margin:10px 0 0;">
            Tabular model: ${data.tabular?.fraud_probability_percent}% fraud · ${data.tabular?.risk_level}
          </p>
        </div>
        ${imgPanel}
      </div>

      <p style="margin-top:14px;">
        <a href="${data.pdf_url}" style="color:#93c5fd;text-decoration:none;font-weight:700;">
          📄 Download PDF Report
        </a>
      </p>`;

  } catch (err) {
    box.classList.add("bad");
    box.innerHTML = `<p><b>Request failed:</b> ${err.message}</p>`;
  } finally {
    btn.textContent = "🔍 Analyse & Decide";
    btn.disabled = false;
  }
});

// ── Bulk CSV Upload ───────────────────────────────────────────────────
let bulkFile = null;

function onBulkFileChosen(input) {
  bulkFile = input.files[0] || null;
  const btn  = document.getElementById('bulk-upload-btn');
  const name = document.getElementById('bulk-chosen-name');
  const err  = document.getElementById('bulk-error');
  const res  = document.getElementById('bulk-result');
  err.style.display = 'none';
  res.style.display = 'none';
  if (bulkFile) {
    name.textContent = '\uD83D\uDCC4 ' + bulkFile.name + ' (' + (bulkFile.size / 1024).toFixed(1) + ' KB)';
    btn.style.opacity = '1';
    btn.style.pointerEvents = 'auto';
    document.getElementById('bulk-file-label').style.borderColor = '#6366f1';
    document.getElementById('bulk-file-label').style.color = '#a5b4fc';
  } else {
    name.textContent = '';
    btn.style.opacity = '0.45';
    btn.style.pointerEvents = 'none';
  }
}

async function doBulkUpload() {
  if (!bulkFile) return;
  const btn  = document.getElementById('bulk-upload-btn');
  const err  = document.getElementById('bulk-error');
  const res  = document.getElementById('bulk-result');
  const body = document.getElementById('bulk-result-body');
  err.style.display = 'none';
  res.style.display = 'none';
  btn.textContent = '\u23F3 Processing\u2026';
  btn.disabled = true;

  try {
    const fd = new FormData();
    fd.append('file', bulkFile);
    const r    = await fetch('/upload-csv', { method: 'POST', body: fd });
    const data = await r.json();

    if (!r.ok || !data.ok) {
      err.textContent = '\u26A0\uFE0F ' + (data.error || 'Upload failed.');
      err.style.display = 'block';
      return;
    }

    body.innerHTML =
      '<b>' + data.count + '</b> claim' + (data.count !== 1 ? 's' : '') +
      ' processed and logged to the Admin Dashboard.<br>' +
      '<a href="' + data.download_url + '" style="color:#86efac;font-weight:700;">\u2B07\uFE0F Download Results CSV</a>' +
      ' &nbsp;&middot;&nbsp; ' +
      '<a href="/admin" style="color:#93c5fd;font-weight:700;">\uD83D\uDCCA View Admin Dashboard \u2192</a>';
    res.style.display = 'block';

    // Reset
    document.getElementById('bulk-csv-input').value = '';
    document.getElementById('bulk-chosen-name').textContent = '';
    document.getElementById('bulk-file-label').style.borderColor = '#334155';
    document.getElementById('bulk-file-label').style.color = '#94a3b8';
    bulkFile = null;
    btn.style.opacity = '0.45';
    btn.style.pointerEvents = 'none';

  } catch (e) {
    err.textContent = '\u26A0\uFE0F Network error: ' + e.message;
    err.style.display = 'block';
  } finally {
    btn.textContent = '\u26A1 Process & Log';
    btn.disabled = false;
  }
}
