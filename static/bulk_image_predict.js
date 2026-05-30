/* bulk_image_predict.js – handles folder / multi-image batch prediction */

let selectedBulkFiles = [];

// ── Handle folder or multi-file selection ────────────────────────────────
function handleFolderSelect(fileList) {
  if (!fileList || fileList.length === 0) return;

  const allowed = ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/gif"];
  selectedBulkFiles = Array.from(fileList).filter(f => allowed.includes(f.type));

  const countEl = document.getElementById("folder-count");
  countEl.textContent = `${selectedBulkFiles.length} image${selectedBulkFiles.length !== 1 ? "s" : ""} selected`;

  // Build thumbnail strip
  const thumbsEl = document.getElementById("folder-thumbs");
  thumbsEl.innerHTML = "";
  selectedBulkFiles.slice(0, 60).forEach(file => {
    const url = URL.createObjectURL(file);
    const div = document.createElement("div");
    div.style.cssText = "position:relative;border-radius:6px;overflow:hidden;flex-shrink:0;";
    div.innerHTML = `
      <img src="${url}" style="width:64px;height:48px;object-fit:cover;display:block;">
      <div style="position:absolute;bottom:0;left:0;right:0;background:rgba(0,0,0,0.55);
                  font-size:0.55em;padding:2px 3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
        ${file.name}
      </div>`;
    thumbsEl.appendChild(div);
  });
  if (selectedBulkFiles.length > 60) {
    const more = document.createElement("div");
    more.style.cssText = "display:flex;align-items:center;padding:0 8px;opacity:0.5;font-size:0.8em;";
    more.textContent = `+${selectedBulkFiles.length - 60} more`;
    thumbsEl.appendChild(more);
  }

  document.getElementById("folder-preview").style.display = "block";
  document.getElementById("bulk-results-grid").style.display = "none";
  document.getElementById("bulk-summary").style.display = "none";
  document.getElementById("bulk-progress").style.display = "none";
}

// ── Clear all ────────────────────────────────────────────────────────────
function clearFolder() {
  selectedBulkFiles = [];
  document.getElementById("folder-count").textContent = "";
  document.getElementById("folder-thumbs").innerHTML = "";
  document.getElementById("folder-preview").style.display = "none";
  document.getElementById("bulk-results-grid").style.display = "none";
  document.getElementById("bulk-summary").style.display = "none";
  document.getElementById("bulk-progress").style.display = "none";
  document.getElementById("folder-input").value = "";
  document.getElementById("multi-img-input").value = "";
  document.getElementById("bulk-results-list").innerHTML = "";
}

// ── Submit all images to /predict-images-bulk ────────────────────────────
async function submitBulkImages() {
  if (selectedBulkFiles.length === 0) {
    alert("Please select images or a folder first.");
    return;
  }

  const btn      = document.getElementById("bulk-img-btn");
  const progBox  = document.getElementById("bulk-progress");
  const progText = document.getElementById("bulk-progress-text");
  const progBar  = document.getElementById("bulk-progress-bar");

  btn.textContent = "Processing…";
  btn.disabled = true;
  progBox.style.display = "block";
  progText.textContent  = `Uploading ${selectedBulkFiles.length} images…`;
  progBar.style.width   = "10%";

  try {
    const fd = new FormData();
    selectedBulkFiles.forEach(f => fd.append("images", f));

    progBar.style.width = "40%";

    const res  = await fetch("/predict-images-bulk", { method: "POST", body: fd });
    progBar.style.width = "80%";

    const text = await res.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch (_) {
      progBox.style.display = "none";
      alert("Server error: unexpected non-JSON response.\n" + text.slice(0, 300));
      return;
    }

    progBar.style.width = "100%";

    if (data.error) {
      progBox.style.display = "none";
      alert("Error: " + data.error);
      return;
    }

    // Update summary cards
    document.getElementById("bulk-real-count").textContent  = data.real_count;
    document.getElementById("bulk-fake-count").textContent  = data.fake_count;
    document.getElementById("bulk-total-count").textContent = data.total;
    document.getElementById("bulk-summary").style.display   = "block";

    // Build results grid
    const listEl = document.getElementById("bulk-results-list");
    listEl.innerHTML = "";

    // Create object-URL map for local preview
    const urlMap = {};
    selectedBulkFiles.forEach(f => { urlMap[f.name] = URL.createObjectURL(f); });

    data.results.forEach(r => {
      const isFraud = r.is_fraud;
      const hasErr  = !!r.error;
      const card    = document.createElement("div");
      card.style.cssText = `
        border-radius:12px; overflow:hidden;
        border:2px solid ${hasErr ? "rgba(156,163,175,0.3)" : isFraud ? "rgba(239,68,68,0.45)" : "rgba(34,197,94,0.45)"};
        background:${isFraud ? "rgba(239,68,68,0.06)" : "rgba(34,197,94,0.06)"};
      `;

      const previewUrl = urlMap[r.filename] || "";
      const badgeColor = hasErr ? "#9ca3af" : isFraud ? "#ef4444" : "#22c55e";
      const verdict    = hasErr ? "ERROR" : r.verdict;

      card.innerHTML = `
        ${previewUrl
          ? `<img src="${previewUrl}" style="width:100%;height:120px;object-fit:cover;display:block;">`
          : `<div style="width:100%;height:120px;background:rgba(255,255,255,0.05);display:flex;align-items:center;justify-content:center;font-size:2em;">&#128247;</div>`
        }
        <div style="padding:10px;">
          <div style="font-size:0.7em;opacity:0.5;margin-bottom:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${r.filename}">
            ${r.filename}
          </div>
          <span style="background:${badgeColor};color:#fff;padding:2px 10px;border-radius:20px;font-size:0.72em;font-weight:700;">
            ${verdict}
          </span>
          ${!hasErr ? `<div style="font-size:0.75em;opacity:0.6;margin-top:6px;">Confidence: <b>${r.confidence}%</b></div>` : ""}
          ${r.error ? `<div style="font-size:0.72em;color:#f87171;margin-top:4px;">${r.error}</div>` : ""}
        </div>
      `;
      listEl.appendChild(card);
    });

    // Skipped files
    const skipEl = document.getElementById("bulk-skipped");
    skipEl.textContent = data.skipped && data.skipped.length > 0
      ? `Skipped (unsupported): ${data.skipped.join(", ")}`
      : "";

    document.getElementById("bulk-results-grid").style.display = "block";

  } catch (err) {
    alert("Request failed: " + err.message);
  } finally {
    btn.textContent = "Run Bulk Prediction";
    btn.disabled    = false;
    setTimeout(() => { progBox.style.display = "none"; }, 1200);
  }
}
