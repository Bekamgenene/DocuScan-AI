/* DocuScan AI Web Client */

const state = {
  selectedFile: null,
  result: null,
  pageIndex: 0,
  lineItems: [],
  validateTimer: null,
};

const els = {
  themeToggle: document.getElementById("theme-toggle"),
  themeLabel: document.getElementById("theme-label"),
  iconMoon: document.getElementById("icon-moon"),
  iconSun: document.getElementById("icon-sun"),
  maxSizeLabel: document.getElementById("max-size-label"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  selectedFile: document.getElementById("selected-file"),
  strategySelect: document.getElementById("strategy-select"),
  modeSelect: document.getElementById("mode-select"),
  psmSelect: document.getElementById("psm-select"),
  langInput: document.getElementById("lang-input"),
  processBtn: document.getElementById("process-btn"),
  sampleBtn: document.getElementById("sample-btn"),
  errorBanner: document.getElementById("error-banner"),
  loadingBar: document.getElementById("loading-bar"),
  loadingText: document.getElementById("loading-text"),
  resultsSection: document.getElementById("results-section"),
  metricConfidence: document.getElementById("metric-confidence"),
  metricEngine: document.getElementById("metric-engine"),
  metricItems: document.getElementById("metric-items"),
  metricReview: document.getElementById("metric-review"),
  warningsBanner: document.getElementById("warnings-banner"),
  okBanner: document.getElementById("ok-banner"),
  pageControls: document.getElementById("page-controls"),
  pageIndicator: document.getElementById("page-indicator"),
  prevPage: document.getElementById("prev-page"),
  nextPage: document.getElementById("next-page"),
  previewOriginal: document.getElementById("preview-original"),
  previewProcessed: document.getElementById("preview-processed"),
  processedCaption: document.getElementById("processed-caption"),
  candidatesBody: document.getElementById("candidates-body"),
  qualityJson: document.getElementById("quality-json"),
  lineItemsBody: document.getElementById("line-items-body"),
  addItemBtn: document.getElementById("add-item-btn"),
  rawTextArea: document.getElementById("raw-text-area"),
  jsonPreview: document.getElementById("json-preview"),
  downloadJsonBtn: document.getElementById("download-json-btn"),
  downloadCsvBtn: document.getElementById("download-csv-btn"),
  downloadTxtBtn: document.getElementById("download-txt-btn"),
  saveLocalBtn: document.getElementById("save-local-btn"),
  saveStatus: document.getElementById("save-status"),
  copyTextBtn: document.getElementById("copy-text-btn"),
  copyJsonBtn: document.getElementById("copy-json-btn"),
};

function showError(message) {
  if (!message) {
    els.errorBanner.classList.add("hidden");
    els.errorBanner.textContent = "";
    return;
  }
  els.errorBanner.textContent = message;
  els.errorBanner.classList.remove("hidden");
}

function setLoading(isLoading, message) {
  els.loadingBar.classList.toggle("hidden", !isLoading);
  if (message) els.loadingText.textContent = message;
  els.processBtn.disabled = isLoading || !state.selectedFile;
  els.sampleBtn.disabled = isLoading;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function parseOptionalNumber(raw) {
  const cleaned = String(raw ?? "").replace(/,/g, "").trim();
  if (!cleaned) return null;
  const num = Number(cleaned);
  return Number.isFinite(num) ? Math.round(num * 100) / 100 : null;
}

function safeStem(filename) {
  return String(filename || "invoice")
    .replace(/\.[^.]+$/, "")
    .replace(/[^A-Za-z0-9._-]+/g, "_")
    .replace(/^[._-]+|[._-]+$/g, "") || "invoice";
}

function applyTheme(theme) {
  const isDark = theme === "dark";
  document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
  if (els.themeLabel) els.themeLabel.textContent = isDark ? "Light" : "Dark";
  if (els.iconMoon) els.iconMoon.classList.toggle("hidden", isDark);
  if (els.iconSun) els.iconSun.classList.toggle("hidden", !isDark);
}

function initTheme() {
  const saved = localStorage.getItem("docuscan_theme");
  const preferred = saved || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  applyTheme(preferred);
  if (els.themeToggle) {
    els.themeToggle.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      const next = current === "dark" ? "light" : "dark";
      localStorage.setItem("docuscan_theme", next);
      applyTheme(next);
    });
  }
}

async function initHealth() {
  try {
    const res = await fetch("/api/health");
    const info = await res.json();
    els.maxSizeLabel.textContent = info.max_file_size_mb;

    if (!info.tesseract_ok) {
      showError(info.tesseract_error || "Tesseract executable not found.");
    }

    els.sampleBtn.disabled = !info.sample_available;

    els.modeSelect.innerHTML = "";
    for (const mode of info.preprocessing_modes || ["auto"]) {
      const opt = document.createElement("option");
      opt.value = mode;
      opt.textContent = mode.replace(/_/g, " ");
      if (mode === "auto") opt.selected = true;
      els.modeSelect.appendChild(opt);
    }

    els.psmSelect.innerHTML = "";
    for (const [key, desc] of Object.entries(info.psm_options || { 6: "Uniform block" })) {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = `PSM ${key}`;
      opt.title = desc;
      if (key === "6") opt.selected = true;
      els.psmSelect.appendChild(opt);
    }
  } catch (err) {
    showError("Could not connect to DocuScan AI backend.");
  }
}

function setSelectedFile(file) {
  state.selectedFile = file;
  showError("");
  if (file) {
    const mb = (file.size / (1024 * 1024)).toFixed(2);
    els.selectedFile.textContent = `Selected: ${file.name} (${mb} MB)`;
    els.selectedFile.classList.remove("hidden");
    els.processBtn.disabled = false;
  } else {
    els.selectedFile.classList.add("hidden");
    els.processBtn.disabled = true;
  }
}

async function processDocument(useSample = false) {
  showError("");
  els.saveStatus.textContent = "";

  const formData = new FormData();
  formData.append("use_sample", String(useSample));
  formData.append("strategy", els.strategySelect.value);
  formData.append("mode", els.modeSelect.value);
  formData.append("psm", els.psmSelect.value);
  formData.append("lang", els.langInput.value.trim() || "eng");

  if (!useSample) {
    if (!state.selectedFile) {
      showError("Please select a PNG, JPG, JPEG, or PDF document first.");
      return;
    }
    formData.append("file", state.selectedFile);
  }

  const label =
    els.strategySelect.value === "high_accuracy"
      ? "Running multi-pass best-of-N OCR & noise-resilient preprocessing..."
      : "Running single-pass preprocessing & OCR...";
  setLoading(true, label);

  try {
    const res = await fetch("/api/process", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "Could not process document.");
      return;
    }
    state.result = data;
    state.pageIndex = 0;
    state.lineItems = (data.invoice_data?.line_items || []).map((item) => ({ ...item }));
    renderResults();
  } catch (err) {
    showError(`Network error while processing document: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

function renderResults() {
  const data = state.result;
  if (!data) return;

  els.resultsSection.classList.remove("hidden");

  // Metrics
  els.metricConfidence.textContent =
    data.avg_confidence !== null && data.avg_confidence !== undefined
      ? `${Number(data.avg_confidence).toFixed(1)}%`
      : "N/A";
  const win = data.winning_config || {};
  els.metricEngine.textContent =
    win.mode === "embedded_pdf_text"
      ? "Direct PDF Text"
      : `${win.mode || "auto"} (PSM ${win.psm ?? "-"})`;

  // Populate editable fields
  const inv = data.invoice_data || {};
  document.querySelectorAll("[data-field]").forEach((input) => {
    const key = input.dataset.field;
    const val = inv[key];
    if (val === null || val === undefined) {
      input.value = "";
    } else if (input.dataset.type === "number") {
      input.value = Number(val).toFixed(2);
    } else {
      input.value = String(val);
    }
  });

  els.rawTextArea.value = data.extracted_text || "";
  renderLineItems();
  renderPagePreview();
  renderCandidates();
  updateReviewUI(inv);
  updateJsonPreview();
}

function renderPagePreview() {
  const pages = state.result?.page_previews || [];
  if (!pages.length) return;
  const page = pages[state.pageIndex] || pages[0];
  els.previewOriginal.src = page.original;
  els.previewProcessed.src = page.processed;
  const modeLabel = page.metadata?.mode || "auto";
  els.processedCaption.textContent = `Preprocessed (${modeLabel})`;
  els.qualityJson.textContent = JSON.stringify(page.metadata || {}, null, 2);

  if (pages.length > 1) {
    els.pageControls.classList.remove("hidden");
    els.pageIndicator.textContent = `Page ${state.pageIndex + 1} / ${pages.length}`;
    els.prevPage.disabled = state.pageIndex === 0;
    els.nextPage.disabled = state.pageIndex >= pages.length - 1;
  } else {
    els.pageControls.classList.add("hidden");
  }
}

function renderCandidates() {
  const rows = state.result?.candidates || [];
  els.candidatesBody.innerHTML = rows
    .map((c) => {
      const conf = c.avg_confidence !== null && c.avg_confidence !== undefined
        ? `${Number(c.avg_confidence).toFixed(1)}%`
        : "N/A";
      const badge = c.winner ? " ★" : "";
      return `
        <tr class="${c.winner ? "winner-row" : ""}">
          <td><strong>${escapeHtml(c.mode)}${badge}</strong></td>
          <td>${escapeHtml(c.psm)}</td>
          <td>${escapeHtml(c.min_width)}</td>
          <td>${escapeHtml(c.score)}</td>
          <td>${escapeHtml(conf)}</td>
          <td>${escapeHtml(c.word_count)}</td>
          <td>${escapeHtml(c.fields_found)}</td>
          <td>${escapeHtml(c.line_items_found)}</td>
          <td>${escapeHtml((c.steps_applied || []).join(", "))}</td>
        </tr>
      `;
    })
    .join("");
}

function renderLineItems() {
  if (!state.lineItems.length) {
    els.lineItemsBody.innerHTML = `
      <tr><td colspan="5" style="color:var(--muted); text-align:center; padding:14px;">
        No line items extracted. Click <strong>+ Add Row</strong> to enter items manually.
      </td></tr>`;
    els.metricItems.textContent = "0";
    return;
  }

  els.metricItems.textContent = String(state.lineItems.length);
  els.lineItemsBody.innerHTML = state.lineItems
    .map(
      (item, idx) => `
      <tr>
        <td><input type="text" data-row="${idx}" data-col="description" value="${escapeHtml(item.description)}" /></td>
        <td><input type="number" step="any" min="0" data-row="${idx}" data-col="quantity" value="${item.quantity ?? ""}" /></td>
        <td><input type="number" step="0.01" min="0" data-row="${idx}" data-col="unit_price" value="${item.unit_price ?? ""}" /></td>
        <td><input type="number" step="0.01" min="0" data-row="${idx}" data-col="total_price" value="${item.total_price ?? ""}" /></td>
        <td><button class="btn btn-small btn-danger" data-remove="${idx}" title="Remove row">✕</button></td>
      </tr>`
    )
    .join("");
}

function collectCurrentInvoice() {
  const record = {
    document_type: "commercial_invoice",
  };
  document.querySelectorAll("[data-field]").forEach((input) => {
    const key = input.dataset.field;
    if (input.dataset.type === "number") {
      record[key] = parseOptionalNumber(input.value);
    } else {
      const val = input.value.trim();
      record[key] = val ? (key === "currency" ? val.toUpperCase() : val) : null;
    }
  });
  record.line_items = state.lineItems
    .filter(
      (i) =>
        (i.description && String(i.description).trim()) ||
        i.quantity !== null && i.quantity !== "" ||
        i.unit_price !== null && i.unit_price !== "" ||
        i.total_price !== null && i.total_price !== ""
    )
    .map((i) => ({
      description: i.description ? String(i.description).trim() : null,
      quantity: parseOptionalNumber(i.quantity),
      unit_price: parseOptionalNumber(i.unit_price),
      total_price: parseOptionalNumber(i.total_price),
    }));

  const inv = state.result?.invoice_data || {};
  record.needs_review = Boolean(inv.needs_review);
  record.missing_fields = inv.missing_fields || [];
  record.warnings = inv.warnings || [];
  record.ocr_confidence = state.result?.avg_confidence ?? null;
  return record;
}

function updateReviewUI(review) {
  const warnings = review.warnings || [];
  const needsReview = Boolean(review.needs_review);

  els.metricReview.textContent = needsReview ? "Needs Review" : "Consistent";
  els.metricReview.style.color = needsReview ? "var(--warning)" : "var(--success)";

  if (warnings.length) {
    els.warningsBanner.innerHTML =
      `<strong>Manual verification recommended:</strong><ul>` +
      warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("") +
      `</ul>`;
    els.warningsBanner.classList.remove("hidden");
    els.okBanner.classList.add("hidden");
  } else {
    els.warningsBanner.classList.add("hidden");
    els.okBanner.textContent =
      "Required fields extracted and arithmetic checks passed. OCR is never 100% accurate—please skim values before exporting.";
    els.okBanner.classList.remove("hidden");
  }
}

function updateJsonPreview() {
  const record = collectCurrentInvoice();
  els.jsonPreview.textContent = JSON.stringify(record, null, 2);
}

function scheduleRevalidation() {
  updateJsonPreview();
  clearTimeout(state.validateTimer);
  state.validateTimer = setTimeout(async () => {
    if (!state.result) return;
    const record = collectCurrentInvoice();
    try {
      const res = await fetch("/api/validate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          invoice_data: record,
          ocr_confidence: state.result.avg_confidence,
        }),
      });
      if (!res.ok) return;
      const report = await res.json();
      state.result.invoice_data.needs_review = report.needs_review;
      state.result.invoice_data.missing_fields = report.missing_fields;
      state.result.invoice_data.warnings = report.warnings;
      updateReviewUI(report);
      updateJsonPreview();
    } catch {
      // Keep UI responsive even if live validation request drops.
    }
  }, 220);
}

function downloadFile(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// Event bindings
els.dropzone.addEventListener("click", () => els.fileInput.click());
els.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") els.fileInput.click();
});
els.fileInput.addEventListener("change", () => {
  if (els.fileInput.files.length) setSelectedFile(els.fileInput.files[0]);
});
["dragenter", "dragover"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
  });
});
els.dropzone.addEventListener("drop", (e) => {
  if (e.dataTransfer.files.length) setSelectedFile(e.dataTransfer.files[0]);
});

els.processBtn.addEventListener("click", () => processDocument(false));
els.sampleBtn.addEventListener("click", () => processDocument(true));

const heroUploadBtn = document.getElementById("hero-upload-btn");
const heroSampleBtn = document.getElementById("hero-sample-btn");
if (heroUploadBtn) {
  heroUploadBtn.addEventListener("click", () => {
    document.getElementById("workspace")?.scrollIntoView({ behavior: "smooth" });
    setTimeout(() => els.fileInput.click(), 300);
  });
}
if (heroSampleBtn) {
  heroSampleBtn.addEventListener("click", () => {
    document.getElementById("workspace")?.scrollIntoView({ behavior: "smooth" });
    processDocument(true);
  });
}

els.prevPage.addEventListener("click", () => {
  if (state.pageIndex > 0) {
    state.pageIndex -= 1;
    renderPagePreview();
  }
});
els.nextPage.addEventListener("click", () => {
  const total = state.result?.page_previews?.length || 1;
  if (state.pageIndex < total - 1) {
    state.pageIndex += 1;
    renderPagePreview();
  }
});

document.querySelectorAll("[data-field]").forEach((input) => {
  input.addEventListener("input", scheduleRevalidation);
});

els.addItemBtn.addEventListener("click", () => {
  state.lineItems.push({ description: "", quantity: "", unit_price: "", total_price: "" });
  renderLineItems();
  scheduleRevalidation();
});

els.lineItemsBody.addEventListener("input", (e) => {
  const row = e.target.dataset.row;
  const col = e.target.dataset.col;
  if (row === undefined || !col) return;
  state.lineItems[Number(row)][col] = e.target.value;
  scheduleRevalidation();
});

els.lineItemsBody.addEventListener("click", (e) => {
  const removeIdx = e.target.dataset.remove;
  if (removeIdx === undefined) return;
  state.lineItems.splice(Number(removeIdx), 1);
  renderLineItems();
  scheduleRevalidation();
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

els.downloadJsonBtn.addEventListener("click", () => {
  const stem = safeStem(state.result?.filename);
  downloadFile(els.jsonPreview.textContent, `${stem}.json`, "application/json");
});

if (els.downloadCsvBtn) {
  els.downloadCsvBtn.addEventListener("click", async () => {
    if (!state.result) return;
    const stem = safeStem(state.result.filename);
    try {
      const res = await fetch("/api/export/csv", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: state.result.filename,
          invoice_data: collectCurrentInvoice(),
        }),
      });
      if (!res.ok) {
        showError("Could not export CSV.");
        return;
      }
      const csvText = await res.text();
      downloadFile(csvText, `${stem}.csv`, "text/csv;charset=utf-8");
    } catch (err) {
      showError(`CSV export failed: ${err.message}`);
    }
  });
}

els.downloadTxtBtn.addEventListener("click", () => {
  const stem = safeStem(state.result?.filename);
  downloadFile(els.rawTextArea.value, `${stem}.txt`, "text/plain");
});

els.copyTextBtn.addEventListener("click", async () => {
  await navigator.clipboard.writeText(els.rawTextArea.value);
  els.copyTextBtn.textContent = "Copied!";
  setTimeout(() => { els.copyTextBtn.textContent = "Copy Text"; }, 1400);
});

els.copyJsonBtn.addEventListener("click", async () => {
  await navigator.clipboard.writeText(els.jsonPreview.textContent);
  els.copyJsonBtn.textContent = "Copied!";
  setTimeout(() => { els.copyJsonBtn.textContent = "Copy JSON"; }, 1400);
});

els.saveLocalBtn.addEventListener("click", async () => {
  if (!state.result) return;
  els.saveStatus.textContent = "Saving...";
  try {
    const res = await fetch("/api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        filename: state.result.filename,
        extracted_text: els.rawTextArea.value,
        invoice_data: collectCurrentInvoice(),
      }),
    });
    const out = await res.json();
    if (!res.ok) {
      els.saveStatus.textContent = `Error: ${out.error}`;
      return;
    }
    els.saveStatus.textContent = "Saved to outputs/extracted_text/ & outputs/json/";
  } catch (err) {
    els.saveStatus.textContent = `Save failed: ${err.message}`;
  }
});

initTheme();
initHealth();
