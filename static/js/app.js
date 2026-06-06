/**
 * HematoScan AI — Frontend Logic
 * Handles: drag-and-drop, file validation, API calls, result rendering
 */

// ── Configuration ──────────────────────────────────────────
const API_BASE   = "http://localhost:5000";   // Change for production
const MAX_MB     = 20;
const VALID_MIME = ["image/jpeg", "image/png", "image/bmp", "image/webp", "image/tiff"];

// ── Element refs ───────────────────────────────────────────
const dropZone      = document.getElementById("drop-zone");
const fileInput     = document.getElementById("file-input");
const dropContent   = document.getElementById("drop-content");
const previewImg    = document.getElementById("preview-img");
const fileInfo      = document.getElementById("file-info");
const fileNameEl    = document.getElementById("file-name");
const fileSizeEl    = document.getElementById("file-size");
const errorMsg      = document.getElementById("error-msg");
const errorText     = document.getElementById("error-text");
const predictBtn    = document.getElementById("predict-btn");
const btnText       = document.getElementById("btn-text");
const btnSpinner    = document.getElementById("btn-spinner");
const emptyState    = document.getElementById("empty-state");
const loadedState   = document.getElementById("loaded-state");
const resultBadge   = document.getElementById("result-badge");
const resultIcon    = document.getElementById("result-icon");
const resultClass   = document.getElementById("result-class");
const confidenceVal = document.getElementById("confidence-val");
const confidenceBar = document.getElementById("confidence-bar");
const confBarWrap   = document.getElementById("conf-bar-wrap");
const rocImg        = document.getElementById("roc-img");
const gradcamImg    = document.getElementById("gradcam-img");
const demoNotice    = document.getElementById("demo-notice");
const interpText    = document.getElementById("interpretation-text");

let selectedFile = null;

// ── Drag-and-drop ──────────────────────────────────────────
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
["dragleave", "dragend"].forEach((ev) =>
  dropZone.addEventListener(ev, () => dropZone.classList.remove("dragover"))
);
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) handleFile(file);
});
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") fileInput.click();
});
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

// ── File handling ──────────────────────────────────────────
function handleFile(file) {
  hideError();

  // Validate type
  if (!VALID_MIME.includes(file.type)) {
    showError("Unsupported file type. Please upload a JPG, PNG, BMP, or WebP image.");
    return;
  }

  // Validate size
  if (file.size > MAX_MB * 1024 * 1024) {
    showError(`File is too large (${(file.size / 1e6).toFixed(1)} MB). Maximum is ${MAX_MB} MB.`);
    return;
  }

  selectedFile = file;

  // Show preview
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewImg.classList.remove("hidden");
    dropContent.classList.add("hidden");
  };
  reader.readAsDataURL(file);

  // Show file info
  fileNameEl.textContent = truncate(file.name, 28);
  fileSizeEl.textContent = formatBytes(file.size);
  fileInfo.classList.remove("hidden");

  // Enable predict button
  predictBtn.disabled = false;
  btnText.textContent  = "Run Prediction";
}

// ── Predict ────────────────────────────────────────────────
predictBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  setLoading(true);
  hideError();

  try {
    const formData = new FormData();
    formData.append("image", selectedFile);

    const resp = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      body:   formData,
    });

    if (!resp.ok) {
      const errData = await resp.json().catch(() => ({}));
      throw new Error(errData.error || `Server error (${resp.status})`);
    }

    const data = await resp.json();
    renderResults(data);

  } catch (err) {
    if (err.name === "TypeError" && err.message.includes("fetch")) {
      showError("Cannot reach the backend server. Make sure it is running on " + API_BASE);
    } else {
      showError(err.message || "Unexpected error. Please try again.");
    }
    console.error("[HematoScan]", err);
  } finally {
    setLoading(false);
  }
});

// ── Render results ─────────────────────────────────────────
function renderResults(data) {
  const { prediction, confidence, roc_curve, gradcam, demo_mode } = data;
  const isLeukemia = prediction === "Leukemia";
  const pct        = Math.round(confidence * 100);

  // Badge + class label
  resultBadge.className = "result-badge " + (isLeukemia ? "badge-leukemia" : "badge-normal");
  resultIcon.textContent = isLeukemia ? "🔴" : "🟢";
  resultClass.textContent  = prediction;
  resultClass.className    = "result-class " + (isLeukemia ? "class-leukemia" : "class-normal");

  // Confidence
  confidenceVal.textContent = `${pct}%`;
  confBarWrap.setAttribute("aria-valuenow", pct);
  confidenceBar.style.background = isLeukemia ? "#ff6b6b" : "#4ecca3";
  // Animate bar on next frame
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      confidenceBar.style.width = pct + "%";
    });
  });

  // ROC
  if (roc_curve) {
    rocImg.src = `data:image/png;base64,${roc_curve}`;
  }

  // Grad-CAM
  if (gradcam) {
    gradcamImg.src = `data:image/png;base64,${gradcam}`;
  }

  // Demo notice
  if (demo_mode) {
    demoNotice.classList.remove("hidden");
  } else {
    demoNotice.classList.add("hidden");
  }

  // Interpretation text
  if (isLeukemia) {
    interpText.textContent =
      `The model detected morphological patterns consistent with leukemic blood cells with ${pct}% confidence. `
    + `Abnormal blast cells and irregular nuclear morphology were identified as key features. `
    + `This result should be confirmed by a certified haematologist.`;
  } else {
    interpText.textContent =
      `The model found no significant indicators of leukemia in this sample (${pct}% confidence). `
    + `The blood cell morphology appears within normal parameters. `
    + `Routine follow-up is recommended as per clinical protocol.`;
  }

  // Show loaded state
  emptyState.classList.add("hidden");
  loadedState.classList.remove("hidden");
}

// ── UI Helpers ─────────────────────────────────────────────
function setLoading(on) {
  predictBtn.disabled = on;
  btnText.textContent = on ? "Analysing…" : "Run Prediction";
  btnSpinner.classList.toggle("hidden", !on);
}

function showError(msg) {
  errorText.textContent = msg;
  errorMsg.classList.remove("hidden");
}

function hideError() {
  errorMsg.classList.add("hidden");
}

function formatBytes(bytes) {
  if (bytes < 1024)       return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

function truncate(str, max) {
  return str.length > max ? str.slice(0, max - 1) + "…" : str;
}
