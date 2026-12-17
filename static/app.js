const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const dropzoneEmpty = document.getElementById("dropzoneEmpty");
const previewContainer = document.getElementById("previewContainer");
const previewImage = document.getElementById("previewImage");
const fileNameLabel = document.getElementById("fileNameLabel");
const analyzeBtn = document.getElementById("analyzeBtn");
const clearBtn = document.getElementById("clearBtn");
const samplesSection = document.getElementById("samplesSection");
const samplesGrid = document.getElementById("samplesGrid");
const statusTag = document.getElementById("statusTag");
const errorBox = document.getElementById("errorBox");

const moistureBadge = document.getElementById("moistureBadge");
const moistureText = document.getElementById("moistureText");
const moistureBar = document.getElementById("moistureBar");
const moistureProb = document.getElementById("moistureProb");

const diseaseBadge = document.getElementById("diseaseBadge");
const diseaseText = document.getElementById("diseaseText");
const diseaseBar = document.getElementById("diseaseBar");
const diseaseProb = document.getElementById("diseaseProb");

let selectedFile = null;
let previewObjectUrl = null;

function setStatus(label, cssClass) {
  statusTag.textContent = label;
  statusTag.className = `status-tag ${cssClass}`;
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function resetResults() {
  setStatus("Waiting for image", "status-idle");
  moistureBadge.textContent = "—";
  moistureBadge.className = "result-badge badge-neutral";
  moistureText.textContent = "Upload an image to inspect leaf moisture.";
  moistureBar.style.width = "0%";
  moistureBar.style.backgroundColor = "var(--accent)";
  moistureProb.textContent = "0.0%";

  diseaseBadge.textContent = "—";
  diseaseBadge.className = "result-badge badge-neutral";
  diseaseText.textContent = "Upload an image to check for leaf disease.";
  diseaseBar.style.width = "0%";
  diseaseBar.style.backgroundColor = "var(--accent)";
  diseaseProb.textContent = "0.0%";
}

function setSelectedFile(file) {
  clearError();
  selectedFile = file;

  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  previewObjectUrl = URL.createObjectURL(file);
  previewImage.src = previewObjectUrl;
  fileNameLabel.textContent = file.name;

  dropzoneEmpty.classList.add("hidden");
  previewContainer.classList.remove("hidden");
  clearBtn.classList.remove("hidden");
  analyzeBtn.disabled = false;
}

function clearSelection() {
  selectedFile = null;
  fileInput.value = "";
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }
  previewImage.removeAttribute("src");
  fileNameLabel.textContent = "";
  previewContainer.classList.add("hidden");
  dropzoneEmpty.classList.remove("hidden");
  clearBtn.classList.add("hidden");
  analyzeBtn.disabled = true;
  clearError();
  resetResults();
}

function renderPrediction(data) {
  const mPct = (data.moisture_probability * 100).toFixed(1);
  moistureProb.textContent = `${mPct}%`;
  moistureBar.style.width = `${mPct}%`;

  if (data.moisturized) {
    moistureBadge.textContent = "YES · Moisturized";
    moistureBadge.className = "result-badge badge-yes-good";
    moistureText.textContent = "Moisturization is present on this plant leaf.";
    moistureBar.style.backgroundColor = "var(--accent)";
  } else {
    moistureBadge.textContent = "NO · Dry";
    moistureBadge.className = "result-badge badge-warn";
    moistureText.textContent = "No moisturization detected — leaf appears dry.";
    moistureBar.style.backgroundColor = "var(--warn)";
  }

  const dPct = (data.disease_probability * 100).toFixed(1);
  diseaseProb.textContent = `${dPct}%`;
  diseaseBar.style.width = `${dPct}%`;

  if (data.diseased) {
    diseaseBadge.textContent = "YES · Diseased";
    diseaseBadge.className = "result-badge badge-danger";
    diseaseText.textContent = "Signs of plant disease were detected in the image.";
    diseaseBar.style.backgroundColor = "var(--danger)";
  } else {
    diseaseBadge.textContent = "NO · Healthy";
    diseaseBadge.className = "result-badge badge-yes-good";
    diseaseText.textContent = "No disease detected — leaf looks healthy.";
    diseaseBar.style.backgroundColor = "var(--accent)";
  }

  const timing = typeof data.inference_ms === "number" ? ` · ${data.inference_ms} ms` : "";
  setStatus(`Analysis complete${timing}`, "status-done");
}

async function analyzeSelectedFile() {
  if (!selectedFile) return;

  clearError();
  analyzeBtn.disabled = true;
  setStatus("Analyzing...", "status-loading");

  try {
    const formData = new FormData();
    formData.append("file", selectedFile);

    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Prediction failed.");
    }

    renderPrediction(payload);
  } catch (err) {
    showError(err.message || "Could not reach backend API.");
    setStatus("Error", "status-idle");
  } finally {
    analyzeBtn.disabled = !selectedFile;
  }
}

async function loadSamples() {
  try {
    const response = await fetch("/api/samples");
    if (!response.ok) return;
    const data = await response.json();
    if (!data.samples || data.samples.length === 0) return;

    samplesSection.classList.remove("hidden");
    for (const sample of data.samples) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.innerHTML = `<img src="${sample.url}" alt="${sample.label}" /><span>${sample.label}</span>`;
      btn.addEventListener("click", async () => {
        try {
          const imgRes = await fetch(sample.url);
          const blob = await imgRes.blob();
          const file = new File([blob], sample.name, { type: blob.type || "image/png" });
          setSelectedFile(file);
          await analyzeSelectedFile();
        } catch {
          showError("Failed to load sample image.");
        }
      });
      samplesGrid.appendChild(btn);
    }
  } catch {
    // Optional demo samples; ignore if unavailable.
  }
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) {
    setSelectedFile(fileInput.files[0]);
    analyzeSelectedFile();
  }
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("drag-over");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("drag-over");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag-over");
  const file = e.dataTransfer?.files?.[0];
  if (file) {
    setSelectedFile(file);
    analyzeSelectedFile();
  }
});

analyzeBtn.addEventListener("click", analyzeSelectedFile);
clearBtn.addEventListener("click", clearSelection);

loadSamples();
