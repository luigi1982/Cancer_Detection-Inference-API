const imageInput = document.getElementById("imageInput");
const chooseFileButton = document.getElementById("chooseFileButton");
const predictButton = document.getElementById("predictButton");
const uploadArea = document.getElementById("uploadArea");
const attentionToggle = document.getElementById("attentionToggle");

const previewImage = document.getElementById("previewImage");
const emptyPreviewText = document.getElementById("emptyPreviewText");

const loadingState = document.getElementById("loadingState");
const resultState = document.getElementById("resultState");
const errorState = document.getElementById("errorState");

const labelBadge = document.getElementById("labelBadge");
const confidenceText = document.getElementById("confidenceText");
const predictionText = document.getElementById("predictionText");
const confidenceValue = document.getElementById("confidenceValue");
const latencyValue = document.getElementById("latencyValue");
const modelVersionValue = document.getElementById("modelVersionValue");

const attentionSection = document.getElementById("attentionSection");
const attentionOriginal = document.getElementById("attentionOriginal");
const attentionOverlay = document.getElementById("attentionOverlay");
const emptyAttentionText = document.getElementById("emptyAttentionText");

let selectedFile = null;
let selectedImageUrl = null;

chooseFileButton.addEventListener("click", () => {
  imageInput.click();
});

imageInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  handleSelectedFile(file);
});

uploadArea.addEventListener("dragover", (event) => {
  event.preventDefault();
  uploadArea.classList.add("drag-over");
});

uploadArea.addEventListener("dragleave", () => {
  uploadArea.classList.remove("drag-over");
});

uploadArea.addEventListener("drop", (event) => {
  event.preventDefault();
  uploadArea.classList.remove("drag-over");

  const file = event.dataTransfer.files[0];
  handleSelectedFile(file);
});

predictButton.addEventListener("click", async () => {
  if (!selectedFile) {
    return;
  }

  await runPrediction();
});

function handleSelectedFile(file) {
  resetResultState();

  if (!file) {
    return;
  }

  const allowedTypes = ["image/png", "image/jpeg"];

  if (!allowedTypes.includes(file.type)) {
    showError("Please select a PNG or JPEG image.");
    return;
  }

  selectedFile = file;
  predictButton.disabled = false;

  if (selectedImageUrl) {
    URL.revokeObjectURL(selectedImageUrl);
  }

  selectedImageUrl = URL.createObjectURL(file);

  previewImage.src = selectedImageUrl;
  previewImage.classList.add("visible");
  emptyPreviewText.classList.add("hidden");

  attentionOriginal.src = selectedImageUrl;
  attentionOriginal.classList.add("visible");
}

async function runPrediction() {
  setLoading(true);
  resetResultState();

  const formData = new FormData();
  formData.append("file", selectedFile);

  const returnAttention = attentionToggle.checked;
  const endpoint = `/predict?return_attention=${returnAttention}`;

  try {
    const response = await fetch(endpoint, {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok) {
      const message = data.detail || "Prediction request failed.";
      throw new Error(message);
    }

    displayPrediction(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false);
  }
}

function displayPrediction(data) {
  resultState.classList.remove("hidden");

  const label = data.label;
  const confidence = Number(data.confidence);
  const confidencePercent = Number.isFinite(confidence)
    ? `${(confidence * 100).toFixed(1)}%`
    : "—";

  labelBadge.textContent = label;
  labelBadge.classList.remove("positive", "negative");

  if (label.toLowerCase().includes("tumor") || data.prediction === true) {
    labelBadge.classList.add("positive");
  } else {
    labelBadge.classList.add("negative");
  }

  confidenceText.textContent = `Confidence ${confidencePercent}`;
  predictionText.textContent = String(data.prediction);
  confidenceValue.textContent = confidencePercent;
  latencyValue.textContent =
    data.inference_time_ms !== undefined
      ? `${data.inference_time_ms} ms`
      : "—";
  modelVersionValue.textContent = data.model_version ?? "—";

  displayAttention(data);
}

function displayAttention(data) {
  const overlay = data.attention_overlay;

  if (!attentionToggle.checked) {
    attentionSection.classList.add("hidden");
    return;
  }

  attentionSection.classList.remove("hidden");

  if (overlay) {
    attentionOverlay.src = overlay;
    attentionOverlay.classList.add("visible");
    emptyAttentionText.classList.add("hidden");
  } else {
    attentionOverlay.removeAttribute("src");
    attentionOverlay.classList.remove("visible");
    emptyAttentionText.classList.remove("hidden");
  }
}

function resetResultState() {
  resultState.classList.add("hidden");
  errorState.classList.add("hidden");
  errorState.textContent = "";

  attentionSection.classList.add("hidden");
  attentionOverlay.removeAttribute("src");
  attentionOverlay.classList.remove("visible");
  emptyAttentionText.classList.remove("hidden");
}

function setLoading(isLoading) {
  predictButton.disabled = isLoading || !selectedFile;
  loadingState.classList.toggle("hidden", !isLoading);
}

function showError(message) {
  errorState.textContent = message;
  errorState.classList.remove("hidden");
}