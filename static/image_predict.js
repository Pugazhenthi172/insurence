/* image_predict.js – drag-and-drop preview for the unified analysis form */

let selectedImageFile = null;

function handleImgDrop(event) {
  event.preventDefault();
  const dz = document.getElementById("img-dropzone");
  dz.classList.remove("dz-over");
  const file = event.dataTransfer.files[0];
  if (file) handleImgFile(file);
}

function handleImgFile(file) {
  if (!file) return;
  const allowed = ["image/jpeg","image/png","image/webp","image/bmp","image/gif"];
  if (!allowed.includes(file.type)) {
    alert("Please upload a JPG, PNG, WEBP or BMP image.");
    return;
  }
  selectedImageFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    document.getElementById("img-preview").src = e.target.result;
    document.getElementById("img-filename").textContent = file.name;
    document.getElementById("img-preview-row").style.display = "flex";
    document.getElementById("result").classList.add("hidden");
  };
  reader.readAsDataURL(file);
}

function clearImage() {
  selectedImageFile = null;
  document.getElementById("img-preview").src = "";
  document.getElementById("img-filename").textContent = "";
  document.getElementById("img-preview-row").style.display = "none";
  document.getElementById("img-file-input").value = "";
}

/* ── Police Report PDF handlers ─────────────────────────────────────── */

let selectedPdfFile = null;

function handlePdfDrop(event) {
  event.preventDefault();
  const dz = document.getElementById("pdf-dropzone");
  dz.classList.remove("dz-over");
  const file = event.dataTransfer.files[0];
  if (file) handlePdfFile(file);
}

function handlePdfFile(file) {
  if (!file) return;
  if (file.type !== "application/pdf") {
    alert("Please upload a PDF file.");
    return;
  }
  selectedPdfFile = file;
  const sizeMB = (file.size / (1024 * 1024)).toFixed(2);
  document.getElementById("pdf-filename").textContent = file.name;
  document.getElementById("pdf-filesize").textContent = sizeMB + " MB";
  document.getElementById("pdf-preview-row").style.display = "flex";
  document.getElementById("pdf-dropzone").style.display = "none";
  document.getElementById("result").classList.add("hidden");
}

function clearPdf() {
  selectedPdfFile = null;
  document.getElementById("pdf-filename").textContent = "";
  document.getElementById("pdf-filesize").textContent = "";
  document.getElementById("pdf-preview-row").style.display = "none";
  document.getElementById("pdf-dropzone").style.display = "";
  document.getElementById("pdf-file-input").value = "";
}
