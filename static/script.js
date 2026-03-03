const floatingBtn = document.getElementById("floating-camera-btn");
const captureArea = document.getElementById("capture-area");

const startCameraBtn = document.getElementById("start-camera-btn");
const pickFileBtn = document.getElementById("pick-file-btn");
const takePhotoBtn = document.getElementById("take-photo-btn");
const sendPhotoBtn = document.getElementById("send-photo-btn");
const resetBtn = document.getElementById("reset-btn");

const video = document.getElementById("camera-stream");
const canvas = document.getElementById("capture-canvas");
const previewImage = document.getElementById("preview-image");
const fileInput = document.getElementById("file-input");

const loading = document.getElementById("loading");
const resultBox = document.getElementById("result-box");
const resultImage = document.getElementById("result-image");
const totalDetected = document.getElementById("total-detected");
const message = document.getElementById("message");

let stream = null;
let capturedBlob = null;

function getUserMediaCompat(constraints) {
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    return navigator.mediaDevices.getUserMedia(constraints);
  }

  const legacyGetUserMedia =
    navigator.getUserMedia ||
    navigator.webkitGetUserMedia ||
    navigator.mozGetUserMedia ||
    navigator.msGetUserMedia;

  if (!legacyGetUserMedia) {
    return Promise.reject(
      new Error("API de câmera não suportada neste navegador.")
    );
  }

  return new Promise((resolve, reject) => {
    legacyGetUserMedia.call(navigator, constraints, resolve, reject);
  });
}

function setMessage(text, isError = false) {
  message.textContent = text;
  message.style.color = isError ? "#b91c1c" : "#616670";
}

function stopStream() {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
}

function loadBlobPreview(blob) {
  capturedBlob = blob;
  previewImage.src = URL.createObjectURL(blob);
  previewImage.hidden = false;
  sendPhotoBtn.disabled = false;
  resetBtn.disabled = false;
}

async function openCamera() {
  try {
    const cameraConstraints = [
      { video: { facingMode: { ideal: "environment" } }, audio: false },
      { video: true, audio: false },
    ];

    let lastError = null;
    for (const constraints of cameraConstraints) {
      try {
        stream = await getUserMediaCompat(constraints);
        break;
      } catch (attemptError) {
        lastError = attemptError;
      }
    }

    if (!stream) {
      throw lastError || new Error("Não foi possível acessar a câmera.");
    }

    video.srcObject = stream;
    video.hidden = false;
    previewImage.hidden = true;

    takePhotoBtn.disabled = false;
    sendPhotoBtn.disabled = true;
    resetBtn.disabled = false;
    setMessage("Câmera pronta. Tire uma foto para iniciar a contagem.");
  } catch (error) {
    const errorMessage = error && error.message ? error.message : "falha desconhecida";
    const errorName = error && error.name ? error.name : "";

    const isInsecureContext = !window.isSecureContext;
    const isLocalHost = location.hostname === "localhost" || location.hostname === "127.0.0.1";
    if (isInsecureContext && !isLocalHost) {
      setMessage(
        `Erro ao abrir câmera: ${errorMessage}. Para liberar a câmera nesse endereço, abra em HTTPS.` ,
        true
      );
      return;
    }

    if (errorName === "NotFoundError" || errorName === "DevicesNotFoundError") {
      setMessage(
        "Erro ao abrir câmera: nenhum dispositivo de câmera foi encontrado neste aparelho.",
        true
      );
      return;
    }

    if (errorName === "NotAllowedError" || errorName === "PermissionDeniedError") {
      setMessage(
        "Erro ao abrir câmera: permissão negada no navegador. Libere a câmera nas configurações do site.",
        true
      );
      return;
    }

    setMessage(`Erro ao abrir câmera: ${errorMessage}. Verifique permissão de câmera no navegador.`, true);
  }
}

function takePhoto() {
  if (!stream) {
    setMessage("Abra a câmera antes de tirar a foto.", true);
    return;
  }

  const context = canvas.getContext("2d");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  context.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(
    (blob) => {
      if (!blob) {
        setMessage("Falha ao capturar imagem.", true);
        return;
      }

      loadBlobPreview(blob);
      setMessage("Foto capturada. Clique em 'Contar toras'.");
    },
    "image/jpeg",
    0.95
  );
}

function pickPhotoFromDevice() {
  fileInput.click();
}

function handleFileSelection(event) {
  const file = event.target.files && event.target.files[0];
  if (!file) {
    return;
  }

  stopStream();
  video.hidden = true;
  takePhotoBtn.disabled = true;

  loadBlobPreview(file);
  setMessage("Imagem carregada. Clique em 'Contar toras'.");
}

async function sendPhoto() {
  if (!capturedBlob) {
    setMessage("Tire uma foto antes de enviar.", true);
    return;
  }

  loading.hidden = false;
  resultBox.hidden = true;
  resultBox.classList.remove("show");
  setMessage("Processando imagem...");

  try {
    const file = new File([capturedBlob], "capture.jpg", { type: "image/jpeg" });
    const formData = new FormData();
    formData.append("image", file);

    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Erro ao processar imagem");
    }

    totalDetected.textContent = String(data.total_detected ?? 0);
    resultImage.src = data.processed_image;
    resultBox.hidden = false;

    requestAnimationFrame(() => {
      resultBox.classList.add("show");
    });

    setMessage("Detecção concluída com sucesso.");
  } catch (error) {
    setMessage(error.message, true);
  } finally {
    loading.hidden = true;
  }
}

function resetAll() {
  stopStream();
  video.hidden = true;
  previewImage.hidden = true;
  previewImage.src = "";

  capturedBlob = null;
  takePhotoBtn.disabled = true;
  sendPhotoBtn.disabled = true;
  resetBtn.disabled = true;

  resultBox.hidden = true;
  resultBox.classList.remove("show");
  totalDetected.textContent = "0";
  resultImage.src = "";
  setMessage("Fluxo resetado. Clique em 'Abrir câmera' para nova captura.");
}

floatingBtn.addEventListener("click", () => {
  captureArea.scrollIntoView({ behavior: "smooth", block: "start" });
  openCamera();
});

startCameraBtn.addEventListener("click", openCamera);
pickFileBtn.addEventListener("click", pickPhotoFromDevice);
takePhotoBtn.addEventListener("click", takePhoto);
sendPhotoBtn.addEventListener("click", sendPhoto);
resetBtn.addEventListener("click", resetAll);
fileInput.addEventListener("change", handleFileSelection);

window.addEventListener("beforeunload", stopStream);
