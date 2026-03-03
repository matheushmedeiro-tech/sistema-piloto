import base64
import os
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from ultralytics import YOLO

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "best.pt"
PROCESSED_DIR = BASE_DIR / "static" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MODEL_LOAD_ERROR = None
DEFAULT_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.10"))
DEFAULT_IOU = float(os.getenv("YOLO_IOU", "0.5"))


def load_yolo_model() -> YOLO:
    """Carrega o modelo YOLOv8 a partir de models/best.pt ou variável de ambiente."""
    model_file = os.getenv("YOLO_MODEL_PATH", str(DEFAULT_MODEL_PATH))
    model_path = Path(model_file)

    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modelo YOLO não encontrado em: {model_path}. "
            "Adicione o arquivo .pt na pasta models/ ou defina YOLO_MODEL_PATH."
        )

    return YOLO(str(model_path))


def decode_image(file_storage):
    """Valida extensão e converte arquivo enviado para matriz OpenCV (BGR)."""
    file_ext = Path(file_storage.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Formato inválido. Use JPG, JPEG, PNG ou WEBP.")

    file_bytes = np.frombuffer(file_storage.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Não foi possível decodificar a imagem enviada.")

    return image


def encode_image_to_base64(image_bgr):
    """Codifica imagem BGR para Data URL base64 (JPEG), usada no frontend."""
    success, buffer = cv2.imencode(".jpg", image_bgr)
    if not success:
        raise ValueError("Falha ao gerar imagem processada.")

    encoded = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def bootstrap_model():
    """Inicializa o modelo uma única vez para uso em Flask dev e Gunicorn."""
    global MODEL_LOAD_ERROR
    try:
        app.config["YOLO_MODEL"] = load_yolo_model()
        MODEL_LOAD_ERROR = None
    except Exception as error:
        MODEL_LOAD_ERROR = str(error)
        app.config["YOLO_MODEL"] = None


@app.route("/", methods=["GET"])
def index():
    model_path_display = os.getenv("YOLO_MODEL_PATH", "models/best.pt")
    return render_template("index.html", model_path_display=model_path_display)


@app.route("/health", methods=["GET"])
def health_check():
    status = "ok" if app.config.get("YOLO_MODEL") is not None else "degraded"
    return jsonify({"status": status, "model_error": MODEL_LOAD_ERROR}), 200


@app.route("/predict", methods=["POST"])
def predict():
    if app.config.get("YOLO_MODEL") is None:
        return jsonify({"error": MODEL_LOAD_ERROR or "Modelo YOLO não carregado."}), 500

    if "image" not in request.files:
        return jsonify({"error": "Nenhuma imagem enviada no campo 'image'."}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "Arquivo vazio. Selecione uma imagem."}), 400

    try:
        image = decode_image(image_file)
        results = app.config["YOLO_MODEL"](
            image,
            verbose=False,
            conf=DEFAULT_CONFIDENCE,
            iou=DEFAULT_IOU,
        )
        result = results[0]

        boxes = result.boxes
        total_detected = int(len(boxes)) if boxes is not None else 0

        annotated_bgr = result.plot()
        image_base64 = encode_image_to_base64(annotated_bgr)

        detections = []
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy().tolist()
            confs = boxes.conf.cpu().numpy().tolist() if boxes.conf is not None else []
            classes = boxes.cls.cpu().numpy().astype(int).tolist() if boxes.cls is not None else []

            for i, coords in enumerate(xyxy):
                class_id = classes[i] if i < len(classes) else -1
                class_name = result.names.get(class_id, str(class_id)) if hasattr(result, "names") else str(class_id)
                confidence = confs[i] if i < len(confs) else None
                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": round(float(confidence), 4) if confidence is not None else None,
                        "bbox_xyxy": [round(float(v), 2) for v in coords],
                    }
                )

        image_name = f"processed_{uuid.uuid4().hex}.jpg"
        image_path = PROCESSED_DIR / image_name
        cv2.imwrite(str(image_path), annotated_bgr)

        return jsonify(
            {
                "total_detected": total_detected,
                "detections": detections,
                "processed_image": image_base64,
                "processed_image_path": f"/static/processed/{image_name}",
            }
        )

    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception as error:
        return jsonify({"error": f"Falha no processamento: {error}"}), 500


bootstrap_model()


if __name__ == "__main__":
    if MODEL_LOAD_ERROR:
        print(f"[ERRO] {MODEL_LOAD_ERROR}")
        print("Inicie novamente após adicionar o modelo .pt em models/best.pt")

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))
    use_https = os.getenv("LOCAL_HTTPS", "0") == "1"

    print(f"[INFO] Servidor disponível na rede local em http://<SEU_IP_LOCAL>:{port}")

    if use_https:
        try:
            print(f"[INFO] Executando com HTTPS local em https://127.0.0.1:{port}")
            app.run(host=host, port=port, debug=True, ssl_context="adhoc")
        except Exception as https_error:
            print(f"[AVISO] HTTPS local indisponível ({https_error}). Iniciando em HTTP.")
            app.run(host=host, port=port, debug=True)
    else:
        app.run(host=host, port=port, debug=True)
