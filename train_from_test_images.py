import random
import shutil
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_IMAGES_DIR = Path(r"D:\guaraarapes\ImagensDeTeste")
DATASET_DIR = PROJECT_DIR / "dataset"
MODEL_OUTPUT_DIR = PROJECT_DIR / "models"

TRAIN_IMG_DIR = DATASET_DIR / "images" / "train"
VAL_IMG_DIR = DATASET_DIR / "images" / "val"
TRAIN_LABEL_DIR = DATASET_DIR / "labels" / "train"
VAL_LABEL_DIR = DATASET_DIR / "labels" / "val"

CLASS_ID = 0
CLASS_NAME = "tora"


def reset_dataset_dirs():
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    for folder in [TRAIN_IMG_DIR, VAL_IMG_DIR, TRAIN_LABEL_DIR, VAL_LABEL_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def detect_log_candidates(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        return []

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 1.5)

    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=25,
        param1=85,
        param2=24,
        minRadius=10,
        maxRadius=130,
    )

    boxes = []
    h, w = gray.shape[:2]

    if circles is not None:
        circles = circles[0]
        for x, y, r in circles:
            x1 = max(0, int(x - r))
            y1 = max(0, int(y - r))
            x2 = min(w - 1, int(x + r))
            y2 = min(h - 1, int(y + r))

            bw = x2 - x1
            bh = y2 - y1
            if bw < 18 or bh < 18:
                continue

            aspect = bw / max(bh, 1)
            if 0.55 <= aspect <= 1.45:
                boxes.append((x1, y1, x2, y2))

    dedup = []
    for box in sorted(boxes, key=lambda b: (b[0], b[1], b[2], b[3])):
        x1, y1, x2, y2 = box
        too_close = False
        for ex1, ey1, ex2, ey2 in dedup:
            ix1 = max(x1, ex1)
            iy1 = max(y1, ey1)
            ix2 = min(x2, ex2)
            iy2 = min(y2, ey2)
            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            inter = iw * ih
            area_a = (x2 - x1) * (y2 - y1)
            area_b = (ex2 - ex1) * (ey2 - ey1)
            union = area_a + area_b - inter
            iou = inter / union if union > 0 else 0
            if iou > 0.5:
                too_close = True
                break

        if not too_close:
            dedup.append(box)

    return dedup


def yolo_label_line(box, img_w, img_h):
    x1, y1, x2, y2 = box
    xc = ((x1 + x2) / 2) / img_w
    yc = ((y1 + y2) / 2) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return f"{CLASS_ID} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def build_dataset():
    image_paths = sorted(
        [p for p in SOURCE_IMAGES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )

    if not image_paths:
        raise RuntimeError(f"Nenhuma imagem encontrada em {SOURCE_IMAGES_DIR}")

    random.seed(42)
    random.shuffle(image_paths)

    split_index = max(1, int(len(image_paths) * 0.8))
    train_paths = image_paths[:split_index]
    val_paths = image_paths[split_index:]

    if not val_paths:
        val_paths = train_paths[-1:]
        train_paths = train_paths[:-1]

    stats = {"train": 0, "val": 0, "boxes": 0}

    for split_name, split_images in [("train", train_paths), ("val", val_paths)]:
        for image_path in split_images:
            image = cv2.imread(str(image_path))
            if image is None:
                continue

            h, w = image.shape[:2]
            boxes = detect_log_candidates(image_path)
            if not boxes:
                continue

            stats[split_name] += 1
            stats["boxes"] += len(boxes)

            target_img = (TRAIN_IMG_DIR if split_name == "train" else VAL_IMG_DIR) / image_path.name
            target_label = (
                (TRAIN_LABEL_DIR if split_name == "train" else VAL_LABEL_DIR) / f"{image_path.stem}.txt"
            )

            shutil.copy2(image_path, target_img)
            lines = [yolo_label_line(box, w, h) for box in boxes]
            target_label.write_text("\n".join(lines), encoding="utf-8")

    if stats["train"] == 0 or stats["val"] == 0:
        raise RuntimeError(
            "Pseudo-rotulagem não gerou dados suficientes para treino/validação. "
            "Revise as imagens ou ajuste os parâmetros do detector."
        )

    yaml_path = DATASET_DIR / "data.yaml"
    yaml_content = {
        "path": str(DATASET_DIR).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "names": [CLASS_NAME],
    }
    yaml_path.write_text(yaml.safe_dump(yaml_content, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return yaml_path, stats


def train_model(data_yaml_path: Path):
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml_path),
        epochs=40,
        imgsz=640,
        batch=4,
        project=str(PROJECT_DIR / "runs"),
        name="woodcount_train",
        exist_ok=True,
        device="cpu",
    )

    best_weights = PROJECT_DIR / "runs" / "woodcount_train" / "weights" / "best.pt"
    if not best_weights.exists():
        raise RuntimeError("Treinamento finalizado sem gerar best.pt")

    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, MODEL_OUTPUT_DIR / "best.pt")


def main():
    print("[1/3] Preparando dataset com pseudo-rótulos...")
    reset_dataset_dirs()
    data_yaml_path, stats = build_dataset()
    print(f"Dataset pronto. Imagens treino: {stats['train']}, validação: {stats['val']}, caixas: {stats['boxes']}")

    print("[2/3] Treinando YOLOv8...")
    train_model(data_yaml_path)

    print("[3/3] Modelo salvo em models/best.pt")


if __name__ == "__main__":
    main()
