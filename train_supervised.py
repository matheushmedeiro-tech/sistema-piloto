import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = PROJECT_DIR / "dataset_labeled"
DEFAULT_RUNS_DIR = PROJECT_DIR / "runs"
DEFAULT_MODEL_OUT = PROJECT_DIR / "models" / "best.pt"


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def find_images(images_dir: Path):
    return sorted([p for p in images_dir.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS])


def validate_dataset(dataset_dir: Path):
    train_images = dataset_dir / "images" / "train"
    val_images = dataset_dir / "images" / "val"
    train_labels = dataset_dir / "labels" / "train"
    val_labels = dataset_dir / "labels" / "val"

    required_dirs = [train_images, val_images, train_labels, val_labels]
    for folder in required_dirs:
        if not folder.exists():
            raise FileNotFoundError(f"Pasta obrigatória não encontrada: {folder}")

    train_files = find_images(train_images)
    val_files = find_images(val_images)

    if not train_files:
        raise RuntimeError("Nenhuma imagem de treino encontrada em dataset_labeled/images/train")
    if not val_files:
        raise RuntimeError("Nenhuma imagem de validação encontrada em dataset_labeled/images/val")

    missing_labels = []
    for image_path in train_files + val_files:
        split = "train" if train_images in image_path.parents else "val"
        labels_dir = train_labels if split == "train" else val_labels
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_labels.append(str(label_path))

    if missing_labels:
        preview = "\n".join(missing_labels[:10])
        raise RuntimeError(
            "Labels YOLO ausentes para algumas imagens. Exemplo(s):\n"
            f"{preview}\n"
            "Crie um .txt por imagem com formato: class x_center y_center width height"
        )


def create_data_yaml(dataset_dir: Path, class_name: str):
    data_yaml_path = dataset_dir / "data.yaml"
    payload = {
        "path": str(dataset_dir).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "names": [class_name],
    }
    data_yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return data_yaml_path


def train(args):
    if args.data_yaml:
        data_yaml = Path(args.data_yaml).resolve()
        if not data_yaml.exists():
            raise FileNotFoundError(f"data.yaml não encontrado: {data_yaml}")
    else:
        dataset_dir = Path(args.dataset_dir).resolve()
        validate_dataset(dataset_dir)
        data_yaml = create_data_yaml(dataset_dir, args.class_name)

    model = YOLO(args.base_model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        project=str(Path(args.runs_dir)),
        name=args.run_name,
        exist_ok=True,
    )

    best_path = Path(args.runs_dir) / args.run_name / "weights" / "best.pt"
    if not best_path.exists():
        raise RuntimeError("Treinamento terminou sem gerar best.pt")

    output_path = Path(args.output_model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, output_path)

    print(f"Modelo final salvo em: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Treino supervisionado YOLOv8 para contagem de toras.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR), help="Pasta do dataset anotado")
    parser.add_argument("--data-yaml", default=None, help="Caminho para data.yaml pronto (ex.: export Roboflow)")
    parser.add_argument("--class-name", default="tora", help="Nome da classe")
    parser.add_argument("--base-model", default="yolov8n.pt", help="Peso base para fine-tuning")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--run-name", default="woodcount_supervised")
    parser.add_argument("--output-model", default=str(DEFAULT_MODEL_OUT))
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    train(arguments)
