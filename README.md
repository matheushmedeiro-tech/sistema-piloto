# WoodCount AI

Sistema web profissional para **detecção e contagem automática de toras de madeira** usando **YOLOv8 (Ultralytics)**, **Flask**, **OpenCV** e frontend em **HTML/CSS/JavaScript puro**.

## Visão geral

O WoodCount AI permite:
- Capturar foto pela câmera do dispositivo (via `getUserMedia`)
- Enviar imagem para o backend Flask
- Executar inferência com modelo YOLOv8 (`.pt`)
- Retornar contagem total + imagem anotada com bounding boxes
- Resetar fluxo para nova captura

## Estrutura do projeto

```bash
woodcount-ai/
├── app.py
├── requirements.txt
├── README.md
├── models/
│   └── best.pt
├── static/
│   ├── style.css
│   ├── script.js
│   └── processed/
└── templates/
    └── index.html
```

> A pasta `static/processed` é criada automaticamente na primeira execução.

## Pré-requisitos

- Python 3.10+
- Pip
- Modelo YOLOv8 treinado (`best.pt`) para detecção de toras

## Instalação

1. Clone o repositório:

```bash
git clone <SEU_REPOSITORIO_GITHUB>
cd woodcount-ai
```

2. Crie e ative ambiente virtual:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate
```

3. Instale dependências:

```bash
pip install -r requirements.txt
```

4. Adicione o modelo YOLOv8:

- Copie o arquivo para `models/best.pt`
- Opcional: defina variável `YOLO_MODEL_PATH` para outro caminho

## Rodando localmente

```bash
python app.py
```

Aplicação disponível em:
- `http://localhost:5000`

Variáveis úteis para reduzir falso positivo na inferência:
- `YOLO_CONFIDENCE` (padrão: `0.45`)
- `YOLO_IOU` (padrão: `0.5`)

Health check:
- `http://localhost:5000/health`

## API

### `POST /predict`

Envia imagem no campo `image` (`multipart/form-data`) e retorna JSON:

```json
{
  "total_detected": 12,
  "detections": [
    {
      "class_id": 0,
      "class_name": "tora",
      "confidence": 0.92,
      "bbox_xyxy": [12.4, 30.5, 110.1, 156.8]
    }
  ],
  "processed_image": "data:image/jpeg;base64,...",
  "processed_image_path": "/static/processed/processed_xxx.jpg"
}
```

## Deploy no Render

1. Suba o projeto no GitHub.
2. No Render, clique em **New +** → **Web Service**.
3. Conecte o repositório.
4. Configure (ou use o `render.yaml` deste projeto):
   - **Environment**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
5. Adicione variável de ambiente (opcional):
   - `YOLO_MODEL_PATH=models/best.pt`
6. Garanta que o `best.pt` esteja incluído no deploy.

## Como adicionar/atualizar modelo YOLOv8

1. Treine seu modelo YOLOv8 externamente (ou no próprio projeto).
2. Copie o novo arquivo `best.pt` para `models/`.
3. Reinicie a aplicação.

## Treinamento no próprio projeto

Este projeto inclui o script `train_from_test_images.py` para treino automático a partir das imagens em:

- `D:\guaraarapes\ImagensDeTeste`

Ele faz:
- Pseudo-rotulagem com OpenCV
- Geração do dataset YOLO (`dataset/`)
- Treino YOLOv8
- Cópia do melhor peso para `models/best.pt`

Execute com:

```bash
python train_from_test_images.py
```

## Treinamento supervisionado (recomendado)

Para corrigir contagem exagerada (ex.: 114 em vez de 17), use treino com anotações humanas.

Estrutura esperada:

```bash
dataset_labeled/
├── images/
│   ├── train/
│   └── val/
└── labels/
  ├── train/
  └── val/
```

Regras:
- Um arquivo `.txt` por imagem com o mesmo nome
- Formato YOLO por linha: `class x_center y_center width height`
- Classe única: `tora` (id `0`)

Treinar:

```bash
python train_supervised.py --dataset-dir dataset_labeled --epochs 120 --device cpu
```

Ao final, o melhor modelo é salvo em `models/best.pt`.

### Como você pode me ajudar no treino

- Separar 60-120 imagens variadas (distâncias, iluminação, ângulos)
- Anotar manualmente as toras (LabelImg, CVAT ou Roboflow)
- Garantir caixas justas sem pegar fundo em excesso
- Incluir casos difíceis (toras sobrepostas, sombras, corte parcial)
- Reservar validação com imagens diferentes do treino

Com esse dataset anotado, eu consigo te ajudar a ajustar hiperparâmetros e iterar até a contagem ficar próxima do real.

## Treinamento (observação importante)

Para treinar YOLOv8 você precisa de:
- Imagens
- **Anotações no formato YOLO** (`.txt` por imagem)
- Arquivo `data.yaml` com paths de treino/validação e classes

Se você tiver apenas imagens, é necessário anotar antes (LabelImg, CVAT, Roboflow etc.) ou usar pseudo-labeling.
O script deste projeto usa pseudo-labeling para acelerar o bootstrap, mas para maior precisão em produção recomenda-se anotar manualmente o dataset.

## Licença

Uso interno / portfólio (ajuste conforme sua política de publicação).
