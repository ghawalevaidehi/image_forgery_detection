# 🔍 AI Image Detector — Backend API

A FastAPI backend that exposes a single `/detect` endpoint to determine whether an image is **AI-generated** or **real**. Two independent detection techniques are available and can be selected per request.

---

## 📐 Architecture

```
POST /detect
  ├── technique=dl  →  DLDetector     (Swin Transformer — Organika/sdxl-detector)
  └── technique=cv  →  CVDetector     (OpenCV ELA + Noise + Metadata + Color + Edge)
```

The deep-learning model is loaded **once** at server startup and stays in memory — no cold-start penalty per request.

---

## 🛠️ Tech Stack

| Layer         | Technology                              |
|---------------|-----------------------------------------|
| API framework | FastAPI + Uvicorn                       |
| DL model      | Swin Transformer (HuggingFace Transformers) |
| CV technique  | OpenCV, Pillow, ELA, EXIF analysis      |
| Runtime       | CPU-only (no GPU required)              |

---

## 🚀 Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-org/ai-image-detector-backend.git
cd ai-image-detector-backend
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux/Mac
.venv\Scripts\activate           # Windows
```

### 3. Install PyTorch (CPU-only — important for low-resource machines)

```bash
# CPU-only build (much smaller, no CUDA required)
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Download model weights

The model weights (~347 MB) are **not** included in the repo. Download them once:

```bash
python scripts/download_weights.py
```

This saves the weights to `weights/sdxl-detector/` so the app runs **fully offline** afterwards.

> **Alternative — manual download:**
> 1. Visit https://huggingface.co/Organika/sdxl-detector/tree/main
> 2. Download `config.json`, `preprocessor_config.json`, and `model.safetensors`
> 3. Place all three files inside `weights/sdxl-detector/`

### 6. Configure environment

```bash
cp .env.example .env
# Edit .env if you want to change port, CORS origins, etc.
```

---

## ▶️ Running the Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`.

Interactive docs: `http://localhost:8000/docs`

---

## 📡 API Reference

### `GET /health`

Returns server and model status.

```json
{
  "status": "ok",
  "dl_model_loaded": true
}
```

---

### `POST /detect`

Analyze an image.

**Form fields:**

| Field       | Type   | Required | Description                          |
|-------------|--------|----------|--------------------------------------|
| `file`      | binary | ✅        | Image file (JPEG / PNG / WEBP, max 20 MB) |
| `technique` | string | ❌        | `dl` (default) or `cv`               |

**Example — cURL:**

```bash
# Deep learning technique
curl -X POST http://localhost:8000/detect \
  -F "file=@photo.jpg" \
  -F "technique=dl"

# Computer vision technique
curl -X POST http://localhost:8000/detect \
  -F "file=@photo.jpg" \
  -F "technique=cv"
```

**Example — JavaScript (frontend):**

```javascript
const formData = new FormData();
formData.append("file", imageFile);
formData.append("technique", "dl");   // or "cv"

const response = await fetch("http://localhost:8000/detect", {
  method: "POST",
  body: formData,
});
const result = await response.json();
```

**Response — DL technique:**

```json
{
  "technique": "dl",
  "filename": "photo.jpg",
  "prediction": "ai_generated",
  "confidence": 0.9731,
  "scores": {
    "ai_generated": 0.9731,
    "real": 0.0269
  },
  "model": "Organika/sdxl-detector (Swin Transformer)"
}
```

**Response — CV technique:**

```json
{
  "technique": "cv",
  "filename": "photo.jpg",
  "prediction": "ai_generated",
  "confidence": 0.712,
  "scores": {
    "ai_generated": 0.712,
    "real": 0.288,
    "signal_ela": 0.65,
    "signal_noise": 0.80,
    "signal_metadata": 0.50,
    "signal_color_stats": 0.70,
    "signal_edge_coherence": 0.75
  },
  "signals": {
    "ela": { "mean": 4.2, "std": 2.1 },
    "noise": { "noise_std": 3.4, "local_variance_cv": 0.3 },
    "metadata": { "exif": "absent", "suspicious_signals": 3 },
    "color_stats": { "mean_saturation": 130.2, "mean_entropy": 6.1 },
    "edge_coherence": { "edge_density": 0.12, "local_edge_cv": 0.4 }
  },
  "md5": "d41d8cd98f00b204e9800998ecf8427e",
  "model": "CV Traditional (ELA + Noise + Metadata + Color + Edge)"
}
```

---

## 🧪 Offline Testing (no server)

```bash
python scripts/test_inference.py --image path/to/image.jpg --technique dl
python scripts/test_inference.py --image path/to/image.jpg --technique cv
```

---

## 📊 CV Technique — Signal Details

| Signal            | Weight | What it detects |
|-------------------|--------|-----------------|
| ELA               | 30%    | Compression artifact uniformity (AI = uniform) |
| Noise uniformity  | 20%    | Sensor noise pattern (AI = unnaturally smooth) |
| Metadata (EXIF)   | 20%    | Missing camera/GPS data, AI software tags |
| Color statistics  | 15%    | Saturation & histogram entropy patterns |
| Edge coherence    | 15%    | Unnatural edge distribution uniformity |

---

## 🔒 Known-Fake Hash Blocklist

The CV detector maintains a set of known-fake image MD5 hashes (`KNOWN_FAKE_HASHES` in `cv_detector.py`). You can extend this from a file or database to build an instant-match blocklist for previously confirmed AI images.

---

## 💡 Suggestions for Future Improvements

- **ONNX inference** — the repo includes an ONNX model (`onnx/` folder on HuggingFace) which runs ~2–3× faster on CPU than the PyTorch version. Worth switching to for production.
- **Batch endpoint** — `POST /detect/batch` to analyze multiple images at once.
- **Confidence calibration** — both detectors can be calibrated with a labeled dataset to improve raw score reliability.
- **Hash blocklist as Redis set** — for high-throughput deployments.
- **Rate limiting** — add slowapi or similar middleware.
- **Auth** — add API key middleware before exposing publicly.
- **Docker** — see `Dockerfile` section below for containerized deployment.

---

## 🐳 Docker (optional)

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt
COPY . .
# Weights must be present at build time or mounted as a volume
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t ai-detector-backend .
docker run -p 8000:8000 -v $(pwd)/weights:/app/weights ai-detector-backend
```

---

## 📁 Project Structure

```
ai-image-detector-backend/
├── app/
│   ├── main.py                  # FastAPI app, routes, lifespan
│   └── detectors/
│       ├── dl_detector.py       # Swin Transformer inference
│       └── cv_detector.py       # Traditional CV signals
├── scripts/
│   ├── download_weights.py      # One-time weight downloader
│   └── test_inference.py        # Offline CLI test
├── weights/                     # ← created by download_weights.py (gitignored)
│   └── sdxl-detector/
│       ├── config.json
│       ├── preprocessor_config.json
│       └── model.safetensors
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📝 License

Model weights: [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) (non-commercial)  
Backend code: MIT
