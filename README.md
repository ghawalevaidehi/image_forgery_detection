# 🛡 ForgeGuard — Hybrid Image Authenticity Detection

A full-stack image forensics platform that detects **AI-generated images** and **locally forged/manipulated photos** using a hybrid of deep learning and classical computer vision.

> **Live demo flow:** User uploads image → FastAPI backend analyzes it → results shown with per-signal breakdown and confidence scores.

---

## 📐 Architecture

```
Browser (frontend/index.html)
        │
        │  POST /detect  { file, technique }
        ▼
FastAPI Backend (app/main.py)
        ├── technique=dl  →  DLDetector   (SigLIP2 ensemble — 2 models, weighted average)
        └── technique=cv  →  CVDetector   (11 forensic signals across 4 forgery categories)
```

### Detection Engines

| Engine | Models / Signals | Best For |
|--------|-----------------|----------|
| **Deep Learning** | Ateeqq/ai-vs-human-image-detector + prithivMLmods/OpenSDI-Flux.1-SigLIP2 | AI-generated images (MJ v6+, DALL-E 3, Flux.1, SD 3.5, GPT-4o) |
| **Computer Vision** | ELA, DCT, SIFT+RANSAC, JPEG Ghost, Noise, Illumination, Texture, Gradient | Copy-move, splicing, inpainting, AI-generated |

### CV Forgery Categories

| Type | Signals | Description |
|------|---------|-------------|
| `ai_generated` | ELA, DCT frequency, color stats, metadata | Fully synthetic diffusion/GAN images |
| `copy_move` | SIFT+RANSAC, DCT block matching | Region copied and pasted within same image |
| `splicing` | JPEG ghost, noise inconsistency, illumination, edge seam | Content from different source images composited together |
| `inpainting` | Texture repetition, over-smooth regions, gradient discontinuity | Object removal / AI-filled regions |

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| API framework | FastAPI + Uvicorn |
| DL models | SigLIP2 via HuggingFace Transformers |
| CV forensics | OpenCV, Pillow, NumPy |
| Runtime | CPU-only (no GPU required) |
| Frontend | Vanilla HTML/CSS/JS (single file) |
| Public deployment | Cloudflare Pages (frontend) + Cloudflare Tunnel (backend) |

---

## 🚀 Local Setup

### Prerequisites

- Python 3.10+
- ~4 GB free RAM (models stay in memory)
- ~1 GB disk (model weights)

### 1. Clone the repository

```bash
git clone https://github.com/your-org/forgeguard.git
cd forgeguard
```

### 2. Create a virtual environment

```bash
# Using venv (built-in, recommended — ~10MB overhead vs conda's ~500MB)
python -m venv .venv

# Activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Windows CMD:
.venv\Scripts\activate.bat
# Mac / Linux:
source .venv/bin/activate
```

### 3. Install PyTorch (CPU-only)

```bash
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cpu
```

> ⚠️ Do this **before** `pip install -r requirements.txt` so pip doesn't pull the CUDA build.

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Download model weights

The two SigLIP2 models (~800 MB total) are not included in the repo. Download once:

```bash
python scripts/download_weights.py
```

This saves weights to `weights/ai-vs-human-detector/` and `weights/opensdi-flux/` so the app runs **fully offline** afterwards.

| Model | Path | Size | Accuracy |
|-------|------|------|----------|
| Ateeqq/ai-vs-human-image-detector | `weights/ai-vs-human-detector/` | ~400MB | 99.2% |
| prithivMLmods/OpenSDI-Flux.1-SigLIP2 | `weights/opensdi-flux/` | ~400MB | 91.6% |

### 6. Configure environment

```bash
cp .env.example .env
```

Edit `.env` — minimum config for local dev (defaults work as-is):

```env
FORGEGUARD_API_KEY=        # leave empty to disable auth locally
ALLOWED_ORIGINS=*          # allow all origins locally
RATE_LIMIT_RPM=10          # max requests per minute per IP
MAX_CONCURRENT=3           # max simultaneous detections (protects RAM)
```

### 7. Start the server

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

You should see:

```
INFO: Loading DL model...
INFO: DL model ready.
WARNING: API key auth: DISABLED — set FORGEGUARD_API_KEY in .env to enable
INFO: Uvicorn running on http://127.0.0.1:8000
```

### 8. Open the frontend

Open `frontend/index.html` directly in your browser, **or** visit:

```
http://localhost:8000/app
```

Interactive API docs (Swagger UI):

```
http://localhost:8000/docs
```

---

## 📡 API Reference

### `GET /health`

```json
{
  "status": "ok",
  "dl_model_loaded": true,
  "auth_enabled": false,
  "rate_limit_rpm": 10,
  "max_concurrent": 3
}
```

### `POST /detect`

**Form fields:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `file` | binary | ✅ | — | JPEG / PNG / WEBP, max 20 MB |
| `technique` | string | ❌ | `dl` | `dl` = Deep Learning, `cv` = Computer Vision |

**Headers (when auth is enabled):**

```
X-API-Key: your_api_key_here
```

**cURL examples:**

```bash
# DL technique (no auth)
curl -X POST http://localhost:8000/detect \
  -F "file=@photo.jpg" \
  -F "technique=dl"

# CV technique with API key
curl -X POST http://localhost:8000/detect \
  -H "X-API-Key: your_key_here" \
  -F "file=@photo.jpg" \
  -F "technique=cv"
```

**DL response:**

```json
{
  "technique": "dl",
  "filename": "photo.jpg",
  "prediction": "ai_generated",
  "confidence": 0.9731,
  "scores": { "ai_generated": 0.9731, "real": 0.0269 },
  "ensemble_details": {
    "general": { "model_id": "Ateeqq/ai-vs-human-image-detector", "prediction": "ai", "ai_confidence": 0.98 },
    "flux":    { "model_id": "prithivMLmods/OpenSDI-Flux.1-SigLIP2", "prediction": "Flux.1_Generated", "ai_confidence": 0.95 }
  },
  "model": "SigLIP2 Ensemble (weighted: general=0.6, flux=0.4)"
}
```

**CV response:**

```json
{
  "technique": "cv",
  "filename": "photo.jpg",
  "prediction": "forged",
  "forgery_type": "splicing",
  "confidence": 0.74,
  "type_scores": {
    "ai_generated": 0.21,
    "copy_move": 0.18,
    "splicing": 0.74,
    "inpainting": 0.12
  },
  "signals": {
    "ela": { "std_ela": 3.2 },
    "noise_inconsistency": { "cv_noise": 1.4 },
    "jpeg_ghost": { "max_ghost_ratio": 0.22 }
  },
  "forgery_type_descriptions": {
    "splicing": "Regions from different source images appear to have been combined."
  },
  "md5": "d41d8cd98f00b204e9800998ecf8427e"
}
```

---

## 🔒 Security

The following security layers are active in production:

| Layer | Details |
|-------|---------|
| **API Key Auth** | `X-API-Key` header required when `FORGEGUARD_API_KEY` is set. Constant-time comparison to prevent timing attacks. |
| **Rate Limiting** | Max `RATE_LIMIT_RPM` (default 10) requests/min per IP. Uses real IP from `CF-Connecting-IP` header. |
| **Concurrency Cap** | Max `MAX_CONCURRENT` (default 3) simultaneous detections. Returns `503` when full. |
| **Magic Bytes Validation** | Validates actual file bytes (JPEG/PNG/WEBP magic), not just the `Content-Type` header which can be spoofed. |
| **Request Timeout** | 60-second hard timeout per detection. Returns `504` if exceeded. |
| **Security Headers** | `X-Frame-Options`, `X-Content-Type-Options`, `X-XSS-Protection`, `Strict-Transport-Security`, `Permissions-Policy` |
| **CORS** | Locked to `ALLOWED_ORIGINS` in `.env`. Set to your Cloudflare Pages domain in production. |

### Enabling API Key Auth

```bash
# 1. Generate a strong random key
python -c "import secrets; print(secrets.token_hex(32))"
# → e.g. 7f3a9c2d1b8e4f0a5c6d3e2b1f9a8c7d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b

# 2. Add to .env
FORGEGUARD_API_KEY=7f3a9c2d1b8e4f0a5c6d3e2b1f9a8c7d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b

# 3. Add the same key to frontend/index.html (top of <script> section)
const API_KEY = '7f3a9c2d1b8e4f0a5c6d3e2b1f9a8c7d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b';
```

### Testing auth in Swagger UI

1. Open `http://localhost:8000/docs`
2. Click the green **🔒 Authorize** button (top right)
3. Paste your API key into the `X-API-Key` field
4. Click **Authorize** → **Close**
5. All "Try it out" requests now include the key automatically

---

## 🌐 Public Deployment (Free — Cloudflare)

Deploy the frontend publicly and expose your local backend via a secure tunnel — no server rental needed.

### Architecture

```
Visitor → forgeguard.pages.dev (Cloudflare Pages, free)
               │
               │ POST /detect  (HTTPS, secure tunnel)
               ▼
        *.trycloudflare.com  (Cloudflare Tunnel)
               │
               ▼
        localhost:8000  (your PC, FastAPI)
```

### Step 1 — Deploy frontend to Cloudflare Pages

1. Create a free account at [cloudflare.com](https://cloudflare.com)
2. Dashboard → **Workers & Pages** → **Create** → **Pages** → **Upload assets**
3. Name your project (e.g. `forgeguard`)
4. Drag and drop the `frontend/` folder
5. Click **Deploy**

You get a permanent URL: `https://forgeguard.pages.dev`

### Step 2 — Install cloudflared on your PC

**Windows (PowerShell — recommended):**

```powershell
winget install Cloudflare.cloudflared
```

If `winget` is not available or `cloudflared` is not recognized after install, download the `.exe` directly — no installation required:

1. Download from:
   ```
   https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe
   ```
2. Rename to `cloudflared.exe`
3. Place it in your project root: `C:\Users\ASUS\forgery_detection\cloudflared.exe`
4. Run it with `.\cloudflared.exe` instead of `cloudflared`

**Mac:**
```bash
brew install cloudflared
```

**Linux (Ubuntu/Debian):**
```bash
curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb -o cloudflared.deb
sudo dpkg -i cloudflared.deb
```

### Step 3 — Start your backend

```bash
cd C:\Users\ASUS\forgery_detection
.venv\Scripts\activate
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Step 4 — Start the tunnel (new terminal)

```bash
# If cloudflared is in PATH:
cloudflared tunnel --url http://localhost:8000

# If using the .exe in project folder:
.\cloudflared.exe tunnel --url http://localhost:8000
```

You will see output like:

```
+-------------------------------------------------------------------------------------------+
|  Your quick Tunnel has been created! Visit it at:                                         |
|  https://random-words-here.trycloudflare.com                                              |
+-------------------------------------------------------------------------------------------+
```

Copy that URL — this is your public backend address.

> ⚠️ **This URL changes every time you restart cloudflared.** See Step 6 for a permanent URL.

### Step 5 — Update frontend with tunnel URL

Open `frontend/index.html` and update these two lines near the top of the `<script>` section:

```javascript
const API     = 'https://random-words-here.trycloudflare.com'; // ← your tunnel URL
const API_KEY = 'your_api_key_here';  // ← from .env, or '' if auth disabled
```

Then redeploy to Cloudflare Pages:

- Dashboard → **Workers & Pages** → your project → **Create new deployment**
- Upload the updated `frontend/` folder again
- Click **Deploy** — live in ~30 seconds, same URL

### Step 6 — (Optional) Permanent tunnel URL

So your tunnel URL never changes:

```bash
# Login to your Cloudflare account
cloudflared tunnel login

# Create a named tunnel
cloudflared tunnel create forgeguard-backend

# If you own a domain, route a subdomain to it:
cloudflared tunnel route dns forgeguard-backend api.yourdomain.com

# Run the named tunnel
cloudflared tunnel run forgeguard-backend
```

Now your backend is always at `https://api.yourdomain.com` — no need to update `index.html` every time.

### Step 7 — Lock CORS to your Pages domain

Once deployed, update `.env` on your PC:

```env
FORGEGUARD_API_KEY=your_generated_key
ALLOWED_ORIGINS=https://forgeguard.pages.dev
```

Restart the backend. Now only your Cloudflare Pages frontend can call the API.

### Startup script (Windows)

Save this as `start_forgeguard.bat` in your project root to start everything with one double-click:

```batch
@echo off
echo Starting ForgeGuard...
cd /d "%~dp0"
call .venv\Scripts\activate
start "ForgeGuard Backend" cmd /k "uvicorn app.main:app --host 127.0.0.1 --port 8000"
timeout /t 5 /nobreak >nul
echo Starting Cloudflare Tunnel...
.\cloudflared.exe tunnel --url http://localhost:8000
pause
```

### Deployment checklist

- [ ] `cloudflared.exe` present in project folder (or in PATH)
- [ ] `.env` configured with API key and `ALLOWED_ORIGINS`
- [ ] Backend running on `localhost:8000`
- [ ] `cloudflared tunnel --url http://localhost:8000` running
- [ ] Tunnel URL copied from cloudflared output
- [ ] `frontend/index.html` updated with tunnel URL and API key
- [ ] Frontend redeployed to Cloudflare Pages
- [ ] Visit `https://forgeguard.pages.dev` — upload an image and verify result

---

## 🧪 Offline Testing

Test detection without starting the server:

```bash
python scripts/test_inference.py --image path/to/image.jpg --technique dl
python scripts/test_inference.py --image path/to/image.jpg --technique cv
```

---

## 📁 Project Structure

```
forgeguard/
├── app/
│   ├── main.py                    # FastAPI app, routes, security middleware
│   └── detectors/
│       ├── dl_detector.py         # SigLIP2 ensemble inference
│       └── cv_detector.py         # 11-signal CV forgery detector
├── frontend/
│   └── index.html                 # Full frontend (single file, no build step)
├── scripts/
│   ├── download_weights.py        # One-time model weight downloader
│   └── test_inference.py          # Offline CLI tester
├── weights/                       # Model weights — gitignored, created by download script
│   ├── ai-vs-human-detector/
│   │   ├── config.json
│   │   ├── preprocessor_config.json
│   │   └── model.safetensors
│   └── opensdi-flux/
│       ├── config.json
│       ├── preprocessor_config.json
│       └── model.safetensors
├── cloudflared.exe                # (Windows) Place here if not in PATH
├── start_forgeguard.bat           # (Windows) One-click startup script
├── .env                           # Your local config — never commit this
├── .env.example                   # Template — safe to commit
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🐳 Docker (optional)

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t forgeguard .
docker run -p 8000:8000 \
  -v $(pwd)/weights:/app/weights \
  -e FORGEGUARD_API_KEY=your_key \
  -e ALLOWED_ORIGINS=https://forgeguard.pages.dev \
  forgeguard
```

---

## 💡 Future Improvements

- **ONNX inference** — convert SigLIP2 to ONNX for 2–3× faster CPU inference
- **Batch endpoint** — `POST /detect/batch` for multiple images at once
- **Heatmap overlay** — highlight suspicious regions in the image
- **Hash blocklist as Redis set** — for high-throughput deployments
- **GitHub Actions CI** — auto-deploy frontend to Cloudflare Pages on push

---

## 📝 License

Model weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) — non-commercial use only  
Backend & frontend code: MIT
