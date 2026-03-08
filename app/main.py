"""
AI Image Forgery Detector — FastAPI Backend
============================================
Security layers:
  1. API key authentication       — Swagger Authorize button + X-API-Key header
  2. Rate limiting per IP         — max 10 requests/min per client
  3. Concurrent request limiter   — max 3 simultaneous detections (protects RAM)
  4. File size + magic bytes      — validates actual file contents, not just headers
  5. Security headers             — XSS, clickjacking, MIME-sniff protection
  6. CORS locked to your frontend — no random sites can call your API
  7. Request timeout              — 60s max, kills hung detections
"""

import asyncio
import hashlib
import logging
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, Security, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles

from app.detectors.cv_detector import CVDetector
from app.detectors.dl_detector import DLDetector

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────
API_KEY         = os.getenv("FORGEGUARD_API_KEY", "")
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
RATE_LIMIT_RPM  = int(os.getenv("RATE_LIMIT_RPM", "10"))
MAX_CONCURRENT  = int(os.getenv("MAX_CONCURRENT", "3"))

# ── Swagger API key scheme ─────────────────────────────────────────────────
# This adds the green 🔒 "Authorize" button to Swagger UI at /docs
# Click it → paste your FORGEGUARD_API_KEY → all test requests will include
# X-API-Key header automatically.
api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,   # We handle the 401 ourselves so we can give a clear message
    description=(
        "API key for ForgeGuard. "
        "Set FORGEGUARD_API_KEY in your .env file to enable authentication. "
        "Leave empty in .env to disable auth (development only)."
    ),
)

# ── State ──────────────────────────────────────────────────────────────────
_rate_store: dict = defaultdict(list)
_rate_lock = asyncio.Lock()
_semaphore = None

dl_detector = DLDetector()
cv_detector = CVDetector()


# ── Lifespan ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _semaphore
    _semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    logger.info("Loading DL model...")
    dl_detector.load()
    logger.info("DL model ready.")
    if API_KEY:
        logger.info("API key auth: ENABLED — use X-API-Key header or Swagger Authorize button")
    else:
        logger.warning("API key auth: DISABLED — set FORGEGUARD_API_KEY in .env to enable")
    yield
    logger.info("Shutting down.")


# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ForgeGuard API",
    description="""
## Image Authenticity & Forgery Detection

Detects **AI-generated images** and **locally forged/manipulated photos** using:
- 🧠 **Deep Learning** — SigLIP2 ensemble (Midjourney, DALL-E 3, Flux.1, SD 3.5, GPT-4o)
- 🔬 **Computer Vision** — ELA, SIFT, JPEG Ghost, noise analysis (copy-move, splicing, inpainting)

### Authentication
If `FORGEGUARD_API_KEY` is set in `.env`, all requests require the key.
Click the **Authorize 🔒** button above and enter your key to test from this page.

### Rate Limits
- Max **10 requests/minute** per IP
- Max **3 concurrent** detections at once
""",
    version="2.0.0",
    lifespan=lifespan,
    # Uncomment to hide Swagger docs on production:
    # docs_url=None,
    # redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


# ── Middlewares ────────────────────────────────────────────────────────────
@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"]    = "nosniff"
    response.headers["X-Frame-Options"]           = "DENY"
    response.headers["X-XSS-Protection"]          = "1; mode=block"
    response.headers["Referrer-Policy"]           = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"]        = "camera=(), microphone=(), geolocation=()"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if request.url.path != "/detect":
        return await call_next(request)

    ip = (
        request.headers.get("CF-Connecting-IP")
        or request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        or request.client.host
    )

    now = time.time()
    window = 60.0

    async with _rate_lock:
        _rate_store[ip] = [t for t in _rate_store[ip] if now - t < window]
        if len(_rate_store[ip]) >= RATE_LIMIT_RPM:
            retry_after = int(window - (now - _rate_store[ip][0])) + 1
            logger.warning(f"Rate limit hit: {ip}")
            return JSONResponse(
                status_code=429,
                content={
                    "detail": f"Too many requests. Max {RATE_LIMIT_RPM} per minute.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )
        _rate_store[ip].append(now)

    return await call_next(request)


# ── Auth dependency ────────────────────────────────────────────────────────
async def verify_api_key(provided_key: str = Security(api_key_header)):
    """
    FastAPI dependency injected into protected routes.

    - If FORGEGUARD_API_KEY is not set in .env  → auth is disabled, all requests pass
    - If it IS set → X-API-Key header must match, else 401

    In Swagger UI: click the 🔒 Authorize button, paste your key, click Authorize.
    All subsequent test requests from /docs will include the header automatically.

    In frontend: the JS fetch() call sends   headers: { 'X-API-Key': API_KEY }
    """
    if not API_KEY:
        return  # auth disabled

    if not provided_key:
        raise HTTPException(
            status_code=401,
            detail="Missing API key. Add X-API-Key header. In Swagger: click the 🔒 Authorize button.",
        )

    # Constant-time comparison — prevents timing side-channel attacks
    expected = hashlib.sha256(API_KEY.encode()).digest()
    provided = hashlib.sha256(provided_key.encode()).digest()
    if expected != provided:
        logger.warning("Invalid API key attempt")
        raise HTTPException(status_code=401, detail="Invalid API key.")


# ── Magic bytes validator ──────────────────────────────────────────────────
def _validate_magic_bytes(data: bytes):
    if data[:3] == b"\xff\xd8\xff":
        return  # JPEG
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return  # PNG
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return  # WEBP
    raise HTTPException(
        status_code=415,
        detail="File content does not match JPEG, PNG, or WEBP. Possible spoofed Content-Type."
    )


# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/", tags=["Status"])
def root():
    return {"status": "ok", "service": "ForgeGuard API", "version": "2.0.0"}


@app.get("/health", tags=["Status"])
def health():
    return {
        "status": "ok",
        "dl_model_loaded": dl_detector.is_loaded(),
        "auth_enabled": bool(API_KEY),
        "rate_limit_rpm": RATE_LIMIT_RPM,
        "max_concurrent": MAX_CONCURRENT,
    }


@app.post(
    "/detect",
    tags=["Detection"],
    summary="Analyze an image for forgery or AI generation",
    response_description="Detection result with prediction, confidence, and signal breakdown",
)
async def detect(
    request: Request,
    _auth: None = Depends(verify_api_key),       # ← auth dependency wired here
    file: UploadFile = File(..., description="Image file — JPEG, PNG, or WEBP. Max 20 MB."),
    technique: str = Form(
        default="dl",
        description=(
            "`dl` — Deep Learning ensemble. Best for detecting AI-generated images.\n\n"
            "`cv` — Computer Vision forensics. Detects copy-move, splicing, inpainting, AI."
        ),
    ),
):
    """
    Submit an image for authenticity analysis.

    **technique=dl** (Deep Learning):
    - Uses a SigLIP2 ensemble of two models
    - Returns `prediction`: `ai_generated` | `real`
    - Returns per-model breakdown in `ensemble_details`

    **technique=cv** (Computer Vision):
    - Runs 11 forensic signals across 4 forgery categories
    - Returns `forgery_type`: `authentic` | `ai_generated` | `copy_move` | `splicing` | `inpainting` | `multiple`
    - Returns per-signal scores in `signals`
    """
    if technique not in {"dl", "cv"}:
        raise HTTPException(status_code=400, detail="technique must be 'dl' or 'cv'")

    if file.content_type not in {"image/jpeg", "image/png", "image/webp", "image/jpg"}:
        raise HTTPException(status_code=415, detail=f"Unsupported Content-Type: {file.content_type}")

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(image_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Max 20 MB.")

    _validate_magic_bytes(image_bytes)

    if _semaphore._value == 0:
        raise HTTPException(
            status_code=503,
            detail=f"Server busy — {MAX_CONCURRENT} detections already running. Try again shortly."
        )

    try:
        async with asyncio.timeout(60):
            async with _semaphore:
                loop = asyncio.get_event_loop()
                if technique == "dl":
                    result = await loop.run_in_executor(None, dl_detector.predict, image_bytes)
                else:
                    result = await loop.run_in_executor(None, cv_detector.predict, image_bytes)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Detection timed out after 60 seconds.")
    except Exception as e:
        logger.exception("Detection failed")
        raise HTTPException(status_code=500, detail=f"Detection error: {str(e)}")

    logger.info(f"[detect] technique={technique} result={result.get('prediction')} file={file.filename}")
    return {"technique": technique, "filename": file.filename, **result}


# ── Frontend ───────────────────────────────────────────────────────────────
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/app", response_class=FileResponse, tags=["Frontend"])
    def serve_frontend():
        return FileResponse(str(FRONTEND_DIR / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)