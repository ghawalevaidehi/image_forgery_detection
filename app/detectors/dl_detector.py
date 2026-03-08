"""
Deep Learning Detector — Ensemble of 2 SigLIP2 models
======================================================

Model 1: Ateeqq/ai-vs-human-image-detector
  - SigLIP2 fine-tuned on 60k AI + 60k real images
  - Broad coverage: MJ v6+, SD 3.5, DALL-E 3, GPT-4o images
  - Labels: read from model.config.id2label at runtime

Model 2: prithivMLmods/OpenSDI-Flux.1-SigLIP2
  - SigLIP2 fine-tuned specifically on Flux.1 diffusion images
  - Labels: {0: "Real_Image", 1: "Flux.1_Generated"}

Ensemble strategy: weighted average of both AI-confidence scores.
  Model 1 weight=0.6 (general purpose, broader training data)
  Model 2 weight=0.4 (specialist for Flux/SD diffusion images)

Both models are loaded ONCE at startup and kept in memory.
"""

import io
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification

logger = logging.getLogger(__name__)

# ── Ensemble config ───────────────────────────────────────────────────────────
MODELS = {
    "general": {
        "repo":        "Ateeqq/ai-vs-human-image-detector",
        "local_dir":   Path("weights/ai-vs-human-detector"),
        "weight":      0.6,
        # id2label is read from model.config at runtime
        # Expected labels contain keywords like "AI", "Human", "artificial"
        "ai_keywords": ["ai", "artificial", "fake", "generated", "synthetic"],
    },
    "flux": {
        "repo":        "prithivMLmods/OpenSDI-Flux.1-SigLIP2",
        "local_dir":   Path("weights/opensdi-flux"),
        "weight":      0.4,
        # Known labels confirmed from model card
        "id2label":    {"0": "Real_Image", "1": "Flux.1_Generated"},
        "ai_keywords": ["flux", "generated", "ai", "fake", "artificial", "synthetic"],
    },
}


class DLDetector:
    def __init__(self):
        self._models: dict = {}   # key -> {model, processor, cfg}

    def load(self):
        """Load all ensemble models into memory. Called once at startup."""
        for key, cfg in MODELS.items():
            local = cfg["local_dir"]
            model_path = str(local) if local.exists() else cfg["repo"]
            logger.info(f"[{key}] Loading from: {model_path}")
            try:
                processor = AutoImageProcessor.from_pretrained(model_path)
                model = SiglipForImageClassification.from_pretrained(model_path)
                model.eval()
                self._models[key] = {
                    "model":     model,
                    "processor": processor,
                    "cfg":       cfg,
                }
                logger.info(f"[{key}] Loaded OK — labels: {model.config.id2label}")
            except Exception as e:
                logger.error(f"[{key}] Failed to load: {e}")

        if not self._models:
            raise RuntimeError("No DL models could be loaded. Run download_weights.py first.")

        loaded = len(self._models)
        total  = len(MODELS)
        logger.info(f"DL ensemble ready — {loaded}/{total} models loaded.")

    def is_loaded(self) -> bool:
        return len(self._models) > 0

    def predict(self, image_bytes: bytes) -> dict:
        if not self.is_loaded():
            raise RuntimeError("DL models are not loaded yet.")

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        per_model = {}
        weighted_ai = 0.0
        total_weight = 0.0

        for key, entry in self._models.items():
            model     = entry["model"]
            processor = entry["processor"]
            cfg       = entry["cfg"]

            inputs = processor(images=image, return_tensors="pt")
            inputs = {k: v.float() for k, v in inputs.items()}  # CPU float32

            with torch.no_grad():
                logits = model(**inputs).logits
                probs  = F.softmax(logits, dim=1).squeeze().tolist()

            # Build {label: prob} — prefer per-cfg override, else use model config
            id2label = cfg.get("id2label") or {
                str(i): v for i, v in model.config.id2label.items()
            }
            label_probs = {
                id2label[str(i)]: round(float(p), 4)
                for i, p in enumerate(probs)
            }

            ai_conf    = _find_ai_confidence(label_probs, cfg["ai_keywords"])
            pred_label = max(label_probs, key=label_probs.get)

            per_model[key] = {
                "model_id":      cfg["repo"],
                "prediction":    pred_label,
                "ai_confidence": round(ai_conf, 4),
                "all_scores":    label_probs,
            }

            weighted_ai  += ai_conf * cfg["weight"]
            total_weight += cfg["weight"]

        ensemble_ai   = round(weighted_ai / total_weight, 4)
        ensemble_real = round(1.0 - ensemble_ai, 4)
        prediction    = "ai_generated" if ensemble_ai >= 0.5 else "real"

        return {
            "prediction": prediction,
            "confidence": ensemble_ai if prediction == "ai_generated" else ensemble_real,
            "scores": {
                "ai_generated": ensemble_ai,
                "real":         ensemble_real,
            },
            "ensemble_details": per_model,
            "model": f"Ensemble SigLIP2 ({', '.join(self._models.keys())})",
        }


# ── Helper ────────────────────────────────────────────────────────────────────

def _find_ai_confidence(label_probs: dict, ai_keywords: list) -> float:
    """Sum probabilities of labels that contain any AI keyword."""
    ai_conf = 0.0
    for label, prob in label_probs.items():
        if any(kw in label.lower() for kw in ai_keywords):
            ai_conf += prob
    return min(max(ai_conf, 0.0), 1.0)