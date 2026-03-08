"""
Traditional CV Detector — Complete Image Forgery Detection
===========================================================

Covers ALL major forgery types and labels which type was detected:

  TYPE 1 — AI_GENERATED
    • ELA uniformity (diffusion models have unnaturally flat residuals)
    • DCT frequency analysis (AI images lack high-freq camera noise)
    • Color statistics + saturation patterns
    • EXIF / metadata absence or AI software tags

  TYPE 2 — COPY_MOVE
    • SIFT keypoint matching with RANSAC (robust, rotation/scale invariant)
    • DCT block matching (fast block-level duplicate detection)
    • Perceptual block hash similarity

  TYPE 3 — SPLICING
    • Noise inconsistency across image regions (spliced regions have
      different noise profiles from different source images)
    • Lighting/illumination inconsistency via chrominance analysis
    • JPEG ghost / double-compression artifact detection
    • Edge boundary inconsistency at potential splice seams

  TYPE 4 — INPAINTING / OBJECT REMOVAL
    • Texture repetition map (inpainting engines sample nearby textures)
    • Gradient discontinuity at inpainted boundaries
    • Over-smooth region detection (inpainted regions often too smooth)

  + MD5 blocklist: instant match for known-fake hashes

Final output includes:
  - prediction: "authentic" | "forged"
  - forgery_type: "authentic" | "ai_generated" | "copy_move" |
                  "splicing" | "inpainting" | "multiple"
  - confidence score per forgery type
"""

import io
import hashlib
import logging
from typing import Dict, Any, Tuple, List

import cv2
import numpy as np
from PIL import Image, ExifTags

logger = logging.getLogger(__name__)

# ── Known-fake MD5 blocklist (extend from DB/file) ────────────────────────────
KNOWN_FAKE_HASHES: set = set()

# ── Forgery type score thresholds ─────────────────────────────────────────────
# Raised to 0.65 — each type score must be confident before declaring forgery.
# This prevents real images from triggering false positives on weak signals.
FORGERY_THRESHOLD = 0.65


class CVDetector:
    """Stateless — pure OpenCV + Pillow. No model weights needed."""

    def predict(self, image_bytes: bytes) -> dict:
        md5_hash = hashlib.md5(image_bytes).hexdigest()

        # ── Instant blocklist hit ─────────────────────────────────────────────
        if md5_hash in KNOWN_FAKE_HASHES:
            return _build_response(
                forgery_type="ai_generated",
                type_scores={"ai_generated": 1.0, "copy_move": 0.0,
                             "splicing": 0.0, "inpainting": 0.0},
                signals={"hash_blocklist": {"hit": True}},
                md5=md5_hash,
                note="Matched known-fake hash blocklist",
            )

        pil_img = Image.open(io.BytesIO(image_bytes))
        cv_img  = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if cv_img is None:
            raise ValueError("OpenCV could not decode the image.")

        signals: Dict[str, Any] = {}

        # ════════════════════════════════════════════════════════════════════
        #  TYPE 1 — AI_GENERATED signals
        # ════════════════════════════════════════════════════════════════════
        ela_score, signals["ela"]             = _ela(pil_img)
        dct_score, signals["dct_freq"]        = _dct_frequency(cv_img)
        color_score, signals["color_stats"]   = _color_stats(cv_img)
        meta_score, signals["metadata"]       = _metadata(pil_img)

        ai_generated_score = round(
            ela_score   * 0.35 +
            dct_score   * 0.30 +
            color_score * 0.15 +
            meta_score  * 0.20,
            4
        )

        # ════════════════════════════════════════════════════════════════════
        #  TYPE 2 — COPY_MOVE signals
        # ════════════════════════════════════════════════════════════════════
        sift_score,  signals["sift_copy_move"]  = _sift_copy_move(cv_img)
        block_score, signals["block_copy_move"] = _block_copy_move(cv_img)

        copy_move_score = round(
            sift_score  * 0.60 +
            block_score * 0.40,
            4
        )

        # ════════════════════════════════════════════════════════════════════
        #  TYPE 3 — SPLICING signals
        # ════════════════════════════════════════════════════════════════════
        noise_inc_score, signals["noise_inconsistency"] = _noise_inconsistency(cv_img)
        illum_score,     signals["illumination"]        = _illumination_inconsistency(cv_img)
        ghost_score,     signals["jpeg_ghost"]          = _jpeg_ghost(pil_img)
        edge_splice_score, signals["edge_splicing"]     = _edge_splicing(cv_img)

        splicing_score = round(
            noise_inc_score  * 0.35 +
            illum_score      * 0.25 +
            ghost_score      * 0.25 +
            edge_splice_score * 0.15,
            4
        )

        # ════════════════════════════════════════════════════════════════════
        #  TYPE 4 — INPAINTING signals
        # ════════════════════════════════════════════════════════════════════
        tex_rep_score,   signals["texture_repetition"] = _texture_repetition(cv_img)
        smooth_score,    signals["over_smooth"]        = _over_smooth_regions(cv_img)
        grad_disc_score, signals["gradient_disc"]      = _gradient_discontinuity(cv_img)

        inpainting_score = round(
            tex_rep_score   * 0.40 +
            smooth_score    * 0.35 +
            grad_disc_score * 0.25,
            4
        )

        type_scores = {
            "ai_generated": ai_generated_score,
            "copy_move":    copy_move_score,
            "splicing":     splicing_score,
            "inpainting":   inpainting_score,
        }

        return _build_response(
            forgery_type=_determine_forgery_type(type_scores),
            type_scores=type_scores,
            signals=signals,
            md5=md5_hash,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  Response builder + forgery type classifier
# ══════════════════════════════════════════════════════════════════════════════

def _determine_forgery_type(type_scores: dict) -> str:
    """
    Determine the dominant forgery type.
    Rules:
    - Nothing crosses FORGERY_THRESHOLD            → authentic
    - Only one type crosses                        → that type
    - Multiple cross AND top score > second by 0.1 → dominant type wins
    - Multiple cross AND scores are close          → "multiple"
    """
    detected = {k: v for k, v in type_scores.items() if v >= FORGERY_THRESHOLD}
    if not detected:
        return "authentic"
    if len(detected) == 1:
        return max(detected, key=detected.get)
    # Multiple detected — check if one clearly dominates
    sorted_scores = sorted(detected.values(), reverse=True)
    if sorted_scores[0] - sorted_scores[1] >= 0.12:
        return max(detected, key=detected.get)
    return "multiple"


def _build_response(forgery_type: str, type_scores: dict,
                    signals: dict, md5: str, note: str = "") -> dict:
    is_forged   = forgery_type != "authentic"
    top_score   = max(type_scores.values()) if is_forged else (1.0 - max(type_scores.values()))
    prediction  = "forged" if is_forged else "authentic"

    resp = {
        "prediction":    prediction,
        "forgery_type":  forgery_type,
        "confidence":    round(min(max(top_score, 0.0), 1.0), 4),
        "type_scores":   {k: round(v, 4) for k, v in type_scores.items()},
        "signals":       signals,
        "md5":           md5,
        "model":         "CV Traditional Forgery Detector",
        "forgery_type_descriptions": _FORGERY_DESCRIPTIONS,
    }
    if note:
        resp["note"] = note
    return resp


_FORGERY_DESCRIPTIONS = {
    "authentic":    "No forgery indicators detected. Image appears genuine.",
    "ai_generated": "Image appears to be fully AI-generated (diffusion model / GAN). "
                    "Detected via ELA uniformity, DCT frequency, color stats, and metadata.",
    "copy_move":    "Copy-move forgery detected. A region within the image appears to have "
                    "been copied and pasted elsewhere in the same image.",
    "splicing":     "Image splicing detected. Regions from different source images appear "
                    "to have been combined into a single composite image.",
    "inpainting":   "Inpainting / object removal detected. A region appears to have been "
                    "synthetically filled in (object removal or AI inpainting).",
    "multiple":     "Multiple forgery types detected. The image may have been manipulated "
                    "using more than one technique.",
}


# ══════════════════════════════════════════════════════════════════════════════
#  TYPE 1 — AI_GENERATED signals
# ══════════════════════════════════════════════════════════════════════════════

def _ela(pil_img: Image.Image) -> Tuple[float, dict]:
    """Error Level Analysis — AI images have unnaturally uniform residuals."""
    try:
        img_rgb = pil_img.convert("RGB")
        buf = io.BytesIO()
        img_rgb.save(buf, format="JPEG", quality=75)
        buf.seek(0)
        recomp = Image.open(buf).convert("RGB")
        ela = np.abs(
            np.array(img_rgb, dtype=np.float32) -
            np.array(recomp,  dtype=np.float32)
        )
        mean_ela = float(np.mean(ela))
        std_ela  = float(np.std(ela))
        # Real photos shot on camera/phone have std_ela typically 8-25+
        # AI images are very flat: std_ela < 4
        # Heavily compressed JPEGs can also be low but not this low
        if std_ela < 2.0:    score = 0.85
        elif std_ela < 4.0:  score = 0.65
        elif std_ela < 8.0:  score = 0.40
        elif std_ela < 15.0: score = 0.20
        else:                score = 0.08
        return score, {"mean": round(mean_ela, 3), "std": round(std_ela, 3)}
    except Exception as e:
        return 0.5, {"error": str(e)}


def _dct_frequency(cv_img: np.ndarray) -> Tuple[float, dict]:
    """DCT high-freq energy ratio — AI images are over-smooth."""
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w, bs = gray.shape[0], gray.shape[1], 8
    ratios = []
    for y in range(0, h - bs, bs):
        for x in range(0, w - bs, bs):
            dct   = cv2.dct(gray[y:y+bs, x:x+bs])
            total = float(np.sum(dct ** 2)) + 1e-9
            hf    = float(np.sum(dct[4:, 4:] ** 2))
            ratios.append(hf / total)
    if not ratios:
        return 0.5, {}
    mean_hf = float(np.mean(ratios))
    # Real uncompressed images: mean_hf ~0.08-0.20+
    # AI diffusion images: mean_hf ~0.01-0.04 (over-smoothed)
    # Heavily compressed real photos: can be ~0.03-0.06 — be careful
    if mean_hf < 0.015:  score = 0.85
    elif mean_hf < 0.03: score = 0.60
    elif mean_hf < 0.05: score = 0.35
    elif mean_hf < 0.08: score = 0.18
    else:                score = 0.05
    return score, {"mean_highfreq_ratio": round(mean_hf, 5)}


def _color_stats(cv_img: np.ndarray) -> Tuple[float, dict]:
    """Saturation + histogram entropy — AI images have vivid uniform palettes."""
    hsv      = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV).astype(np.float32)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    std_sat  = float(np.std(hsv[:, :, 1]))
    # Be conservative — many real holiday/nature photos are vivid too
    # Only flag very extreme saturation + extreme uniformity together
    if mean_sat > 150 and std_sat < 40:   sat_s = 0.75
    elif mean_sat > 130 and std_sat < 50: sat_s = 0.50
    elif mean_sat > 110:                  sat_s = 0.30
    else:                                 sat_s = 0.12
    entropy_vals = []
    for ch in range(3):
        hist = cv2.calcHist([cv_img], [ch], None, [256], [0, 256]).flatten()
        hist /= (hist.sum() + 1e-6)
        entropy_vals.append(-float(np.sum(hist * np.log2(hist + 1e-9))))
    ent_s = max(0.0, 1.0 - (float(np.mean(entropy_vals)) / 8.0))
    return round((sat_s + ent_s) / 2.0, 4), {
        "mean_saturation": round(mean_sat, 2),
        "std_saturation":  round(std_sat, 2),
        "mean_entropy":    round(float(np.mean(entropy_vals)), 3),
    }


def _metadata(pil_img: Image.Image) -> Tuple[float, dict]:
    """EXIF inspection — missing camera data or AI software tags."""
    detail, suspicious = {}, 0
    AI_TAGS = ["stable diffusion","midjourney","dall-e","dalle","firefly","canva ai",
               "invoke ai","comfyui","automatic1111","novelai","flux","ideogram","kling"]
    try:
        exif_data = pil_img._getexif()  # type: ignore
        if exif_data is None:
            detail["exif"] = "absent"; suspicious += 3
        else:
            readable = {ExifTags.TAGS.get(k, k): v for k, v in exif_data.items() if k in ExifTags.TAGS}
            if "Make" not in readable and "Model" not in readable:
                suspicious += 2; detail["camera"] = "missing"
            if "DateTimeOriginal" not in readable:
                suspicious += 1
            combined = " ".join(str(readable.get(f,"")) for f in
                ["Software","ImageDescription","UserComment","Make","Model"]).lower()
            for kw in AI_TAGS:
                if kw in combined:
                    suspicious += 6; detail["ai_software"] = kw; break
        if pil_img.format == "PNG":
            png_info = pil_img.info or {}
            if "parameters" in png_info:
                suspicious += 6; detail["sd_params"] = "present"
            for v in png_info.values():
                if any(kw in str(v).lower() for kw in AI_TAGS):
                    suspicious += 4; detail["ai_in_png"] = True; break
    except Exception as e:
        detail["error"] = str(e); suspicious += 2
    return round(min(suspicious / 8.0, 1.0), 4), {"suspicious_signals": suspicious, **detail}


# ══════════════════════════════════════════════════════════════════════════════
#  TYPE 2 — COPY_MOVE signals
# ══════════════════════════════════════════════════════════════════════════════

def _sift_copy_move(cv_img: np.ndarray) -> Tuple[float, dict]:
    """
    SIFT keypoint matching with RANSAC.
    Copy-move forged regions produce clusters of matching keypoints
    with a consistent geometric transform between them.
    """
    try:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(nfeatures=500)
        kps, descs = sift.detectAndCompute(gray, None)

        if descs is None or len(kps) < 10:
            return 0.0, {"keypoints": len(kps) if kps else 0, "matches": 0}

        # Match descriptors against themselves (excluding trivial self-match)
        index_params = dict(algorithm=1, trees=5)      # FLANN KD-tree
        search_params = dict(checks=50)
        flann   = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(descs, descs, k=3)

        # Keep matches where 2nd-best != same point (Lowe ratio test)
        good = []
        for m_list in matches:
            for i in range(len(m_list) - 1):
                m, n = m_list[i], m_list[i + 1]
                if m.queryIdx == m.trainIdx:
                    continue
                if m.distance < 0.70 * n.distance:
                    pt1 = kps[m.queryIdx].pt
                    pt2 = kps[m.trainIdx].pt
                    dist = np.sqrt((pt1[0]-pt2[0])**2 + (pt1[1]-pt2[1])**2)
                    if dist > 20:   # ignore nearly co-located matches
                        good.append(m)
                    break

        if len(good) < 4:
            return 0.05, {"keypoints": len(kps), "good_matches": len(good)}

        # RANSAC homography to filter geometric outliers
        src_pts = np.float32([kps[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kps[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        inliers = int(mask.sum()) if mask is not None else 0

        # Score based on inlier count
        if inliers >= 20:   score = 0.90
        elif inliers >= 10: score = 0.75
        elif inliers >= 6:  score = 0.55
        elif inliers >= 3:  score = 0.35
        else:               score = 0.10

        return score, {"keypoints": len(kps), "good_matches": len(good), "ransac_inliers": inliers}

    except Exception as e:
        logger.warning(f"SIFT copy-move error: {e}")
        return 0.0, {"error": str(e)}


def _block_copy_move(cv_img: np.ndarray) -> Tuple[float, dict]:
    """
    DCT-based block matching.
    Divides image into overlapping blocks, computes DCT of each,
    sorts by DCT coefficients, and flags blocks that are too similar.
    """
    gray  = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w  = gray.shape
    bs    = 16
    step  = 8          # overlapping blocks
    blocks: List[Tuple[np.ndarray, Tuple[int, int]]] = []

    for y in range(0, h - bs, step):
        for x in range(0, w - bs, step):
            block = gray[y:y+bs, x:x+bs]
            dct   = cv2.dct(block).flatten()[:32]   # keep first 32 coeffs
            blocks.append((dct, (y, x)))

    if len(blocks) < 2:
        return 0.0, {"blocks": 0}

    # Sort by DCT coefficients, compare neighbours (sorted order = similar blocks are adjacent)
    blocks.sort(key=lambda b: b[0].tolist())
    match_count = 0

    for i in range(len(blocks) - 1):
        d1, p1 = blocks[i]
        d2, p2 = blocks[i + 1]
        dist_feat = float(np.linalg.norm(d1 - d2))
        dist_pos  = float(np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2))
        # Tightened: feature distance < 120 (was 500) to reduce false positives
        # on naturally similar textures (uniform walls, sky, grass)
        if dist_feat < 120 and dist_pos > bs * 3:
            match_count += 1

    ratio = match_count / max(len(blocks), 1)

    if ratio > 0.05:    score = 0.85
    elif ratio > 0.025: score = 0.65
    elif ratio > 0.01:  score = 0.40
    elif ratio > 0.003: score = 0.20
    else:               score = 0.05

    return score, {"blocks_checked": len(blocks), "matching_pairs": match_count,
                   "match_ratio": round(ratio, 4)}


# ══════════════════════════════════════════════════════════════════════════════
#  TYPE 3 — SPLICING signals
# ══════════════════════════════════════════════════════════════════════════════

def _noise_inconsistency(cv_img: np.ndarray) -> Tuple[float, dict]:
    """
    Spliced regions from different source images have different noise profiles.
    We divide the image into quadrants and compare their noise std-devs.
    High variance between quadrant noise levels → likely spliced.
    """
    gray    = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    noise   = gray - blurred

    h, w  = noise.shape
    hh, hw = h // 2, w // 2
    # 4 quadrants + centre crop
    regions = [
        noise[:hh,    :hw],
        noise[:hh,    hw:],
        noise[hh:,    :hw],
        noise[hh:,    hw:],
        noise[hh//2:hh+hh//2, hw//2:hw+hw//2],
    ]
    stds = [float(np.std(r)) for r in regions if r.size > 0]
    if len(stds) < 2:
        return 0.5, {}
    cv_noise = float(np.std(stds)) / (float(np.mean(stds)) + 1e-6)

    # IMPORTANT: real photos NATURALLY have varied noise across regions
    # (sky is smooth, grass is noisy). High CV is NORMAL for real photos.
    # Splicing shows EXTREME inconsistency — very different noise levels in adjacent regions.
    # We also look for LOW cv (too uniform = AI), not just high cv.
    if cv_noise > 1.2:    score = 0.75   # extreme = likely spliced
    elif cv_noise > 0.80: score = 0.45   # elevated but could be natural scene
    elif cv_noise > 0.45: score = 0.20   # normal range for real photos
    else:                 score = 0.10   # very uniform = slightly suspicious but not splicing

    return score, {"region_noise_stds": [round(s, 3) for s in stds],
                   "noise_cv": round(cv_noise, 4)}


def _illumination_inconsistency(cv_img: np.ndarray) -> Tuple[float, dict]:
    """
    Spliced images often combine regions with different lighting.
    We analyse the chrominance (Cb/Cr) channel variance across regions.
    Real photos have smoothly varying illumination.
    """
    ycrcb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    cr    = ycrcb[:, :, 1]
    cb    = ycrcb[:, :, 2]

    h, w  = cr.shape
    block = max(h // 4, 32)
    region_means_cr, region_means_cb = [], []

    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            region_means_cr.append(float(np.mean(cr[y:y+block, x:x+block])))
            region_means_cb.append(float(np.mean(cb[y:y+block, x:x+block])))

    if not region_means_cr:
        return 0.5, {}

    cv_cr = float(np.std(region_means_cr)) / (float(np.mean(region_means_cr)) + 1e-6)
    cv_cb = float(np.std(region_means_cb)) / (float(np.mean(region_means_cb)) + 1e-6)
    combined_cv = (cv_cr + cv_cb) / 2.0

    # Real photos with varied scenes (indoor+outdoor, skin+sky) have high chrominance CV
    # Only flag very extreme values — spliced images combine incompatible lighting sources
    if combined_cv > 0.20:    score = 0.75
    elif combined_cv > 0.12:  score = 0.45
    elif combined_cv > 0.06:  score = 0.20
    else:                     score = 0.08

    return score, {"chrominance_cv_cr": round(cv_cr, 4), "chrominance_cv_cb": round(cv_cb, 4)}


def _jpeg_ghost(pil_img: Image.Image) -> Tuple[float, dict]:
    """
    JPEG Ghost detection.
    If a region was spliced from a differently-compressed image, re-compressing
    at multiple quality levels reveals ghosts — regions with anomalously low
    residual at the source quality.
    """
    try:
        img_rgb = pil_img.convert("RGB")
        orig    = np.array(img_rgb, dtype=np.float32)
        ghost_scores = []

        for q in [50, 65, 80, 90]:
            buf = io.BytesIO()
            img_rgb.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            recomp  = np.array(Image.open(buf).convert("RGB"), dtype=np.float32)
            residual = np.abs(orig - recomp)

            # Check if any 64x64 block has anomalously low residual compared to neighbours
            h, w = residual.shape[:2]
            bs   = 64
            block_means = []
            for y in range(0, h - bs, bs):
                for x in range(0, w - bs, bs):
                    block_means.append(float(np.mean(residual[y:y+bs, x:x+bs])))

            if block_means:
                global_mean = float(np.mean(block_means))
                global_std  = float(np.std(block_means))
                # Ghost = blocks that are statistical outliers (very low residual)
                # Use stricter 2.5 std to avoid false positives on normal block variance
                ghost_blocks = sum(1 for m in block_means if m < global_mean - 2.5 * global_std)
                ghost_scores.append(ghost_blocks / max(len(block_means), 1))

        if not ghost_scores:
            return 0.5, {}

        max_ghost = float(max(ghost_scores))

        if max_ghost > 0.20:   score = 0.80
        elif max_ghost > 0.12: score = 0.55
        elif max_ghost > 0.06: score = 0.28
        else:                  score = 0.08

        return score, {"max_ghost_ratio": round(max_ghost, 4),
                       "ghost_per_quality": [round(g, 4) for g in ghost_scores]}
    except Exception as e:
        return 0.5, {"error": str(e)}


def _edge_splicing(cv_img: np.ndarray) -> Tuple[float, dict]:
    """
    Detect unnatural edge boundaries that could indicate a splice seam.
    Spliced images often have abrupt, unnaturally straight or curved edge
    boundaries where the pasted region meets the background.
    """
    gray   = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    edges  = cv2.Canny(gray, 30, 100)
    lines  = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80,
                              minLineLength=60, maxLineGap=10)

    if lines is None:
        return 0.10, {"suspicious_lines": 0}

    num_lines = len(lines)
    # Very long, perfectly straight lines across the image are suspect
    h, w    = gray.shape
    diag    = np.sqrt(h**2 + w**2)
    long_lines = 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
        if length > diag * 0.35:
            long_lines += 1

    long_ratio = long_lines / max(num_lines, 1)

    # Real photos of buildings, roads, horizons naturally have many long straight lines
    # Only flag very extreme long-line dominance
    if long_ratio > 0.55:   score = 0.70
    elif long_ratio > 0.35: score = 0.40
    elif long_ratio > 0.15: score = 0.18
    else:                   score = 0.06

    return score, {"total_lines": num_lines, "long_suspicious_lines": long_lines,
                   "long_ratio": round(long_ratio, 4)}


# ══════════════════════════════════════════════════════════════════════════════
#  TYPE 4 — INPAINTING / OBJECT REMOVAL signals
# ══════════════════════════════════════════════════════════════════════════════

def _texture_repetition(cv_img: np.ndarray) -> Tuple[float, dict]:
    """
    Inpainting engines fill regions by sampling nearby textures.
    This creates repeating texture patches that shouldn't naturally exist.
    We use a finer-grained perceptual block hash to detect this.
    """
    gray  = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    h, w  = gray.shape
    bs    = 24
    step  = 12   # overlapping for better coverage
    hashes: Dict[bytes, int] = {}
    total = 0

    for y in range(0, h - bs, step):
        for x in range(0, w - bs, step):
            patch = gray[y:y+bs, x:x+bs]
            small = cv2.resize(patch, (8, 8), interpolation=cv2.INTER_AREA)
            mean  = float(np.mean(small))
            bits  = (small > mean).astype(np.uint8).tobytes()
            hashes[bits] = hashes.get(bits, 0) + 1
            total += 1

    if total == 0:
        return 0.0, {}

    dup_blocks = sum(v - 1 for v in hashes.values() if v > 1)
    dup_ratio  = dup_blocks / total

    # CRITICAL: overlapping blocks (step=12, size=24) by design share pixels,
    # so many will hash similarly. Need much higher thresholds.
    # Genuine inpainting repetition would show extreme rates.
    if dup_ratio > 0.55:    score = 0.85
    elif dup_ratio > 0.38:  score = 0.65
    elif dup_ratio > 0.25:  score = 0.40
    elif dup_ratio > 0.15:  score = 0.18
    else:                   score = 0.05

    return score, {"total_blocks": total, "duplicate_blocks": dup_blocks,
                   "duplicate_ratio": round(dup_ratio, 4)}


def _over_smooth_regions(cv_img: np.ndarray) -> Tuple[float, dict]:
    """
    Inpainted regions are often over-smooth compared to natural texture.
    We compute local Laplacian variance (sharpness proxy) across blocks.
    Blocks with very low variance are suspiciously smooth.
    """
    gray  = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap   = cv2.Laplacian(gray, cv2.CV_32F)
    h, w  = gray.shape
    bs    = 32
    local_vars = []

    for y in range(0, h - bs, bs):
        for x in range(0, w - bs, bs):
            lv = float(np.var(lap[y:y+bs, x:x+bs]))
            local_vars.append(lv)

    if not local_vars:
        return 0.5, {}

    mean_var = float(np.mean(local_vars))
    std_var  = float(np.std(local_vars))

    # Real photos always have smooth regions (sky, walls, skin).
    # The threshold v < 5.0 is far too low — most real image blocks will qualify.
    # Inpainting shows a distinctly isolated smooth patch amid sharp surroundings.
    # Raise the Laplacian variance threshold and smooth_ratio cutoffs significantly.
    threshold   = max(mean_var - 2.5 * std_var, 0)
    smooth_cnt  = sum(1 for v in local_vars if v < threshold and v < 2.0)
    smooth_ratio = smooth_cnt / max(len(local_vars), 1)

    if smooth_ratio > 0.15:    score = 0.75
    elif smooth_ratio > 0.08:  score = 0.50
    elif smooth_ratio > 0.03:  score = 0.25
    else:                      score = 0.08

    return score, {"total_blocks": len(local_vars), "smooth_blocks": smooth_cnt,
                   "smooth_ratio": round(smooth_ratio, 4), "mean_sharpness": round(mean_var, 3)}


def _gradient_discontinuity(cv_img: np.ndarray) -> Tuple[float, dict]:
    """
    Inpainted region boundaries sometimes create gradient discontinuities —
    abrupt changes in the gradient field that aren't present in natural images.
    We detect this by looking at gradient magnitude std across local regions.
    """
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx   = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy   = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag  = np.sqrt(gx**2 + gy**2)

    h, w  = mag.shape
    bs    = 32
    local_stds = []

    for y in range(0, h - bs, bs):
        for x in range(0, w - bs, bs):
            local_stds.append(float(np.std(mag[y:y+bs, x:x+bs])))

    if not local_stds:
        return 0.5, {}

    mean_std = float(np.mean(local_stds))
    cv_std   = float(np.std(local_stds)) / (mean_std + 1e-6)

    # Natural scenes have very high gradient CV (smooth sky next to sharp trees).
    # Only extreme outliers suggest inpainting boundary artifacts.
    if cv_std > 3.5:    score = 0.75
    elif cv_std > 2.5:  score = 0.50
    elif cv_std > 1.8:  score = 0.25
    else:               score = 0.08

    return score, {"gradient_cv": round(cv_std, 4), "mean_gradient_std": round(mean_std, 3)}