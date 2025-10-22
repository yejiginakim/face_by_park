# reco_overlay.py
import os, glob, unicodedata, random
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import cv2

ALLOWED_EXTS = (".png",".jpg",".jpeg",".webp",".avif",".PNG",".JPG",".JPEG",".WEBP",".AVIF")

# ---------- 합성 유틸 ----------
def remove_white_to_alpha(bgra, thr=240):
    if bgra.ndim == 3 and bgra.shape[2] == 3:
        bgra = cv2.cvtColor(bgra, cv2.COLOR_BGR2BGRA)
    b, g, r, *rest = cv2.split(bgra) if bgra.shape[2] == 4 else (*cv2.split(bgra), None)
    a = np.full(b.shape, 255, dtype=np.uint8) if (len(rest) == 0 or rest[0] is None) else rest[0]
    mask = (r > thr) & (g > thr) & (b > thr)
    a = np.where(mask, 0, a)
    return cv2.merge([b, g, r, a])

def trim_transparent(bgra, pad=8):
    if bgra.shape[2] == 3:
        return bgra
    a = bgra[:, :, 3]
    ys, xs = np.where(a > 0)
    if len(xs) == 0:
        return bgra
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, bgra.shape[1]-1)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, bgra.shape[0]-1)
    return bgra[y0:y1+1, x0:x1+1]

def soften_lens_tint(bgra, alpha_ratio=0.65):
    """
    렌즈 영역(어두운 영역)에 투명도 조정.
    alpha_ratio=1.0 → 원래 불투명 / 0.5 → 반투명
    """
    if bgra.shape[2] != 4:
        bgra = cv2.cvtColor(bgra, cv2.COLOR_BGR2BGRA)

    b, g, r, a = cv2.split(bgra)
    gray = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2GRAY)
    # 렌즈 후보: 어두운 부분 (임계값은 필요에 따라 조절)
    lens_mask = gray < 120
    a = np.where(lens_mask, (a * alpha_ratio).astype(np.uint8), a)
    return cv2.merge([b, g, r, a])


def overlay_rgba(bg_bgr, fg_bgra, x, y):
    if fg_bgra.shape[2] == 3:
        fg_bgra = cv2.cvtColor(fg_bgra, cv2.COLOR_BGR2BGRA)
    h, w = fg_bgra.shape[:2]
    H, W = bg_bgr.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x+w, W), min(y+h, H)
    if x0 >= x1 or y0 >= y1:
        return bg_bgr
    fg_crop = fg_bgra[y0 - y : y1 - y, x0 - x : x1 - x]
    bg_crop = bg_bgr[y0:y1, x0:x1]
    alpha = (fg_crop[:, :, 3:4] / 255.0)
    fg_rgb = fg_crop[:, :, :3]
    out = (fg_rgb * alpha + bg_crop * (1 - alpha)).astype(np.uint8)
    bg_bgr[y0:y1, x0:x1] = out
    return bg_bgr

def crop_black_borders(bgr, thr: int = 3):
    """검은 테두리를 자동으로 잘라냄"""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = g > thr
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return bgr
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return bgr[y0:y1+1, x0:x1+1]

# ---------- 파일 매칭 유틸 ----------
def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", (s or "").strip())

def index_frame_files(base_dir: str):
    idx_exact, idx_lower = {}, {}
    for fp in glob.glob(os.path.join(base_dir, "**", "*"), recursive=True):
        if not os.path.isfile(fp):
            continue
        if not fp.lower().endswith(tuple(e.lower() for e in ALLOWED_EXTS)):
            continue
        name = os.path.splitext(os.path.basename(fp))[0]
        key = _nfc(name)
        idx_exact.setdefault(key, fp)
        idx_lower.setdefault(key.lower(), fp)
    return idx_exact, idx_lower

def match_by_product_id(pid: str, idx_exact, idx_lower):
    pid = _nfc(pid or "")
    if not pid:
        return None
    if pid in idx_exact:
        return idx_exact[pid]
    if pid.lower() in idx_lower:
        return idx_lower[pid.lower()]
    if "_" in pid:
        base = pid.split("_", 1)[0]
        if base in idx_exact:
            return idx_exact[base]
        if base.lower() in idx_lower:
            return idx_lower[base.lower()]
    for k, path in idx_exact.items():
        if k.lower().startswith(pid.lower()):
            return path
    return None

# ---------- 규칙/카탈로그 ----------
FRAME_RULES_ORDERED = {
    "Oval":   ["trapezoid","rectangular"],
    "Round":  ["rectangular"],
    "Square": ["round","aviator"],
    "Oblong": ["rectangular","trapezoid"],
    "Heart":  ["cat_eye","round","cat-eye"],
}

def load_catalog(excel_path: str) -> pd.DataFrame:
    df = pd.read_excel(excel_path)
    need_cols = ["product_id","brand","shape","purpose","sex","lens_mm","bridge_mm","total_mm"]
    missing = [c for c in need_cols if c not in df.columns]
    if missing:
        raise ValueError(f"엑셀 필수 컬럼 누락: {missing}")
    df["shape"]   = df["shape"].astype(str).str.strip().str.lower().str.replace("-", "_", regex=False)
    df["purpose"] = df["purpose"].astype(str).str.strip().str.lower()
    df["sex"]     = df["sex"].astype(str).str.strip().str.lower()
    for c in ["lens_mm","bridge_mm","total_mm"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def filter_candidates(df: pd.DataFrame, pred_label: str, genders: List[str], kinds: List[str]) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    if genders:
        gl = [g.lower() for g in genders]
        mask &= df["sex"].isin(gl) | (df["sex"] == "unisex")
    if kinds:
        kl = [k.lower() for k in kinds]
        mask &= df["purpose"].isin(kl)
    cand = df[mask].copy()
    ok_shapes = FRAME_RULES_ORDERED.get(pred_label, [])
    if kinds and ("sports" in [k.lower() for k in kinds]) and ("shield" not in ok_shapes):
        if pred_label in ("Oval","Round","Oblong"):
            ok_shapes = (ok_shapes + ["shield"])[:2]
    if ok_shapes:
        cand = cand[cand["shape"].isin(set(ok_shapes))]
    return cand

# ---------- 합성 메인 ----------
def compose_from_catalog(
    pil_image,                    # PIL.Image (업로드 얼굴)
    pred_label: str,              # 모델 예측 라벨
    excel_path: str,              # 엑셀 경로
    frame_dir: str,               # 프레임 폴더
    genders: List[str],
    kinds: List[str],
    cheek_mm: float = 150.0,      # 얼굴 폭(mm) 옵션
    dx: int = 0, dy: int = 0, scale_mult: float = 1.0,
    rng_seed: Optional[int] = None,
    left_eye: Optional[Tuple[float, float]] = None,   # 눈 좌표(옵션)
    right_eye: Optional[Tuple[float, float]] = None,  # 눈 좌표(옵션)
):
    if rng_seed is not None:
        random.seed(rng_seed)

    df = load_catalog(excel_path)
    cand = filter_candidates(df, pred_label, genders, kinds)
    if len(cand) == 0:
        raise RuntimeError("조건(성별/분류/얼굴형)에 맞는 프레임을 찾지 못했습니다.")

    idx_exact, idx_lower = index_frame_files(frame_dir)
    cand["__img_path__"] = cand["product_id"].astype(str).map(
        lambda x: match_by_product_id(x, idx_exact, idx_lower)
    )
    cand2 = cand[~cand["__img_path__"].isna()].copy()
    if len(cand2) == 0:
        raise RuntimeError("후보는 있으나 프레임 폴더에서 일치하는 파일을 찾지 못했습니다.")

    row = cand2.sample(1, random_state=random.randint(0, 10_000)).iloc[0]
    img_path = row["__img_path__"]
    A, DBL, TOTAL = float(row["lens_mm"]), float(row["bridge_mm"]), float(row["total_mm"])

    # PIL → BGR
    bg = np.array(pil_image)[:, :, ::-1].copy()

    fg = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if fg is None:
        raise RuntimeError(f"프레임 이미지를 읽을 수 없습니다: {img_path}")
    fg = remove_white_to_alpha(fg, thr=240)
    fg = trim_transparent(fg, pad=8)

    h_bg, w_bg = bg.shape[:2]
    h_fg, w_fg = fg.shape[:2]

    if cheek_mm and cheek_mm > 0:
        mm_per_px = cheek_mm / max(w_bg, 1e-6)
        target_total_px = TOTAL / max(mm_per_px, 1e-6)
    else:
        target_total_px = 0.8 * w_bg

    min_w = 0.6 * w_bg
    max_w = 0.95 * w_bg
    target_total_px = float(np.clip(target_total_px, min_w, max_w))

    scale = (target_total_px / max(w_fg, 1)) * float(scale_mult)
    scale = float(np.clip(scale, 0.35, 2.2))

    new_size = (max(1, int(w_fg * scale)), max(1, int(h_fg * scale)))
    fg_scaled = cv2.resize(fg, new_size, interpolation=cv2.INTER_LINEAR)

    # 위치 계산: 눈 좌표가 있으면 그걸 기준, 없으면 기존 앵커
    if left_eye and right_eye:
        eye_cx = (left_eye[0] + right_eye[0]) / 2.0
        eye_cy = (left_eye[1] + right_eye[1]) / 2.0
        vx, vy = 0.50, 0.60  # 필요시 0.55~0.65로 미세조정
        gx = int(eye_cx - fg_scaled.shape[1] * vx) + dx
        gy = int(eye_cy - fg_scaled.shape[0] * vy) + dy
    else:
        gx = int(w_bg * 0.5 - fg_scaled.shape[1] * 0.5) + dx
        gy = int(h_bg * 0.45 - fg_scaled.shape[0] * 0.5) + dy

    # 가장자리 여백 후 합성 → 자동 크롭
    margin_x, margin_y = 300, 150
    bg_expanded = cv2.copyMakeBorder(
        bg, margin_y, margin_y, margin_x, margin_x,
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    gx_expanded, gy_expanded = gx + margin_x, gy + margin_y
    out = overlay_rgba(bg_expanded, fg_scaled, gx_expanded, gy_expanded)
    out = crop_black_borders(out)

    meta = {
        "brand": str(row.get("brand", "")),
        "product_id": str(row.get("product_id", "")),
        "shape": str(row.get("shape", "")),
        "img_path": img_path,
        "A": A, "DBL": DBL, "TOTAL": TOTAL
    }
    return out, meta
