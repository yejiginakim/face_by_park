# app.py
# -*- coding: utf-8 -*-
# 얼굴형 Top-2 예측 → 선글라스 Top-10 추천 → product_id.png 오버레이 (Streamlit)

import os, math
import numpy as np
import pandas as pd
from urllib.parse import urlparse
from math import atan2, degrees

import streamlit as st
import torch
from PIL import Image

# OpenCV / MediaPipe (가상 착용용)
import cv2
import mediapipe as mp

from reco_overlay import compose_from_catalog  # ★ 추가

# 파이프라인 모듈 (같은 폴더의 face_glasses_pipeline.py)
from face_glasses_pipeline import (
    build_model, load_state_dict_flexible, predict_one, recommend_sunglasses,
    read_products_table, CLASSES
)

# ======================
# 기본 설정
# ======================
st.set_page_config(page_title="얼굴형 맞춤 선글라스 추천", layout="wide")
st.title("🕶 얼굴형 기반 선글라스 추천 시스템")

# 경로(필요에 맞게 수정)
DEFAULT_CKPT = "./runs/b3/best.pth"
DEFAULT_CSV  = "./sunglasses.csv"
PNG_DIR      = "./png"  # product_id.png들이 있는 폴더

# ======================
# 유틸: URL/이미지 안전 처리
# ======================
def safe_url(u):
    if u is None:
        return None
    if isinstance(u, float) and math.isnan(u):
        return None
    u = str(u).strip()
    if not u:
        return None
    if u.startswith("//"):
        u = "https:" + u
    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https"):
        return None
    return u

def is_image_link(url: str) -> bool:
    if not isinstance(url, str):
        return False
    u = url.lower()
    return any(u.endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".webp", ".gif"])

# ======================
# 유틸: 얼굴 랜드마크 → 오버레이
# ======================
mp_face = mp.solutions.face_mesh
LEFT_EYE_IDX  = [33, 133]    # 좌안 외측/내측
RIGHT_EYE_IDX = [362, 263]   # 우안 외측/내측

def eye_centers_from_mesh(landmarks, w, h):
    lx = np.mean([landmarks[i].x for i in LEFT_EYE_IDX]) * w
    ly = np.mean([landmarks[i].y for i in LEFT_EYE_IDX]) * h
    rx = np.mean([landmarks[i].x for i in RIGHT_EYE_IDX]) * w
    ry = np.mean([landmarks[i].y for i in RIGHT_EYE_IDX]) * h
    return (lx, ly), (rx, ry)

def detect_eyes_cv2pil(pil_img):
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    with mp_face.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=False) as fm:
        res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None, None, (w, h)
    lms = res.multi_face_landmarks[0].landmark
    (lx, ly), (rx, ry) = eye_centers_from_mesh(lms, w, h)
    return (lx, ly), (rx, ry), (w, h)

def overlay_png(base_pil, png_pil, center_xy, angle_deg, scale):
    base = base_pil.convert("RGBA")
    w, h = png_pil.size
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    png_rs = png_pil.resize((new_w, new_h), resample=Image.LANCZOS)
    png_rot = png_rs.rotate(angle_deg, resample=Image.BICUBIC, expand=True)
    bx, by = center_xy
    x = int(bx - png_rot.width / 2)
    y = int(by - png_rot.height / 2)
    canvas = Image.new("RGBA", base.size, (0, 0, 0, 0))
    canvas.paste(png_rot, (x, y), png_rot)
    out = Image.alpha_composite(base, canvas).convert("RGB")
    return out

def find_product_png(product_id: str):
    if not isinstance(product_id, str):
        return None
    cands = [
        f"{product_id}.png",
        f"{product_id}.PNG",
        f"{product_id.replace(' ','_')}.png",
        f"{product_id.replace(' ','_')}.PNG",
        f"{product_id.replace('/','_').replace(':','-')}.png",
        f"{product_id.replace('/','_').replace(':','-')}.PNG",
    ]
    for name in cands:
        p = os.path.join(PNG_DIR, name)
        if os.path.exists(p):
            return p
    return None

def trim_transparent(png_rgba: Image.Image) -> Image.Image:
    """알파 채널 기준으로 투명 여백을 제거"""
    if png_rgba.mode != "RGBA":
        png_rgba = png_rgba.convert("RGBA")
    alpha = png_rgba.split()[-1]
    bbox = alpha.getbbox()
    if bbox:
        return png_rgba.crop(bbox)
    return png_rgba


# ======================
# 캐시
# ======================
@st.cache_resource
def load_model_ckpt(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    class_names = ckpt.get("class_names", CLASSES)
    img_size = ckpt.get("img_size", 224)
    model = build_model(num_classes=len(class_names), pretrained=False)
    load_state_dict_flexible(model, ckpt_path)
    model.eval()
    return model, class_names, img_size

@st.cache_data
def load_products_table(csv_path: str):
    # face_glasses_pipeline.py의 자동 매핑/엑셀 지원 활용
    df = read_products_table(csv_path)
    return df

# ======================
# 사이드바 설정
# ======================

# 사이드바 설정 맨 위 or 아래 적당한 곳에 추가
# 🔎 표시 모드 (중복 방지)
view_mode = st.sidebar.radio(
    "표시 모드",
    ["🧩 자동 합성(엑셀+프레임 폴더)", "😎 가상 착용(PNG)", "둘 다"],
    index=2
)

st.sidebar.header("⚙️ 설정")
ckpt_path = st.sidebar.text_input("모델 체크포인트 경로", value=DEFAULT_CKPT)
csv_path  = st.sidebar.text_input("추천용 CSV/Excel 경로", value=DEFAULT_CSV)
topn_pred = st.sidebar.slider("예측 Top-N", 1, 3, 2)
topk_rec  = st.sidebar.slider("추천 Top-K", 5, 20, 10, 1)

# 썸네일/결과 크기 옵션
thumb_w   = st.sidebar.slider("미리보기 썸네일 가로(px)", 80, 320, 140, 10)
thumb_cols = st.sidebar.slider("미리보기 가로 열 개수", 3, 8, 5, 1)
result_w  = st.sidebar.slider("합성 결과 표시 너비(px)", 360, 1024, 720, 10)


# --- 카탈로그/프레임 합성용 설정 ---
excel_overlay_path = st.sidebar.text_input("엑셀(카탈로그) 경로", value="sunglass_df_test.xlsx")
frame_dir = st.sidebar.text_input("프레임 이미지 폴더", value="./frame")

use_gender = st.sidebar.multiselect("성별(필터)", ["female", "male", "unisex"])
use_kind   = st.sidebar.multiselect("분류(필터)", ["fashion", "sports"])

dx = st.sidebar.slider("합성: 수평 오프셋(px)", -200, 200, 0)
dy = st.sidebar.slider("합성: 수직 오프셋(px)", -200, 200, 0)
scale_mult = st.sidebar.slider("합성: 스케일 보정(배)", 0.8, 1.2, 1.0)
cheek_mm = st.sidebar.number_input("합성: 얼굴 폭(mm, 옵션)", min_value=0.0, value=150.0, step=0.5)


# 모델/데이터 로드
try:
    model, class_names, img_size = load_model_ckpt(ckpt_path)
    st.sidebar.success("모델 로드 완료")
except Exception as e:
    st.sidebar.error(f"모델 로드 실패: {e}")

try:
    products_df = load_products_table(csv_path)
    st.sidebar.success("추천 데이터 로드 완료")
except Exception as e:
    products_df = None
    st.sidebar.error(f"추천 데이터 로드 실패: {e}")

# ======================
# 메인 UI
# ======================
uploaded_file = st.file_uploader("얼굴 이미지를 업로드하세요", type=["jpg", "jpeg", "png"])

if uploaded_file:
    face_img = Image.open(uploaded_file).convert("RGB")
    st.image(face_img, caption="업로드한 얼굴 이미지", use_container_width=True)

    with st.spinner("얼굴형 분석 중..."):
        preds = predict_one(
            model, uploaded_file, img_size, class_names,
            device=torch.device("cpu"), topn=topn_pred
        )

    st.subheader("📊 얼굴형 예측 결과")
    for i, (label, prob) in enumerate(preds, start=1):
        st.write(f"**Top-{i}: {label}** ({prob*100:.2f}%)")

    if products_df is None:
        st.stop()

    st.markdown("## 🕶 추천 선글라스 리스트 + 이미지")

    # 얼굴형 선택(Top-N 중 하나)
    shape_choice = st.selectbox(
        "추천을 볼 얼굴형 선택", options=[lbl for lbl, _ in preds],
        index=0
    )
    # ★ 추천표 계산 + 화면 표시 + 세션 저장
    recs = recommend_sunglasses(shape_choice, csv_path, topk=topk_rec)
    st.dataframe(recs, use_container_width=True)
    st.session_state["recs"] = recs

    # ==========================================
    # 🖼️ 이미지 미리보기 (썸네일 작게)
    # ==========================================
    if "source_url" in recs.columns:
        st.markdown("**🖼️ 이미지 미리보기**")

        # 썸네일 관련 슬라이더 (필요하면 사이드바로 옮겨도 됨)
        thumb_w = st.slider("썸네일 크기(px)", 80, 300, 140, 10)
        thumb_cols = st.slider("한 줄에 표시할 이미지 개수", 3, 8, 5, 1)

        cols = st.columns(thumb_cols, gap="small")
        for i, (_, row) in enumerate(recs.iterrows()):
            with cols[i % thumb_cols]:
                cap = f"{row.get('brand', '')}/{row.get('product_id', '')}"
                url = safe_url(row.get("source_url"))
                if url and is_image_link(url):
                    st.image(url, caption=cap, width=thumb_w)  # ← use_container_width 대신 width 지정
                elif url:
                    st.caption(cap)
                    st.markdown(f"[상품 페이지 열기]({url})")
                else:
                    st.caption(cap)
                    st.caption("링크 없음")

    # -------------------------------
    # [공용] 얼굴 랜드마크 1회 추출
    # -------------------------------
    left = right = None
    try:
        left, right, (W, H) = detect_eyes_cv2pil(face_img)
    except Exception:
        left = right = None


    # -------------------------------
    # [섹션 함수] 자동 합성(엑셀+프레임)
    # -------------------------------
    def render_auto_composite(
            face_img, shape_choice, excel_overlay_path, frame_dir,
            use_gender, use_kind, cheek_mm, dx, dy, scale_mult,
            left, right
    ):
        st.markdown("## 🧩 카탈로그 기반 자동 합성 (엑셀+프레임 폴더)")
        try:
            from reco_overlay import compose_from_catalog

            # 전제 체크
            if not excel_overlay_path or not os.path.exists(excel_overlay_path):
                st.info("엑셀(카탈로그) 경로가 없거나 파일이 존재하지 않아요.")
                return
            if not frame_dir or not os.path.isdir(frame_dir):
                st.info("프레임 이미지 폴더 경로가 없거나 폴더가 아니에요.")
                return

            out_bgr, meta = compose_from_catalog(
                pil_image=face_img,
                pred_label=shape_choice,
                excel_path=excel_overlay_path,
                frame_dir=frame_dir,
                genders=use_gender,
                kinds=use_kind,
                cheek_mm=cheek_mm,
                dx=dx, dy=dy, scale_mult=scale_mult,
                left_eye=left, right_eye=right,  # 눈 좌표 전달(없으면 내부에서 fallback)
            )

            st.image(out_bgr[:, :, ::-1],
                     caption=f"{meta['brand']} · {meta['product_id']} (shape={meta['shape']})",
                     use_container_width=True)

            import io
            from PIL import Image as PILImage
            buf = io.BytesIO()
            PILImage.fromarray(out_bgr[:, :, ::-1]).save(buf, format="PNG")
            fname = f"{meta['brand'].strip()}_{meta['product_id'].strip()}.png"
            st.download_button("📥 합성 결과 PNG 다운로드", data=buf.getvalue(),
                               file_name=fname, mime="image/png")

        except Exception as e:
            st.info("카탈로그 기반 합성은 선택 사항이에요. 설정/경로가 준비되면 자동으로 동작합니다.")
            st.caption(f"(디버그) 합성 스킵/오류: {e}")


    # -------------------------------
    # [섹션 함수] PNG 가상 착용(Mediapipe)
    # -------------------------------
    def render_png_overlay(face_img, recs, left, right):
        st.markdown("## 😎 가상 착용(Overlay)")
        if recs is None or len(recs) == 0:
            st.info("추천 표가 비어 있어요. 먼저 추천 리스트가 나오도록 해 주세요.")
            return
        if left is None or right is None:
            st.warning("얼굴 랜드마크를 찾지 못했어요. 정면/밝은 사진으로 다시 시도해 주세요!")
            return

        pid_list = recs["product_id"].astype(str).tolist()
        sel_pid = st.selectbox("착용해볼 product_id 선택", options=pid_list)

        png_path = find_product_png(sel_pid)
        if not png_path:
            st.error(f"PNG 파일을 찾을 수 없음: {sel_pid}.png (폴더: {PNG_DIR})")
            return

        png = Image.open(png_path).convert("RGBA")
        flip_png = st.checkbox("PNG 좌우 반전", value=False)
        if flip_png:
            png = png.transpose(Image.FLIP_LEFT_RIGHT)
        png = trim_transparent(png)

        from math import atan2, degrees
        eye_dist = np.hypot(right[0] - left[0], right[1] - left[1])
        scale_factor = st.slider("크기(scale) 계수", 1.0, 5.0, 3.0, 0.05)
        v_off = st.slider("수직 오프셋(px)", -80, 80, -5, 1)
        h_off = st.slider("수평 오프셋(px)", -80, 80, 0, 1)
        base_angle = degrees(atan2(right[1] - left[1], right[0] - left[0]))
        invert_angle = st.checkbox("각도 부호 뒤집기(사진/웹캠 미러링 대응)", value=False)
        angle_offset = st.slider("회전 보정(°)", -90.0, 90.0, 0.0, 0.5)
        angle = (-base_angle if invert_angle else base_angle) + angle_offset

        target_w = max(1.0, eye_dist * scale_factor)
        scale = target_w / max(1.0, png.width)
        cx = (left[0] + right[0]) / 2 + h_off
        cy = (left[1] + right[1]) / 2 + v_off

        result = overlay_png(face_img, png, (cx, cy), angle, scale)
        st.image(result, caption=f"{sel_pid} 가상 착용 결과", use_container_width=True)

        if st.button("이미지 저장"):
            out_path = f"overlay_{sel_pid}.jpg"
            result.save(out_path, quality=95)
            st.success(f"저장됨: {out_path}")


    # -------------------------------
    # 보기 모드에 따라 “딱 1번씩” 호출
    # -------------------------------
    if view_mode in ["🧩 자동 합성(엑셀+프레임 폴더)", "둘 다"]:
        render_auto_composite(
            face_img=face_img,
            shape_choice=shape_choice,
            excel_overlay_path=excel_overlay_path,
            frame_dir=frame_dir,
            use_gender=use_gender,
            use_kind=use_kind,
            cheek_mm=cheek_mm,
            dx=dx, dy=dy, scale_mult=scale_mult,
            left=left, right=right,
        )

    # ★ 세션에서 안전하게 꺼냄 (없으면 None)
    recs_for_overlay = st.session_state.get("recs")

    if view_mode in ["😎 가상 착용(PNG)", "둘 다"]:
        render_png_overlay(face_img, recs_for_overlay, left, right)


else:
    st.info("얼굴 이미지를 업로드하면 예측 및 추천이 진행돼요.")
