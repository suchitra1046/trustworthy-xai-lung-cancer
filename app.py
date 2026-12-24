import os
import urllib.request
import streamlit as st
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

st.set_page_config(
    page_title="Trustworthy XAI — Lung Cancer",
    page_icon="🫁",
    layout="wide",
)

# Custom Dark-Mode Glassmorphism CSS + Rotating 3D Lungs
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #0f172a 0%, #020617 55%, #0a192f 100%);
        color: #e2e8f0;
    }
    .hero-box {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.14), rgba(99, 102, 241, 0.12));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 18px;
        padding: 24px 30px;
        margin-bottom: 20px;
        flex-wrap: wrap;
    }
    .hero-text { flex: 1; min-width: 240px; }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.18);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.4);
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.06em;
        margin-bottom: 10px;
    }
    .hero-title { font-size: 28px; font-weight: 800; color: #f8fafc; margin: 0 0 8px 0; }
    .hero-sub { color: #94a3b8; font-size: 14px; margin: 0; line-height: 1.5; }
    .lung-stage {
        width: 170px; height: 150px; perspective: 700px;
        display: flex; align-items: center; justify-content: center;
        flex-shrink: 0; position: relative; margin: auto;
    }
    .lung-glow {
        position: absolute; width: 130px; height: 130px; border-radius: 50%;
        background: radial-gradient(circle, rgba(56, 189, 248, 0.35) 0%, rgba(14, 165, 233, 0) 70%);
        filter: blur(8px); animation: pulseGlow 3s ease-in-out infinite;
    }
    .lung-3d {
        width: 140px; height: 140px; transform-style: preserve-3d;
        animation: spinLungs 10s linear infinite;
    }
    .lung-layer { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; }
    .layer-front { transform: translateZ(14px); opacity: 0.95; }
    .layer-mid   { transform: translateZ(0px);  opacity: 0.65; }
    .layer-back  { transform: translateZ(-14px); opacity: 0.35; }
    @keyframes spinLungs {
        0%   { transform: rotateY(0deg) rotateX(6deg); }
        50%  { transform: rotateY(180deg) rotateX(-6deg); }
        100% { transform: rotateY(360deg) rotateX(6deg); }
    }
    @keyframes pulseGlow {
        0%, 100% { transform: scale(0.95); opacity: 0.6; }
        50%      { transform: scale(1.12); opacity: 1; }
    }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 14px; margin: 18px 0 22px 0; }
    .kpi-card {
        background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px; padding: 16px; text-align: center;
    }
    .kpi-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; margin-bottom: 6px; }
    .kpi-val { font-size: 22px; font-weight: 800; color: #38bdf8; }
    .kpi-delta { font-size: 11px; color: #34d399; margin-top: 4px; }
    .result-banner {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(14, 165, 233, 0.12));
        border: 1px solid rgba(52, 211, 153, 0.35); border-radius: 14px;
        padding: 16px 20px; margin-bottom: 12px;
    }
    .result-label { font-size: 11px; letter-spacing: 0.08em; color: #6ee7b7; font-weight: 700; }
    .result-value { font-size: 24px; font-weight: 800; color: #f8fafc; margin: 4px 0; }
    .result-sub { font-size: 12px; color: #cbd5e1; }
    .disclaimer {
        background: rgba(245, 158, 11, 0.1); border: 1px solid rgba(245, 158, 11, 0.3);
        border-radius: 12px; padding: 12px 16px; font-size: 12px; color: #fcd34d; margin-top: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

lung_svg = """
<svg viewBox="0 0 160 150" width="136" height="136" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="lungGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="#6366f1" stop-opacity="0.7"/>
    </linearGradient>
  </defs>
  <path d="M80 12 V54 M80 46 C70 52 58 60 48 72 M80 46 C90 52 102 60 112 72"
        stroke="#7dd3fc" stroke-width="4" stroke-linecap="round"/>
  <path d="M71 48 C50 42 28 60 22 90 C18 112 24 134 42 136 C56 138 68 128 71 112 Z"
        fill="url(#lungGrad)" fill-opacity="0.18" stroke="#38bdf8" stroke-width="2.4"/>
  <path d="M89 48 C110 42 132 60 138 90 C142 112 136 134 118 136 C104 138 92 128 89 112 Z"
        fill="url(#lungGrad)" fill-opacity="0.18" stroke="#38bdf8" stroke-width="2.4"/>
  <circle cx="112" cy="96" r="5" fill="#fb7185"/>
  <circle cx="112" cy="96" r="10" stroke="#fb7185" stroke-width="1.2" stroke-opacity="0.6" stroke-dasharray="3 2"/>
</svg>
"""

st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-text">
            <div class="hero-badge">REVA UNIVERSITY &bull; CENTER FOR AI &amp; MACHINE LEARNING</div>
            <h1 class="hero-title">Trustworthy Explainable AI for Lung Cancer</h1>
            <p class="hero-sub">
                Interactive 3-class CT scan classifier with live <b>Grad-CAM</b> visual explanations and a quantitative
                <b>Localization, Faithfulness &amp; Stability</b> benchmark audit on the LIDC-IDRI dataset.
            </p>
        </div>
        <div class="lung-stage">
            <div class="lung-glow"></div>
            <div class="lung-3d">
                <div class="lung-layer layer-back">{lung_svg}</div>
                <div class="lung-layer layer-mid">{lung_svg}</div>
                <div class="lung-layer layer-front">{lung_svg}</div>
            </div>
        </div>
    </div>
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-title">Test Accuracy (v2)</div>
            <div class="kpi-val">49.02%</div>
            <div class="kpi-delta">100 / 204 test scans</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Insertion AUC</div>
            <div class="kpi-val">0.7439</div>
            <div class="kpi-delta">&uarr; from 0.7181 (v1)</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Stability (Noise)</div>
            <div class="kpi-val">0.6891</div>
            <div class="kpi-delta">&uarr; +16% vs v1 (0.5933)</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Pointing Game</div>
            <div class="kpi-val">0.0000</div>
            <div class="kpi-delta">Key research finding</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = "best_model_v2.pth"
MODEL_URL = "https://github.com/suchitra1046/trustworthy-xai-lung-cancer/releases/download/v1.0/best_model_v2.pth"

class_names = ["No Tumor", "1 Nodule", "Multiple Nodules"]
IMG_SIZE = 384
device = torch.device("cpu")

@st.cache_resource
def load_v2_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading trained model weights (one-time setup)..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, 3))
    m.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    m.eval()
    return m.to(device)

app_model = load_v2_model()
cam_engine = GradCAM(model=app_model, target_layers=[app_model.layer4[-1]])

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

col1, col2 = st.columns(2)
with col1:
    uploaded = st.file_uploader("Upload 2D Lung CT Slice (PNG / JPG)", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        input_img = Image.open(uploaded).convert("RGB")
        st.image(input_img, caption="Uploaded CT Slice", use_container_width=True)

with col2:
    if uploaded is not None:
        with st.spinner("Analyzing CT slice & generating Grad-CAM..."):
            img_pil = input_img.resize((IMG_SIZE, IMG_SIZE))
            img_np = np.array(img_pil, dtype=np.float32) / 255.0
            tensor = preprocess(img_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                probs = F.softmax(app_model(tensor), dim=1)[0].cpu().numpy()
                pred_idx = int(np.argmax(probs))

            grayscale_cam = cam_engine(
                input_tensor=tensor,
                targets=[ClassifierOutputTarget(pred_idx)],
            )[0]
            overlay = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

        st.image(overlay, caption="Grad-CAM Attention Overlay", use_container_width=True)
        st.markdown(
            f"""
            <div class="result-banner">
                <div class="result-label">PRIMARY PREDICTION</div>
                <div class="result-value">{class_names[pred_idx]}</div>
                <div class="result-sub">Confidence: {probs[pred_idx]*100:.1f}% &bull; Model: ResNet-18 v2 (384&times;384)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for i, name in enumerate(class_names):
            st.progress(float(probs[i]), text=f"{name}: {probs[i]*100:.1f}%")
    else:
        st.info("Upload a lung CT slice on the left to run the live prediction and Grad-CAM heatmap.")

st.markdown(
    """
    <div class="disclaimer">
        <b>Research Audit Note:</b> This app is an academic prototype built for REVA University Final Year Major Project defense.
        Our quantitative audit demonstrates <b>high faithfulness</b> (Deletion AUC 0.4643, Insertion AUC 0.7439) alongside
        <b>poor nodule localization</b> (IoU 0.0015, Pointing Game 0.0000)—proving why visual heatmaps alone should not be trusted
        without quantitative verification.
    </div>
    """,
    unsafe_allow_html=True,
)
