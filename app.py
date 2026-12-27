import base64
import io
import os
import urllib.request
from datetime import datetime
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, LayerCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

APP_TITLE = "NodulLens"
APP_SUBTITLE = "Explainable Lung CT Analysis"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🫁",
    layout="wide",
)

# 1. 3D Rotating Neon Purple Hologram Lungs (Wireframe + Glowing Bronchial Tree)
components.html(
    """
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        html, body {
          margin: 0; padding: 0; overflow: hidden;
          background: transparent; width: 100%; height: 100%;
        }
      </style>
    </head>
    <body>
      <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
      <script>
        const bgCanvas = document.createElement('canvas');
        bgCanvas.style.position = 'fixed';
        bgCanvas.style.top = '0';
        bgCanvas.style.left = '0';
        bgCanvas.style.width = '100vw';
        bgCanvas.style.height = '100vh';
        bgCanvas.style.zIndex = '-1';
        bgCanvas.style.pointerEvents = 'none';
        bgCanvas.style.background = '#000000';

        const hostDoc = window.parent ? window.parent.document : document;
        const old = hostDoc.getElementById('lung-3d-bg');
        if (old) old.remove();
        bgCanvas.id = 'lung-3d-bg';
        hostDoc.body.appendChild(bgCanvas);

        const renderer = new THREE.WebGLRenderer({ canvas: bgCanvas, antialias: true, alpha: true });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        renderer.setSize(window.parent.innerWidth, window.parent.innerHeight);

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(
          36,
          window.parent.innerWidth / window.parent.innerHeight,
          0.1,
          100
        );
        camera.position.set(0, 0.35, 11.2);

        const modelGroup = new THREE.Group();
        modelGroup.position.set(2.3, -0.35, 0);
        scene.add(modelGroup);

        // Hologram materials (additive blending for authentic neon glow)
        const lungWireMat = new THREE.MeshBasicMaterial({
          color: 0x7c3aed,
          wireframe: true,
          transparent: true,
          opacity: 0.24,
          blending: THREE.AdditiveBlending,
          depthWrite: false
        });

        const lungInnerMat = new THREE.MeshBasicMaterial({
          color: 0x4c1d95,
          transparent: true,
          opacity: 0.10,
          side: THREE.DoubleSide,
          blending: THREE.AdditiveBlending,
          depthWrite: false
        });

        const airwayWireMat = new THREE.MeshBasicMaterial({
          color: 0xc084fc,
          wireframe: true,
          transparent: true,
          opacity: 0.55,
          blending: THREE.AdditiveBlending,
          depthWrite: false
        });

        const branchMat = new THREE.MeshBasicMaterial({
          color: 0xd8b4fe,
          transparent: true,
          opacity: 0.85,
          blending: THREE.AdditiveBlending,
          depthWrite: false
        });

        const glowCoreMat = new THREE.MeshBasicMaterial({
          color: 0xf5f3ff,
          transparent: true,
          opacity: 0.95,
          blending: THREE.AdditiveBlending,
          depthWrite: false
        });

        const tracheaCoreMat = new THREE.MeshBasicMaterial({
          color: 0x9333ea,
          transparent: true,
          opacity: 0.38,
          side: THREE.DoubleSide,
          blending: THREE.AdditiveBlending,
          depthWrite: false
        });

        // 1. Larynx (top flared section)
        const larynxGeo = new THREE.CylinderGeometry(0.40, 0.24, 0.72, 24, 8, true);
        const lPos = larynxGeo.attributes.position;
        for (let i = 0; i < lPos.count; i++) {
          let x = lPos.getX(i), y = lPos.getY(i), z = lPos.getZ(i);
          if (y > 0.15) x *= 1.15;
          z *= 0.78;
          lPos.setXYZ(i, x, y, z);
        }
        larynxGeo.computeVertexNormals();
        const larynx = new THREE.Mesh(larynxGeo, airwayWireMat);
        larynx.position.y = 2.65;
        modelGroup.add(larynx);

        const larynxFill = new THREE.Mesh(larynxGeo, tracheaCoreMat);
        larynxFill.position.y = 2.65;
        modelGroup.add(larynxFill);

        // 2. Ribbed Trachea
        const tracheaGeo = new THREE.CylinderGeometry(0.21, 0.23, 2.25, 22, 16, true);
        const tracheaMesh = new THREE.Mesh(tracheaGeo, airwayWireMat);
        tracheaMesh.position.y = 1.2;
        modelGroup.add(tracheaMesh);

        const tracheaFill = new THREE.Mesh(tracheaGeo, tracheaCoreMat);
        tracheaFill.position.y = 1.2;
        modelGroup.add(tracheaFill);

        for (let i = 0; i < 14; i++) {
          const ring = new THREE.Mesh(
            new THREE.TorusGeometry(0.225, 0.016, 6, 24),
            branchMat
          );
          ring.rotation.x = Math.PI / 2;
          ring.position.y = 0.22 + i * 0.145;
          modelGroup.add(ring);
        }

        // Helper to build a smooth glowing branch + optional terminal glow node
        const pulseNodes = [];
        function addBranch(points, rStart, rEnd, addNode = false) {
          const curve = new THREE.CatmullRomCurve3(points);
          const tubeGeo = new THREE.TubeGeometry(curve, 18, rStart, 10, false);
          const tube = new THREE.Mesh(tubeGeo, branchMat);
          modelGroup.add(tube);

          const innerGeo = new THREE.TubeGeometry(curve, 14, rStart * 0.45, 8, false);
          const innerTube = new THREE.Mesh(innerGeo, glowCoreMat);
          modelGroup.add(innerTube);

          if (addNode) {
            const tip = points[points.length - 1];
            const node = new THREE.Mesh(
              new THREE.SphereGeometry(rEnd * 2.1, 10, 10),
              glowCoreMat.clone()
            );
            node.position.copy(tip);
            modelGroup.add(node);
            pulseNodes.push(node);
          }
        }

        // 3. Wireframe Lung Lobes + Branching Bronchial Trees
        function buildHologramLung(side) {
          const isLeft = side === -1;
          const geo = new THREE.SphereGeometry(1.38, 42, 34);
          const pos = geo.attributes.position;
          for (let i = 0; i < pos.count; i++) {
            let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
            y *= 1.52;
            const t = (y + 2.1) / 4.2;
            const taper = 0.46 + (1 - t) * 0.68;
            x *= (isLeft ? 0.78 : 0.88) * taper;
            z *= 0.68 * taper;

            // Concave base curving outward slightly like the reference hologram
            if (y < -1.15) {
              const b = (-1.15 - y);
              y = -1.15 - b * 0.35;
              x *= (1.0 + b * 0.14);
            }
            // Subtle medial indentation (cardiac notch)
            if (x * side < 0 && y < 0.4 && y > -1.4) {
              x += side * 0.28 * Math.sin(((y + 1.4) / 1.8) * Math.PI);
            }
            pos.setXYZ(i, x, y, z);
          }
          geo.computeVertexNormals();

          const lungGroup = new THREE.Group();
          lungGroup.add(new THREE.Mesh(geo, lungWireMat));
          lungGroup.add(new THREE.Mesh(geo, lungInnerMat));
          lungGroup.position.set(side * 1.28, -0.45, 0);
          modelGroup.add(lungGroup);

          // Main bronchus splitting from carina (0, 0.15, 0)
          const mainPts = [
            new THREE.Vector3(0, 0.18, 0),
            new THREE.Vector3(side * 0.48, -0.10, 0.02),
            new THREE.Vector3(side * 0.96, -0.36, 0.0),
            new THREE.Vector3(side * 1.28, -0.82, -0.05)
          ];
          addBranch(mainPts, 0.095, 0.05, false);

          // Upper lobe branches
          addBranch([
            new THREE.Vector3(side * 0.72, -0.22, 0.02),
            new THREE.Vector3(side * 1.02, 0.25, 0.08),
            new THREE.Vector3(side * 1.22, 0.65, 0.02)
          ], 0.048, 0.025, true);

          addBranch([
            new THREE.Vector3(side * 0.95, 0.12, 0.06),
            new THREE.Vector3(side * 1.42, 0.28, -0.04)
          ], 0.032, 0.02, true);

          // Mid / Lateral branches
          addBranch([
            new THREE.Vector3(side * 0.98, -0.36, 0.0),
            new THREE.Vector3(side * 1.55, -0.32, 0.10),
            new THREE.Vector3(side * 1.92, -0.45, 0.02)
          ], 0.042, 0.022, false);

          addBranch([
            new THREE.Vector3(side * 1.42, -0.34, 0.08),
            new THREE.Vector3(side * 1.72, -0.05, 0.14)
          ], 0.026, 0.018, true);

          // Lower lobe descending branches
          addBranch([
            new THREE.Vector3(side * 1.22, -0.76, -0.04),
            new THREE.Vector3(side * 1.58, -1.18, 0.06),
            new THREE.Vector3(side * 1.82, -1.55, -0.02)
          ], 0.038, 0.02, false);

          addBranch([
            new THREE.Vector3(side * 1.22, -0.76, -0.04),
            new THREE.Vector3(side * 1.02, -1.32, 0.10),
            new THREE.Vector3(side * 0.88, -1.72, 0.04)
          ], 0.034, 0.022, true);

          addBranch([
            new THREE.Vector3(side * 1.28, -0.82, -0.05),
            new THREE.Vector3(side * 1.32, -1.38, -0.14),
            new THREE.Vector3(side * 1.42, -1.78, -0.08)
          ], 0.028, 0.018, false);
        }

        buildHologramLung(-1);
        buildHologramLung(1);

        window.parent.addEventListener('resize', () => {
          const w = window.parent.innerWidth;
          const h = window.parent.innerHeight;
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h);
        });

        const clock = new THREE.Clock();
        function animate() {
          requestAnimationFrame(animate);
          const t = clock.getElapsedTime();
          modelGroup.rotation.y = t * 0.28;
          modelGroup.rotation.x = Math.sin(t * 0.35) * 0.03;
          const breath = 1.0 + Math.sin(t * 1.3) * 0.02;
          modelGroup.scale.set(breath, breath, breath);

          // Gentle shimmer on terminal bronchial nodes
          pulseNodes.forEach((n, i) => {
            n.material.opacity = 0.55 + 0.45 * Math.sin(t * 2.4 + i * 1.3);
          });
          renderer.render(scene, camera);
        }
        animate();
      </script>
    </body>
    </html>
    """,
    height=0,
    width=0,
)

# 2. Clean clinical UI CSS + solid dark cards behind progress bars
st.markdown(
    """
    <style>
    .stApp {
        background: transparent !important;
        color: #e6edf3;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    [data-testid="stHeader"] { background: transparent !important; }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
        position: relative;
        z-index: 2;
    }
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 12px;
        margin-bottom: 24px;
        border-bottom: 1px solid #2b213a;
    }
    .brand { font-size: 16px; font-weight: 600; color: #f5f3ff; }
    .brand span { font-weight: 400; color: #a78bfa; margin-left: 10px; font-size: 13px; }
    .badge {
        font-size: 11px; color: #c4b5fd; border: 1px solid #4c1d95;
        border-radius: 6px; padding: 3px 8px; background: rgba(17, 12, 28, 0.92);
    }
    .page-title {
        font-size: 28px; font-weight: 600; color: #f5f3ff;
        margin: 0 0 6px 0; letter-spacing: -0.02em;
    }
    .page-sub {
        font-size: 14px; color: #a1a1aa; line-height: 1.5;
        margin-bottom: 18px; max-width: 620px;
    }
    .panel {
        background: rgba(10, 10, 16, 0.92);
        border: 1px solid #2b213a;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 14px;
    }
    .panel-label {
        font-size: 11px; font-weight: 600; text-transform: uppercase;
        letter-spacing: 0.06em; color: #a78bfa; margin-bottom: 6px;
    }
    .result-title { font-size: 22px; font-weight: 600; color: #f5f3ff; margin: 0 0 6px 0; }
    .body-text { font-size: 13.5px; color: #d4d4d8; line-height: 1.55; margin: 0 0 8px 0; }
    .body-text:last-child { margin-bottom: 0; }
    .metric-row {
        display: flex; justify-content: space-between;
        padding: 8px 0; border-bottom: 1px solid #211b2e; font-size: 13px;
    }
    .metric-row:last-child { border-bottom: none; padding-bottom: 0; }
    .m-label { color: #a1a1aa; }
    .m-val { color: #f5f3ff; font-weight: 600; }
    .m-warn { color: #f87171; font-weight: 600; }
    .note-box {
        background: rgba(24, 20, 12, 0.94);
        border: 1px solid #5c4b1e;
        border-radius: 8px;
        padding: 12px 14px;
        font-size: 12.5px;
        color: #e6cc80;
        line-height: 1.5;
        margin-top: 10px;
    }
    .xai-box {
        background: rgba(15, 11, 26, 0.94);
        border: 1px solid #4c1d95;
        border-radius: 10px;
        padding: 14px 16px;
        margin-top: 12px;
        font-size: 13px;
        color: #e4e4e7;
        line-height: 1.55;
    }
    .flag-box {
        background: rgba(45, 22, 24, 0.95);
        border: 1px solid #8a3038;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 12.5px;
        color: #ffb3b8;
        line-height: 1.5;
        margin-top: 8px;
    }
    div[data-testid="stProgress"] {
        background: #0a0a10;
        border: 1px solid #2b213a;
        border-radius: 8px;
        padding: 10px 12px;
        margin-bottom: 8px;
    }
    div[data-testid="stFileUploader"] {
        background: rgba(10, 10, 16, 0.92);
        border: 1px dashed #4c1d95;
        border-radius: 10px;
        padding: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="topbar">
        <div class="brand">{APP_TITLE} <span>{APP_SUBTITLE}</span></div>
        <div class="badge">Research Prototype &bull; U-Net + Dual XAI</div>
    </div>
    """,
    unsafe_allow_html=True,
)

V2_PATH = "best_model_v2.pth"
V2_URL = "https://github.com/suchitra1046/trustworthy-xai-lung-cancer/releases/download/v1.0/best_model_v2.pth"

V3_PATH = "best_model_v3_malignancy.pth"
V3_URL = "https://github.com/suchitra1046/trustworthy-xai-lung-cancer/releases/download/v1.0/best_model_v3_malignancy.pth"

UNET_PATH = "unet_best.pth"
UNET_URL = "https://github.com/suchitra1046/trustworthy-xai-lung-cancer/releases/download/v1.0/unet_best.pth"

count_labels = ["No Nodule Detected", "1 Nodule Detected", "Multiple Nodules Detected"]
malig_labels = ["Low Suspicion (Benign)", "High Suspicion (Malignant)"]

patient_content = {
    0: {
        "summary": "This single CT slice did not show a clear lung nodule.",
        "explain": (
            "A chest CT scan is made up of dozens or hundreds of thin cross-sectional slices. "
            "Even if this one slice looks clear, a small spot could still appear on a different slice."
        ),
        "ask": "Has the radiologist reviewed the complete set of slices, and when should my next routine check be?",
    },
    1: {
        "summary": "This slice shows a pattern consistent with a single small spot (nodule).",
        "explain": (
            "Finding a lung nodule is common and does not automatically mean cancer. "
            "Many nodules are harmless scars from past infections, inflammation, or benign tissue. "
            "Doctors look at size, shape, borders, and change over time to decide what it means."
        ),
        "ask": "What size is the spot on the official report, do I have any older scans to compare it with, and do I need a follow-up scan in 3–12 months?",
    },
    2: {
        "summary": "This slice shows patterns consistent with more than one spot (nodule).",
        "explain": (
            "Multiple small spots on a lung CT often come from prior infections, airway inflammation, "
            "or other non-cancerous causes, though they always deserve a thorough look by a specialist."
        ),
        "ask": "Should I see a pulmonologist for a full review, and what follow-up imaging or tests make sense for me?",
    },
}

IMG_SIZE = 384
device = torch.device("cpu")


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.output = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)


@st.cache_resource
def load_models():
    if not os.path.exists(V2_PATH):
        with st.spinner("Downloading nodule-count model (v2)..."):
            urllib.request.urlretrieve(V2_URL, V2_PATH)
    m2 = models.resnet18(weights=None)
    m2.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m2.fc.in_features, 3))
    m2.load_state_dict(torch.load(V2_PATH, map_location=device))
    m2.eval()

    m3 = None
    try:
        if not os.path.exists(V3_PATH):
            with st.spinner("Downloading malignancy-suspicion model (v3)..."):
                urllib.request.urlretrieve(V3_URL, V3_PATH)
        m3 = models.resnet18(weights=None)
        m3.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m3.fc.in_features, 2))
        m3.load_state_dict(torch.load(V3_PATH, map_location=device))
        m3.eval()
    except Exception:
        m3 = None

    unet = None
    try:
        if not os.path.exists(UNET_PATH):
            with st.spinner("Downloading U-Net segmentation model..."):
                urllib.request.urlretrieve(UNET_URL, UNET_PATH)
        sd = torch.load(UNET_PATH, map_location=device, weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        elif isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        in_ch = int(sd["enc1.block.0.weight"].shape[1])
        base = int(sd["enc1.block.0.weight"].shape[0])
        unet = UNet(in_ch=in_ch, out_ch=1, base=base)
        unet.load_state_dict(sd)
        unet.eval()
    except Exception:
        unet = None

    return (
        m2.to(device),
        (m3.to(device) if m3 is not None else None),
        (unet.to(device) if unet is not None else None),
    )


def build_cam(model, method_name):
    target_layers = [model.layer4[-1]]
    if method_name == "Grad-CAM++":
        return GradCAMPlusPlus(model=model, target_layers=target_layers)
    if method_name == "LayerCAM":
        return LayerCAM(model=model, target_layers=target_layers)
    return GradCAM(model=model, target_layers=target_layers)


def temp_scaled_probs(logits, temperature=2.0):
    return F.softmax(logits / temperature, dim=0).cpu().numpy()


def run_unet_overlay(unet_model, img_pil, threshold=0.5):
    in_ch = unet_model.enc1.block[0].in_channels
    img_resized = img_pil.resize((256, 256))
    if in_ch == 1:
        arr = np.array(img_resized.convert("L"), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
    else:
        arr = np.array(img_resized.convert("RGB"), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        mask_prob = torch.sigmoid(unet_model(t))[0, 0].cpu().numpy()

    mask_bin = (mask_prob >= threshold).astype(np.uint8)
    mask_full = (
        np.array(Image.fromarray(mask_bin * 255).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)) > 127
    )

    base_rgb = np.array(img_pil.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    overlay = base_rgb.copy()
    if mask_full.any():
        overlay[mask_full, 0] = overlay[mask_full, 0] * 0.45
        overlay[mask_full, 1] = np.clip(overlay[mask_full, 1] * 0.45 + 0.55, 0, 1)
        overlay[mask_full, 2] = overlay[mask_full, 2] * 0.45
    return overlay, mask_full, float(mask_prob.max()), int(mask_full.sum())


def compute_overlap_metrics(unet_mask, cam_map, cam_thresh=0.5):
    if unet_mask is None or not unet_mask.any():
        return None, None
    cam_bin = cam_map >= cam_thresh
    inter = np.logical_and(unet_mask, cam_bin).sum()
    union = np.logical_or(unet_mask, cam_bin).sum()
    iou = float(inter) / float(union) if union > 0 else 0.0
    max_y, max_x = np.unravel_index(np.argmax(cam_map), cam_map.shape)
    pointing_hit = bool(unet_mask[max_y, max_x])
    return iou, pointing_hit


def img_to_b64(img_obj):
    if isinstance(img_obj, np.ndarray):
        arr = img_obj
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr)
    else:
        pil_img = img_obj
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def build_html_report(
    input_img, unet_overlay, overlay_v2, overlay_v3,
    count_label, raw_v2, cal_v2, malig_label, raw_v3, cal_v3,
    cam_method, iou_v2, hit_v2, iou_v3, hit_v3, flags,
):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    img_tags = f'<div class="card"><img src="data:image/png;base64,{img_to_b64(input_img)}"><p>Uploaded CT Slice</p></div>'
    if unet_overlay is not None:
        img_tags += f'<div class="card"><img src="data:image/png;base64,{img_to_b64(unet_overlay)}"><p>U-Net Mask (Green)</p></div>'
    img_tags += f'<div class="card"><img src="data:image/png;base64,{img_to_b64(overlay_v2)}"><p>v2 Nodule Count ({cam_method})</p></div>'
    if overlay_v3 is not None:
        img_tags += f'<div class="card"><img src="data:image/png;base64,{img_to_b64(overlay_v3)}"><p>v3 Malignancy ({cam_method})</p></div>'

    overlap_html = ""
    if iou_v2 is not None:
        overlap_html += f"<li><b>v2 vs. U-Net Live Overlap (IoU):</b> {iou_v2*100:.1f}% (Pointing Game: {'HIT' if hit_v2 else 'MISS'})</li>"
    if iou_v3 is not None:
        overlap_html += f"<li><b>v3 vs. U-Net Live Overlap (IoU):</b> {iou_v3*100:.1f}% (Pointing Game: {'HIT' if hit_v3 else 'MISS'})</li>"

    flag_html = f'<div class="warn"><b>Needs Human Review:</b> {" ".join(flags)}</div>' if flags else ""
    v3_line = (
        f"<p><b>Malignancy Suspicion (v3):</b> {malig_label} &mdash; Raw: {raw_v3:.1f}% | Calibrated (T=2.0): {cal_v3:.1f}%</p>"
        if malig_label else "<p><b>Malignancy Suspicion (v3):</b> Not triggered</p>"
    )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{APP_TITLE} — Summary Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #111827; max-width: 960px; margin: 24px auto; padding: 0 20px; }}
  h1 {{ margin-bottom: 4px; }}
  .meta {{ color: #6b7280; font-size: 13px; margin-bottom: 18px; }}
  .grid {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 16px 0; }}
  .card {{ flex: 1; min-width: 190px; border: 1px solid #e5e7eb; border-radius: 8px; padding: 8px; text-align: center; }}
  .card img {{ width: 100%; border-radius: 4px; }}
  .card p {{ margin: 6px 0 0; font-size: 12px; font-weight: 600; }}
  .box {{ background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px; margin: 12px 0; }}
  .warn {{ background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; padding: 10px 14px; border-radius: 8px; margin: 12px 0; font-size: 13px; }}
  .disc {{ font-size: 12px; color: #6b7280; border-top: 1px solid #e5e7eb; padding-top: 10px; margin-top: 20px; }}
  @media print {{ .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <button class="no-print" onclick="window.print()" style="float:right;padding:8px 14px;cursor:pointer;">Print / Save as PDF</button>
  <h1>{APP_TITLE}</h1>
  <div class="meta">{APP_SUBTITLE} &bull; Generated: {ts} &bull; Explainability: {cam_method}</div>
  <div class="grid">{img_tags}</div>
  <div class="box">
    <p><b>Nodule Count (v2):</b> {count_label} &mdash; Raw: {raw_v2:.1f}% | Calibrated (T=2.0): {cal_v2:.1f}%</p>
    {v3_line}
    <ul>{overlap_html if overlap_html else "<li>Live U-Net overlap could not be computed (no U-Net mask pixels &ge; 0.5 on this slice).</li>"}</ul>
  </div>
  {flag_html}
  <div class="box">
    <p style="margin-top:0;"><b>LIDC-IDRI Benchmark Summary</b></p>
    <ul>
      <li><b>v2 Nodule Count (n=204 test):</b> 49.02% Accuracy | Localization IoU: 0.0015 | Pointing Game: 0.0000</li>
      <li><b>v3 Malignancy (n=196 val/test):</b> 69.90% Acc | 0.7737 ROC-AUC | Sensitivity: 67.86% | Specificity: 72.62% | CM (TN, FP, FN, TP): 61, 23, 36, 76</li>
    </ul>
  </div>
  <div class="disc">
    <b>Disclaimer:</b> Research prototype only &mdash; not a clinical diagnostic device. Do not use this output for medical decisions. Always rely on a qualified radiologist reading the full 3D DICOM study.
  </div>
</body>
</html>"""


model_v2, model_v3, model_unet = load_models()

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Dynamic samples/ folder loader (works with 3, 5, 10+ PNG/JPG slices)
SAMPLES_DIR = "samples"
available_samples = {}
if os.path.isdir(SAMPLES_DIR):
    for fname in sorted(os.listdir(SAMPLES_DIR)):
        if fname.lower().endswith((".png", ".jpg", ".jpeg")):
            label = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ").title()
            available_samples[label] = os.path.join(SAMPLES_DIR, fname)

if "sample_choice" not in st.session_state:
    st.session_state["sample_choice"] = None

left_col, right_col = st.columns([1.3, 1.0], gap="large")
pred_idx = None
probs = None
cal_probs = None
malig_idx = None
malig_probs = None
cal_malig_probs = None
ran_v3 = False
input_img = None
unet_overlay = None
overlay_v2 = None
overlay_v3 = None
iou_v2, hit_v2, iou_v3, hit_v3 = None, None, None, None
flags = []

with left_col:
    st.markdown(
        """
        <div class="page-title">Single-Slice Lung CT Check</div>
        <div class="page-sub">
            Upload one 2D axial lung CT image (PNG or JPG), or pick a sample below.
            Compares <b>U-Net nodule localization</b> (green mask) directly against
            <b>ResNet-18 heatmaps</b> for <b>v2</b> (nodule count) and <b>v3</b> (benign vs. malignant suspicion).
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload 2D CT Slice (PNG or JPG)", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        st.session_state["sample_choice"] = None
        input_img = Image.open(uploaded).convert("RGB")

    if available_samples:
        st.caption("Quick-test sample slices:")
        btn_cols = st.columns(min(len(available_samples), 4))
        for idx, (label, path) in enumerate(available_samples.items()):
            with btn_cols[idx % len(btn_cols)]:
                if st.button(label, key=f"sample_{idx}", use_container_width=True):
                    st.session_state["sample_choice"] = path
    else:
        sb1, sb2, sb3 = st.columns(3)
        with sb1:
            if st.button("Try Normal", use_container_width=True):
                st.session_state["sample_choice"] = "samples/normal.png"
        with sb2:
            if st.button("Try Benign", use_container_width=True):
                st.session_state["sample_choice"] = "samples/benign.png"
        with sb3:
            if st.button("Try Malignant", use_container_width=True):
                st.session_state["sample_choice"] = "samples/malignant.png"

    if input_img is None and st.session_state["sample_choice"]:
        s_path = st.session_state["sample_choice"]
        if os.path.exists(s_path):
            input_img = Image.open(s_path).convert("RGB")
            st.caption(f"Loaded sample slice: `{s_path}`")
        else:
            st.info(
                f"Sample file `{s_path}` not found yet. Drop PNG/JPG slices into a `samples/` folder in your GitHub repo to enable one-click sample buttons."
            )

    ctrl1, ctrl2 = st.columns(2)
    with ctrl1:
        cam_method = st.selectbox(
            "Explainability method",
            ["Grad-CAM++", "LayerCAM", "Grad-CAM"],
            index=0,
            help="Grad-CAM++ and LayerCAM typically highlight tighter nodule regions than standard Grad-CAM.",
        )
    with ctrl2:
        force_v3 = st.checkbox(
            "Run malignancy check (v3) even if v2 says No Nodule",
            value=False,
        )

    if input_img is not None:
        with st.spinner(f"Running U-Net, v2, v3, and {cam_method}..."):
            img_pil = input_img.resize((IMG_SIZE, IMG_SIZE))
            img_np = np.array(img_pil, dtype=np.float32) / 255.0
            tensor = preprocess(img_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                logits_v2 = model_v2(tensor)[0]
                probs = F.softmax(logits_v2, dim=0).cpu().numpy()
                cal_probs = temp_scaled_probs(logits_v2, temperature=2.0)
                pred_idx = int(np.argmax(probs))

                ran_v3 = (model_v3 is not None) and (pred_idx > 0 or force_v3)
                if ran_v3:
                    logits_v3 = model_v3(tensor)[0]
                    malig_probs = F.softmax(logits_v3, dim=0).cpu().numpy()
                    cal_malig_probs = temp_scaled_probs(logits_v3, temperature=2.0)
                    malig_idx = int(np.argmax(malig_probs))

            cam_v2 = build_cam(model_v2, cam_method)(
                input_tensor=tensor,
                targets=[ClassifierOutputTarget(pred_idx)],
            )[0]
            overlay_v2 = show_cam_on_image(img_np, cam_v2, use_rgb=True)

            cam_v3 = None
            if ran_v3 and malig_idx is not None:
                cam_v3 = build_cam(model_v3, cam_method)(
                    input_tensor=tensor,
                    targets=[ClassifierOutputTarget(malig_idx)],
                )[0]
                overlay_v3 = show_cam_on_image(img_np, cam_v3, use_rgb=True)

            unet_mask, unet_max_p, unet_px = (None, 0.0, 0)
            if model_unet is not None:
                try:
                    unet_overlay, unet_mask, unet_max_p, unet_px = run_unet_overlay(
                        model_unet, img_pil, threshold=0.5
                    )
                except Exception:
                    unet_overlay = None

            iou_v2, hit_v2 = compute_overlap_metrics(unet_mask, cam_v2, cam_thresh=0.5)
            if cam_v3 is not None:
                iou_v3, hit_v3 = compute_overlap_metrics(unet_mask, cam_v3, cam_thresh=0.5)

        panels = [("Uploaded CT slice", input_img)]
        if unet_overlay is not None:
            cap = (
                f"U-Net mask ({unet_px} px)"
                if unet_px > 0
                else f"U-Net mask (no spot ≥0.5, max {unet_max_p:.2f})"
            )
            panels.append((cap, unet_overlay))
        panels.append((f"v2 Nodule Count ({cam_method})", overlay_v2))
        if overlay_v3 is not None:
            panels.append((f"v3 Malignancy ({cam_method})", overlay_v3))

        cols = st.columns(len(panels))
        for col, (caption, img_obj) in zip(cols, panels):
            with col:
                st.image(img_obj, caption=caption, use_container_width=True)

        if iou_v2 is not None:
            v2_stat = f"v2 vs. U-Net IoU: <b>{iou_v2*100:.1f}%</b> (Pointing Game: <b>{'HIT' if hit_v2 else 'MISS'}</b>)"
            v3_stat = (
                f" &nbsp;|&nbsp; v3 vs. U-Net IoU: <b>{iou_v3*100:.1f}%</b> (Pointing Game: <b>{'HIT' if hit_v3 else 'MISS'}</b>)"
                if iou_v3 is not None
                else ""
            )
            overlap_line = f"<div style='margin-top:8px;padding-top:8px;border-top:1px solid #4c1d95;'><b>Live Localization Check:</b> {v2_stat}{v3_stat}</div>"
        else:
            overlap_line = "<div style='margin-top:8px;padding-top:8px;border-top:1px solid #4c1d95;'><b>Live Localization Check:</b> No U-Net mask pixels ≥ 0.5 on this slice, so live IoU overlap is N/A.</div>"

        st.markdown(
            f"""
            <div class="xai-box">
                <b>How to read these visuals (and why heatmaps can look blurry):</b><br>
                • <b style="color:#4ade80;">Green mask (U-Net):</b> Trained pixel-by-pixel to highlight where a nodule physically sits on the slice.<br>
                • <b style="color:#f87171;">Red / yellow areas ({cam_method}):</b> Show which broad regions pushed the classifier's score up—<b>not</b> an exact tumor outline. ResNet-18's final layer shrinks a 384×384 slice down to 12×12, so upsampling turns small clues into wide blobs.<br>
                • <b>Why they may not overlap:</b> On LIDC-IDRI validation, <b>v2</b> Grad-CAM localization was low (IoU <code>0.0015</code>, Pointing Game <code>0.0000</code>). Comparing green vs. red lets you verify whether the classifier is looking at the nodule or surrounding context.
                {overlap_line}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="panel" style="margin-top:12px;">
                <div class="panel-label">Before you upload</div>
                <p class="body-text">
                    • Upload a <b>single 2D axial lung CT slice</b> (PNG or JPG), not a chest X-ray or PDF report.<br>
                    • Standard hospital CT files are <code>.dcm</code> (DICOM); export one slice as PNG or JPG to test it here.<br>
                    • Compare the <b>green U-Net outline</b> against the <b>red/yellow heatmaps</b> to see where each model is actually looking.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

with right_col:
    if pred_idx is not None and probs is not None:
        malig_line = ""
        if ran_v3 and malig_idx is not None and malig_probs is not None:
            malig_line = (
                f"<p class='body-text' style='margin-top:6px;'>Malignancy model (v3): "
                f"<b>{malig_labels[malig_idx]}</b> (raw: {malig_probs[malig_idx]*100:.1f}% "
                f"| calibrated: {cal_malig_probs[malig_idx]*100:.1f}%)</p>"
            )
        elif pred_idx == 0:
            malig_line = (
                "<p class='body-text' style='margin-top:6px;'>Malignancy model (v3): "
                "<b>Not triggered</b> (v2 predicted No Nodule — toggle checkbox to override)</p>"
            )

        st.markdown(
            f"""
            <div class="panel">
                <div class="panel-label">Model Output (Not a Diagnosis)</div>
                <div class="result-title">{count_labels[pred_idx]}</div>
                <p class="body-text">v2 confidence: <b>{probs[pred_idx]*100:.1f}% raw</b> "
                f"({cal_probs[pred_idx]*100:.1f}% temperature-calibrated, T=2.0)</p>
                {malig_line}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if cal_probs[pred_idx] < 0.60:
            flags.append("Low calibrated confidence on nodule counting (v2).")
        if ran_v3 and cal_malig_probs is not None and cal_malig_probs[malig_idx] < 0.65:
            flags.append("Uncertain malignancy score (v3) — borderline slice.")
        if pred_idx == 0 and force_v3 and malig_idx == 1:
            flags.append("Model disagreement: v2 predicted No Nodule, but forced v3 flagged High Suspicion.")
        if flags:
            st.markdown(
                "<div class='flag-box'><b>⚠ Needs Human Review:</b> " + " ".join(flags) + "</div>",
                unsafe_allow_html=True,
            )

        report_html = build_html_report(
            input_img, unet_overlay, overlay_v2, overlay_v3,
            count_labels[pred_idx], float(probs[pred_idx] * 100), float(cal_probs[pred_idx] * 100),
            (malig_labels[malig_idx] if ran_v3 and malig_idx is not None else None),
            (float(malig_probs[malig_idx] * 100) if ran_v3 and malig_probs is not None else 0.0),
            (float(cal_malig_probs[malig_idx] * 100) if ran_v3 and cal_malig_probs is not None else 0.0),
            cam_method, iou_v2, hit_v2, iou_v3, hit_v3, flags,
        )
        st.download_button(
            label="Download One-Page Summary Report (Printable to PDF)",
            data=report_html.encode("utf-8"),
            file_name="nodullens_ct_report.html",
            mime="text/html",
            use_container_width=True,
        )
    else:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-label">Status</div>
                <div class="result-title">No scan uploaded</div>
                <p class="body-text">Upload a 2D CT slice on the left to view the U-Net nodule mask, dual-model predictions, live overlap score, and downloadable report.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab_patient, tab_doctor = st.tabs(["Patient Guide", "Clinician & Model Audit"])

    with tab_patient:
        if pred_idx is not None:
            info = patient_content[pred_idx]
            st.markdown(
                f"""
                <div class="panel" style="margin-top:8px;">
                    <div class="panel-label">What this means</div>
                    <p class="body-text"><b>{info['summary']}</b></p>
                    <p class="body-text">{info['explain']}</p>
                    <div class="panel-label" style="margin-top:14px;">Good question to ask your doctor</div>
                    <p class="body-text">“{info['ask']}”</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="panel" style="margin-top:8px;">
                    <div class="panel-label">Understanding lung CT terms</div>
                    <p class="body-text"><b>What is a nodule?</b> A small, round spot on the lung seen on a CT scan. Most small nodules are benign scars or past infections rather than cancer.</p>
                    <p class="body-text"><b>What does Low vs. High Suspicion mean?</b> It reflects how closely the slice resembles nodules radiologists rated lower (1–2) vs. higher (4–5) for cancer risk in LIDC-IDRI—not a confirmed diagnosis.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_doctor:
        if probs is not None:
            st.markdown(
                '<div class="panel" style="margin-top:8px;"><div class="panel-label">Nodule Count Probabilities (v2) — Raw vs. Calibrated (T=2.0)</div></div>',
                unsafe_allow_html=True,
            )
            for i, name in enumerate(count_labels):
                st.progress(float(probs[i]), text=f"{name}: {probs[i]*100:.1f}% raw  |  {cal_probs[i]*100:.1f}% cal.")

        if ran_v3 and malig_probs is not None:
            st.markdown(
                '<div class="panel" style="margin-top:8px;"><div class="panel-label">Malignancy Suspicion Probabilities (v3) — Raw vs. Calibrated (T=2.0)</div></div>',
                unsafe_allow_html=True,
            )
            for i, name in enumerate(malig_labels):
                st.progress(float(malig_probs[i]), text=f"{name}: {malig_probs[i]*100:.1f}% raw  |  {cal_malig_probs[i]*100:.1f}% cal.")

        st.markdown(
            """
            <div class="panel" style="margin-top:8px;">
                <div class="panel-label">LIDC-IDRI Validation Metrics</div>
                <div class="metric-row"><span class="m-label">v2 Nodule Count (n=204 test)</span><span class="m-val">49.02% Accuracy</span></div>
                <div class="metric-row"><span class="m-label">v3 Malignancy (n=196 val/test)</span><span class="m-val">69.90% Acc &bull; 0.7737 ROC-AUC</span></div>
                <div class="metric-row"><span class="m-label">v3 Sensitivity / Specificity</span><span class="m-val">67.86% / 72.62%</span></div>
                <div class="metric-row"><span class="m-label">v3 Confusion Matrix (TN, FP, FN, TP)</span><span class="m-val">61, 23, 36, 76</span></div>
                <div class="metric-row"><span class="m-label">v3 Class Balance (Train + Val/Test)</span><span class="m-val">554 Low / 293 High Suspicion</span></div>
                <div class="metric-row"><span class="m-label">v2 Faithfulness — Insertion / Deletion AUC</span><span class="m-val">0.7439 / 0.4643</span></div>
                <div class="metric-row"><span class="m-label">v2 Stability — Noise / +3° Rot SSIM</span><span class="m-val">0.6891 / 0.8109</span></div>
                <div class="metric-row"><span class="m-label">v2 Localization — IoU / Pointing Game</span><span class="m-warn">0.0015 / 0.0000</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="note-box">
            <b>Limitations:</b> This is a research prototype, not a clinical device.
            Grad-CAM localization on v2 is poor (Pointing Game 0.0), and v3 is trained on 847 imbalanced
            LIDC-IDRI slices (554 low vs. 293 high suspicion) with 36 false negatives on the held-out
            set. Temperature scaling (T=2.0) is applied only as a heuristic to soften overconfident
            softmax scores. Do not use this output for medical decisions; always rely on a radiologist
            reading the full 3D DICOM study.
        </div>
        """,
        unsafe_allow_html=True,
    )
