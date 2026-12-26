import os
import urllib.request
import streamlit as st
import streamlit.components.v1 as components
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
    page_title="Lung CT Review Tool",
    page_icon="🫁",
    layout="wide",
)

# 1. 3D Rotating Translucent Blue Body Silhouette with Orange Lungs inside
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
        bgCanvas.style.background = '#090d16';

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
        camera.position.set(0, 0.4, 11.5);

        // Medical workspace lighting
        scene.add(new THREE.AmbientLight(0x1e293b, 0.75));
        const keyLight = new THREE.DirectionalLight(0xfff5ea, 1.2);
        keyLight.position.set(-3, 6, 7);
        scene.add(keyLight);

        const blueRimLight = new THREE.DirectionalLight(0x38bdf8, 1.5);
        blueRimLight.position.set(6, -2, 2);
        scene.add(blueRimLight);

        const orangeFillLight = new THREE.DirectionalLight(0xea580c, 0.8);
        orangeFillLight.position.set(-6, -2, -2);
        scene.add(orangeFillLight);

        const modelGroup = new THREE.Group();
        modelGroup.position.set(2.4, -0.2, -0.5);
        scene.add(modelGroup);

        // Materials
        // Translucent Deep Blue Body / Torso Shell
        const bodyMat = new THREE.MeshPhysicalMaterial({
          color: 0x1d4ed8,
          emissive: 0x091e42,
          emissiveIntensity: 0.5,
          roughness: 0.35,
          metalness: 0.1,
          transparent: true,
          opacity: 0.16,
          transmission: 0.25,
          side: THREE.DoubleSide,
          depthWrite: false
        });

        const bodyWireMat = new THREE.MeshBasicMaterial({
          color: 0x2563eb,
          wireframe: true,
          transparent: true,
          opacity: 0.08
        });

        // Translucent Anatomical Orange Lungs
        const lungMat = new THREE.MeshPhysicalMaterial({
          color: 0xf97316,
          emissive: 0xc2410c,
          emissiveIntensity: 0.4,
          roughness: 0.42,
          metalness: 0.1,
          transparent: true,
          opacity: 0.52,
          side: THREE.DoubleSide,
          depthWrite: true
        });

        const airwayMat = new THREE.MeshStandardMaterial({
          color: 0xffedd5,
          roughness: 0.4,
          transparent: true,
          opacity: 0.65
        });

        // 1. Torso / Body Silhouette (Chest cavity)
        const torsoGroup = new THREE.Group();
        const torsoGeo = new THREE.CylinderGeometry(1.6, 1.85, 4.8, 36, 18);
        const tPos = torsoGeo.attributes.position;
        for (let i = 0; i < tPos.count; i++) {
          let x = tPos.getX(i);
          let y = tPos.getY(i);
          let z = tPos.getZ(i);

          // Flatten front-to-back, widen shoulders/chest
          z *= 0.62;
          const widen = 1.0 + Math.sin((y + 2.4) / 4.8 * Math.PI) * 0.32;
          x *= widen;

          // Neck taper at top
          if (y > 1.6) {
            const nt = (2.4 - y) / 0.8;
            x *= (0.42 + 0.58 * nt);
            z *= (0.48 + 0.52 * nt);
          }
          tPos.setXYZ(i, x, y, z);
        }
        torsoGeo.computeVertexNormals();
        const torsoMesh = new THREE.Mesh(torsoGeo, bodyMat);
        const torsoWire = new THREE.Mesh(torsoGeo, bodyWireMat);
        torsoGroup.add(torsoMesh, torsoWire);
        modelGroup.add(torsoGroup);

        // 2. Trachea & Airway inside (Orange-tinted light airway)
        const trachea = new THREE.Group();
        const tube = new THREE.Mesh(
          new THREE.CylinderGeometry(0.18, 0.20, 2.0, 18, 1, true),
          airwayMat
        );
        tube.position.y = 1.85;
        trachea.add(tube);

        for (let i = 0; i < 11; i++) {
          const ring = new THREE.Mesh(
            new THREE.TorusGeometry(0.195, 0.02, 6, 20, Math.PI * 1.6),
            airwayMat
          );
          ring.rotation.x = Math.PI / 2;
          ring.rotation.z = -Math.PI * 0.3;
          ring.position.y = 0.95 + i * 0.15;
          trachea.add(ring);
        }
        modelGroup.add(trachea);

        // 3. Orange Lung Lobes
        function buildOrangeLung(side) {
          const g = new THREE.Group();
          const isLeft = side === -1;
          const geo = new THREE.SphereGeometry(1.35, 36, 36);
          const pos = geo.attributes.position;

          for (let i = 0; i < pos.count; i++) {
            let x = pos.getX(i);
            let y = pos.getY(i);
            let z = pos.getZ(i);

            y *= 1.45;
            const t = (y + 1.95) / 3.9;
            const taper = 0.52 + (1 - t) * 0.62;
            x *= (isLeft ? 0.78 : 0.86) * taper;
            z *= 0.72 * taper;

            if (y < -1.3) y = -1.3 + (y + 1.3) * 0.35;

            // Cardiac notch on left lung
            if (isLeft && x > 0.05 && y < 0.2 && y > -1.5) {
              x -= 0.32 * Math.sin(((y + 1.5) / 1.7) * Math.PI);
            }
            pos.setXYZ(i, x, y, z);
          }
          geo.computeVertexNormals();
          g.add(new THREE.Mesh(geo, lungMat));

          // Bronchial branches
          const pts = [
            new THREE.Vector3(-side * 1.05, 0.85, 0),
            new THREE.Vector3(-side * 0.45, 0.45, 0.02),
            new THREE.Vector3(0.0, 0.02, 0.04),
            new THREE.Vector3(side * 0.3, -0.75, -0.04)
          ];
          g.add(new THREE.Mesh(
            new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 20, 0.055, 8, false),
            airwayMat
          ));

          g.position.set(side * 1.25, -0.22, 0);
          return g;
        }

        modelGroup.add(buildOrangeLung(-1), buildOrangeLung(1));

        window.parent.addEventListener('resize', () => {
          const w = window.parent.innerWidth, h = window.parent.innerHeight;
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h);
        });

        // Rotation & rhythmic breathing animation
        const clock = new THREE.Clock();
        function animate() {
          requestAnimationFrame(animate);
          const t = clock.getElapsedTime();
          modelGroup.rotation.y = t * 0.25;
          modelGroup.rotation.x = Math.sin(t * 0.28) * 0.03;
          const breath = 1.0 + Math.sin(t * 1.2) * 0.016;
          modelGroup.scale.set(breath, breath, breath);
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

# 2. Clean, restrained clinical UI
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
        max-width: 1280px;
        position: relative;
        z-index: 2;
    }
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 12px;
        margin-bottom: 24px;
        border-bottom: 1px solid #262c36;
    }
    .brand {
        font-size: 16px;
        font-weight: 600;
        color: #f0f6fc;
    }
    .brand span {
        font-weight: 400;
        color: #8b949e;
        margin-left: 10px;
        font-size: 13px;
    }
    .badge {
        font-size: 11px;
        color: #8b949e;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 3px 8px;
        background: rgba(22, 27, 34, 0.8);
    }
    .page-title {
        font-size: 28px;
        font-weight: 600;
        color: #f0f6fc;
        margin: 0 0 6px 0;
        letter-spacing: -0.02em;
    }
    .page-sub {
        font-size: 14px;
        color: #9ba3b0;
        line-height: 1.5;
        margin-bottom: 18px;
        max-width: 580px;
    }
    .panel {
        background: rgba(18, 22, 29, 0.88);
        border: 1px solid #262c36;
        border-radius: 10px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .panel-label {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #8b949e;
        margin-bottom: 6px;
    }
    .result-title {
        font-size: 22px;
        font-weight: 600;
        color: #f0f6fc;
        margin: 0 0 6px 0;
    }
    .body-text {
        font-size: 13.5px;
        color: #c9d1d9;
        line-height: 1.55;
        margin: 0 0 10px 0;
    }
    .body-text:last-child { margin-bottom: 0; }
    .metric-row {
        display: flex;
        justify-content: space-between;
        padding: 8px 0;
        border-bottom: 1px solid #21262d;
        font-size: 13px;
    }
    .metric-row:last-child { border-bottom: none; padding-bottom: 0; }
    .m-label { color: #9ba3b0; }
    .m-val { color: #e6edf3; font-weight: 600; }
    .m-warn { color: #f87171; font-weight: 600; }
    .note-box {
        background: rgba(30, 27, 20, 0.88);
        border: 1px solid #5c4b1e;
        border-radius: 8px;
        padding: 12px 14px;
        font-size: 12.5px;
        color: #e6cc80;
        line-height: 1.5;
        margin-top: 10px;
    }
    div[data-testid="stFileUploader"] {
        background: rgba(18, 22, 29, 0.88);
        border: 1px dashed #30363d;
        border-radius: 10px;
        padding: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="topbar">
        <div class="brand">Lung CT Review Tool <span>REVA University Final Year Project</span></div>
        <div class="badge">Research Prototype &bull; 2D Axial CT Slices</div>
    </div>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = "best_model_v2.pth"
MODEL_URL = "https://github.com/suchitra1046/trustworthy-xai-lung-cancer/releases/download/v1.0/best_model_v2.pth"

class_labels = ["No Nodule Detected", "1 Nodule Detected", "Multiple Nodules Detected"]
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

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading model weights (first load only)..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, 3))
    m.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    m.eval()
    return m.to(device)

app_model = load_model()
cam_engine = GradCAM(model=app_model, target_layers=[app_model.layer4[-1]])

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

left_col, right_col = st.columns([1.25, 1.0], gap="large")
pred_idx = None
probs = None

with left_col:
    st.markdown(
        """
        <div class="page-title">Single-Slice Lung CT Check</div>
        <div class="page-sub">
            Upload one 2D axial lung CT image (PNG or JPG). This tool runs a ResNet-18 classifier
            trained on the LIDC-IDRI dataset and generates a Grad-CAM heatmap showing which pixels
            influenced the model's output.
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload 2D CT Slice (PNG or JPG)", type=["png", "jpg", "jpeg"])

    if uploaded is not None:
        input_img = Image.open(uploaded).convert("RGB")
        with st.spinner("Running model and computing Grad-CAM..."):
            img_pil = input_img.resize((IMG_SIZE, IMG_
