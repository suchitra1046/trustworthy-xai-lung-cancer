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
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, LayerCAM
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

        const torsoGroup = new THREE.Group();
        const torsoGeo = new THREE.CylinderGeometry(1.6, 1.85, 4.8, 36, 18);
        const tPos = torsoGeo.attributes.position;
        for (let i = 0; i < tPos.count; i++) {
          let x = tPos.getX(i);
          let y = tPos.getY(i);
          let z = tPos.getZ(i);
          z *= 0.62;
          const widen = 1.0 + Math.sin((y + 2.4) / 4.8 * Math.PI) * 0.32;
          x *= widen;
          if (y > 1.6) {
            const nt = (2.4 - y) / 0.8;
            x *= (0.42 + 0.58 * nt);
            z *= (0.48 + 0.52 * nt);
          }
          tPos.setXYZ(i, x, y, z);
        }
        torsoGeo.computeVertexNormals();
        torsoGroup.add(new THREE.Mesh(torsoGeo, bodyMat), new THREE.Mesh(torsoGeo, bodyWireMat));
        modelGroup.add(torsoGroup);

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
            if (isLeft && x > 0.05 && y < 0.2 && y > -1.5) {
              x -= 0.32 * Math.sin(((y + 1.5) / 1.7) * Math.PI);
            }
            pos.setXYZ(i, x, y, z);
          }
          geo.computeVertexNormals();
          g.add(new THREE.Mesh(geo, lungMat));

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

# 2. Clean clinical UI CSS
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
    .brand { font-size: 16px; font-weight: 600; color: #f0f6fc; }
    .brand span { font-weight: 400; color: #8b949e; margin-left: 10px; font-size: 13px; }
    .badge {
        font-size: 11px; color: #8b949e; border: 1px solid #30363d;
        border-radius: 6px; padding: 3px 8px; background: rgba(22, 27, 34, 0.85);
    }
    .page-title {
        font-size: 28px; font-weight: 600; color: #f0f6fc;
        margin: 0 0 6px 0; letter-spacing: -0.02em;
    }
    .page-sub {
        font-size: 14px; color: #9ba3b0; line-height: 1.5;
        margin-bottom: 18px; max-width: 580px;
    }
    .panel {
        background: rgba(13, 17, 23, 0.92);
        border: 1px solid #262c36;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 14px;
    }
    .panel-label {
        font-size: 11px; font-weight: 600; text-transform: uppercase;
        letter-spacing: 0.06em; color: #8b949e; margin-bottom: 6px;
    }
    .result-title { font-size: 22px; font-weight: 600; color: #f0f6fc; margin: 0 0 6px 0; }
    .body-text { font-size: 13.5px; color: #c9d1d9; line-height: 1.55; margin: 0 0 8px 0; }
    .body-text:last-child { margin-bottom: 0; }
    .metric-row {
        display: flex; justify-content: space-between;
        padding: 8px 0; border-bottom: 1px solid #21262d; font-size: 13px;
    }
    .metric-row:last-child { border-bottom: none; padding-bottom: 0; }
    .m-label { color: #9ba3b0; }
    .m-val { color: #e6edf3; font-weight: 600; }
    .m-warn { color: #f87171; font-weight: 600; }
    .note-box {
        background: rgba(30, 27, 20, 0.92);
        border: 1px solid #5c4b1e;
        border-radius: 8px;
        padding: 12px 14px;
        font-size: 12.5px;
        color: #e6cc80;
        line-height: 1.5;
        margin-top: 10px;
    }
    .flag-box {
        background: rgba(45, 22, 24, 0.92);
        border: 1px solid #8a3038;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 12.5px;
        color: #ffb3b8;
        line-height: 1.5;
        margin-top: 8px;
    }
    div[data-testid="stFileUploader"] {
        background: rgba(13, 17, 23, 0.90);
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
        <div class="badge">Research Prototype &bull; Dual XAI (v2 + v3)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

V2_PATH = "best_model_v2.pth"
V2_URL = "https://github.com/suchitra1046/trustworthy-xai-lung-cancer/releases/download/v1.0/best_model_v2.pth"

V3_PATH = "best_model_v3_malignancy.pth"
V3_URL = "https://github.com/suchitra1046/trustworthy-xai-lung-cancer/releases/download/v1.0/best_model_v3_malignancy.pth"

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

    return m2.to(device), (m3.to(device) if m3 is not None else None)


def build_cam(model, method_name):
    target_layers = [model.layer4[-1]]
    if method_name == "Grad-CAM++":
        return GradCAMPlusPlus(model=model, target_layers=target_layers)
    if method_name == "LayerCAM":
        return LayerCAM(model=model, target_layers=target_layers)
    return GradCAM(model=model, target_layers=target_layers)


def temp_scaled_probs(logits, temperature=2.0):
    return F.softmax(logits / temperature, dim=0).cpu().numpy()


model_v2, model_v3 = load_models()

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

left_col, right_col = st.columns([1.25, 1.0], gap="large")
pred_idx = None
probs = None
cal_probs = None
malig_idx = None
malig_probs = None
cal_malig_probs = None
ran_v3 = False

with left_col:
    st.markdown(
        """
        <div class="page-title">Single-Slice Lung CT Check</div>
        <div class="page-sub">
            Upload one 2D axial lung CT image (PNG or JPG). Runs both ResNet-18 models trained
            on LIDC-IDRI: <b>v2</b> (nodule count) and <b>v3</b> (benign vs. malignant suspicion),
            with side-by-side explainability heatmaps.
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload 2D CT Slice (PNG or JPG)", type=["png", "jpg", "jpeg"])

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

    if uploaded is not None:
        input_img = Image.open(uploaded).convert("RGB")
        with st.spinner(f"Running v2, v3, and {cam_method}..."):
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

            overlay_v3 = None
            if ran_v3 and malig_idx is not None:
                cam_v3 = build_cam(model_v3, cam_method)(
                    input_tensor=tensor,
                    targets=[ClassifierOutputTarget(malig_idx)],
                )[0]
                overlay_v3 = show_cam_on_image(img_np, cam_v3, use_rgb=True)

        if overlay_v3 is not None:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(input_img, caption="Uploaded CT slice", use_container_width=True)
            with c2:
                st.image(overlay_v2, caption=f"v2 Nodule Count ({cam_method})", use_container_width=True)
            with c3:
                st.image(overlay_v3, caption=f"v3 Malignancy ({cam_method})", use_container_width=True)
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.image(input_img, caption="Uploaded CT slice", use_container_width=True)
            with c2:
                st.image(overlay_v2, caption=f"v2 Nodule Count ({cam_method})", use_container_width=True)
    else:
        st.markdown(
            """
            <div class="panel" style="margin-top:12px;">
                <div class="panel-label">Before you upload</div>
                <p class="body-text">
                    • This tool expects a <b>single 2D axial lung CT slice</b>, not a chest X-ray or a PDF report.<br>
                    • Standard hospital CT files are <code>.dcm</code> (DICOM); you will need a PNG or JPG export of one slice to test it here.<br>
                    • Switch between <b>Grad-CAM++</b>, <b>LayerCAM</b>, and <b>Grad-CAM</b> above to compare how focused the heatmaps are.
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

        # Reliability / Disagreement Flag
        flags = []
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
    else:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-label">Status</div>
                <div class="result-title">No scan uploaded</div>
                <p class="body-text">Upload a 2D CT slice on the left to view dual-model predictions, side-by-side heatmaps, and reliability checks.</p>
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
                '<div class="panel" style="margin-top:8px;"><div class="panel-label">Nodule Count Probabilities (v2) — Raw vs. Calibrated (T=2.0)</div>',
                unsafe_allow_html=True,
            )
            for i, name in enumerate(count_labels):
                st.progress(float(probs[i]), text=f"{name}: {probs[i]*100:.1f}% raw  |  {cal_probs[i]*100:.1f}% cal.")
            st.markdown("</div>", unsafe_allow_html=True)

        if ran_v3 and malig_probs is not None:
            st.markdown(
                '<div class="panel" style="margin-top:8px;"><div class="panel-label">Malignancy Suspicion Probabilities (v3) — Raw vs. Calibrated (T=2.0)</div>',
                unsafe_allow_html=True,
            )
            for i, name in enumerate(malig_labels):
                st.progress(float(malig_probs[i]), text=f"{name}: {malig_probs[i]*100:.1f}% raw  |  {cal_malig_probs[i]*100:.1f}% cal.")
            st.markdown("</div>", unsafe_allow_html=True)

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
            <b>Limitations:</b> This is a student research prototype, not a clinical device.
            Grad-CAM localization on v2 is poor (Pointing Game 0.0), and v3 is trained on 847 imbalanced
            LIDC-IDRI slices (554 low vs. 293 high suspicion) with 36 false negatives on the held-out
            set. Temperature scaling (T=2.0) is applied only as a heuristic to soften overconfident
            softmax scores. Do not use this output for medical decisions; always rely on a radiologist
            reading the full 3D DICOM study.
        </div>
        """,
        unsafe_allow_html=True,
    )
