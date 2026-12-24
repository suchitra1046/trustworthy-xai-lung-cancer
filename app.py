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
    page_title="pulmoXAI — Lung Scan Guide",
    page_icon="🫁",
    layout="wide",
)

# 1. Full-screen 3D Rotating Translucent Lungs (Three.js)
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
        canvas { display: block; width: 100%; height: 100%; }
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
        bgCanvas.style.background =
          'radial-gradient(circle at 38% 50%, #17153b 0%, #090a14 55%, #040509 100%)';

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
          42,
          window.parent.innerWidth / window.parent.innerHeight,
          0.1,
          100
        );
        camera.position.set(0, 0.3, 9.2);

        scene.add(new THREE.AmbientLight(0x88bfff, 0.75));
        const keyLight = new THREE.PointLight(0x6366f1, 2.2, 30);
        keyLight.position.set(-5, 4, 6);
        scene.add(keyLight);

        const rimLight = new THREE.PointLight(0x38bdf8, 2.0, 30);
        rimLight.position.set(5, -2, 4);
        scene.add(rimLight);

        const lungGroup = new THREE.Group();
        lungGroup.position.set(-1.35, -0.15, 0);
        scene.add(lungGroup);

        const lobeGlass = new THREE.MeshPhysicalMaterial({
          color: 0x7dd3fc, emissive: 0x1e1b4b, emissiveIntensity: 0.45,
          transparent: true, opacity: 0.16, roughness: 0.25, metalness: 0.1,
          side: THREE.DoubleSide, depthWrite: false
        });
        const lobeWire = new THREE.MeshBasicMaterial({
          color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.14
        });
        const tracheaMat = new THREE.MeshStandardMaterial({
          color: 0xcbd5e1, emissive: 0x334155, emissiveIntensity: 0.4,
          transparent: true, opacity: 0.65, roughness: 0.4
        });
        const noduleMat = new THREE.MeshStandardMaterial({
          color: 0xfb7185, emissive: 0xe11d48, emissiveIntensity: 1.6, roughness: 0.2
        });

        const tracheaGroup = new THREE.Group();
        const tracheaCore = new THREE.Mesh(
          new THREE.CylinderGeometry(0.24, 0.26, 2.5, 20, 1, true), tracheaMat
        );
        tracheaCore.position.y = 2.05;
        tracheaGroup.add(tracheaCore);
        for (let i = 0; i < 11; i++) {
          const ring = new THREE.Mesh(new THREE.TorusGeometry(0.255, 0.032, 8, 24), tracheaMat);
          ring.rotation.x = Math.PI / 2;
          ring.position.y = 0.95 + i * 0.21;
          tracheaGroup.add(ring);
        }
        lungGroup.add(tracheaGroup);

        function buildLobe(side) {
          const g = new THREE.Group();
          const geo = new THREE.SphereGeometry(1.55, 28, 28);
          const pos = geo.attributes.position;
          for (let i = 0; i < pos.count; i++) {
            let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
            y *= 1.48;
            const taper = y > 0 ? Math.max(0.45, 1.0 - y * 0.22) : 1.0 + Math.abs(y) * 0.08;
            x *= 0.86 * taper; z *= 0.72 * taper;
            if (y < 0.2 && x * side < 0) x += side * 0.26 * (1 - Math.abs(y) / 2.4);
            pos.setXYZ(i, x, y, z);
          }
          geo.computeVertexNormals();
          g.add(new THREE.Mesh(geo, lobeGlass));
          const wire = new THREE.Mesh(geo, lobeWire);
          wire.scale.set(1.01, 1.01, 1.01);
          g.add(wire);

          const branchMat = new THREE.MeshBasicMaterial({
            color: 0xe0f2fe, transparent: true, opacity: 0.42
          });
          const curve = new THREE.CatmullRomCurve3([
            new THREE.Vector3(0, 0.9, 0),
            new THREE.Vector3(side * 0.85, 0.35, 0.05),
            new THREE.Vector3(side * 1.45, -0.55, 0.1),
            new THREE.Vector3(side * 1.85, -1.35, -0.05)
          ]);
          g.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 20, 0.065, 8, false), branchMat));

          const subTargets = [
            [side * 1.9, 0.6, 0.3], [side * 2.1, -0.1, -0.35],
            [side * 1.35, -1.45, 0.35], [side * 2.25, -1.1, 0.2]
          ];
          subTargets.forEach(t => {
            const sub = new THREE.CatmullRomCurve3([
              new THREE.Vector3(side * 1.05, 0.15, 0),
              new THREE.Vector3(t[0] * 0.72, t[1] * 0.6, t[2] * 0.6),
              new THREE.Vector3(t[0] * 0.85, t[1], t[2])
            ]);
            g.add(new THREE.Mesh(new THREE.TubeGeometry(sub, 12, 0.025, 6, false), branchMat));
          });
          g.position.set(side * 1.48, -0.35, 0);
          return g;
        }

        lungGroup.add(buildLobe(-1), buildLobe(1));

        const nodules = [];
        [[1.45, 0.55, 0.35, 0.16], [1.95, 0.05, 0.2, 0.12],
         [1.6, -0.55, 0.42, 0.18], [2.1, -0.95, -0.15, 0.14],
         [1.35, -1.15, 0.25, 0.11]].forEach(([x, y, z, r]) => {
          const m = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 16), noduleMat);
          m.position.set(x, y, z);
          lungGroup.add(m);
          nodules.push({ mesh: m });
        });

        const pGeo = new THREE.BufferGeometry();
        const pArr = new Float32Array(120 * 3);
        for (let i = 0; i < pArr.length; i++) pArr[i] = (Math.random() - 0.5) * 18;
        pGeo.setAttribute('position', new THREE.BufferAttribute(pArr, 3));
        const particles = new THREE.Points(
          pGeo,
          new THREE.PointsMaterial({ color: 0x38bdf8, size: 0.045, transparent: true, opacity: 0.45 })
        );
        scene.add(particles);

        window.parent.addEventListener('resize', () => {
          const w = window.parent.innerWidth, h = window.parent.innerHeight;
          camera.aspect = w / h; camera.updateProjectionMatrix(); renderer.setSize(w, h);
        });

        const clock = new THREE.Clock();
        function animate() {
          requestAnimationFrame(animate);
          const t = clock.getElapsedTime();
          lungGroup.rotation.y = t * 0.38;
          lungGroup.rotation.x = Math.sin(t * 0.45) * 0.08;
          const breath = 1.0 + Math.sin(t * 1.4) * 0.025;
          lungGroup.scale.set(breath, breath, breath);
          particles.rotation.y = t * 0.04;
          nodules.forEach((n, idx) => {
            const s = 1.0 + Math.sin(t * 3.0 + idx) * 0.22;
            n.mesh.scale.set(s, s, s);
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

# 2. Frosted-glass Dark Medical UI
st.markdown(
    """
    <style>
    .stApp {
        background: transparent !important;
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    [data-testid="stHeader"] { background: transparent !important; }
    .block-container {
        padding-top: 1.5rem; padding-bottom: 2rem;
        max-width: 1380px; position: relative; z-index: 2;
    }
    .topbar {
        display: flex; justify-content: space-between; align-items: center;
        margin-bottom: 1.4rem; padding-bottom: 0.75rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    .brand { font-size: 18px; font-weight: 800; letter-spacing: -0.02em; color: #ffffff; }
    .brand span {
        font-weight: 400; color: rgba(226, 232, 240, 0.68); margin-left: 10px;
        font-size: 14px; border-left: 1px solid rgba(255, 255, 255, 0.2); padding-left: 10px;
    }
    .pill-date {
        background: rgba(255, 255, 255, 0.08); border: 1px solid rgba(255, 255, 255, 0.16);
        backdrop-filter: blur(12px); border-radius: 999px;
        padding: 6px 14px; font-size: 12px; color: #e2e8f0;
    }
    .hero-heading {
        font-size: 38px; font-weight: 700; line-height: 1.14;
        letter-spacing: -0.03em; color: #ffffff; margin: 0 0 8px 0;
        text-shadow: 0 8px 30px rgba(0, 0, 0, 0.7);
    }
    .hero-sub {
        font-size: 14.5px; color: rgba(226, 232, 240, 0.82);
        line-height: 1.5; margin-bottom: 16px; max-width: 560px;
    }
    .glass-card {
        background: rgba(12, 14, 24, 0.58); border: 1px solid rgba(255, 255, 255, 0.12);
        backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
        border-radius: 20px; padding: 20px 22px; margin-bottom: 16px;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.42);
    }
    .conclusion-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.44) 0%, rgba(30, 27, 75, 0.72) 60%, rgba(15, 23, 42, 0.78) 100%);
        border: 1px solid rgba(165, 180, 252, 0.3);
        backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
        border-radius: 20px; padding: 22px; margin-bottom: 16px;
        box-shadow: 0 20px 50px rgba(67, 56, 202, 0.24);
    }
    .card-tag {
        display: inline-block; font-size: 10.5px; font-weight: 700;
        letter-spacing: 0.08em; text-transform: uppercase;
        color: #7dd3fc; margin-bottom: 6px;
    }
    .card-title { font-size: 15px; font-weight: 600; color: #ffffff; margin: 0 0 8px 0; }
    .pred-big { font-size: 26px; font-weight: 800; color: #ffffff; margin: 4px 0 8px 0; }
    .pred-desc { font-size: 13.5px; color: rgba(226, 232, 240, 0.88); line-height: 1.5; margin-bottom: 12px; }
    .step-list { font-size: 13px; color: rgba(226, 232, 240, 0.85); line-height: 1.6; padding-left: 18px; margin: 0; }
    .mini-metrics {
        display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;
        padding-top: 12px; border-top: 1px solid rgba(255, 255, 255, 0.14);
    }
    .mini-label { font-size: 11px; color: rgba(226, 232, 240, 0.65); }
    .mini-val { font-size: 15px; font-weight: 700; color: #f8fafc; margin-top: 2px; }
    .audit-row {
        display: flex; justify-content: space-between; align-items: center;
        padding: 9px 0; border-bottom: 1px solid rgba(255, 255, 255, 0.08); font-size: 13px;
    }
    .audit-row:last-child { border-bottom: none; padding-bottom: 0; }
    .audit-name { color: rgba(226, 232, 240, 0.82); }
    .audit-val { font-weight: 700; color: #38bdf8; }
    .audit-warn { font-weight: 700; color: #fb7185; }
    .disclaimer {
        font-size: 12px; color: rgba(253, 230, 138, 0.92);
        background: rgba(120, 53, 15, 0.34); border: 1px solid rgba(245, 158, 11, 0.32);
        border-radius: 14px; padding: 12px 16px; margin-top: 12px; backdrop-filter: blur(12px);
        line-height: 1.45;
    }
    div[data-testid="stFileUploader"] {
        background: rgba(12, 14, 24, 0.58);
        border: 1px dashed rgba(148, 163, 184, 0.38);
        border-radius: 16px; padding: 10px; backdrop-filter: blur(14px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Top Bar
st.markdown(
    """
    <div class="topbar">
        <div class="brand">pulmoXAI <span>Lung CT Screening Assistant &bull; REVA University</span></div>
        <div class="pill-date">For Doctors &amp; Patients</div>
    </div>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = "best_model_v2.pth"
MODEL_URL = "https://github.com/suchitra1046/trustworthy-xai-lung-cancer/releases/download/v1.0/best_model_v2.pth"

class_names = ["No Tumor Detected", "Single Nodule Detected", "Multiple Nodules Detected"]
patient_guides = {
    0: {
        "headline": "No clear lung nodule spotted in this slice",
        "meaning": "The AI did not detect any suspicious spot (nodule) in this specific CT image slice. Keep in mind that a full lung scan has many slices—only a radiologist reviewing the entire scan can confirm everything is clear.",
        "next": "Share your full CT report with your doctor and continue any routine follow-ups they recommend.",
    },
    1: {
        "headline": "One possible spot (nodule) flagged for review",
        "meaning": "A lung nodule is a small, round spot on the lung. Most small nodules are actually harmless (such as old scars or past infections), not cancer—but a doctor should always check its exact size and shape.",
        "next": "Ask your doctor to review the original CT slices and discuss whether a repeat scan or closer look is needed.",
    },
    2: {
        "headline": "Multiple possible spots flagged for review",
        "meaning": "The AI noticed patterns that look like more than one small spot in this CT slice. Multiple spots can have many non-cancerous causes (like inflammation or past infection) as well as conditions that need medical attention.",
        "next": "Schedule a prompt review with a pulmonologist or radiologist using the complete set of CT scans.",
    },
}

IMG_SIZE = 384
device = torch.device("cpu")

@st.cache_resource
def load_v2_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Loading AI model (one-time setup)..."):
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

left_col, right_col = st.columns([1.32, 0.98], gap="large")
pred_idx = None
probs = None

with left_col:
    st.markdown(
        """
        <div class="hero-heading">Clearer lung scan<br>insights for everyone</div>
        <div class="hero-sub">
            Upload a single 2D lung CT slice to see a <b>plain-language explanation for patients</b>
            alongside an <b>AI reliability summary for doctors</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload a Lung CT Image (PNG / JPG)",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded is not None:
        input_img = Image.open(uploaded).convert("RGB")
        with st.spinner("Reading CT image & highlighting focus areas..."):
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

        img_c1, img_c2 = st.columns(2)
        with img_c1:
            st.image(input_img, caption="Original CT Slice", use_container_width=True)
        with img_c2:
            st.image(overlay, caption="AI Focus Heatmap (Red = Most Influential)", use_container_width=True)
    else:
        st.markdown(
            """
            <div class="glass-card" style="margin-top: 12px;">
                <div class="card-tag">How to Use</div>
                <ul class="step-list">
                    <li><b>Upload</b> a 2D axial lung CT image (PNG or JPG) above.</li>
                    <li><b>Patients:</b> Read the plain-English summary explaining what the result means and what to ask your doctor.</li>
                    <li><b>Doctors:</b> Switch to the Clinician tab on the right to inspect probabilities and known AI limitations.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

with right_col:
    if pred_idx is not None and probs is not None:
        guide = patient_guides[pred_idx]
        conf_pct = f"{probs[pred_idx]*100:.1f}%"
        st.markdown(
            f"""
            <div class="conclusion-card">
                <div class="card-tag">AI Screening Summary</div>
                <div class="pred-big">{class_names[pred_idx]}</div>
                <div class="pred-desc">{guide['headline']} (Model confidence: <b>{conf_pct}</b>)</div>
                <div class="mini-metrics">
                    <div><div class="mini-label">No Tumor</div><div class="mini-val">{probs[0]*100:.1f}%</div></div>
                    <div><div class="mini-label">1 Nodule</div><div class="mini-val">{probs[1]*100:.1f}%</div></div>
                    <div><div class="mini-label">Multiple</div><div class="mini-val">{probs[2]*100:.1f}%</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="conclusion-card">
                <div class="card-tag">Waiting for Scan</div>
                <div class="pred-big">Upload a CT Slice</div>
                <div class="pred-desc">
                    Once you upload an image, you will see both a simple explanation for patients
                    and a detailed reliability breakdown for doctors.
                </div>
                <div class="mini-metrics">
                    <div><div class="mini-label">Scans Studied</div><div class="mini-val">1,018</div></div>
                    <div><div class="mini-label">Test Accuracy</div><div class="mini-val">49.0%</div></div>
                    <div><div class="mini-label">AI Heatmaps</div><div class="mini-val">Grad-CAM</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    patient_tab, doctor_tab = st.tabs(["For Patients (Simple Guide)", "For Doctors (Clinical & AI Audit)"])

    with patient_tab:
        if pred_idx is not None:
            g = patient_guides[pred_idx]
            st.markdown(
                f"""
                <div class="glass-card" style="margin-top:8px;">
                    <div class="card-title">What does this mean?</div>
                    <div class="pred-desc">{g['meaning']}</div>
                    <div class="card-title">Recommended Next Step</div>
                    <div class="pred-desc" style="margin-bottom:0;">{g['next']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="glass-card" style="margin-top:8px;">
                    <div class="card-title">What the colors on the scan mean</div>
                    <div class="pred-desc">
                        When a scan is analyzed, <b>warm red/yellow areas</b> show which parts of the image
                        the AI looked at most closely—not necessarily where cancer is located.
                    </div>
                    <div class="card-title">Important to know</div>
                    <div class="pred-desc" style="margin-bottom:0;">
                        Most lung spots found on CT scans are harmless. Always discuss your full scan and
                        symptoms with a qualified doctor.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with doctor_tab:
        if probs is not None:
            st.markdown('<div class="glass-card" style="margin-top:8px;"><div class="card-title">Class Probability Breakdown</div>', unsafe_allow_html=True)
            for i, name in enumerate(class_names):
                st.progress(float(probs[i]), text=f"{name}: {probs[i]*100:.1f}%")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            """
            <div class="glass-card" style="margin-top:8px;">
                <div class="card-title">Model Reliability &amp; XAI Audit (LIDC-IDRI)</div>
                <div class="audit-row"><span class="audit-name">Architecture / Resolution</span><span class="audit-val">ResNet-18 v2 (384&times;384)</span></div>
                <div class="audit-row"><span class="audit-name">3-Class Test Accuracy (n=204)</span><span class="audit-val">49.02%</span></div>
                <div class="audit-row"><span class="audit-name">Faithfulness (Insertion / Deletion AUC)</span><span class="audit-val">0.7439 / 0.4643</span></div>
                <div class="audit-row"><span class="audit-name">Stability (Noise / +3&deg; Rot SSIM)</span><span class="audit-val">0.6891 / 0.8109</span></div>
                <div class="audit-row"><span class="audit-name">Localization (IoU / Pointing Game)</span><span class="audit-warn">0.0015 / 0.0000</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="disclaimer">
            <b>Medical Disclaimer:</b> This is an academic research prototype—<b>not a medical diagnosis</b>.
            Because the model has moderate accuracy (49.0%) and low nodule localization (Pointing Game = 0.0),
            every decision must be made by a qualified radiologist or physician reviewing the full 3D CT study.
        </div>
        """,
        unsafe_allow_html=True,
    )
