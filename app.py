import base64
import io
import os
import urllib.request
from datetime import datetime

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import models, transforms

APP_TITLE = "NodulLens"
APP_SUBTITLE = "Explainable Lung CT Workstation"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🫁",
    layout="wide",
)

V2_PATH = "best_model_v2.pth"
V2_URL = "https://github.com/suchitra1046/trustworthy-xai-lung-cancer/releases/download/v1.0/best_model_v2.pth"

V3_PATH = "best_model_v3_malignancy.pth"
V3_URL = "https://github.com/suchitra1046/trustworthy-xai-lung-cancer/releases/download/v1.0/best_model_v3_malignancy.pth"

UNET_PATH = "unet_best.pth"
UNET_URL = "https://github.com/suchitra1046/trustworthy-xai-lung-cancer/releases/download/v1.0/unet_best.pth"

IMG_SIZE = 384
TEMPERATURE = 2.0
DEVICE = torch.device("cpu")

count_labels = ["No Nodule Detected", "1 Nodule Detected", "Multiple Nodules Detected"]
malig_labels = ["Low Suspicion (Benign-like)", "High Suspicion (Malignant-like)"]

patient_content = {
    0: {
        "summary": "This single CT slice did not show a clear lung nodule.",
        "explain": (
            "A chest CT scan contains many thin cross-sections. Even if this one slice looks clear, "
            "a small spot can still appear on slices above or below it."
        ),
        "ask": "Has the radiologist reviewed the complete scan, and when is my next routine check?",
    },
    1: {
        "summary": "This slice shows a pattern consistent with one small spot (nodule).",
        "explain": (
            "Most small lung nodules are not cancer—many are harmless scars or old inflammation. "
            "Doctors judge risk from the full scan, size, shape, and any prior scans."
        ),
        "ask": "What size is the spot on the full report, do you have older scans to compare, and do I need a follow-up scan?",
    },
    2: {
        "summary": "This slice shows patterns consistent with more than one spot (nodule).",
        "explain": (
            "Multiple small spots on a CT slice often reflect past infections, airway irritation, "
            "or benign tissue, and still need a specialist’s review of the full study."
        ),
        "ask": "Should a chest specialist review the full scan, and what follow-up timing makes sense for me?",
    },
}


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
    m2.load_state_dict(torch.load(V2_PATH, map_location=DEVICE))
    m2.eval()

    m3 = None
    try:
        if not os.path.exists(V3_PATH):
            with st.spinner("Downloading suspicion model (v3)..."):
                urllib.request.urlretrieve(V3_URL, V3_PATH)
        m3 = models.resnet18(weights=None)
        m3.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m3.fc.in_features, 2))
        m3.load_state_dict(torch.load(V3_PATH, map_location=DEVICE))
        m3.eval()
    except Exception:
        m3 = None

    unet = None
    try:
        if not os.path.exists(UNET_PATH):
            with st.spinner("Downloading contour segmentation model (U-Net)..."):
                urllib.request.urlretrieve(UNET_URL, UNET_PATH)
        sd = torch.load(UNET_PATH, map_location=DEVICE, weights_only=False)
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

    return m2.to(DEVICE), m3, unet


def build_cam(model, method_name):
    target_layers = [model.layer4[-1]]
    if method_name == "Grad-CAM++":
        return GradCAMPlusPlus(model=model, target_layers=target_layers)
    if method_name == "LayerCAM":
        return LayerCAM(model=model, target_layers=target_layers)
    return GradCAM(model=model, target_layers=target_layers)


def temp_scaled_probs(logits, temperature=TEMPERATURE):
    return F.softmax(logits / temperature, dim=0).cpu().numpy()


def run_unet_contour(unet_model, img_pil, threshold=0.5):
    in_ch = unet_model.enc1.block[0].in_channels
    img_resized = img_pil.resize((256, 256))
    if in_ch == 1:
        arr = np.array(img_resized.convert("L"), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(DEVICE)
    else:
        arr = np.array(img_resized.convert("RGB"), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        mask_prob = torch.sigmoid(unet_model(t))[0, 0].cpu().numpy()

    mask_bin = (mask_prob >= threshold).astype(np.uint8)
    mask_full = (
        np.array(Image.fromarray(mask_bin * 255).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)) > 127
    )

    # Crisp contour outline instead of heavy solid fill
    eroded = np.array(
        Image.fromarray(mask_full.astype(np.uint8) * 255).filter(Image.MinFilter(3))
    ) > 127
    contour = np.logical_and(mask_full, np.logical_not(eroded))

    base_rgb = np.array(img_pil.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    overlay = base_rgb.copy()
    if contour.any():
        overlay[contour, 0] = 0.15
        overlay[contour, 1] = 0.95
        overlay[contour, 2] = 0.45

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


def render_centered_3d_lung(dimmed: bool):
    opacity = "0.22" if dimmed else "0.95"
    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <head>
          <style>
            html, body {{
              margin: 0; padding: 0; overflow: hidden;
              background: transparent; width: 100%; height: 100%;
            }}
          </style>
        </head>
        <body>
          <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
          <script>
            const hostDoc = window.parent ? window.parent.document : document;
            let bgCanvas = hostDoc.getElementById('lung-3d-bg');
            if (!bgCanvas) {{
              bgCanvas = document.createElement('canvas');
              bgCanvas.id = 'lung-3d-bg';
              bgCanvas.style.position = 'fixed';
              bgCanvas.style.top = '0';
              bgCanvas.style.left = '0';
              bgCanvas.style.width = '100vw';
              bgCanvas.style.height = '100vh';
              bgCanvas.style.zIndex = '-1';
              bgCanvas.style.pointerEvents = 'none';
              bgCanvas.style.transition = 'opacity 0.35s ease';
              hostDoc.body.appendChild(bgCanvas);
            }}
            bgCanvas.style.opacity = '{opacity}';

            const renderer = new THREE.WebGLRenderer({{ canvas: bgCanvas, antialias: true, alpha: true }});
            renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
            renderer.setSize(window.parent.innerWidth, window.parent.innerHeight);

            const scene = new THREE.Scene();
            const camera = new THREE.PerspectiveCamera(
              34,
              window.parent.innerWidth / window.parent.innerHeight,
              0.1,
              100
            );
            camera.position.set(0, 0.2, 10.6);

            scene.add(new THREE.AmbientLight(0x94a3b8, 0.65));
            const keyLight = new THREE.DirectionalLight(0xf8fafc, 1.15);
            keyLight.position.set(-4, 6, 7);
            scene.add(keyLight);

            const rimLight = new THREE.DirectionalLight(0x64748b, 0.9);
            rimLight.position.set(5, -2, 3);
            scene.add(rimLight);

            const modelGroup = new THREE.Group();
            modelGroup.position.set(0, -0.25, 0);
            scene.add(modelGroup);

            const lungMat = new THREE.MeshPhysicalMaterial({{
              color: 0xb87a72,
              emissive: 0x261414,
              emissiveIntensity: 0.25,
              roughness: 0.62,
              metalness: 0.05,
              transparent: true,
              opacity: 0.56,
              side: THREE.DoubleSide
            }});

            const airwayMat = new THREE.MeshStandardMaterial({{
              color: 0xcbd5e1,
              roughness: 0.55,
              metalness: 0.05,
              transparent: true,
              opacity: 0.72
            }});

            const trachea = new THREE.Mesh(
              new THREE.CylinderGeometry(0.18, 0.20, 2.0, 20, 1, true),
              airwayMat
            );
            trachea.position.y = 1.75;
            modelGroup.add(trachea);

            for (let i = 0; i < 11; i++) {{
              const ring = new THREE.Mesh(
                new THREE.TorusGeometry(0.195, 0.018, 6, 20),
                airwayMat
              );
              ring.rotation.x = Math.PI / 2;
              ring.position.y = 0.92 + i * 0.15;
              modelGroup.add(ring);
            }}

            function buildLobe(side) {{
              const isLeft = side === -1;
              const geo = new THREE.SphereGeometry(1.32, 36, 36);
              const pos = geo.attributes.position;
              for (let i = 0; i < pos.count; i++) {{
                let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
                y *= 1.45;
                const t = (y + 1.9) / 3.8;
                const taper = 0.50 + (1 - t) * 0.64;
                x *= (isLeft ? 0.78 : 0.86) * taper;
                z *= 0.70 * taper;
                if (y < -1.25) y = -1.25 + (y + 1.25) * 0.35;
                if (isLeft && x > 0.05 && y < 0.2 && y > -1.45) {{
                  x -= 0.30 * Math.sin(((y + 1.45) / 1.65) * Math.PI);
                }}
                pos.setXYZ(i, x, y, z);
              }}
              geo.computeVertexNormals();
              const g = new THREE.Group();
              g.add(new THREE.Mesh(geo, lungMat));

              const pts = [
                new THREE.Vector3(-side * 0.95, 0.78, 0),
                new THREE.Vector3(-side * 0.42, 0.40, 0.02),
                new THREE.Vector3(0.0, 0.0, 0.04),
                new THREE.Vector3(side * 0.28, -0.72, -0.04)
              ];
              g.add(new THREE.Mesh(
                new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 18, 0.05, 8, false),
                airwayMat
              ));
              g.position.set(side * 1.20, -0.25, 0);
              return g;
            }}

            modelGroup.add(buildLobe(-1), buildLobe(1));

            window.parent.addEventListener('resize', () => {{
              const w = window.parent.innerWidth;
              const h = window.parent.innerHeight;
              camera.aspect = w / h;
              camera.updateProjectionMatrix();
              renderer.setSize(w, h);
            }});

            const clock = new THREE.Clock();
            function animate() {{
              requestAnimationFrame(animate);
              const t = clock.getElapsedTime();
              modelGroup.rotation.y = t * 0.18;
              const breath = 1.0 + Math.sin(t * 1.1) * 0.015;
              modelGroup.scale.set(breath, breath, breath);
              renderer.render(scene, camera);
            }}
            animate();
          </script>
        </body>
        </html>
        """,
        height=0,
        width=0,
    )


def build_doctor_report(
    input_img, unet_overlay, overlay_v2, overlay_v3,
    count_label, raw_v2, cal_v2, malig_label, raw_v3, cal_v3,
    cam_method, iou_v2, hit_v2, iou_v3, hit_v3, flags,
):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    cards = [f'<div class="card"><img src="data:image/png;base64,{img_to_b64(input_img)}"><p>Single Axial Slice</p></div>']
    if unet_overlay is not None:
        cards.append(f'<div class="card"><img src="data:image/png;base64,{img_to_b64(unet_overlay)}"><p>U-Net Contour (Green)</p></div>')
    cards.append(f'<div class="card"><img src="data:image/png;base64,{img_to_b64(overlay_v2)}"><p>{cam_method} Context (v2)</p></div>')
    if overlay_v3 is not None:
        cards.append(f'<div class="card"><img src="data:image/png;base64,{img_to_b64(overlay_v3)}"><p>{cam_method} Context (v3)</p></div>')

    v3_summary = (
        f"{malig_label} (raw {raw_v3:.1f}%, softened {cal_v3:.1f}%)"
        if malig_label else "Not run on this slice"
    )
    overlap_bits = []
    if iou_v2 is not None:
        overlap_bits.append(f"Spot-count map vs. contour overlap: {iou_v2*100:.1f}% (peak inside contour: {'Yes' if hit_v2 else 'No'})")
    if iou_v3 is not None:
        overlap_bits.append(f"Suspicion map vs. contour overlap: {iou_v3*100:.1f}% (peak inside contour: {'Yes' if hit_v3 else 'No'})")
    overlap_text = "; ".join(overlap_bits) if overlap_bits else "No contour pixels met threshold on this slice."
    flag_html = f'<div class="warn"><b>Human Review Required:</b> {" ".join(flags)}</div>' if flags else ""

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{APP_TITLE} — Clinician Note</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #111827; max-width: 960px; margin: 24px auto; padding: 0 20px; }}
  .meta {{ color: #4b5563; font-size: 13px; margin-bottom: 16px; }}
  .grid {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 14px 0; }}
  .card {{ flex: 1; min-width: 190px; border: 1px solid #d1d5db; border-radius: 6px; padding: 8px; text-align: center; }}
  .card img {{ width: 100%; border-radius: 4px; }}
  .card p {{ margin: 6px 0 0; font-size: 12px; font-weight: 600; }}
  .box {{ background: #f9fafb; border: 1px solid #d1d5db; border-radius: 6px; padding: 14px; margin: 12px 0; font-size: 14px; line-height: 1.5; }}
  .warn {{ background: #fef2f2; border: 1px solid #fca5a5; color: #991b1b; padding: 10px 14px; border-radius: 6px; margin: 12px 0; }}
  @media print {{ .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <button class="no-print" onclick="window.print()" style="float:right;padding:8px 14px;">Print / Save PDF</button>
  <h2>Clinician Note — {APP_TITLE}</h2>
  <div class="meta">Generated {ts} &bull; Single-slice research aid (not a diagnostic report)</div>
  <div class="grid">{''.join(cards)}</div>
  <div class="box">
    <p><b>What the software is identifying:</b></p>
    <ul>
      <li><b>Spot-count estimate:</b> {count_label} (raw {raw_v2:.1f}%, softened {cal_v2:.1f}%). This is a rough slice-level count guess, not a complete chest read.</li>
      <li><b>Cancer-likelihood pattern score:</b> {v3_summary}. Reflects similarity to past LIDC-IDRI cases rated low vs. high suspicion—not pathology.</li>
      <li><b>Contour &amp; overlap:</b> {overlap_text}</li>
    </ul>
    <p><b>What is currently unreliable / limits to watch:</b></p>
    <ul>
      <li><b>Missed cancers remain possible:</b> Validation had 36 false negatives (0.7737 ROC-AUC); a low-suspicion score cannot rule out malignancy.</li>
      <li><b>Color maps are not tumor borders:</b> Heatmaps often highlight surrounding lung, vessels, or chest wall rather than the nodule.</li>
      <li><b>Single-slice blind spot:</b> Nodules on adjacent slices, motion/noise, and prior-scan growth are outside this view.</li>
    </ul>
    <p><b>Required action:</b> Correlate with the full 3D DICOM study, prior imaging, and local/Fleischner follow-up standards.</p>
  </div>
  {flag_html}
</body>
</html>"""


def build_patient_report(count_idx, malig_label, flags):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    info = patient_content[count_idx]
    note_line = f"<p><b>Extra check requested:</b> A specialist should double-check this slice ({' '.join(flags)})</p>" if flags else ""
    malig_line = f"<p><b>Pattern note:</b> {malig_label} (this is a computer pattern check, not a cancer diagnosis).</p>" if malig_label else ""
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{APP_TITLE} — Patient Summary</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #111827; max-width: 780px; margin: 28px auto; padding: 0 20px; line-height: 1.6; }}
  .box {{ background: #f9fafb; border: 1px solid #d1d5db; border-radius: 6px; padding: 16px; margin: 14px 0; }}
  @media print {{ .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <button class="no-print" onclick="window.print()" style="float:right;padding:8px 14px;">Print / Save PDF</button>
  <h2>Your CT Slice Summary</h2>
  <div style="color:#4b5563;font-size:13px;">Generated {ts}</div>
  <div class="box">
    <p><b>{info['summary']}</b></p>
    <p>{info['explain']}</p>
    {malig_line}
    {note_line}
    <p><b>Questions to ask your doctor:</b> “{info['ask']}”</p>
  </div>
  <p style="font-size:12px;color:#4b5563;">This research summary cannot diagnose or rule out any condition. Always rely on your care team’s full scan review.</p>
</body>
</html>"""


st.markdown(
    """
    <style>
    .stApp { background: #0b0e14 !important; color: #e2e8f0; }
    [data-testid="stHeader"] { background: transparent !important; }
    .block-container { padding-top: 1.2rem; max-width: 1320px; }
    .topbar { display:flex; justify-content:space-between; align-items:center; padding-bottom:10px; margin-bottom:18px; border-bottom:1px solid #1f242d; }
    .brand { font-size:16px; font-weight:600; color:#f8fafc; }
    .brand span { font-size:13px; color:#94a3b8; font-weight:400; margin-left:10px; }
    .pill { font-size:11px; color:#94a3b8; border:1px solid #262c36; border-radius:4px; padding:3px 8px; background:#11161f; }
    .panel { background:rgba(15, 20, 29, 0.92); border:1px solid #1f242d; border-radius:8px; padding:14px 16px; margin-bottom:12px; }
    .label { font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:#94a3b8; margin-bottom:4px; }
    .title { font-size:21px; font-weight:600; color:#f8fafc; margin:0 0 6px 0; }
    .flag { background:#2a1417; border:1px solid #7f1d1d; color:#fecaca; border-radius:6px; padding:10px 12px; font-size:13px; margin-bottom:12px; }
    .warn { background:#221c0e; border:1px solid #5c4b1e; color:#fde68a; border-radius:6px; padding:10px 12px; font-size:12.5px; margin-top:8px; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="topbar"><div class="brand">{APP_TITLE}<span>{APP_SUBTITLE}</span></div><div class="pill">Research Prototype &bull; Single-Slice Upload</div></div>',
    unsafe_allow_html=True,
)

model_v2, model_v3, model_unet = load_models()

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

uploaded = st.file_uploader("Upload one 2D axial lung CT slice (PNG or JPG)", type=["png", "jpg", "jpeg"])
input_img = Image.open(uploaded).convert("RGB") if uploaded is not None else None

render_centered_3d_lung(dimmed=(input_img is not None))

if input_img is None:
    st.markdown(
        """
        <div class="panel" style="max-width:620px;margin:28vh auto 0 auto;text-align:center;">
            <div class="label">Idle Workstation</div>
            <div class="title">Upload a 2D axial CT slice to begin</div>
            <div style="font-size:13px;color:#94a3b8;">
                Export one slice from a CT study as PNG or JPG. Green outlines show U-Net contour estimates;
                heatmaps remain secondary classifier context.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

left, right = st.columns([1.3, 1.0], gap="large")

with left:
    c1, c2 = st.columns(2)
    with c1:
        cam_method = st.selectbox("Context map (unverified localization)", ["Grad-CAM++", "LayerCAM", "Grad-CAM"], index=0)
    with c2:
        force_v3 = st.checkbox("Run suspicion check (v3) even if 0 nodules", value=False)

    img_pil = input_img.resize((IMG_SIZE, IMG_SIZE))
    img_np = np.array(img_pil, dtype=np.float32) / 255.0
    tensor = preprocess(img_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits_v2 = model_v2(tensor)[0]
        probs = F.softmax(logits_v2, dim=0).cpu().numpy()
        cal_probs = temp_scaled_probs(logits_v2, TEMPERATURE)
        pred_idx = int(np.argmax(probs))

        ran_v3 = (model_v3 is not None) and (pred_idx > 0 or force_v3)
        malig_idx = None
        malig_probs = None
        cal_malig_probs = None
        if ran_v3:
            logits_v3 = model_v3(tensor)[0]
            malig_probs = F.softmax(logits_v3, dim=0).cpu().numpy()
            cal_malig_probs = temp_scaled_probs(logits_v3, TEMPERATURE)
            malig_idx = int(np.argmax(malig_probs))

    cam_v2 = build_cam(model_v2, cam_method)(input_tensor=tensor, targets=[ClassifierOutputTarget(pred_idx)])[0]
    overlay_v2 = show_cam_on_image(img_np, cam_v2, use_rgb=True)

    overlay_v3 = None
    cam_v3 = None
    if ran_v3 and malig_idx is not None:
        cam_v3 = build_cam(model_v3, cam_method)(input_tensor=tensor, targets=[ClassifierOutputTarget(malig_idx)])[0]
        overlay_v3 = show_cam_on_image(img_np, cam_v3, use_rgb=True)

    unet_overlay, unet_mask, unet_max_p, unet_px = None, None, 0.0, 0
    if model_unet is not None:
        try:
            unet_overlay, unet_mask, unet_max_p, unet_px = run_unet_contour(model_unet, img_pil, threshold=0.5)
        except Exception:
            unet_overlay = None

    iou_v2, hit_v2 = compute_overlap_metrics(unet_mask, cam_v2, cam_thresh=0.5)
    iou_v3, hit_v3 = compute_overlap_metrics(unet_mask, cam_v3, cam_thresh=0.5) if cam_v3 is not None else (None, None)

    panels = [("Uploaded Slice", input_img)]
    if unet_overlay is not None:
        cap = f"U-Net Contour ({unet_px} px)" if unet_px > 0 else f"U-Net Contour (none ≥0.5, max {unet_max_p:.2f})"
        panels.append((cap, unet_overlay))
    panels.append((f"{cam_method} Context (v2)", overlay_v2))
    if overlay_v3 is not None:
        panels.append((f"{cam_method} Context (v3)", overlay_v3))

    p_cols = st.columns(len(panels))
    for col, (cap, im) in zip(p_cols, panels):
        with col:
            st.image(im, caption=cap, use_container_width=True)

    overlap_msg = (
        f"v2 vs. U-Net IoU: <span class='mono'>{iou_v2*100:.1f}%</span> (hit: <span class='mono'>{hit_v2}</span>)"
        if iou_v2 is not None else "Live IoU: <span class='mono'>N/A</span> (no U-Net contour ≥ 0.5)"
    )
    st.markdown(
        f"""
        <div class="panel">
            <div class="label">Spatial Reading</div>
            <div style="font-size:13px;color:#cbd5e1;">
                Primary location cue: <b>green U-Net contour</b>. Secondary context: <b>{cam_method}</b> (do not treat as a tumor border).<br>
                {overlap_msg}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    flags = []
    if unet_px == 0:
        flags.append("No U-Net contour detected on this slice.")
    if cal_probs[pred_idx] < 0.60:
        flags.append("Low confidence on spot-count estimate.")
    if ran_v3 and cal_malig_probs is not None and cal_malig_probs[malig_idx] < 0.65:
        flags.append("Borderline suspicion score.")
    if pred_idx == 0 and force_v3 and malig_idx == 1:
        flags.append("Disagreement: 0 nodules estimated, but suspicion check flagged high.")

    malig_text = (
        f"{malig_labels[malig_idx]} (raw {malig_probs[malig_idx]*100:.1f}%, softened {cal_malig_probs[malig_idx]*100:.1f}%)"
        if ran_v3 and malig_idx is not None else "Not run on this slice"
    )

    st.markdown(
        f"""
        <div class="panel">
            <div class="label">Slice Triage Output (Not a Diagnosis)</div>
            <div class="title">{count_labels[pred_idx]}</div>
            <div style="font-size:13px;color:#cbd5e1;">
                Count confidence: <b>{probs[pred_idx]*100:.1f}% raw</b> ({cal_probs[pred_idx]*100:.1f}% softened)<br>
                Suspicion check: <b>{malig_text}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if flags:
        st.markdown(f'<div class="flag"><b>Human Review Required:</b> {" ".join(flags)}</div>', unsafe_allow_html=True)

    d_col, p_col = st.columns(2)
    with d_col:
        doc_html = build_doctor_report(
            input_img, unet_overlay, overlay_v2, overlay_v3,
            count_labels[pred_idx], float(probs[pred_idx] * 100), float(cal_probs[pred_idx] * 100),
            (malig_labels[malig_idx] if ran_v3 and malig_idx is not None else None),
            (float(malig_probs[malig_idx] * 100) if ran_v3 and malig_probs is not None else 0.0),
            (float(cal_malig_probs[malig_idx] * 100) if ran_v3 and cal_malig_probs is not None else 0.0),
            cam_method, iou_v2, hit_v2, iou_v3, hit_v3, flags,
        )
        st.download_button("Doctor Report (HTML/PDF)", doc_html.encode("utf-8"), "nodullens_doctor_report.html", "text/html", use_container_width=True)
    with p_col:
        pat_html = build_patient_report(pred_idx, malig_labels[malig_idx] if ran_v3 and malig_idx is not None else None, flags)
        st.download_button("Patient Report (HTML/PDF)", pat_html.encode("utf-8"), "nodullens_patient_report.html", "text/html", use_container_width=True)

    t_pat, t_doc = st.tabs(["Patient View", "Clinician Audit"])
    with t_pat:
        info = patient_content[pred_idx]
        st.markdown(
            f"""
            <div class="panel">
                <div class="label">Plain Summary</div>
                <div style="font-size:13.5px;color:#e2e8f0;"><b>{info['summary']}</b><br><br>{info['explain']}</div>
                <div class="label" style="margin-top:10px;">Ask Your Doctor</div>
                <div style="font-size:13px;color:#cbd5e1;">“{info['ask']}”</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with t_doc:
        for i, name in enumerate(count_labels):
            st.progress(float(probs[i]), text=f"{name}: {probs[i]*100:.1f}% raw | {cal_probs[i]*100:.1f}% softened")
        if ran_v3 and malig_probs is not None:
            for i, name in enumerate(malig_labels):
                st.progress(float(malig_probs[i]), text=f"{name}: {malig_probs[i]*100:.1f}% raw | {cal_malig_probs[i]*100:.1f}% softened")
        st.markdown(
            """
            <div class="warn">
                <b>Known limits:</b> v3 validation baseline is 0.7737 ROC-AUC with 36 false negatives;
                v2 localization overlap is weak, so always verify against the full 3D DICOM study.
            </div>
            """,
            unsafe_allow_html=True,
        )
