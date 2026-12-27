import base64
import gc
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
from torchvision import models, transforms

try:
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, LayerCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    HAS_GRADCAM_LIB = True
except Exception:
    HAS_GRADCAM_LIB = False

APP_TITLE = "NodulLens"
APP_SUBTITLE = "Explainable Lung CT Workstation"

st.set_page_config(page_title=APP_TITLE, page_icon="🫁", layout="wide")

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
        "explain": "A chest CT has many thin slices. Even if this slice looks clear, small spots can appear on adjacent slices.",
        "ask": "Has a radiologist reviewed the complete scan, and when is my next routine check?",
    },
    1: {
        "summary": "This slice shows a pattern consistent with one small spot (nodule).",
        "explain": "Many small lung nodules are benign scars or old inflammation. Specialists judge risk from the full scan and prior comparisons.",
        "ask": "What size is the spot on the full report, and do you have prior scans to compare?",
    },
    2: {
        "summary": "This slice shows patterns consistent with more than one spot (nodule).",
        "explain": "Multiple small spots often reflect past inflammation or benign tissue and still require full-study specialist review.",
        "ask": "Should a chest specialist review the full 3D study, and what follow-up timing fits?",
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


def _safe_load_state_dict(path):
    try:
        sd = torch.load(path, map_location=DEVICE, weights_only=True)
    except Exception:
        sd = torch.load(path, map_location=DEVICE, weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    elif isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    return sd


@st.cache_resource
def load_models():
    if not os.path.exists(V2_PATH):
        with st.spinner("Downloading v2 nodule-count weights..."):
            urllib.request.urlretrieve(V2_URL, V2_PATH)
    m2 = models.resnet18(weights=None)
    m2.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m2.fc.in_features, 3))
    m2.load_state_dict(_safe_load_state_dict(V2_PATH))
    m2.eval()

    m3 = None
    try:
        if not os.path.exists(V3_PATH):
            urllib.request.urlretrieve(V3_URL, V3_PATH)
        m3 = models.resnet18(weights=None)
        m3.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m3.fc.in_features, 2))
        m3.load_state_dict(_safe_load_state_dict(V3_PATH))
        m3.eval()
    except Exception:
        m3 = None

    unet = None
    try:
        if not os.path.exists(UNET_PATH):
            urllib.request.urlretrieve(UNET_URL, UNET_PATH)
        sd = _safe_load_state_dict(UNET_PATH)
        in_ch = int(sd["enc1.block.0.weight"].shape[1])
        base = int(sd["enc1.block.0.weight"].shape[0])
        unet = UNet(in_ch=in_ch, out_ch=1, base=base)
        unet.load_state_dict(sd)
        unet.eval()
        del sd
    except Exception:
        unet = None

    gc.collect()
    return m2.to(DEVICE), (m3.to(DEVICE) if m3 else None), (unet.to(DEVICE) if unet else None)


def plt_jet_like(cam_map):
    x = np.clip(cam_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _manual_gradcam(model, target_layer, tensor, target_idx):
    activations, gradients = {}, {}
    h1 = target_layer.register_forward_hook(lambda _, __, out: activations.setdefault("val", out))
    h2 = target_layer.register_full_backward_hook(lambda _, __, g: gradients.setdefault("val", g[0]))
    try:
        model.zero_grad(set_to_none=True)
        out = model(tensor)
        out[0, target_idx].backward()
        act = activations["val"][0].detach()
        grad = gradients["val"][0].detach()
        cam_np = F.relu((grad.mean(dim=(1, 2), keepdim=True) * act).sum(dim=0)).cpu().numpy()
    finally:
        h1.remove()
        h2.remove()
        model.zero_grad(set_to_none=True)
        activations.clear()
        gradients.clear()
    if cam_np.max() > cam_np.min():
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
    else:
        cam_np = np.zeros_like(cam_np)
    return (
        np.array(
            Image.fromarray((cam_np * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )


def compute_cam_overlay(model, img_np, tensor, target_idx, method_name, layer_choice):
    target_layer = model.layer3[-1] if layer_choice.startswith("layer3") else model.layer4[-1]
    cam_map, err = None, None
    with torch.enable_grad():
        inp = tensor.detach().clone().requires_grad_(True)
        if HAS_GRADCAM_LIB:
            try:
                cls = (
                    GradCAMPlusPlus
                    if method_name == "Grad-CAM++"
                    else LayerCAM if method_name == "LayerCAM" else GradCAM
                )
                with cls(model=model, target_layers=[target_layer]) as engine:
                    cam_map = engine(input_tensor=inp, targets=[ClassifierOutputTarget(target_idx)])[0]
            except Exception as exc:
                err = str(exc)
        if cam_map is None or not np.isfinite(cam_map).any() or float(np.max(cam_map)) == 0.0:
            cam_map = _manual_gradcam(model, target_layer, inp, target_idx)
        del inp
    cam_map = np.nan_to_num(cam_map.astype(np.float32), nan=0.0)
    if cam_map.shape != (IMG_SIZE, IMG_SIZE):
        cam_map = (
            np.array(
                Image.fromarray((np.clip(cam_map, 0, 1) * 255).astype(np.uint8)).resize(
                    (IMG_SIZE, IMG_SIZE), Image.BILINEAR
                ),
                dtype=np.float32,
            )
            / 255.0
        )
    if HAS_GRADCAM_LIB:
        try:
            overlay = show_cam_on_image(np.clip(img_np, 0, 1), np.clip(cam_map, 0, 1), use_rgb=True)
        except Exception:
            overlay = np.clip(0.58 * img_np + 0.42 * plt_jet_like(cam_map), 0, 1)
    else:
        overlay = np.clip(0.58 * img_np + 0.42 * plt_jet_like(cam_map), 0, 1)
    return cam_map, overlay, err


def temp_scaled_probs(logits, temperature=TEMPERATURE):
    return F.softmax(logits / temperature, dim=0).cpu().numpy()


def run_unet_contour(unet_model, img_pil, threshold=0.5):
    in_ch = unet_model.enc1.block[0].in_channels
    img_r = img_pil.resize((256, 256))
    if in_ch == 1:
        t = torch.from_numpy(np.array(img_r.convert("L"), dtype=np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(DEVICE)
    else:
        t = torch.from_numpy(np.array(img_r.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        mask_prob = torch.sigmoid(unet_model(t))[0, 0].cpu().numpy()
    del t
    mask_full = (
        np.array(
            Image.fromarray(((mask_prob >= threshold).astype(np.uint8)) * 255).resize(
                (IMG_SIZE, IMG_SIZE), Image.NEAREST
            )
        )
        > 127
    )
    eroded = (
        np.array(Image.fromarray(mask_full.astype(np.uint8) * 255).filter(Image.MinFilter(3))) > 127
    )
    contour = np.logical_and(mask_full, np.logical_not(eroded))
    overlay = np.array(img_pil.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    if contour.any():
        overlay[contour] = [0.15, 0.95, 0.45]
    return overlay, mask_full, float(mask_prob.max()), int(mask_full.sum())


def analyze_cam_region(cam_map, unet_mask):
    my, mx = np.unravel_index(np.argmax(cam_map), cam_map.shape)
    ny, nx = my / float(IMG_SIZE), mx / float(IMG_SIZE)
    if 0.35 <= nx <= 0.65 and 0.35 <= ny <= 0.65:
        zone = "central chest / hilum"
    elif nx < 0.25 or nx > 0.75 or ny < 0.22 or ny > 0.82:
        zone = "peripheral chest wall / rib margin"
    else:
        zone = "lung parenchyma"
    in_contour = bool(unet_mask is not None and unet_mask.any() and unet_mask[my, mx])
    iou = None
    if unet_mask is not None and unet_mask.any():
        cam_bin = cam_map >= 0.5
        union = np.logical_or(unet_mask, cam_bin).sum()
        iou = float(np.logical_and(unet_mask, cam_bin).sum()) / float(union) if union > 0 else 0.0
    return {"zone": zone, "in_contour": in_contour, "iou": iou}


def build_clinician_reasons(
    pred_idx, probs, cal_probs, ran_v3, malig_idx, malig_probs, cal_malig_probs,
    unet_px, unet_max_p, cam_diag_v2, cam_diag_v3, cam_method, layer_choice,
):
    reasons = []
    order = np.argsort(cal_probs)[::-1]
    gap_count = float((cal_probs[order[0]] - cal_probs[order[1]]) * 100.0)
    certainty = "clear lead" if gap_count >= 20 else "close split"
    reasons.append(
        f"<b>Nodule count (v2):</b> Favors <i>{count_labels[pred_idx]}</i> ({certainty} over "
        f"<i>{count_labels[order[1]]}</i> by {gap_count:.1f} pts; raw {probs[pred_idx]*100:.1f}%, "
        f"calibrated {cal_probs[pred_idx]*100:.1f}%). Whole-slice screening remains sensitive to "
        f"vascular shadows and adjacent-slice volume."
    )

    if ran_v3 and malig_idx is not None and cal_malig_probs is not None:
        gap_susp = abs(float(cal_malig_probs[1] - cal_malig_probs[0])) * 100.0
        strength = "distinct separation" if gap_susp >= 25 else "borderline separation"
        reasons.append(
            f"<b>Benign vs. malignant pattern (v3):</b> <i>{malig_labels[malig_idx]}</i> "
            f"({strength}, {gap_susp:.1f}-pt gap; raw {malig_probs[malig_idx]*100:.1f}%, "
            f"calibrated {cal_malig_probs[malig_idx]*100:.1f}%). Reflects LIDC-IDRI appearance "
            f"similarity rather than histopathology; 36 false negatives occurred on validation."
        )
    else:
        reasons.append(
            "<b>Benign vs. malignant pattern (v3):</b> Not run because 0 nodules were estimated on this slice."
        )

    if unet_px > 0:
        reasons.append(
            f"<b>U-Net contour:</b> Segmented {unet_px} px (peak {unet_max_p:.2f}), providing a "
            f"candidate boundary to correlate across adjacent slices."
        )
    else:
        reasons.append(
            f"<b>U-Net contour:</b> No mask crossed 0.50 (peak {unet_max_p:.2f}). A missing contour "
            f"can reflect a truly clear slice, subtle sub-threshold opacity, or windowing limits—triggering human review."
        )

    loc = (
        f"{cam_method} ({layer_choice}) peaks in <b>{cam_diag_v2['zone']}</b> "
        f"({'inside U-Net contour' if cam_diag_v2['in_contour'] else 'outside U-Net contour'})."
    )
    if cam_diag_v3 is not None:
        loc += (
            f" Suspicion map peaks in <b>{cam_diag_v3['zone']}</b> "
            f"({'inside contour' if cam_diag_v3['in_contour'] else 'outside contour'})."
        )
    reasons.append(f"<b>Spatial alignment:</b> {loc}")
    return reasons


def img_to_b64(img_obj):
    arr = img_obj if isinstance(img_obj, np.ndarray) else np.array(img_obj)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def render_holographic_lungs(dimmed: bool):
    opacity = "0.22" if dimmed else "0.98"
    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <head><style>html,body{{margin:0;padding:0;overflow:hidden;background:transparent;width:100%;height:100%;}}</style></head>
        <body>
          <canvas id="local-stage" style="display:none;width:100%;height:100%;"></canvas>
          <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
          <script>
            (function () {{
              let hostDoc = null, hostWin = window, canvas = null, target = 'parent';
              try {{
                if (window.parent && window.parent.document) {{
                  hostDoc = window.parent.document;
                  hostWin = window.parent;
                  canvas = hostDoc.getElementById('lung-holo-bg');
                  if (!canvas) {{
                    canvas = hostDoc.createElement('canvas');
                    canvas.id = 'lung-holo-bg';
                    canvas.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;z-index:0;pointer-events:none;background:#070812;transition:opacity 0.35s ease;';
                    hostDoc.body.prepend(canvas);
                  }}
                }}
              }} catch (err) {{
                target = 'local';
              }}

              if (!canvas) {{
                target = 'local';
                canvas = document.getElementById('local-stage');
                canvas.style.display = 'block';
              }}
              canvas.style.opacity = '{opacity}';

              if (hostWin.__lungHoloStop) hostWin.__lungHoloStop();

              const renderer = new THREE.WebGLRenderer({{ canvas, antialias: true, alpha: true }});
              renderer.setClearColor(0x070812, 1);
              const getSize = () => target === 'parent'
                ? [hostWin.innerWidth || window.innerWidth, hostWin.innerHeight || window.innerHeight]
                : [window.innerWidth || 900, window.innerHeight || 480];
              const [w0, h0] = getSize();
              renderer.setPixelRatio(Math.min(hostWin.devicePixelRatio || 1, 1.5));
              renderer.setSize(w0, h0);

              const scene = new THREE.Scene();
              const camera = new THREE.PerspectiveCamera(34, w0 / Math.max(h0, 1), 0.1, 100);
              camera.position.set(0, 0.25, 8.2);

              const root = new THREE.Group();
              root.position.set(0, -0.35, 0);
              scene.add(root);

              const shellMat = new THREE.MeshBasicMaterial({{
                color: 0x6d28d9, transparent: true, opacity: 0.18,
                side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false
              }});
              const rimWireMat = new THREE.MeshBasicMaterial({{
                color: 0xa78bfa, wireframe: true, transparent: true, opacity: 0.22,
                blending: THREE.AdditiveBlending, depthWrite: false
              }});
              const airwayMat = new THREE.MeshBasicMaterial({{
                color: 0xe9d5ff, transparent: true, opacity: 0.92,
                blending: THREE.AdditiveBlending, depthWrite: false
              }});
              const tracheaMat = new THREE.MeshBasicMaterial({{
                color: 0xc4b5fd, transparent: true, opacity: 0.78,
                blending: THREE.AdditiveBlending, depthWrite: false
              }});

              const trachea = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.26, 2.1, 18, 10, true), rimWireMat);
              trachea.position.y = 1.48;
              root.add(trachea);
              for (let i = 0; i < 14; i++) {{
                const ring = new THREE.Mesh(new THREE.TorusGeometry(0.255, 0.018, 6, 18), tracheaMat);
                ring.rotation.x = Math.PI / 2;
                ring.position.y = 0.50 + i * 0.145;
                root.add(ring);
              }}

              const sparkPts = [];
              const nodes = [];
              function addBranch(pts, r, hasTip) {{
                const curve = new THREE.CatmullRomCurve3(pts);
                root.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 18, r, 8, false), airwayMat));
                for (let k = 0.2; k <= 1.0; k += 0.2) {{
                  const p = curve.getPoint(k);
                  sparkPts.push(p.x, p.y, p.z);
                }}
                if (hasTip) {{
                  const tip = pts[pts.length - 1];
                  const dot = new THREE.Mesh(new THREE.SphereGeometry(r * 2.1, 8, 8), airwayMat.clone());
                  dot.position.copy(tip);
                  root.add(dot);
                  nodes.push(dot);
                }}
              }}

              function buildLobe(side) {{
                const isLeft = side === -1;
                const geo = new THREE.SphereGeometry(1.56, 36, 30);
                const pos = geo.attributes.position;
                for (let i = 0; i < pos.count; i++) {{
                  let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
                  y *= 1.56;
                  const t = (y + 2.43) / 4.86;
                  const taper = 0.45 + (1 - t) * 0.72;
                  x *= (isLeft ? 0.80 : 0.90) * taper;
                  z *= 0.72 * taper;
                  if (y < -1.25) y = -1.25 + (y + 1.25) * 0.34;
                  if (x * side < 0 && y < 0.4 && y > -1.5) {{
                    x += side * 0.34 * Math.sin(((y + 1.5) / 1.9) * Math.PI);
                  }}
                  pos.setXYZ(i, x, y, z);
                }}
                geo.computeVertexNormals();

                const lobe = new THREE.Group();
                lobe.add(new THREE.Mesh(geo, shellMat), new THREE.Mesh(geo, rimWireMat));
                lobe.position.set(side * 1.48, -0.40, 0);
                root.add(lobe);

                addBranch([new THREE.Vector3(0, 0.32, 0), new THREE.Vector3(side * 0.56, 0.0, 0.02), new THREE.Vector3(side * 1.12, -0.34, 0.0), new THREE.Vector3(side * 1.48, -0.88, -0.05)], 0.115, false);
                addBranch([new THREE.Vector3(side * 0.82, -0.18, 0.02), new THREE.Vector3(side * 1.18, 0.36, 0.10), new THREE.Vector3(side * 1.44, 0.96, 0.04)], 0.058, true);
                addBranch([new THREE.Vector3(side * 1.18, 0.36, 0.10), new THREE.Vector3(side * 1.68, 0.52, -0.08), new THREE.Vector3(side * 2.02, 0.25, 0.04)], 0.032, true);
                addBranch([new THREE.Vector3(side * 1.12, -0.34, 0.0), new THREE.Vector3(side * 1.84, -0.28, 0.12), new THREE.Vector3(side * 2.34, -0.44, 0.02)], 0.052, true);
                addBranch([new THREE.Vector3(side * 1.84, -0.28, 0.12), new THREE.Vector3(side * 2.15, 0.18, -0.06), new THREE.Vector3(side * 2.45, 0.04, 0.05)], 0.028, true);
                addBranch([new THREE.Vector3(side * 1.46, -0.82, -0.04), new THREE.Vector3(side * 1.92, -1.36, 0.08), new THREE.Vector3(side * 2.22, -1.92, -0.02)], 0.046, true);
                addBranch([new THREE.Vector3(side * 1.46, -0.82, -0.04), new THREE.Vector3(side * 1.16, -1.56, 0.14), new THREE.Vector3(side * 0.96, -2.14, 0.05)], 0.042, true);
              }}
              buildLobe(-1); buildLobe(1);

              for (let l = 0; l < 2; l++) {{
                const side = l === 0 ? -1 : 1;
                for (let i = 0; i < 75; i++) {{
                  const ang = i * 2.39996;
                  const rad = 0.25 + (i / 75) * 1.15;
                  const px = side * 1.48 + Math.cos(ang) * rad * 0.72;
                  const py = -0.40 + (((i % 15) / 14) - 0.5) * 3.1;
                  const pz = Math.sin(ang) * rad * 0.55;
                  sparkPts.push(px, py, pz);
                }}
              }}

              const pGeo = new THREE.BufferGeometry();
              pGeo.setAttribute('position', new THREE.Float32BufferAttribute(sparkPts, 3));
              root.add(new THREE.Points(pGeo, new THREE.PointsMaterial({{
                color: 0xf5f3ff, size: 0.085, transparent: true, opacity: 0.92,
                blending: THREE.AdditiveBlending, depthWrite: false
              }})));

              const onResize = () => {{
                const [w, h] = getSize();
                camera.aspect = w / Math.max(h, 1);
                camera.updateProjectionMatrix();
                renderer.setSize(w, h);
              }};
              hostWin.addEventListener('resize', onResize);

              let rafId = 0;
              const clock = new THREE.Clock();
              const animate = () => {{
                rafId = hostWin.requestAnimationFrame(animate);
                const t = clock.getElapsedTime();
                root.rotation.y = t * 0.28;
                const breath = 1.0 + Math.sin(t * 1.25) * 0.02;
                root.scale.set(breath, breath, breath);
                nodes.forEach((n, i) => {{ n.material.opacity = 0.55 + 0.45 * Math.sin(t * 2.4 + i * 1.1); }});
                renderer.render(scene, camera);
              }};
              animate();

              hostWin.__lungHoloStop = () => {{
                hostWin.cancelAnimationFrame(rafId);
                hostWin.removeEventListener('resize', onResize);
                renderer.dispose();
              }};
            }})();
          </script>
        </body>
        </html>
        """,
        height=(220 if dimmed else 460),
        scrolling=False,
    )


def build_doctor_report(
    input_img, unet_overlay, overlay_v2, overlay_v3,
    count_label, raw_v2, cal_v2, malig_label, raw_v3, cal_v3,
    cam_method, layer_choice, cam_diag_v2, reasons, flags,
):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    cards = [f'<div class="card"><img src="data:image/png;base64,{img_to_b64(input_img)}"><p>Single Axial Slice</p></div>']
    if unet_overlay is not None:
        cards.append(f'<div class="card"><img src="data:image/png;base64,{img_to_b64(unet_overlay)}"><p>U-Net Contour</p></div>')
    cards.append(f'<div class="card"><img src="data:image/png;base64,{img_to_b64(overlay_v2)}"><p>{cam_method} (v2)</p></div>')
    if overlay_v3 is not None:
        cards.append(f'<div class="card"><img src="data:image/png;base64,{img_to_b64(overlay_v3)}"><p>{cam_method} (v3)</p></div>')
    reasons_li = "".join(f"<li>{r}</li>" for r in reasons)
    iou_str = f"{cam_diag_v2['iou']*100:.1f}%" if cam_diag_v2["iou"] is not None else "N/A"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>NodulLens Clinician Note</title>
<style>body{{font-family:sans-serif;max-width:960px;margin:24px auto;padding:0 20px;color:#111827;}}
.grid{{display:flex;gap:12px;flex-wrap:wrap;}}.card{{flex:1;min-width:190px;border:1px solid #d1d5db;border-radius:6px;padding:8px;text-align:center;}}
.card img{{width:100%;border-radius:4px;}}.box{{background:#f9fafb;border:1px solid #d1d5db;border-radius:6px;padding:14px;margin-top:14px;}}
@media print{{.no-print{{display:none;}}}}</style></head><body>
<button class="no-print" onclick="window.print()" style="float:right;padding:8px 14px;">Print / Save PDF</button>
<h2>Clinician Note — {APP_TITLE}</h2><p style="color:#4b5563;font-size:13px;">Generated {ts} &bull; {cam_method} ({layer_choice}) &bull; IoU: {iou_str}</p>
<div class="grid">{''.join(cards)}</div>
<div class="box">
  <p><b>Summary:</b> {count_label} (raw {raw_v2:.1f}%, calibrated {cal_v2:.1f}%) &bull; Suspicion: {malig_label or 'Not run'}{f' (raw {raw_v3:.1f}%, calibrated {cal_v3:.1f}%)' if malig_label else ''}</p>
  <ul>{reasons_li}</ul>
  {f"<p><b>Flags:</b> {' '.join(flags)}</p>" if flags else ""}
  <p><b>Clinical action:</b> Correlate with full 3D DICOM study, prior scans, and institutional guidelines.</p>
</div></body></html>"""


def build_patient_report(count_idx, malig_label, flags):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    info = patient_content[count_idx]
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>NodulLens Patient Summary</title>
<style>body{{font-family:sans-serif;max-width:780px;margin:28px auto;padding:0 20px;line-height:1.6;color:#111827;}}
.box{{background:#f9fafb;border:1px solid #d1d5db;border-radius:6px;padding:16px;}}@media print{{.no-print{{display:none;}}}}</style></head><body>
<button class="no-print" onclick="window.print()" style="float:right;padding:8px 14px;">Print / Save PDF</button>
<h2>Your CT Slice Summary</h2><p style="color:#4b5563;font-size:13px;">Generated {ts}</p>
<div class="box"><p><b>{info['summary']}</b></p><p>{info['explain']}</p>
{f"<p><b>Pattern note:</b> {malig_label} (not a cancer diagnosis).</p>" if malig_label else ""}
{f"<p><b>Extra check:</b> {' '.join(flags)}</p>" if flags else ""}
<p><b>Questions to ask your doctor:</b> “{info['ask']}”</p></div></body></html>"""


st.markdown(
    """
    <style>
    .stApp,[data-testid="stAppViewContainer"],[data-testid="stHeader"]{background:transparent!important;color:#e2e8f0;}
    .block-container{padding-top:1rem;max-width:1360px;position:relative;z-index:2;}
    .topbar{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;padding-bottom:14px;margin-bottom:16px;border-bottom:1px solid rgba(139,92,246,0.28);}
    .brand{grid-column:2;text-align:center;line-height:1.15;}
    .brand-title{font-size:28px;font-weight:700;letter-spacing:0.08em;background:linear-gradient(90deg,#f5f3ff 0%,#c4b5fd 52%,#8b5cf6 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
    .brand-sub{display:block;font-size:11.5px;letter-spacing:0.16em;text-transform:uppercase;color:#a78bfa;margin-top:4px;font-weight:500;}
    .pill-wrap{grid-column:3;justify-self:end;}
    .pill{font-size:11px;color:#c4b5fd;border:1px solid #4c1d95;border-radius:999px;padding:4px 10px;background:rgba(15,11,26,0.85);}
    .panel{background:rgba(12,12,22,0.78);backdrop-filter:blur(8px);border:1px solid #2a243b;border-radius:10px;padding:14px 16px;margin-bottom:12px;}
    .label{font-size:11px;text-transform:uppercase;letter-spacing:0.06em;color:#a78bfa;margin-bottom:4px;}
    .title{font-size:20px;font-weight:600;color:#f8fafc;margin:0 0 6px 0;}
    .flag{background:rgba(45,20,23,0.9);border:1px solid #7f1d1d;color:#fecaca;border-radius:8px;padding:10px 12px;font-size:13px;margin-bottom:12px;}
    .warn{background:rgba(34,28,14,0.9);border:1px solid #5c4b1e;color:#fde68a;border-radius:8px;padding:10px 12px;font-size:12.5px;margin-top:8px;}
    .status-row{display:flex;justify-content:space-between;padding:7px 10px;border:1px solid #272238;border-radius:7px;margin-bottom:7px;background:rgba(18,16,30,0.85);font-size:13px;}
    .badge{color:#34d399;font-size:11px;font-weight:600;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="topbar"><div class="brand"><div class="brand-title">{APP_TITLE}</div><span class="brand-sub">{APP_SUBTITLE}</span></div><div class="pill-wrap"><div class="pill">Research Prototype &bull; Single-Slice Upload</div></div></div>',
    unsafe_allow_html=True,
)

model_v2, model_v3, model_unet = load_models()

uploaded = st.file_uploader("Upload one 2D axial lung CT slice (PNG or JPG)", type=["png", "jpg", "jpeg"])
input_img = Image.open(uploaded).convert("RGB") if uploaded is not None else None

if input_img is None:
    l_col, c_col, r_col = st.columns([1.0, 1.45, 1.0], gap="large")
    with l_col:
        st.markdown(
            f"""
            <div class="panel">
                <div class="label">Pipeline Status</div>
                <div class="status-row"><span>U-Net Contour</span><span class="badge">{'READY' if model_unet else 'FALLBACK'}</span></div>
                <div class="status-row"><span>v2 Nodule Count</span><span class="badge">READY</span></div>
                <div class="status-row"><span>v3 Suspicion</span><span class="badge">{'READY' if model_v3 else 'OFF'}</span></div>
                <div class="status-row"><span>Grad-CAM Context</span><span class="badge">READY</span></div>
            </div>
            <div class="panel">
                <div class="label">Model Calibration &amp; Metrics</div>
                <div style="font-size:13px;color:#cbd5e1;line-height:1.55;">
                    Validation Baseline: <b>0.7737 ROC-AUC</b><br>
                    False Negatives: <b>36</b> (LIDC-IDRI validation)<br>
                    Resolution: <b>384×384</b> &bull; Feature Layer: <b>layer3</b><br>
                    Segmentation Framework: <b>UNet + Focal-Tversky</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_col:
        render_holographic_lungs(dimmed=False)
        st.markdown(
            """
            <div class="panel" style="text-align:center;">
                <div class="label">Workstation Standby</div>
                <div class="title">Single-Slice Axial CT Intake</div>
                <div style="font-size:12.5px;color:#94a3b8;">PNG / JPG up to 200 MB &bull; 384×384 normalization</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r_col:
        st.markdown(
            """
            <div class="panel">
                <div class="label">Clinician Audit &amp; Report (Preview)</div>
                <div style="font-size:13px;color:#cbd5e1;">Count &amp; suspicion reasoning, contour/heatmap overlap, IoU audit, and 3D DICOM follow-up.</div>
            </div>
            <div class="panel">
                <div class="label">Patient View &amp; Report (Preview)</div>
                <div style="font-size:13px;color:#cbd5e1;">Plain-language summary, benign scar vs. nodule context, and care-team questions.</div>
            </div>
            <div class="flag"><b>Human Review Required:</b> Single-slice research prototype. Not for standalone diagnostic use.</div>
            """,
            unsafe_allow_html=True,
        )
    st.stop()

render_holographic_lungs(dimmed=True)

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

left, right = st.columns([1.3, 1.0], gap="large")
with left:
    c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
    cam_method = c1.selectbox("Context map", ["Grad-CAM++", "LayerCAM", "Grad-CAM"], index=0)
    layer_choice = c2.selectbox("Feature layer", ["layer3 (24x24)", "layer4 (12x12)"], index=0)
    force_v3 = c3.checkbox("Run v3 even if 0", value=False)

    img_pil = input_img.resize((IMG_SIZE, IMG_SIZE))
    img_np = np.clip(np.array(img_pil, dtype=np.float32) / 255.0, 0.0, 1.0)
    tensor = preprocess(img_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits_v2 = model_v2(tensor)[0]
        probs = F.softmax(logits_v2, dim=0).cpu().numpy()
        cal_probs = temp_scaled_probs(logits_v2, TEMPERATURE)
        pred_idx = int(np.argmax(probs))

        ran_v3 = (model_v3 is not None) and (pred_idx > 0 or force_v3)
        malig_idx = malig_probs = cal_malig_probs = None
        if ran_v3:
            logits_v3 = model_v3(tensor)[0]
            malig_probs = F.softmax(logits_v3, dim=0).cpu().numpy()
            cal_malig_probs = temp_scaled_probs(logits_v3, TEMPERATURE)
            malig_idx = int(np.argmax(malig_probs))

    cam_v2, overlay_v2, _ = compute_cam_overlay(model_v2, img_np, tensor, pred_idx, cam_method, layer_choice)
    cam_v3 = overlay_v3 = None
    if ran_v3 and malig_idx is not None:
        cam_v3, overlay_v3, _ = compute_cam_overlay(model_v3, img_np, tensor, malig_idx, cam_method, layer_choice)

    del tensor
    gc.collect()

    unet_overlay = unet_mask = None
    unet_max_p = 0.0
    unet_px = 0
    if model_unet is not None:
        unet_overlay, unet_mask, unet_max_p, unet_px = run_unet_contour(model_unet, img_pil, threshold=0.5)

    cam_diag_v2 = analyze_cam_region(cam_v2, unet_mask)
    cam_diag_v3 = analyze_cam_region(cam_v3, unet_mask) if cam_v3 is not None else None

    panels = [("Uploaded Slice", input_img)]
    if unet_overlay is not None:
        panels.append((f"U-Net Contour ({unet_px} px)" if unet_px > 0 else f"U-Net Contour (peak {unet_max_p:.2f})", unet_overlay))
    panels.append((f"{cam_method} (v2)", overlay_v2))
    if overlay_v3 is not None:
        panels.append((f"{cam_method} (v3)", overlay_v3))
    for col, (cap, im) in zip(st.columns(len(panels)), panels):
        col.image(im, caption=cap, use_container_width=True)

    iou_label = f"IoU {cam_diag_v2['iou']*100:.1f}%, inside={cam_diag_v2['in_contour']}" if cam_diag_v2["iou"] is not None else "no contour ≥0.5"
    st.markdown(
        f"""
        <div class="panel">
            <div class="label">Heatmap Legend (Context Only)</div>
            <div style="font-size:13px;color:#cbd5e1;">
                <b>Red/Yellow</b> = strongest positive pull &bull; <b>Cyan/Blue</b> = low influence.
                Contour alignment: <b>green U-Net outline</b> ({iou_label}).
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
        flags.append("Low confidence on nodule count.")
    if ran_v3 and cal_malig_probs is not None and cal_malig_probs[malig_idx] < 0.65:
        flags.append("Borderline benign/malignant suspicion score.")

    reasons = build_clinician_reasons(
        pred_idx, probs, cal_probs, ran_v3, malig_idx, malig_probs, cal_malig_probs,
        unet_px, unet_max_p, cam_diag_v2, cam_diag_v3, cam_method, layer_choice,
    )

    malig_text = (
        f"{malig_labels[malig_idx]} ({probs[pred_idx]*100:.1f}% raw / {cal_malig_probs[malig_idx]*100:.1f}% cal)"
        if ran_v3 and malig_idx is not None else "Not run on this slice"
    )
    if ran_v3 and malig_idx is not None and malig_probs is not None and cal_malig_probs is not None:
        malig_text = f"{malig_labels[malig_idx]} ({malig_probs[malig_idx]*100:.1f}% raw / {cal_malig_probs[malig_idx]*100:.1f}% cal)"

    st.markdown(
        f"""
        <div class="panel">
            <div class="label">Slice Triage Output (Not a Diagnosis)</div>
            <div class="title">{count_labels[pred_idx]}</div>
            <div style="font-size:13px;color:#cbd5e1;">
                Count: <b>{probs[pred_idx]*100:.1f}% raw</b> ({cal_probs[pred_idx]*100:.1f}% cal)<br>
                Suspicion: <b>{malig_text}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if flags:
        st.markdown(f'<div class="flag"><b>Human Review Required:</b> {" ".join(flags)}</div>', unsafe_allow_html=True)

    t_pat, t_doc = st.tabs(["Patient View", "Clinician Audit"])
    with t_pat:
        info = patient_content[pred_idx]
        st.markdown(
            f'<div class="panel"><div class="label">Summary</div><b>{info["summary"]}</b><br><br>{info["explain"]}'
            f'<div class="label" style="margin-top:10px;">Questions for Your Care Team</div>“{info["ask"]}”</div>',
            unsafe_allow_html=True,
        )
        pat_html = build_patient_report(pred_idx, malig_labels[malig_idx] if ran_v3 and malig_idx is not None else None, flags)
        st.download_button("Download Patient Report (HTML/PDF)", pat_html.encode("utf-8"), "nodullens_patient_report.html", "text/html", use_container_width=True)

    with t_doc:
        for i, name in enumerate(count_labels):
            st.progress(float(probs[i]), text=f"{name}: {probs[i]*100:.1f}% raw | {cal_probs[i]*100:.1f}% cal")
        if ran_v3 and malig_probs is not None and cal_malig_probs is not None:
            for i, name in enumerate(malig_labels):
                st.progress(float(malig_probs[i]), text=f"{name}: {malig_probs[i]*100:.1f}% raw | {cal_malig_probs[i]*100:.1f}% cal")

        st.markdown(
            '<div class="panel"><div class="label">Clinician Audit &amp; Reasoning</div><ul style="margin:6px 0 0 18px;font-size:13px;line-height:1.55;">'
            + "".join(f"<li>{r}</li>" for r in reasons)
            + "</ul></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="warn"><b>Calibration note:</b> 0.7737 ROC-AUC &bull; 36 false negatives on LIDC-IDRI validation; confirm with full 3D DICOM.</div>',
            unsafe_allow_html=True,
        )
        doc_html = build_doctor_report(
            input_img, unet_overlay, overlay_v2, overlay_v3,
            count_labels[pred_idx], float(probs[pred_idx] * 100), float(cal_probs[pred_idx] * 100),
            (malig_labels[malig_idx] if ran_v3 and malig_idx is not None else None),
            (float(malig_probs[malig_idx] * 100) if ran_v3 and malig_probs is not None else 0.0),
            (float(cal_malig_probs[malig_idx] * 100) if ran_v3 and cal_malig_probs is not None else 0.0),
            cam_method, layer_choice, cam_diag_v2, reasons, flags,
        )
        st.download_button("Download Clinician Report (HTML/PDF)", doc_html.encode("utf-8"), "nodullens_doctor_report.html", "text/html", use_container_width=True)
