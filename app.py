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

    return m2.to(DEVICE), (m3.to(DEVICE) if m3 else None), (unet.to(DEVICE) if unet else None)


def plt_jet_like(cam_map):
    x = np.clip(cam_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _fallback_overlay(img_np, cam_map):
    return np.clip(0.58 * img_np + 0.42 * plt_jet_like(cam_map), 0.0, 1.0)


def _manual_gradcam(model, target_layer, tensor, target_idx):
    activations = {}
    gradients = {}

    def fwd_hook(_, __, output):
        activations["val"] = output

    def bwd_hook(_, __, grad_output):
        gradients["val"] = grad_output[0]

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        out = model(tensor)
        out[0, target_idx].backward()
        act = activations["val"][0].detach()
        grad = gradients["val"][0].detach()
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam_np = F.relu((weights * act).sum(dim=0)).cpu().numpy()
    finally:
        h1.remove()
        h2.remove()
        model.zero_grad(set_to_none=True)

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
    target_layer = model.layer3[-1] if layer_choice == "layer3 (24x24)" else model.layer4[-1]
    cam_map = None
    err = None

    with torch.enable_grad():
        inp = tensor.detach().clone().requires_grad_(True)
        if HAS_GRADCAM_LIB:
            try:
                cam_cls = (
                    GradCAMPlusPlus
                    if method_name == "Grad-CAM++"
                    else LayerCAM if method_name == "LayerCAM" else GradCAM
                )
                with cam_cls(model=model, target_layers=[target_layer]) as cam_engine:
                    cam_map = cam_engine(input_tensor=inp, targets=[ClassifierOutputTarget(target_idx)])[0]
            except Exception as exc:
                err = str(exc)

        if cam_map is None or not np.isfinite(cam_map).any() or float(np.max(cam_map)) == 0.0:
            try:
                cam_map = _manual_gradcam(model, target_layer, inp, target_idx)
            except Exception as exc:
                err = str(exc)

    if cam_map is None:
        cam_map = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

    cam_map = np.nan_to_num(cam_map.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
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
            overlay = show_cam_on_image(np.clip(img_np, 0.0, 1.0), np.clip(cam_map, 0.0, 1.0), use_rgb=True)
        except Exception:
            overlay = _fallback_overlay(img_np, cam_map)
    else:
        overlay = _fallback_overlay(img_np, cam_map)

    return cam_map, overlay, err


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

    eroded = (
        np.array(Image.fromarray(mask_full.astype(np.uint8) * 255).filter(Image.MinFilter(3))) > 127
    )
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


def render_hologram_lung_background(dimmed: bool):
    opacity = "0.28" if dimmed else "0.96"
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
            (function () {{
              const hostDoc = window.parent ? window.parent.document : document;
              const hostWin = window.parent || window;
              let canvas = hostDoc.getElementById('lung-holo-bg');
              if (!canvas) {{
                canvas = hostDoc.createElement('canvas');
                canvas.id = 'lung-holo-bg';
                canvas.style.position = 'fixed';
                canvas.style.inset = '0';
                canvas.style.width = '100vw';
                canvas.style.height = '100vh';
                canvas.style.zIndex = '0';
                canvas.style.pointerEvents = 'none';
                canvas.style.background = '#000000';
                canvas.style.transition = 'opacity 0.35s ease';
                hostDoc.body.prepend(canvas);
              }}
              canvas.style.opacity = '{opacity}';

              if (hostWin.__lungHoloStop) {{
                hostWin.__lungHoloStop();
              }}

              const renderer = new THREE.WebGLRenderer({{ canvas, antialias: true, alpha: true }});
              renderer.setClearColor(0x000000, 1);
              renderer.setPixelRatio(Math.min(hostWin.devicePixelRatio || 1, 2));
              renderer.setSize(hostWin.innerWidth, hostWin.innerHeight);

              const scene = new THREE.Scene();
              // Pulled closer so the holographic lungs fill the center like the reference image
              const camera = new THREE.PerspectiveCamera(38, hostWin.innerWidth / hostWin.innerHeight, 0.1, 100);
              camera.position.set(0, 0.25, 7.6);

              const root = new THREE.Group();
              root.position.set(0, -0.35, 0);
              scene.add(root);

              const wireMat = new THREE.MeshBasicMaterial({{
                color: 0x8b5cf6,
                wireframe: true,
                transparent: true,
                opacity: 0.34,
                blending: THREE.AdditiveBlending,
                depthWrite: false
              }});

              const lobeGlowMat = new THREE.MeshBasicMaterial({{
                color: 0x5b21b6,
                transparent: true,
                opacity: 0.14,
                side: THREE.DoubleSide,
                blending: THREE.AdditiveBlending,
                depthWrite: false
              }});

              const airwayMat = new THREE.MeshBasicMaterial({{
                color: 0xc084fc,
                wireframe: true,
                transparent: true,
                opacity: 0.65,
                blending: THREE.AdditiveBlending,
                depthWrite: false
              }});

              const branchMat = new THREE.MeshBasicMaterial({{
                color: 0xd8b4fe,
                transparent: true,
                opacity: 0.90,
                blending: THREE.AdditiveBlending,
                depthWrite: false
              }});

              const coreMat = new THREE.MeshBasicMaterial({{
                color: 0xf5f3ff,
                transparent: true,
                opacity: 0.98,
                blending: THREE.AdditiveBlending,
                depthWrite: false
              }});

              // Larynx + ribbed trachea
              const larynxGeo = new THREE.CylinderGeometry(0.46, 0.28, 0.82, 24, 8, true);
              const lPos = larynxGeo.attributes.position;
              for (let i = 0; i < lPos.count; i++) {{
                let x = lPos.getX(i), y = lPos.getY(i), z = lPos.getZ(i);
                if (y > 0.15) x *= 1.18;
                z *= 0.78;
                lPos.setXYZ(i, x, y, z);
              }}
              larynxGeo.computeVertexNormals();
              const larynx = new THREE.Mesh(larynxGeo, airwayMat);
              larynx.position.y = 2.85;
              root.add(larynx);

              const trachea = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.26, 2.35, 22, 16, true), airwayMat);
              trachea.position.y = 1.32;
              root.add(trachea);

              for (let i = 0; i < 14; i++) {{
                const ring = new THREE.Mesh(new THREE.TorusGeometry(0.255, 0.018, 6, 24), branchMat);
                ring.rotation.x = Math.PI / 2;
                ring.position.y = 0.28 + i * 0.15;
                root.add(ring);
              }}

              const nodes = [];
              function addBranch(pts, rStart, rEnd, hasNode = false) {{
                const curve = new THREE.CatmullRomCurve3(pts);
                root.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 18, rStart, 10, false), branchMat));
                root.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 14, rStart * 0.48, 8, false), coreMat));
                if (hasNode) {{
                  const tip = pts[pts.length - 1];
                  const node = new THREE.Mesh(new THREE.SphereGeometry(rEnd * 2.4, 10, 10), coreMat.clone());
                  node.position.copy(tip);
                  root.add(node);
                  nodes.push(node);
                }}
              }}

              function buildLung(side) {{
                const isLeft = side === -1;
                const geo = new THREE.SphereGeometry(1.58, 44, 36);
                const pos = geo.attributes.position;
                for (let i = 0; i < pos.count; i++) {{
                  let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
                  y *= 1.56;
                  const t = (y + 2.4) / 4.8;
                  const taper = 0.46 + (1 - t) * 0.70;
                  x *= (isLeft ? 0.80 : 0.90) * taper;
                  z *= 0.70 * taper;
                  if (y < -1.25) {{
                    const b = -1.25 - y;
                    y = -1.25 - b * 0.35;
                    x *= 1.0 + b * 0.14;
                  }}
                  if (x * side < 0 && y < 0.4 && y > -1.5) {{
                    x += side * 0.30 * Math.sin(((y + 1.5) / 1.9) * Math.PI);
                  }}
                  pos.setXYZ(i, x, y, z);
                }}
                geo.computeVertexNormals();

                const lobe = new THREE.Group();
                lobe.add(new THREE.Mesh(geo, wireMat));
                lobe.add(new THREE.Mesh(geo, lobeGlowMat));
                lobe.position.set(side * 1.48, -0.42, 0);
                root.add(lobe);

                addBranch([
                  new THREE.Vector3(0, 0.22, 0),
                  new THREE.Vector3(side * 0.56, -0.08, 0.02),
                  new THREE.Vector3(side * 1.12, -0.38, 0.0),
                  new THREE.Vector3(side * 1.48, -0.88, -0.05)
                ], 0.11, 0.06, false);

                addBranch([
                  new THREE.Vector3(side * 0.85, -0.22, 0.02),
                  new THREE.Vector3(side * 1.18, 0.32, 0.08),
                  new THREE.Vector3(side * 1.42, 0.78, 0.02)
                ], 0.056, 0.03, true);

                addBranch([
                  new THREE.Vector3(side * 1.14, -0.38, 0.0),
                  new THREE.Vector3(side * 1.82, -0.34, 0.10),
                  new THREE.Vector3(side * 2.25, -0.48, 0.02)
                ], 0.048, 0.026, true);

                addBranch([
                  new THREE.Vector3(side * 1.42, -0.82, -0.04),
                  new THREE.Vector3(side * 1.86, -1.32, 0.06),
                  new THREE.Vector3(side * 2.12, -1.78, -0.02)
                ], 0.044, 0.024, true);

                addBranch([
                  new THREE.Vector3(side * 1.42, -0.82, -0.04),
                  new THREE.Vector3(side * 1.18, -1.48, 0.10),
                  new THREE.Vector3(side * 1.02, -1.96, 0.04)
                ], 0.040, 0.024, true);
              }}

              buildLung(-1);
              buildLung(1);

              const onResize = () => {{
                camera.aspect = hostWin.innerWidth / hostWin.innerHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(hostWin.innerWidth, hostWin.innerHeight);
              }};
              hostWin.addEventListener('resize', onResize);

              let rafId = 0;
              const clock = new THREE.Clock();
              const animate = () => {{
                rafId = hostWin.requestAnimationFrame(animate);
                const t = clock.getElapsedTime();
                root.rotation.y = t * 0.24;
                const breath = 1.0 + Math.sin(t * 1.25) * 0.022;
                root.scale.set(breath, breath, breath);
                nodes.forEach((n, i) => {{
                  n.material.opacity = 0.55 + 0.45 * Math.sin(t * 2.4 + i * 1.2);
                }});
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
        height=0,
        width=0,
    )


def build_doctor_report(
    input_img, unet_overlay, overlay_v2, overlay_v3,
    count_label, raw_v2, cal_v2, malig_label, raw_v3, cal_v3,
    cam_method, layer_choice, iou_v2, hit_v2, iou_v3, hit_v3, flags,
):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    cards = [f'<div class="card"><img src="data:image/png;base64,{img_to_b64(input_img)}"><p>Single Axial Slice</p></div>']
    if unet_overlay is not None:
        cards.append(f'<div class="card"><img src="data:image/png;base64,{img_to_b64(unet_overlay)}"><p>U-Net Contour (Green)</p></div>')
    cards.append(f'<div class="card"><img src="data:image/png;base64,{img_to_b64(overlay_v2)}"><p>{cam_method} Context (v2)</p></div>')
    if overlay_v3 is not None:
        cards.append(f'<div class="card"><img src="data:image/png;base64,{img_to_b64(overlay_v3)}"><p>{cam_method} Context (v3)</p></div>')

    v3_summary = f"{malig_label} (raw {raw_v3:.1f}%, softened {cal_v3:.1f}%)" if malig_label else "Not run on this slice"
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
  <div class="meta">Generated {ts} &bull; Context: {cam_method} ({layer_choice}) &bull; Single-slice research aid</div>
  <div class="grid">{''.join(cards)}</div>
  <div class="box">
    <p><b>What the software is identifying:</b></p>
    <ul>
      <li><b>Spot-count estimate:</b> {count_label} (raw {raw_v2:.1f}%, softened {cal_v2:.1f}%). Rough slice-level count guess, not a complete chest read.</li>
      <li><b>Cancer-likelihood pattern score:</b> {v3_summary}. Pattern match vs. LIDC-IDRI suspicion ratings, not pathology.</li>
      <li><b>Contour &amp; overlap:</b> {overlap_text}</li>
    </ul>
    <p><b>What is currently unreliable / limits to watch:</b></p>
    <ul>
      <li><b>Missed cancers remain possible:</b> Validation baseline had 36 false negatives (0.7737 ROC-AUC).</li>
      <li><b>Color maps are not tumor borders:</b> Context maps often reflect surrounding lung, vessels, or chest wall.</li>
      <li><b>Single-slice blind spot:</b> Adjacent slices, motion/noise, and prior-scan growth are outside this view.</li>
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
    malig_line = f"<p><b>Pattern note:</b> {malig_label} (computer pattern check, not a cancer diagnosis).</p>" if malig_label else ""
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
  <p style="font-size:12px;color:#4b5563;">Research summary only; cannot diagnose or rule out any condition.</p>
</body>
</html>"""


st.markdown(
    """
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background: transparent !important;
        color: #e2e8f0;
    }
    .block-container {
        padding-top: 1.0rem;
        max-width: 1320px;
        position: relative;
        z-index: 2;
    }
    .topbar { display:flex; justify-content:space-between; align-items:center; padding-bottom:10px; margin-bottom:14px; border-bottom:1px solid #2b213a; }
    .brand { font-size:16px; font-weight:600; color:#f5f3ff; }
    .brand span { font-size:13px; color:#a78bfa; font-weight:400; margin-left:10px; }
    .pill { font-size:11px; color:#c4b5fd; border:1px solid #4c1d95; border-radius:4px; padding:3px 8px; background:rgba(15, 11, 26, 0.85); }
    .panel { background:rgba(10, 10, 18, 0.72); backdrop-filter:blur(6px); border:1px solid #2b213a; border-radius:8px; padding:14px 16px; margin-bottom:12px; }
    .label { font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:#a78bfa; margin-bottom:4px; }
    .title { font-size:21px; font-weight:600; color:#f8fafc; margin:0 0 6px 0; }
    .flag { background:rgba(45, 20, 23, 0.88); border:1px solid #7f1d1d; color:#fecaca; border-radius:6px; padding:10px 12px; font-size:13px; margin-bottom:12px; }
    .warn { background:rgba(34, 28, 14, 0.88); border:1px solid #5c4b1e; color:#fde68a; border-radius:6px; padding:10px 12px; font-size:12.5px; margin-top:8px; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; }
    div[data-testid="stFileUploader"] { background:rgba(10, 10, 18, 0.72); backdrop-filter:blur(6px); border-radius:8px; }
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

render_hologram_lung_background(dimmed=(input_img is not None))

if input_img is None:
    st.markdown(
        """
        <div class="panel" style="max-width:580px;margin:34vh auto 14px auto;text-align:center;">
            <div class="label">Idle Workstation</div>
            <div class="title">Upload a 2D axial CT slice to begin</div>
            <div style="font-size:13px;color:#cbd5e1;">
                Green outlines show U-Net contour estimates; heatmaps remain secondary classifier context.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("What’s inside the Clinician & Patient reports"):
        st.markdown(
            "- **Clinician Audit tab & report:** Plain-language breakdown of spot count vs. suspicion score, "
            "why heatmaps aren't tumor borders, 0.7737 ROC-AUC / 36 false negatives, and 3D DICOM follow-up.\n"
            "- **Patient View tab & report:** Reassuring summary, benign/scar context, and questions for the care team."
        )
    st.stop()

left, right = st.columns([1.3, 1.0], gap="large")

with left:
    c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
    with c1:
        cam_method = st.selectbox("Context map", ["Grad-CAM++", "LayerCAM", "Grad-CAM"], index=0)
    with c2:
        layer_choice = st.selectbox("Feature layer", ["layer3 (24x24)", "layer4 (12x12)"], index=0)
    with c3:
        force_v3 = st.checkbox("Run v3 even if 0", value=False)

    img_pil = input_img.resize((IMG_SIZE, IMG_SIZE))
    img_np = np.clip(np.array(img_pil, dtype=np.float32) / 255.0, 0.0, 1.0)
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

    cam_v2, overlay_v2, err_v2 = compute_cam_overlay(model_v2, img_np, tensor, pred_idx, cam_method, layer_choice)

    overlay_v3 = None
    cam_v3 = None
    err_v3 = None
    if ran_v3 and malig_idx is not None:
        cam_v3, overlay_v3, err_v3 = compute_cam_overlay(
            model_v3, img_np, tensor, malig_idx, cam_method, layer_choice
        )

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
        cap = f"U-Net Contour ({unet_px} px)" if unet_px > 0 else f"U-Net Contour (max {unet_max_p:.2f})"
        panels.append((cap, unet_overlay))
    panels.append((f"{cam_method} Context (v2)", overlay_v2))
    if overlay_v3 is not None:
        panels.append((f"{cam_method} Context (v3)", overlay_v3))

    p_cols = st.columns(len(panels))
    for col, (cap, im) in zip(p_cols, panels):
        with col:
            st.image(im, caption=cap, use_container_width=True)

    cam_diag = ""
    if err_v2 or err_v3:
        cam_diag = f"<br><span class='mono' style='color:#fca5a5;'>CAM fallback used: {err_v2 or err_v3}</span>"

    overlap_msg = (
        f"v2 vs. U-Net IoU: <span class='mono'>{iou_v2*100:.1f}%</span> (hit: <span class='mono'>{hit_v2}</span>)"
        if iou_v2 is not None else "Live IoU: <span class='mono'>N/A</span> (no U-Net contour ≥ 0.5)"
    )
    st.markdown(
        f"""
        <div class="panel">
            <div class="label">Spatial Reading ({layer_choice})</div>
            <div style="font-size:13px;color:#cbd5e1;">
                Primary location cue: <b>green U-Net contour</b>. Secondary context: <b>{cam_method}</b> (not a tumor border).<br>
                {overlap_msg}{cam_diag}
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
        pat_html = build_patient_report(
            pred_idx,
            malig_labels[malig_idx] if ran_v3 and malig_idx is not None else None,
            flags,
        )
        st.download_button(
            "Download Patient Report (HTML/PDF)",
            pat_html.encode("utf-8"),
            "nodullens_patient_report.html",
            "text/html",
            use_container_width=True,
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
        doc_html = build_doctor_report(
            input_img, unet_overlay, overlay_v2, overlay_v3,
            count_labels[pred_idx], float(probs[pred_idx] * 100), float(cal_probs[pred_idx] * 100),
            (malig_labels[malig_idx] if ran_v3 and malig_idx is not None else None),
            (float(malig_probs[malig_idx] * 100) if ran_v3 and malig_probs is not None else 0.0),
            (float(cal_malig_probs[malig_idx] * 100) if ran_v3 and cal_malig_probs is not None else 0.0),
            cam_method, layer_choice, iou_v2, hit_v2, iou_v3, hit_v3, flags,
        )
        st.download_button(
            "Download Clinician Report (HTML/PDF)",
            doc_html.encode("utf-8"),
            "nodullens_doctor_report.html",
            "text/html",
            use_container_width=True,
        )
