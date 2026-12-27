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


def render_holographic_lungs(height: int = 440):
    """
    Renders a glowing, rotating 3D holographic lung model with branching bronchi
    and particles in WebGL, fitting the clinical workstation theme.
    """
    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <head>
          <style>
            html, body {{
              margin: 0; padding: 0; overflow: hidden;
              background: #060810; width: 100%; height: 100%;
            }}
            canvas {{
              display: block; width: 100%; height: 100%;
            }}
          </style>
        </head>
        <body>
          <canvas id="stage"></canvas>
          <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
          <script>
            const canvas = document.getElementById('stage');
            const renderer = new THREE.WebGLRenderer({{ canvas, antialias: true, alpha: false }});
            renderer.setClearColor(0x060810, 1);
            renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
            renderer.setSize(window.innerWidth, window.innerHeight);

            const scene = new THREE.Scene();
            const camera = new THREE.PerspectiveCamera(36, window.innerWidth / window.innerHeight, 0.1, 100);
            camera.position.set(0, 0.35, 7.8);

            scene.add(new THREE.AmbientLight(0x7c3aed, 0.6));
            const keyLight = new THREE.DirectionalLight(0xc084fc, 1.5);
            keyLight.position.set(-3, 5, 6);
            scene.add(keyLight);

            const rimLight = new THREE.DirectionalLight(0x8b5cf6, 1.2);
            rimLight.position.set(4, -2, 4);
            scene.add(rimLight);

            const modelGroup = new THREE.Group();
            modelGroup.position.set(0, -0.4, 0);
            scene.add(modelGroup);

            // Holographic lung material
            const wireMat = new THREE.MeshBasicMaterial({{
              color: 0x8b5cf6,
              wireframe: true,
              transparent: true,
              opacity: 0.38,
              blending: THREE.AdditiveBlending,
              depthWrite: false
            }});

            const volumeMat = new THREE.MeshBasicMaterial({{
              color: 0x5b21b6,
              transparent: true,
              opacity: 0.16,
              side: THREE.DoubleSide,
              blending: THREE.AdditiveBlending,
              depthWrite: false
            }});

            const airwayMat = new THREE.MeshBasicMaterial({{
              color: 0xc084fc,
              wireframe: true,
              transparent: true,
              opacity: 0.68,
              blending: THREE.AdditiveBlending
            }});

            const branchMat = new THREE.MeshBasicMaterial({{
              color: 0xd8b4fe,
              transparent: true,
              opacity: 0.88,
              blending: THREE.AdditiveBlending
            }});

            const coreMat = new THREE.MeshBasicMaterial({{
              color: 0xf5f3ff,
              transparent: true,
              opacity: 0.95,
              blending: THREE.AdditiveBlending
            }});

            // Trachea and larynx structure
            const trachea = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.24, 2.2, 22, 14, true), airwayMat);
            trachea.position.y = 1.35;
            modelGroup.add(trachea);

            for (let i = 0; i < 12; i++) {{
              const ring = new THREE.Mesh(new THREE.TorusGeometry(0.245, 0.016, 6, 24), branchMat);
              ring.rotation.x = Math.PI / 2;
              ring.position.y = 0.45 + i * 0.15;
              modelGroup.add(ring);
            }}

            const nodes = [];
            function addBranch(pts, rStart, rEnd, hasNode = false) {{
              const curve = new THREE.CatmullRomCurve3(pts);
              modelGroup.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 16, rStart, 8, false), branchMat));
              modelGroup.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 12, rStart * 0.45, 6, false), coreMat));
              if (hasNode) {{
                const tip = pts[pts.length - 1];
                const node = new THREE.Mesh(new THREE.SphereGeometry(rEnd * 2.5, 8, 8), coreMat);
                node.position.copy(tip);
                modelGroup.add(node);
                nodes.push(node);
              }}
            }}

            function buildLobe(side) {{
              const isLeft = side === -1;
              const geo = new THREE.SphereGeometry(1.5, 42, 34);
              const pos = geo.attributes.position;
              for (let i = 0; i < pos.count; i++) {{
                let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
                y *= 1.54;
                const t = (y + 2.3) / 4.6;
                const taper = 0.48 + (1 - t) * 0.68;
                x *= (isLeft ? 0.78 : 0.88) * taper;
                z *= 0.68 * taper;
                if (y < -1.2) {{
                  const b = -1.2 - y;
                  y = -1.2 - b * 0.35;
                  x *= 1.0 + b * 0.12;
                }}
                if (x * side < 0 && y < 0.4 && y > -1.4) {{
                  x += side * 0.28 * Math.sin(((y + 1.4) / 1.8) * Math.PI);
                }}
                pos.setXYZ(i, x, y, z);
              }}
              geo.computeVertexNormals();

              const lobe = new THREE.Group();
              lobe.add(new THREE.Mesh(geo, wireMat));
              lobe.add(new THREE.Mesh(geo, volumeMat));
              lobe.position.set(side * 1.35, -0.4, 0);
              modelGroup.add(lobe);

              // Bronchial branching paths
              addBranch([
                new THREE.Vector3(0, 0.25, 0),
                new THREE.Vector3(side * 0.52, -0.05, 0.02),
                new THREE.Vector3(side * 1.05, -0.32, 0.0),
                new THREE.Vector3(side * 1.42, -0.82, -0.04)
              ], 0.11, 0.06, false);

              addBranch([
                new THREE.Vector3(side * 0.82, -0.18, 0.02),
                new THREE.Vector3(side * 1.15, 0.35, 0.08),
                new THREE.Vector3(side * 1.38, 0.75, 0.02)
              ], 0.055, 0.03, true);

              addBranch([
                new THREE.Vector3(side * 1.05, -0.32, 0.0),
                new THREE.Vector3(side * 1.75, -0.30, 0.10),
                new THREE.Vector3(side * 2.15, -0.42, 0.02)
              ], 0.048, 0.026, true);

              addBranch([
                new THREE.Vector3(side * 1.42, -0.78, -0.04),
                new THREE.Vector3(side * 1.82, -1.25, 0.06),
                new THREE.Vector3(side * 2.05, -1.72, -0.02)
              ], 0.042, 0.024, true);
            }}

            buildLobe(-1);
            buildLobe(1);

            window.addEventListener('resize', () => {{
              camera.aspect = window.innerWidth / window.innerHeight;
              camera.updateProjectionMatrix();
              renderer.setSize(window.innerWidth, window.innerHeight);
            }});

            const clock = new THREE.Clock();
            function animate() {{
              requestAnimationFrame(animate);
              const t = clock.getElapsedTime();
              modelGroup.rotation.y = t * 0.24; // Smooth continuous rotation
              const breath = 1.0 + Math.sin(t * 1.25) * 0.02;
              modelGroup.scale.set(breath, breath, breath);
              nodes.forEach((n, i) => {{
                n.material.opacity = 0.55 + 0.45 * Math.sin(t * 2.2 + i * 1.1);
              }});
              renderer.render(scene, camera);
            }}
            animate();
          </script>
        </body>
        </html>
        """,
        height=height,
        scrolling=False,
    )


def build_doctor_report(
    input_img, unet_overlay, overlay_v2, overlay_v3,
    count_label, raw_v2, cal_v2, malig_label, raw_v3, cal_v3,
    cam_method, layer_choice, iou_v2, hit_v2, iou_v3, hit_v3, flags,
):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    cards = [f'<div class="card"><img src="data:image/png;base64,{img_to_b64(input_img)}"><p>Single Axial Slice</p></div>']
    if unet_overlay
