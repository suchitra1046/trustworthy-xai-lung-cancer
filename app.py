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


@st.cache_resource
def load_models():
    if not os.path.exists(V2_PATH):
        with st.spinner("Downloading v2 nodule-count weights..."):
            urllib.request.urlretrieve(V2_URL, V2_PATH)
    m2 = models.resnet18(weights=None)
    m2.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m2.fc.in_features, 3))
    m2.load_state_dict(torch.load(V2_PATH, map_location=DEVICE))
    m2.eval()

    m3 = None
    try:
        if not os.path.exists(V3_PATH):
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
        zone = "central mediastinum/hilum"
    elif nx < 0.25 or nx > 0.75 or ny < 0.22 or ny > 0.82:
        zone = "peripheral chest wall/rib border"
    else:
        zone = "mid-lung parenchyma"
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
    sorted_idx = np.argsort(cal_probs)[::-1]
    margin_v2 = float((cal_probs[sorted_idx[0]] - cal_probs[sorted_idx[1]]) * 100.0)
    reasons.append(
        f"<b>Count reasoning (v2):</b> Chose <i>{count_labels[pred_idx]}</i> with a {margin_v2:.1f} pt "
        f"margin over <i>{count_labels[sorted_idx[1]]}</i> (softened {cal_probs[pred_idx]*100:.1f}% vs. "
        f"{cal_probs[sorted_idx[1]]*100:.1f}%). Because v2 is a whole-slice ResNet-18, slice texture and "
        f"vessel density strongly affect its count."
    )

    if ran_v3 and malig_idx is not None and cal_malig_probs is not None:
        gap_v3 = abs(float(cal_malig_probs[1] - cal_malig_probs[0])) * 100.0
        strength = "clear separation" if gap_v3 >= 25 else "narrow/borderline separation"
        reasons.append(
            f"<b>Suspicion reasoning (v3):</b> Scored <i>{malig_labels[malig_idx]}</i> ({strength}, "
            f"{gap_v3:.1f} pt gap). This reflects LIDC-IDRI rating similarity—not histology—and carries "
            f"36 validation false negatives (0.7737 ROC-AUC)."
        )
    else:
        reasons.append("<b>Suspicion reasoning (v3):</b> Skipped because 0 nodules were estimated and force-run was off.")

    if unet_px > 0:
        reasons.append(
            f"<b>Contour evidence (U-Net):</b> Segmented {unet_px} pixels (peak prob {unet_max_p:.2f}), "
            f"providing a spatial anchor for the candidate region."
        )
    else:
        reasons.append(
            f"<b>Contour evidence (U-Net):</b> 0 pixels crossed 0.50 (peak prob {unet_max_p:.2f}). "
            f"Either no discrete nodule sits on this cut, the lesion is sub-threshold/off-window, or the "
            f"2D segmentation missed it—forcing escalation."
        )

    loc_note = (
        f"{cam_method} on {layer_choice} peaks in <b>{cam_diag_v2['zone']}</b> "
        f"({'inside U-Net contour' if cam_diag_v2['in_contour'] else 'outside U-Net contour'})."
    )
    if cam_diag_v3 is not None:
        loc_note += (
            f" v3 context peaks in <b>{cam_diag_v3['zone']}</b> "
            f"({'inside contour' if cam_diag_v3['in_contour'] else 'outside contour'})."
        )
    reasons.append(f"<b>Heatmap attribution check:</b> {loc_note}")
    return reasons


def img_to_b64(img_obj):
    arr = img_obj if isinstance(img_obj, np.ndarray) else np.array(img_obj)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def render_holographic_lungs(dimmed: bool):
    opacity = "0.24" if dimmed else "0.98"
    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <head><style>html,body{{margin:0;padding:0;overflow:hidden;background:transparent;width:100%;height:100%;}}</style></head>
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
                canvas.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;z-index:0;pointer-events:none;background:#070811;transition:opacity 0.35s ease;';
                hostDoc.body.prepend(canvas);
              }}
              canvas.style.opacity = '{opacity}';
              if (hostWin.__lungHoloStop) hostWin.__lungHoloStop();

              const renderer = new THREE.WebGLRenderer({{ canvas, antialias: true, alpha: true }});
              renderer.setClearColor(0x070811, 1);
              renderer.setPixelRatio(Math.min(hostWin.devicePixelRatio || 1, 2));
              renderer.setSize(hostWin.innerWidth, hostWin.innerHeight);

              const scene = new THREE.Scene();
              const camera = new THREE.PerspectiveCamera(35, hostWin.innerWidth / hostWin.innerHeight, 0.1, 100);
              camera.position.set(0, 0.25, 7.9);

              const root = new THREE.Group();
              root.position.set(0, -0.32, 0);
              scene.add(root);

              // Translucent holographic shell + subtle wireframe + glowing inner branches
              const shellMat = new THREE.ShaderMaterial({{
                transparent: true,
                depthWrite: false,
                blending: THREE.AdditiveBlending,
                side: THREE.DoubleSide,
                uniforms: {{
                  uColorCore: {{ value: new THREE.Color(0x6d28d9) }},
                  uColorRim:  {{ value: new THREE.Color(0xc4b5fd) }},
                  uOpacity:   {{ value: 0.42 }}
                }},
                vertexShader: `
                  varying vec3 vNormal;
                  varying vec3 vViewDir;
                  void main() {{
                    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
                    vNormal = normalize(normalMatrix * normal);
                    vViewDir = normalize(-mvPos.xyz);
                    gl_Position = projectionMatrix * mvPos;
                  }}
                `,
                fragmentShader: `
                  uniform vec3 uColorCore;
                  uniform vec3 uColorRim;
                  uniform float uOpacity;
                  varying vec3 vNormal;
                  varying vec3 vViewDir;
                  void main() {{
                    float fresnel = pow(1.0 - abs(dot(normalize(vNormal), normalize(vViewDir))), 2.1);
                    vec3 col = mix(uColorCore, uColorRim, fresnel);
                    float alpha = clamp(0.10 + fresnel * 0.68, 0.0, 0.85) * uOpacity;
                    gl_FragColor = vec4(col, alpha);
                  }}
                `
              }});

              const meshNetMat = new THREE.MeshBasicMaterial({{
                color: 0xa78bfa,
                wireframe: true,
                transparent: true,
                opacity: 0.16,
                blending: THREE.AdditiveBlending,
                depthWrite: false
              }});

              const airwayMat = new THREE.MeshBasicMaterial({{
                color: 0xe9d5ff,
                transparent: true,
                opacity: 0.90,
                blending: THREE.AdditiveBlending,
                depthWrite: false
              }});

              const trachea = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.26, 2.25, 24, 16, true), meshNetMat);
              trachea.position.y = 1.42;
              root.add(trachea);
              for (let i = 0; i < 14; i++) {{
                const ring = new THREE.Mesh(new THREE.TorusGeometry(0.255, 0.017, 6, 24), airwayMat);
                ring.rotation.x = Math.PI / 2;
                ring.position.y = 0.42 + i * 0.15;
                root.add(ring);
              }}

              const sparkPositions = [];
              const nodes = [];
              function addBranch(pts, r, hasNode) {{
                const curve = new THREE.CatmullRomCurve3(pts);
                root.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 22, r, 10, false), airwayMat));
                for (let s = 0.25; s <= 1.0; s += 0.25) {{
                  const p = curve.getPoint(s);
                  sparkPositions.push(p.x, p.y, p.z);
                }}
                if (hasNode) {{
                  const tip = pts[pts.length - 1];
                  const dot = new THREE.Mesh(new THREE.SphereGeometry(r * 2.2, 10, 10), airwayMat.clone());
                  dot.position.copy(tip);
                  root.add(dot);
                  nodes.push(dot);
                }}
              }}

              function buildLung(side) {{
                const isLeft = side === -1;
                const geo = new THREE.SphereGeometry(1.58, 52, 42);
                const pos = geo.attributes.position;
                for (let i = 0; i < pos.count; i++) {{
                  let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
                  y *= 1.58;
                  const t = (y + 2.45) / 4.9;
                  const taper = 0.46 + (1 - t) * 0.72;
                  x *= (isLeft ? 0.80 : 0.90) * taper;
                  z *= 0.72 * taper;
                  if (y < -1.25) y = -1.25 + (y + 1.25) * 0.34;
                  if (x * side < 0 && y < 0.4 && y > -1.5) x += side * 0.32 * Math.sin(((y + 1.5) / 1.9) * Math.PI);
                  pos.setXYZ(i, x, y, z);
                }}
                geo.computeVertexNormals();
                const lobe = new THREE.Group();
                lobe.add(new THREE.Mesh(geo, shellMat), new THREE.Mesh(geo, meshNetMat));
                lobe.position.set(side * 1.50, -0.40, 0);
                root.add(lobe);

                addBranch([new THREE.Vector3(0, 0.25, 0), new THREE.Vector3(side * 0.58, -0.06, 0.02), new THREE.Vector3(side * 1.14, -0.36, 0), new THREE.Vector3(side * 1.50, -0.88, -0.05)], 0.11, false);
                addBranch([new THREE.Vector3(side * 0.86, -0.20, 0.02), new THREE.Vector3(side * 1.20, 0.34, 0.08), new THREE.Vector3(side * 1.45, 0.84, 0.02)], 0.055, true);
                addBranch([new THREE.Vector3(side * 1.14, -0.36, 0), new THREE.Vector3(side * 1.84, -0.32, 0.10), new THREE.Vector3(side * 2.28, -0.46, 0.02)], 0.048, true);
                addBranch([new THREE.Vector3(side * 1.46, -0.82, -0.04), new THREE.Vector3(side * 1.90, -1.34, 0.06), new THREE.Vector3(side * 2.16, -1.84, -0.02)], 0.044, true);
                addBranch([new THREE.Vector3(side * 1.46, -0.82, -0.04), new THREE.Vector3(side * 1.18, -1.52, 0.12), new THREE.Vector3(side * 1.02, -2.02, 0.05)], 0.040, true);
              }}
              buildLung(-1); buildLung(1);

              const sparkGeo = new THREE.BufferGeometry();
              sparkGeo.setAttribute('position', new THREE.Float32BufferAttribute(sparkPositions, 3));
              const sparks = new THREE.Points(sparkGeo, new THREE.PointsMaterial({{
                color: 0xf5f3ff, size: 0.085, transparent: true, opacity: 0.9,
                blending: THREE.AdditiveBlending, depthWrite: false
              }}));
              root.add(sparks);

              const onResize = () => {{ camera.aspect = hostWin.innerWidth / hostWin.innerHeight; camera.updateProjectionMatrix(); renderer.setSize(hostWin.innerWidth, hostWin.innerHeight); }};
              hostWin.addEventListener('resize', onResize);
              let rafId = 0;
              const clock = new THREE.Clock();
              const animate = () => {{
                rafId = hostWin.requestAnimationFrame(animate);
                const t = clock.getElapsedTime();
                root.rotation.y = Math.sin(t * 0.35) * 0.55;
                const b = 1.0 + Math.sin(t * 1.3) * 0.02;
                root.scale.set(b, b, b);
                nodes.forEach((n, i) => {{ n.material.opacity = 0.55 + 0.45 * Math.sin(t * 2.5 + i * 1.2); }});
                renderer.render(scene, camera);
              }};
              animate();
              hostWin.__lungHoloStop = () => {{ hostWin.cancelAnimationFrame(rafId); hostWin.removeEventListener('resize', onResize); renderer.dispose(); }};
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
  <p><b>Summary:</b> {count_label} (raw {raw_v2:.1f}%, softened {cal_v2:.1f}%) &bull; Suspicion: {malig_label or 'Not run'} (raw {raw_v3:.1f}%, softened {cal_v3:.1f}%)</p>
  <ul>{reasons_li}</ul>
  {f"<p><b>Flags:</b> {' '.join(flags)}</p>" if flags else ""}
  <p><b>Required action:</b> Correlate with full 3D DICOM study, prior scans, and clinical guidelines.</p>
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
    .topbar{display:flex;justify-content:space-between;align-items:center;padding-bottom:10px;margin-bottom:14px;border-bottom:1px solid #2b213a;}
    .brand{font-size:17px;font-weight:600;color:#f5f3ff;}.brand span{font-size:13px;color:#a78bfa;margin-left:10px;font-weight:400;}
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
    f'<div class="topbar"><div class="brand">{APP_TITLE}<span>{APP_SUBTITLE}</span></div><div class="pill">Research Prototype &bull; Single-Slice Upload</div></div>',
    unsafe_allow_html=True,
)

model_v2, model_v3, model_unet = load_models()

uploaded = st.file_uploader("Upload one 2D axial lung CT slice (PNG or JPG)", type=["png", "jpg", "jpeg"])
input_img = Image.open(uploaded).convert("RGB") if uploaded is not None else None
render_holographic_lungs(dimmed=(input_img is not None))

if input_img is None:
    l_col, c_col, r_col = st.columns([1.0, 1.35, 1.0], gap="large")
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
                <div class="label">Calibration &amp; Limits</div>
                <div style="font-size:13px;color:#cbd5e1;line-height:1.55;">
                    Baseline: <b>0.7737 ROC-AUC</b> &bull; <b>36 FN</b><br>
                    Resolution: <b>384×384</b> &bull; Layer: <b>layer3</b><br>
                    Heatmaps are secondary context, not borders.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_col:
        st.markdown(
            """
            <div class="panel" style="margin-top:26vh;text-align:center;">
                <div class="label">Idle Workstation</div>
                <div class="title">Upload a CT slice to inspect contours &amp; audit</div>
                <div style="font-size:12.5px;color:#94a3b8;">Rotating holographic lungs in backdrop; panels dim once uploaded.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r_col:
        st.markdown(
            """
            <div class="panel">
                <div class="label">Clinician Audit &amp; Report (Preview)</div>
                <div style="font-size:13px;color:#cbd5e1;">Model reasoning, contour/heatmap checks, IoU overlap, and 3D DICOM follow-up.</div>
            </div>
            <div class="panel">
                <div class="label">Patient View &amp; Report (Preview)</div>
                <div style="font-size:13px;color:#cbd5e1;">Plain-language summary, benign scar context, and questions for your doctor.</div>
            </div>
            <div class="flag"><b>Human Review Required:</b> Research prototype only; never a standalone diagnosis.</div>
            """,
            unsafe_allow_html=True,
        )
    st.stop()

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

    unet_overlay = unet_mask = None
    unet_max_p = 0.0
    unet_px = 0
    if model_unet is not None:
        unet_overlay, unet_mask, unet_max_p, unet_px = run_unet_contour(model_unet, img_pil, threshold=0.5)

    cam_diag_v2 = analyze_cam_region(cam_v2, unet_mask)
    cam_diag_v3 = analyze_cam_region(cam_v3, unet_mask) if cam_v3 is not None else None

    panels = [("Uploaded Slice", input_img)]
    if unet_overlay is not None:
        panels.append((f"U-Net Contour ({unet_px} px)" if unet_px > 0 else f"U-Net Contour (max {unet_max_p:.2f})", unet_overlay))
    panels.append((f"{cam_method} (v2)", overlay_v2))
    if overlay_v3 is not None:
        panels.append((f"{cam_method} (v3)", overlay_v3))
    for col, (cap, im) in zip(st.columns(len(panels)), panels):
        col.image(im, caption=cap, use_container_width=True)

    st.markdown(
        f"""
        <div class="panel">
            <div class="label">Heatmap Color Legend (Context Only)</div>
            <div style="font-size:13px;color:#cbd5e1;">
                <b>Red/Yellow</b> = strongest positive pull toward the model’s guess &bull; <b>Cyan/Blue</b> = low influence.
                Primary spatial check: <b>green U-Net contour</b> ({f'IoU {cam_diag_v2["iou"]*100:.1f}%, hit={cam_diag_v2["in_contour"]}' if cam_diag_v2["iou"] is not None else 'no contour ≥0.5'}).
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
        flags.append("Borderline suspicion score.")

    reasons = build_clinician_reasons(
        pred_idx, probs, cal_probs, ran_v3, malig_idx, malig_probs, cal_malig_probs,
        unet_px, unet_max_p, cam_diag_v2, cam_diag_v3, cam_method, layer_choice,
    )

    malig_text = (
        f"{malig_labels[malig_idx]} ({malig_probs[malig_idx]*100:.1f}% raw / {cal_malig_probs[malig_idx]*100:.1f}% softened)"
        if ran_v3 and malig_idx is not None else "Not run on this slice"
    )
    st.markdown(
        f"""
        <div class="panel">
            <div class="label">Slice Triage Output (Not a Diagnosis)</div>
            <div class="title">{count_labels[pred_idx]}</div>
            <div style="font-size:13px;color:#cbd5e1;">Count: <b>{probs[pred_idx]*100:.1f}% raw</b> ({cal_probs[pred_idx]*100:.1f}% softened)<br>Suspicion: <b>{malig_text}</b></div>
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
            f'<div class="label" style="margin-top:10px;">Ask Your Doctor</div>“{info["ask"]}”</div>',
            unsafe_allow_html=True,
        )
        pat_html = build_patient_report(pred_idx, malig_labels[malig_idx] if ran_v3 and malig_idx is not None else None, flags)
        st.download_button("Download Patient Report (HTML/PDF)", pat_html.encode("utf-8"), "nodullens_patient_report.html", "text/html", use_container_width=True)

    with t_doc:
        for i, name in enumerate(count_labels):
            st.progress(float(probs[i]), text=f"{name}: {probs[i]*100:.1f}% raw | {cal_probs[i]*100:.1f}% softened")
        if ran_v3 and malig_probs is not None:
            for i, name in enumerate(malig_labels):
                st.progress(float(malig_probs[i]), text=f"{name}: {malig_probs[i]*100:.1f}% raw | {cal_malig_probs[i]*100:.1f}% softened")

        st.markdown(
            '<div class="panel"><div class="label">Why the Model Responded This Way</div><ul style="margin:6px 0 0 18px;font-size:13px;line-height:1.55;">'
            + "".join(f"<li>{r}</li>" for r in reasons)
            + "</ul></div>",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="warn"><b>Known limits:</b> v3 validation baseline 0.7737 ROC-AUC, 36 false negatives; verify with full 3D DICOM.</div>', unsafe_allow_html=True)
        doc_html = build_doctor_report(
            input_img, unet_overlay, overlay_v2, overlay_v3,
            count_labels[pred_idx], float(probs[pred_idx] * 100), float(cal_probs[pred_idx] * 100),
            (malig_labels[malig_idx] if ran_v3 and malig_idx is not None else None),
            (float(malig_probs[malig_idx] * 100) if ran_v3 and malig_probs is not None else 0.0),
            (float(cal_malig_probs[malig_idx] * 100) if ran_v3 and cal_malig_probs is not None else 0.0),
            cam_method, layer_choice, cam_diag_v2, reasons, flags,
        )
        st.download_button("Download Clinician Report (HTML/PDF)", doc_html.encode("utf-8"), "nodullens_doctor_report.html", "text/html", use_container_width=True)
