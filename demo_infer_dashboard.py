# demo_infer_dashboard.py
# Interactive, analysis-rich dashboard for the two-stage rotation model.
# Deps: torch, torchvision, numpy, pillow, opencv-python, matplotlib, tqdm (no new packages)

import argparse, os, sys, json, random, math, webbrowser
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from torchvision.transforms import functional as TF

import cv2
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from tqdm import tqdm

# ----------------------------
# Repro & device
# ----------------------------
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------
# Model (must match training)
# ----------------------------
class TwoStageRotationModel(nn.Module):
    """ResNet18 backbone; quadrant head (4 logits), fine head (cos,sin)."""
    def __init__(self, dropout_rate: float = 0.3):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        nf = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.quadrant_head = nn.Sequential(nn.Dropout(p=dropout_rate), nn.Linear(nf, 4))
        self.fine_head     = nn.Sequential(nn.Dropout(p=dropout_rate), nn.Linear(nf, 2))

    def forward(self, x: torch.Tensor):
        feat = self.backbone(x)
        return self.quadrant_head(feat), self.fine_head(feat)

    @torch.no_grad()
    def predict_two_pass(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: normalized batch tensor [B,3,H,W] of ORIGINAL (uncorrected) images
        Returns: (full_angle_deg in [0,360), pred_quadrant (0..3), quadrant_probs softmax)
        """
        self.eval()
        q_logits, _ = self.forward(x.to(DEVICE))
        q_probs = F.softmax(q_logits, dim=1)
        pred_q = q_probs.argmax(dim=1)                  # [B]
        card = (pred_q * 90.0).float().cpu()

        # Rotate CW by predicted cardinal to "de-cardinalize"
        corrected = torch.stack([
            TF.rotate(img.cpu(), angle=-ang.item(), interpolation=TF.InterpolationMode.BILINEAR)
            for img, ang in zip(x.cpu(), card)
        ]).to(DEVICE)

        _, fine = self.forward(corrected)
        fine_angles = torch.rad2deg(torch.atan2(fine[:, 1], fine[:, 0])).clamp(-45, 45)
        full = (pred_q.to(DEVICE).float() * 90.0 + fine_angles) % 360.0
        return full, pred_q, q_probs

def load_model(combined_path: Path, stage2_path: Path) -> TwoStageRotationModel:
    model = TwoStageRotationModel().to(DEVICE)
    ckpt_path = combined_path if combined_path.exists() else stage2_path
    if not ckpt_path.exists():
        print("❌ No model weights found. Expected one of:", combined_path, "or", stage2_path, file=sys.stderr)
        sys.exit(1)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model

# ----------------------------
# Pre/Post utils
# ----------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def make_preprocess(size: int = 224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def pil_read(path: Path, respect_exif: bool = True) -> Image.Image:
    img = Image.open(path).convert("RGB")
    return ImageOps.exif_transpose(img) if respect_exif else img

def save_resized(img: Image.Image, width: int, out_path: Path, quality: int = 92) -> Path:
    w, h = img.size
    if w <= width:
        img.save(out_path, quality=quality)
        return out_path
    nh = int(h * (width / w))
    img.resize((width, nh), Image.BICUBIC).save(out_path, quality=quality)
    return out_path

def correct_image_pil(img: Image.Image, angle_deg: float, expand: bool = True) -> Image.Image:
    """Rotate image CW by 'angle_deg' to correct. PIL positive=CCW ⇒ pass -angle for CW."""
    return img.rotate(-float(angle_deg), resample=Image.BICUBIC, expand=expand, fillcolor=(0, 0, 0))

def draw_grid_overlay(img: Image.Image, step: int = 64) -> Image.Image:
    im = img.copy(); d = ImageDraw.Draw(im); w, h = im.size
    for x in range(0, w, step): d.line((x,0,x,h), fill=(60,60,60))
    for y in range(0, h, step): d.line((0,y,w,y), fill=(60,60,60))
    return im

# ----------------------------
# Grad-CAM (with gradients)
# ----------------------------
class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model; self.target_layer = target_layer
        self.gradients = None; self.activations = None; self._handles = []

    def _save_activation(self, m, i, o): self.activations = o
    def _save_gradient(self, m, gin, gout): self.gradients = gout[0]

    def register(self):
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activation),
            self.target_layer.register_full_backward_hook(self._save_gradient),
        ]
    def remove(self):
        for h in self._handles: h.remove()
        self._handles = []

    def __call__(self, x: torch.Tensor, stage: int = 1) -> np.ndarray:
        self.register()
        try:
            self.model.eval()
            with torch.enable_grad():
                xin = x.to(DEVICE).detach().clone().requires_grad_(True)
                q_logits, fine = self.model(xin)
                self.model.zero_grad(set_to_none=True)
                target = q_logits[0, q_logits[0].argmax().item()] if stage == 1 else fine[0, 1]
                target.backward(retain_graph=True)

            grads = self.gradients.detach().cpu().numpy()[0]
            acts  = self.activations.detach().cpu().numpy()[0]
            weights = np.mean(grads, axis=(1, 2))
            cam = np.maximum(np.sum(weights[:, None, None] * acts, axis=0), 0)
            cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
            return cam / cam.max() if cam.max() > 0 else cam
        finally:
            self.remove()

def overlay_heatmap(rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    hm = (heatmap * 255.0).astype(np.uint8)
    hm = cv2.applyColorMap(hm, cv2.COLORMAP_INFERNO)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(hm, alpha, rgb, 1 - alpha, 0)

# ----------------------------
# Extra analysis visuals
# ----------------------------
def canny_edges_overlay(rgb: np.ndarray, low: int = 60, high: int = 120) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, low, high)
    out = rgb.copy()
    out[edges > 0] = [0, 255, 180]
    return out

def orientation_color_map(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)  # 0..360
    mag = np.clip(mag / (mag.max() + 1e-6), 0, 1)
    hue = (ang * (179.0 / 360.0)).astype(np.uint8)  # HSV hue 0..179
    sat = np.full_like(hue, 255, dtype=np.uint8)
    val = (mag * 255).astype(np.uint8)
    hsv = cv2.merge([hue, sat, val])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    rgb_map = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb_map

def hough_lines_overlay(rgb: np.ndarray, max_lines: int = 12) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(g, 60, 150)
    lines = cv2.HoughLinesP(e, 1, np.pi/180, threshold=80, minLineLength=40, maxLineGap=10)
    out = rgb.copy()
    if lines is not None:
        # sort by length desc
        segs = sorted(lines[:, 0, :], key=lambda s: (s[2]-s[0])**2 + (s[3]-s[1])**2, reverse=True)[:max_lines]
        for x1,y1,x2,y2 in segs:
            cv2.line(out, (x1,y1), (x2,y2), (255, 210, 0), 2)
    return out

def orb_keypoints_overlay(rgb: np.ndarray, n=400) -> np.ndarray:
    out = rgb.copy()
    try:
        orb = cv2.ORB_create(nfeatures=n)
    except Exception:
        return out
    kp = orb.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
    kp, des = orb.compute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), kp)
    for k in (kp or [])[:n]:
        x, y = int(k.pt[0]), int(k.pt[1])
        cv2.circle(out, (x,y), 2, (0, 200, 255), -1)
        if k.angle >= 0:
            ang = math.radians(k.angle)
            x2 = x + int(14 * math.cos(ang)); y2 = y + int(14 * math.sin(ang))
            cv2.line(out, (x,y), (x2,y2), (0, 200, 255), 1)
    return out

def fft_spectrum(gray: np.ndarray) -> np.ndarray:
    # window to reduce ringing
    h, w = gray.shape
    wy = np.hanning(h); wx = np.hanning(w)
    window = np.outer(wy, wx)
    f = np.fft.fftshift(np.fft.fft2(gray * window))
    mag = np.log1p(np.abs(f))
    mag = mag / (mag.max() + 1e-6)
    img = (mag * 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

def auto_crop_box(rgb: np.ndarray) -> Tuple[np.ndarray, Tuple[int,int,int,int]]:
    # Detect largest non-black area for corrected images
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = (gray > 2).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return rgb, (0,0,rgb.shape[1]-1,rgb.shape[0]-1)
    c = max(cnts, key=cv2.contourArea)
    x,y,w,h = cv2.boundingRect(c)
    vis = rgb.copy()
    cv2.rectangle(vis, (x,y), (x+w, y+h), (120,255,120), 2)
    return vis, (x,y,x+w,y+h)

# ----------------------------
# Geometry diagnostics
# ----------------------------
def orientation_histogram(img_bgr: np.ndarray, bins: int = 36) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)  # 0..360
    hist, _ = np.histogram(ang.flatten(), bins=bins, range=(0, 360), weights=mag.flatten())
    hist = hist / (hist.max() + 1e-6)
    return hist

def straightness_score(hist: np.ndarray, window_deg: float = 10.0) -> float:
    """Energy around 0/90/180/270 within ±window, normalized to [0,1]."""
    bins = len(hist); deg_per = 360.0 / bins
    half = max(1, int(window_deg / deg_per))
    idxs = [0, int(90/deg_per), int(180/deg_per), int(270/deg_per)]
    sel = []
    for c in idxs:
        rng = [(c+i) % bins for i in range(-half, half+1)]
        sel.extend(rng)
    energy = hist[sel].sum()
    return float(np.clip(energy / (len(sel) * hist.max() + 1e-6), 0, 1))

# ----------------------------
# Simple visual gauges (PIL)
# ----------------------------
def draw_compass(angle_deg: float, conf: float, out_path: Path, size: int = 240):
    im = Image.new("RGBA", (size, size), (18,18,18,255))
    d = ImageDraw.Draw(im)
    cx = cy = size//2; r = size//2 - 14
    d.ellipse((cx-r, cy-r, cx+r, cy+r), outline=(70,70,70), width=2)
    for k in range(0,360,30):
        rad = math.radians(k); x = cx + int(r*math.cos(rad)); y = cy + int(r*math.sin(rad))
        d.line((cx, cy, x, y), fill=(40,40,40), width=1)
    for k in [0,90,180,270]:
        rad = math.radians(k); x = cx + int((r+8)*math.cos(rad)); y = cy + int((r+8)*math.sin(rad))
        txt = {0:"E",90:"N",180:"W",270:"S"}[k]; d.text((x-6,y-8), txt, fill=(180,180,180))
    rad = math.radians(angle_deg)
    x2 = cx + int(r*0.9*math.cos(rad)); y2 = cy + int(r*0.9*math.sin(rad))
    d.line((cx, cy, x2, y2), fill=(120,200,255), width=4)
    d.ellipse((cx-4, cy-4, cx+4, cy+4), fill=(120,200,255))
    arc_span = int(360 * float(np.clip(conf,0,1)))
    d.arc((cx-(r+10), cy-(r+10), cx+(r+10), cy+(r+10)), start=-90, end=-90+arc_span, fill=(120,200,255), width=6)
    d.text((12, size-22), f"{angle_deg:.2f}°  conf={conf:.2f}", fill=(200,200,200))
    im.save(out_path)

# ----------------------------
# GIF maker
# ----------------------------
def make_correction_gif(orig: Image.Image, predicted_angle: float, out_path: Path, frames: int = 22):
    angs = np.linspace(0, -predicted_angle, num=frames).tolist() + [-predicted_angle]*4
    imgs = [correct_image_pil(orig, -a, expand=True) for a in angs]  # invert because CW
    imgs[0].save(out_path, save_all=True, append_images=imgs[1:], duration=55, loop=0, optimize=False)

# ----------------------------
# I/O helpers
# ----------------------------
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
def find_images(root: Path) -> List[Path]:
    if root.is_file(): return [root] if root.suffix.lower() in IMG_EXT else []
    return [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT]
def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

# ----------------------------
# HTML/CSS/JS (interactive)
# ----------------------------
DASH_CSS = """
:root{
  --bg:#0c0d11; --panel:#14161b; --muted:#aab2c0; --hi:#aaddff; --card:#171922; --border:#2a2e3a; --accent:#5fb3ff;
}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:#e6e9ef;font-family:Inter,system-ui,Segoe UI,Roboto,Arial}
header{position:sticky;top:0;background:rgba(12,13,17,.92);backdrop-filter:blur(6px);z-index:5;border-bottom:1px solid var(--border)}
.wrap{max-width:1480px;margin:0 auto;padding:14px 18px}
h1{font-size:20px;margin:6px 0 4px 0}
.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;color:var(--muted);font-size:14px}
.controls input[type=text]{min-width:240px}
select,input[type=range],input[type=text]{background:var(--panel);color:#e6e9ef;border:1px solid var(--border);border-radius:8px;padding:6px 8px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:16px;padding:16px}
.card{background:var(--card);border:1px solid var(--border);border-radius:14px;overflow:hidden}
.card h3{font-size:14px;margin:0;padding:10px 12px;border-bottom:1px solid var(--border);display:flex;gap:6px;align-items:center;justify-content:space-between}
.badge{font:12px/1.6 monospace;background:#1b1f29;border:1px solid var(--border);padding:2px 6px;border-radius:6px;color:#cbd3e3}
.meta{padding:8px 12px;border-top:1px solid var(--border);display:flex;gap:10px;flex-wrap:wrap}
.tabs{display:flex;border-bottom:1px solid var(--border)}
.tab{flex:1;text-align:center;padding:8px 0;cursor:pointer;color:#aab2c0;background:#13151b}
.tab.active{background:#0f1116;color:#e6e9ef}
.panel{display:none}
.panel.active{display:block}
.row{display:grid;grid-template-columns:1fr 1fr;gap:8px}
img{width:100%;display:block}
.small{font-size:12px;color:var(--muted)}
footer{color:var(--muted);text-align:center;padding:18px}
.slider-wrap{position:relative; user-select:none}
.slider-wrap .over{position:absolute;inset:0;overflow:hidden;border-left:2px solid var(--accent)}
.slider-wrap input[type=range]{position:absolute;inset:auto 0 10px 0;width:100%}
.figure{padding:10px}
.summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;padding:12px}
.kpi{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px}
.controls .btn{border:1px solid var(--border);background:#161922;color:#e6e9ef;border-radius:8px;padding:6px 10px;cursor:pointer}
.stack{display:grid;gap:8px}
.overlay-controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:6px 0}
.range{display:flex;gap:6px;align-items:center}
.manual{display:grid;grid-template-columns:auto 1fr;gap:8px;align-items:center}
canvas{width:100%}
"""

DASH_JS = """
const cards=[...document.querySelectorAll('.card')];
const sortSel=document.getElementById('sort'); const conf=document.getElementById('minconf'); const qSel=document.getElementById('qfilter'); const search=document.getElementById('search');
function apply(){
  const minp=parseFloat(conf.value); const key=sortSel.value; const q=qSel.value.toString(); const qAny=(q==='-1');
  const term=search.value.toLowerCase();
  cards.forEach(c=>{
    const p=parseFloat(c.dataset.prob);
    const cq=c.dataset.quad;
    const name=c.dataset.name.toLowerCase();
    const ok=p>=minp && (qAny || cq===q) && (term==='' || name.includes(term));
    c.style.display = ok ? 'block' : 'none';
  });
  const vis=cards.filter(c=>c.style.display!=='none');
  vis.sort((a,b)=>{
    if(key==='name') return a.dataset.name.localeCompare(b.dataset.name);
    if(key==='angle') return parseFloat(a.dataset.angle)-parseFloat(b.dataset.angle);
    return parseFloat(b.dataset.prob)-parseFloat(a.dataset.prob);
  });
  const grid=document.querySelector('.grid'); vis.forEach(c=>grid.appendChild(c));
}
[sortSel,conf,qSel,search].forEach(el=>el && (el.oninput=apply, el.onchange=apply));
apply();

// Tabs
document.querySelectorAll('.tabs').forEach(t=>{
  const btns=t.querySelectorAll('.tab'); const panels=t.parentElement.querySelectorAll('.panel');
  btns.forEach((b,i)=>b.addEventListener('click',()=>{btns.forEach(x=>x.classList.remove('active')); panels.forEach(x=>x.classList.remove('active')); b.classList.add('active'); panels[i].classList.add('active');}));
});

// Sliders & overlay opacity
document.querySelectorAll('.slider-wrap').forEach(sw=>{
  const over=sw.querySelector('.over'); const range=sw.querySelector('input[type=range]');
  if(range) range.addEventListener('input',()=>{over.style.width=range.value+'%';}); if(range) range.dispatchEvent(new Event('input'));
});
document.querySelectorAll('[data-heat-range]').forEach(r=>{
  const id=r.getAttribute('data-heat-range'); const img=document.getElementById(id);
  r.addEventListener('input',()=>{img.style.opacity = parseFloat(r.value).toFixed(2);});
});

// Manual rotate (CSS transform)
document.querySelectorAll('[data-rotate-range]').forEach(r=>{
  const id=r.getAttribute('data-rotate-range'); const img=document.getElementById(id);
  r.addEventListener('input',()=>{img.style.transform = `rotate(${r.value}deg)`;});
});
"""

def render_html_index(records: List[Dict], out_dir: Path, summary_paths: Dict[str,str]):
    html = [f"""<!doctype html><html><head><meta charset="utf-8"><title>Rotation Model — Demo</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>{DASH_CSS}</style></head><body>
<header><div class="wrap"><h1>Rotation Model — Demo Dashboard</h1>
<div class="controls">
  <div>Items: {len(records)}</div>
  <label>Sort: <select id="sort"><option value="prob">Confidence</option><option value="angle">Angle</option><option value="name">Name</option></select></label>
  <label>Min confidence: <input id="minconf" type="range" min="0" max="1" step="0.01" value="0.0"></label>
  <label>Quadrant: <select id="qfilter"><option value="-1">Any</option><option value="0">Q0</option><option value="1">Q1</option><option value="2">Q2</option><option value="3">Q3</option></select></label>
  <input id="search" type="text" placeholder="Search filename...">
  <button class="btn" onclick="document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));document.querySelectorAll('.tabs').forEach(t=>{{const b=t.querySelector('.tab'); b&&b.click();}});">Collapse to first tab</button>
</div></div></header>
<section class="wrap summary">
  <div class="kpi"><img src="{summary_paths['angles']}" alt="Angles histogram"></div>
  <div class="kpi"><img src="{summary_paths['confidence']}" alt="Confidence histogram"></div>
  <div class="kpi"><img src="{summary_paths['improvement']}" alt="Improvement chart"></div>
</section>
<main class="grid">"""]

    for r in records:
        rp = r['rel_paths']
        # IDs for interactive controls
        heat_id = f"heat_{r['uid']}"
        rotate_id = f"rotate_{r['uid']}"
        html.append(f"""
<article class="card" data-prob="{r['max_prob']:.4f}" data-angle="{r['pred_angle_deg']:.2f}" data-name="{r['source_name']}" data-quad="{r['pred_quadrant']}">
  <h3>
    <span>{r['source_name']}</span>
    <span>
      <span class="badge">Pred {r['pred_angle_deg']:.2f}°</span>
      <span class="badge">Q{r['pred_quadrant']}</span>
      <span class="badge">p={r['max_prob']:.2f}</span>
      <a class="badge" href="{rp['orig_full']}" target="_blank">orig</a>
      <a class="badge" href="{rp['corr_full']}" target="_blank">corrected</a>
    </span>
  </h3>

  <div class="tabs">
    <div class="tab active">Slider</div>
    <div class="tab">Overlays</div>
    <div class="tab">Analysis</div>
    <div class="tab">Gauges</div>
  </div>

  <!-- Slider tab -->
  <div class="panel active figure">
    <div class="slider-wrap">
      <img src="{rp['orig_med']}" alt="original">
      <div class="over" style="width:50%"><img src="{rp['corr_med']}" alt="corrected"></div>
      <input type="range" min="0" max="100" value="50">
    </div>
    <div class="small">Drag to compare original vs corrected (pred angle is CCW; correction rotates CW).</div>
  </div>

  <!-- Overlays tab -->
  <div class="panel figure">
    <div class="overlay-controls small">
      <div class="range">Heatmap opacity
        <input type="range" data-heat-range="{heat_id}_range" id="{heat_id}_range" min="0" max="1" step="0.05" value="0.6">
      </div>
    </div>
    <div class="row">
      <div class="stack">
        <div class="small">Grad-CAM heatmap</div>
        <div style="position:relative">
          <img src="{rp['orig_224']}" alt="224 base">
          <img id="{heat_id}" src="{rp['heatmap']}" alt="heat" style="position:absolute;inset:0;opacity:.6">
        </div>
      </div>
      <div class="stack">
        <div class="small">Hotspots / edges / orientation map</div>
        <img src="{rp['hotspots']}" alt="hotspots">
      </div>
    </div>
    <div class="row">
      <img src="{rp['edges']}" alt="canny edges overlay">
      <img src="{rp['orient_color']}" alt="orientation hue map">
    </div>
    <div class="row">
      <img src="{rp['hough']}" alt="hough lines">
      <img src="{rp['orb']}" alt="ORB keypoints">
    </div>
  </div>

  <!-- Analysis tab -->
  <div class="panel figure">
    <div class="row">
      <div class="stack">
        <div class="small">FFT spectrum (original)</div>
        <img src="{rp['fft_before']}" alt="fft before">
      </div>
      <div class="stack">
        <div class="small">FFT spectrum (corrected)</div>
        <img src="{rp['fft_after']}" alt="fft after">
      </div>
    </div>
    <div class="row">
      <div class="stack">
        <div class="small">Orientation histograms (polar)</div>
        <img src="{rp['orient_hist']}" alt="orientation hist">
      </div>
      <div class="stack">
        <div class="small">Auto-crop suggestion (corrected)</div>
        <img src="{rp['auto_crop']}" alt="auto crop">
      </div>
    </div>
    <div class="row">
      <div class="stack">
        <div class="small">Correction animation</div>
        {"<img src='"+rp["gif"]+"' alt='gif animation'>" if "gif" in rp else "<div class='small'>GIF disabled</div>"}
      </div>
      <div class="stack">
        <div class="small">Manual tweak (client-side)</div>
        <div class="manual">
          <span class="small">Rotate</span>
          <input type="range" min="-20" max="20" value="0" step="0.5" data-rotate-range="{rotate_id}">
        </div>
        <img id="{rotate_id}" src="{rp['corr_med']}" style="transform:rotate(0deg);transform-origin:center center;" alt="manual rotate">
      </div>
    </div>
  </div>

  <!-- Gauges tab -->
  <div class="panel figure">
    <div class="row">
      <img src="{rp['compass']}" alt="compass">
      <img src="{rp['bars']}" alt="quadrant bars">
    </div>
    <div class="meta small">Straightness ↑ (after/before): {r['improvement']:.2f}</div>
  </div>

  <div class="meta small">
    CCW angle predicted by model; dashboard rotates CW by that amount to correct. Download corrected via link above.
  </div>
</article>""")

    html.append(f"</main><script>{DASH_JS}</script><footer>Generated by demo_infer_dashboard.py</footer></body></html>")
    (out_dir / "index.html").write_text("\n".join(html), encoding="utf-8")

# ----------------------------
# Summary charts
# ----------------------------
def save_hist(data: np.ndarray, bins: int, title: str, path: Path, polar=False):
    fig = plt.figure(figsize=(5,4))
    if polar:
        ax = fig.add_subplot(111, projection='polar')
        theta = np.linspace(0, 2*np.pi, bins, endpoint=False)
        counts, _ = np.histogram(data, bins=bins, range=(0, 360))
        ax.bar(theta, counts, width=(2*np.pi/bins))
        ax.set_title(title)
    else:
        ax = fig.add_subplot(111)
        ax.hist(data, bins=bins)
        ax.set_title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)

def save_improvement_plot(improvements: List[float], path: Path):
    fig = plt.figure(figsize=(5,4)); ax = fig.add_subplot(111)
    ax.hist(improvements, bins=20)
    ax.set_title("Straightness improvement (after / before)")
    ax.set_xlabel("ratio"); ax.set_ylabel("count")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)

# ----------------------------
# Main pipeline
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Interactive demo + dashboard for the two-stage rotation model.")
    ap.add_argument("--input", type=str, required=True, help="Image file or directory (recurses).")
    ap.add_argument("--output", type=str, default="demo_dashboard", help="Output directory.")
    ap.add_argument("--limit", type=int, default=0, help="Max images (0 = all).")
    ap.add_argument("--size", type=int, default=224, help="Model input size (must match training).")
    ap.add_argument("--max-side", type=int, default=1024, help="Max side for preview images.")
    ap.add_argument("--respect-exif", action="store_true", help="Apply EXIF orientation if present.")
    ap.add_argument("--make-gifs", action="store_true", help="Create correction GIFs.")
    ap.add_argument("--no-gradcam", action="store_true", help="Disable Grad-CAM to speed up.")
    ap.add_argument("--augment-rotate", nargs="*", type=float, default=[0.0, 0.0],
                    help="0/1/2 args accepted. If max>min, add a rotated copy within [min,max]° CCW.")
    ap.add_argument("--combined-weights", type=str, default="rotation_model_stage2_best.pth")
    ap.add_argument("--stage2-weights", type=str, default="rotation_model_stage2_best.pth")
    ap.add_argument("--open", action="store_true", help="Open the dashboard in your browser when done.")
    args = ap.parse_args()

    # Normalize --augment-rotate
    vals = getattr(args, "augment_rotate", [0.0, 0.0])
    if len(vals) == 0: aug_min, aug_max = 0.0, 0.0
    elif len(vals) == 1: aug_min = aug_max = float(vals[0])
    else: aug_min, aug_max = float(vals[0]), float(vals[1])

    root = Path(args.input); out_dir = Path(args.output); ensure_dir(out_dir)
    img_dir = out_dir / "images"; ensure_dir(img_dir)
    assets_dir = out_dir / "assets"; ensure_dir(assets_dir)

    # model
    model = load_model(Path(args.combined_weights), Path(args.stage2_weights))
    preprocess = make_preprocess(size=args.size)

    # enumerate inputs
    files = find_images(root)
    if args.limit and args.limit > 0: files = files[:args.limit]
    if not files: print("No images found under:", root, file=sys.stderr); sys.exit(1)

    # gradcam helper
    if not args.no_gradcam:
        gradcam = GradCAM(model, model.backbone.layer4[-1])

    records = []; csv_rows = []; improvements = []; angles_list = []; conf_list = []

    for ipath in tqdm(files, desc="Processing images"):
        try:
            pil = pil_read(ipath, respect_exif=args.respect_exif)
        except Exception as e:
            print(f"⚠️  Skipping {ipath} ({e})"); continue

        # Optional augmented variant
        variants = [("orig", pil)]
        if aug_max > aug_min:
            ang = float(np.random.uniform(aug_min, aug_max))
            variants.append((f"rot{ang:+.1f}", pil.rotate(ang, resample=Image.BICUBIC, expand=True, fillcolor=(0,0,0))))

        for tag, pil_img in variants:
            safe_stem = (ipath.stem + f"_{tag}").replace(" ", "_")
            uid = safe_stem  # used for element ids

            # Save originals (full + medium for slider)
            orig_full = img_dir / f"{safe_stem}_orig.jpg"; pil_img.save(orig_full, quality=95)
            orig_med  = assets_dir / f"{safe_stem}_orig_{args.max_side}.jpg"; save_resized(pil_img, args.max_side, orig_med)

            # Predict on ORIGINAL
            x = preprocess(pil_img).unsqueeze(0).to(DEVICE)
            full_deg, pred_q, q_probs = model.predict_two_pass(x)
            pred_angle = float(full_deg.item()); probs = q_probs[0].detach().cpu().numpy()
            pred_quadrant = int(pred_q.item()); max_prob = float(probs.max())
            angles_list.append(pred_angle); conf_list.append(max_prob)

            # Correct (full + medium)
            corrected = correct_image_pil(pil_img, pred_angle, expand=True)
            corr_full = img_dir / f"{safe_stem}_corrected.jpg"; corrected.save(corr_full, quality=95)
            corr_med  = assets_dir / f"{safe_stem}_corrected_{args.max_side}.jpg"; save_resized(corrected, args.max_side, corr_med)
            corr_grid = assets_dir / f"{safe_stem}_corrected_grid_{args.max_side}.jpg"; draw_grid_overlay(corrected).resize(Image.open(corr_med).size, Image.BICUBIC).save(corr_grid, quality=92)

            # 224 base for heatmap overlay
            orig_224_path = assets_dir / f"{safe_stem}_orig_224.jpg"
            Image.fromarray(np.array(pil_img.resize((args.size, args.size), Image.BICUBIC))).save(orig_224_path, quality=95)

            # Grad-CAM & hotspots (on 224)
            heat_path = assets_dir / f"{safe_stem}_heat.png"
            hotspots_path = assets_dir / f"{safe_stem}_hotspots.png"
            if not args.no_gradcam:
                cam = gradcam(x, stage=1)
                rgb224 = np.array(pil_img.copy().resize((args.size, args.size), Image.BICUBIC))
                heat = overlay_heatmap(rgb224, cam)
                # hotspots drawing
                thr = np.quantile(cam, 0.85)
                mask = (cam >= thr).astype(np.uint8) * 255
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                hot = rgb224.copy()
                for c in sorted(cnts, key=lambda x: cv2.contourArea(x), reverse=True)[:3]:
                    x0,y0,w,h = cv2.boundingRect(c)
                    cv2.rectangle(heat, (x0,y0), (x0+w,y0+h), (0,255,0), 2)
                    cv2.rectangle(hot, (x0,y0), (x0+w,y0+h), (0,255,0), 2)
                Image.fromarray(heat).save(heat_path)
                Image.fromarray(hot).save(hotspots_path)
            else:
                Image.fromarray(np.zeros((args.size,args.size,3),dtype=np.uint8)).save(heat_path)
                Image.fromarray(np.zeros((args.size,args.size,3),dtype=np.uint8)).save(hotspots_path)

            # Quadrant bars
            bars_path = assets_dir / f"{safe_stem}_bars.png"
            fig = plt.figure(figsize=(4.8,3.2)); ax = fig.add_subplot(111)
            labs = ['Q0 [-45,45)', 'Q1 [45,135)', 'Q2 [135,225)', 'Q3 [225,315)']
            ax.bar(np.arange(4), probs); ax.set_xticks(np.arange(4)); ax.set_xticklabels(labs, rotation=20, ha='right')
            ax.set_ylim(0,1); ax.set_ylabel('Probability'); ax.set_title('Quadrant probabilities')
            plt.tight_layout(); plt.savefig(bars_path, dpi=150); plt.close(fig)

            # Orientation histograms + straightness
            bgr_before = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            bgr_after  = cv2.cvtColor(np.array(corrected), cv2.COLOR_RGB2BGR)
            hb = orientation_histogram(bgr_before); ha = orientation_histogram(bgr_after)
            before_score = straightness_score(hb); after_score = straightness_score(ha)
            improve = (after_score / (before_score + 1e-6))
            improvements.append(improve)
            hist_path = assets_dir / f"{safe_stem}_orient_hist.png"
            fig = plt.figure(figsize=(8,4))
            ax1 = fig.add_subplot(121, projection='polar'); ax2 = fig.add_subplot(122, projection='polar')
            th = np.linspace(0.0, 2*np.pi, len(hb), endpoint=False)
            ax1.bar(th, hb, width=(2*np.pi/len(hb))); ax1.set_title("Before")
            ax2.bar(th, ha, width=(2*np.pi/len(ha))); ax2.set_title("After")
            plt.tight_layout(); plt.savefig(hist_path, dpi=150); plt.close(fig)

            # Compass gauge
            compass_path = assets_dir / f"{safe_stem}_compass.png"
            draw_compass(pred_angle, max_prob, compass_path, size=240)

            # Additional overlays (med size)
            base_med_rgb = np.array(Image.open(orig_med))
            corr_med_rgb = np.array(Image.open(corr_med))
            edges_path = assets_dir / f"{safe_stem}_edges.png"
            orient_color_path = assets_dir / f"{safe_stem}_orient_color.png"
            hough_path = assets_dir / f"{safe_stem}_hough.png"
            orb_path = assets_dir / f"{safe_stem}_orb.png"

            Image.fromarray(canny_edges_overlay(base_med_rgb)).save(edges_path)
            Image.fromarray(orientation_color_map(base_med_rgb)).save(orient_color_path)
            Image.fromarray(hough_lines_overlay(corr_med_rgb)).save(hough_path)
            Image.fromarray(orb_keypoints_overlay(base_med_rgb)).save(orb_path)

            # FFT before/after
            fft_b_path = assets_dir / f"{safe_stem}_fft_before.png"
            fft_a_path = assets_dir / f"{safe_stem}_fft_after.png"
            gray_b = cv2.cvtColor(base_med_rgb, cv2.COLOR_RGB2GRAY)/255.0
            gray_a = cv2.cvtColor(corr_med_rgb, cv2.COLOR_RGB2GRAY)/255.0
            Image.fromarray(fft_spectrum(gray_b)).save(fft_b_path)
            Image.fromarray(fft_spectrum(gray_a)).save(fft_a_path)

            # Auto-crop suggestion
            ac_img, _ = auto_crop_box(corr_med_rgb)
            auto_crop_path = assets_dir / f"{safe_stem}_autocrop.png"
            Image.fromarray(ac_img).save(auto_crop_path)

            # GIF
            gif_rel = None
            if args.make_gifs:
                gif_out = assets_dir / f"{safe_stem}_correction.gif"
                try:
                    make_correction_gif(pil_img, pred_angle, gif_out, frames=22)
                    gif_rel = f"assets/{gif_out.name}"
                except Exception as e:
                    print(f"GIF failed on {ipath.name}: {e}")

            # Record
            rec = {
                "uid": uid,
                "source_path": str(ipath.resolve()),
                "source_name": ipath.name if tag == "orig" else f"{ipath.name} ({tag})",
                "pred_angle_deg": pred_angle,
                "pred_quadrant": pred_quadrant,
                "max_prob": max_prob,
                "improvement": improve,
                "rel_paths": {
                    "orig_full": f"images/{orig_full.name}",
                    "corr_full": f"images/{corr_full.name}",
                    "orig_med": f"assets/{orig_med.name}",
                    "corr_med": f"assets/{corr_med.name}",
                    "corr_grid": f"assets/{corr_grid.name}",
                    "orig_224": f"assets/{orig_224_path.name}",
                    "heatmap": f"assets/{heat_path.name}",
                    "hotspots": f"assets/{hotspots_path.name}",
                    "bars": f"assets/{bars_path.name}",
                    "orient_hist": f"assets/{hist_path.name}",
                    "compass": f"assets/{compass_path.name}",
                    "edges": f"assets/{edges_path.name}",
                    "orient_color": f"assets/{orient_color_path.name}",
                    "hough": f"assets/{hough_path.name}",
                    "orb": f"assets/{orb_path.name}",
                    "fft_before": f"assets/{fft_b_path.name}",
                    "fft_after": f"assets/{fft_a_path.name}",
                    "auto_crop": f"assets/{auto_crop_path.name}",
                },
            }
            if gif_rel: rec["rel_paths"]["gif"] = gif_rel
            records.append(rec)

            csv_rows.append({
                "source": str(ipath), "variant": tag,
                "pred_angle_deg": pred_angle, "pred_quadrant": pred_quadrant,
                "p_q0": float(probs[0]), "p_q1": float(probs[1]), "p_q2": float(probs[2]), "p_q3": float(probs[3]),
                "orig": rec["rel_paths"]["orig_full"], "corrected": rec["rel_paths"]["corr_full"],
                "improvement": improve, "confidence": max_prob,
            })

    # Summary charts
    angles = np.array(angles_list) if angles_list else np.array([0.0])
    confs  = np.array(conf_list) if conf_list else np.array([0.0])
    summary_angles = out_dir / "summary_angles.png"; save_hist(angles, bins=36, title="Predicted angle distribution (polar)", path=summary_angles, polar=True)
    summary_conf   = out_dir / "summary_confidence.png"; save_hist(confs, bins=20, title="Confidence distribution", path=summary_conf, polar=False)
    summary_improv = out_dir / "summary_improvement.png"; save_improvement_plot(improvements or [0.0], path=summary_improv)
    summary = {"angles": summary_angles.name, "confidence": summary_conf.name, "improvement": summary_improv.name}

    # HTML
    render_html_index(records, out_dir, summary_paths=summary)

    # JSON + CSV
    with open(out_dir / "predictions.json", "w", encoding="utf-8") as f: json.dump(records, f, indent=2)
    with open(out_dir / "predictions.csv", "w", encoding="utf-8") as f:
        f.write("source,variant,pred_angle_deg,pred_quadrant,p_q0,p_q1,p_q2,p_q3,confidence,improvement,orig,corrected\n")
        for r in csv_rows:
            f.write(",".join([
                r["source"].replace(","," "), r["variant"], f"{r['pred_angle_deg']:.4f}", str(r["pred_quadrant"]),
                f"{r['p_q0']:.6f}", f"{r['p_q1']:.6f}", f"{r['p_q2']:.6f}", f"{r['p_q3']:.6f}",
                f"{r['confidence']:.4f}", f"{r['improvement']:.4f}", r["orig"], r["corrected"]
            ]) + "\n")

    idx = out_dir / "index.html"
    print(f"\n✅ Done. Open: {idx}")
    if args.open:
        try:
            if os.name == "nt": os.startfile(idx)  # type: ignore[attr-defined]
            else: webbrowser.open(idx.as_uri())
        except Exception: pass

if __name__ == "__main__":
    main()
