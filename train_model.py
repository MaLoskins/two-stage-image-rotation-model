# train_model.py - Two-Stage Training (AMP + TF32 + cuDNN autotune + channels_last + faster I/O)
import fiftyone as fo
from fiftyone import ViewField as F
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torchvision.transforms import functional as TF
from torch.amp import autocast as amp_autocast  # NEW: modern autocast API
from torch.cuda.amp import GradScaler
from PIL import Image
import numpy as np
import random
import os
from pathlib import Path
import matplotlib.pyplot as plt
import cv2
import time
import shutil
import json
from typing import Tuple, Dict, List, Optional
import warnings
from tqdm import tqdm
import logging

warnings.filterwarnings("ignore", category=UserWarning)

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# --- Configuration ---
CONFIG = {
    "TEST_MODE": False,
    "DATASET_NAME": "coco-2017-rotated-twostage-31",
    # TRAINING_STAGE: 1 = stage1 only, 2 = stage2 only, 0 = both sequentially
    "TRAINING_STAGE": 2,

    "MODEL_PATHS": [
        Path("rotation_model_stage1_best.pth"),
        Path("rotation_model_stage2_best.pth"),
        Path("rotation_model_twostage_best.pth"),
    ],
    "CHECKPOINT_DIR": Path("checkpoints_twostage"),
    "UNFROZEN_LAYERS": ("layer4", "quadrant_head", "fine_head"),

    "LEARNING_RATE": 1e-3,
    "WEIGHT_DECAY": 1e-4,

    # Device
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",

    # I/O & performance knobs
    # On Windows you can reduce this to 0 or 2 if workers are problematic.
    "NUM_WORKERS": max(2, min(8, (os.cpu_count() or 4) // 2)),
    "PIN_MEMORY": True,
    "PREFETCH_FACTOR": 2,
    "PERSISTENT_WORKERS": True,

    # Early stopping & regularisation
    "VIZ_DIR": Path("visualizations_twostage"),
    "EARLY_STOPPING_PATIENCE": 7,
    "MIN_DELTA": 0.005,
    "GRADIENT_CLIP": 1.0,
    "STAGE1_THRESHOLD": 0.95,
    "SEED": 42,
    "STAGE2_LR": {"backbone": 5e-5, "quadrant": 1e-6, "fine": 1e-3},
    "STAGE2_QUADRANT_LOSS_WEIGHT": 0.1,

    # Optional: make splits at original image level to avoid leakage
    "GROUP_SPLIT_BY_ORIGINAL": False,

    # New: hard cap on batch size for VRAM safety
    "BATCH_SIZE_CAP": 64,

    # New: global performance flags
    "ALLOW_TF32": True,
    "USE_CHANNELS_LAST": True,
}


def get_recommended_batch_size() -> int:
    if CONFIG["DEVICE"] == "cpu":
        return 32
    try:
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        if mem_gb < 8:   return 128
        if mem_gb < 12:  return 256
        return 512
    except Exception:
        return 256


CONFIG["BATCH_SIZE"] = 4 if CONFIG["TEST_MODE"] else min(get_recommended_batch_size(),
                                                         CONFIG["BATCH_SIZE_CAP"])
CONFIG["NUM_EPOCHS"] = 1 if CONFIG["TEST_MODE"] else 30
CONFIG["GRAD_CAM_COUNT"] = 2 if CONFIG["TEST_MODE"] else 10


# --- Global perf configuration ---
def configure_performance():
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    if CONFIG["DEVICE"] == "cuda" and CONFIG.get("ALLOW_TF32", True):
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    logger.info("✓ Performance configured: cuDNN benchmark ON, determinism OFF, TF32 allowed where available.")


# --- Utils ---
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.info(f"✓ All random generators seeded with: {seed}")


def to_jsonable(obj):
    if isinstance(obj, Path): return str(obj)
    if isinstance(obj, dict): return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list): return [to_jsonable(v) for v in obj]
    return obj


def circular_mae_deg(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(pred - true)
    return torch.min(diff, 360 - diff).mean()


def rotate_image_pil(img: Image.Image, angle_deg: float) -> Image.Image:
    return img.rotate(angle_deg, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0))


# --- Visualization helpers (unchanged) ---
class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.handles = []

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, gin, gout):
        self.gradients = gout[0].detach()

    def register(self):
        self.handles = [
            self.target_layer.register_forward_hook(self._save_activation),
            self.target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def __call__(self, x: torch.Tensor, class_idx: Optional[int] = None, stage: int = 1) -> np.ndarray:
        self.register()
        try:
            self.model.eval()
            # keep fp32 here
            q_logits, fine_out = self.model(x)
            self.model.zero_grad()
            if stage == 1:
                target = q_logits[0][class_idx or q_logits[0].argmax().item()]
            else:
                target = fine_out[0][1]
            target.backward(retain_graph=True)

            grads = self.gradients.cpu().numpy()[0]
            acts = self.activations.cpu().numpy()[0]
            weights = np.mean(grads, axis=(1, 2))
            cam = np.maximum(np.sum(weights[:, None, None] * acts, axis=0), 0)
            cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
            return cam / cam.max() if cam.max() > 0 else cam
        finally:
            self.remove()


def plot_training_history(history: Dict[str, List[float]], save_path: Path, stage: int):
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    if stage == 1:
        pairs = [('train_loss', 'val_loss', 'Stage 1: CE Loss', 'Loss'),
                 ('train_acc', 'val_acc', 'Stage 1: Accuracy', 'Accuracy (%)')]
    else:
        pairs = [('train_loss', 'val_loss', 'Stage 2: Total Loss', 'Loss'),
                 ('combined_mae', None, 'Stage 2: Combined MAE', 'MAE (°)')]

    for ax, (k1, k2, title, ylabel) in zip(axes.flat[:2], pairs):
        if k1 in history: ax.plot(history[k1], label='Train', linewidth=2)
        if k2 and k2 in history: ax.plot(history[k2], label='Val', linewidth=2)
        elif k1 == 'combined_mae': ax.plot(history[k1], label='Val MAE', linewidth=2)
        if stage == 1 and 'acc' in k1:
            ax.axhline(y=CONFIG['STAGE1_THRESHOLD']*100, linestyle='--', label='Target', alpha=0.6)
            ax.set_ylim(0, 100)
        ax.set_title(title); ax.set_xlabel('Epoch'); ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.legend()

    if stage == 2 and 'val_quadrant_acc' in history:
        ax = axes[1, 0]
        ax.plot(history['val_quadrant_acc'], label='Quadrant Acc', linewidth=2)
        ax.set_ylim(80, 100); ax.set_title('Quadrant Head (val)'); ax.grid(alpha=0.3); ax.legend()
    else:
        axes[1, 0].axis('off')

    if 'lr' in history:
        ax = axes[1, 1]
        ax.plot(history['lr'], label='LR', linewidth=2)
        ax.set_yscale('log'); ax.set_title('LR Schedule'); ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()


def plot_confusion_matrix(true_labels: np.ndarray, pred_labels: np.ndarray, save_path: Path):
    try:
        from sklearn.metrics import confusion_matrix
        import seaborn as sns
    except ImportError:
        logger.warning("sklearn or seaborn not installed. Skipping confusion matrix.")
        return
    cm = confusion_matrix(true_labels, pred_labels)
    plt.figure(figsize=(10, 8))
    lab = ['Q0\n[-45,45)', 'Q1\n[45,135)', 'Q2\n[135,225)', 'Q3\n[225,315)']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, xticklabels=lab, yticklabels=lab)
    plt.title('Stage 1: Quadrant Confusion'); plt.xlabel('Pred'); plt.ylabel('True')
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()


# --- Dataset & Model ---

def _entry_from_sample(s) -> Dict[str, object]:
    """
    Convert a FiftyOne Sample -> plain dict (picklable).
    """
    return {
        "filepath": s.filepath,
        "quadrant_class": int(s.quadrant_class),
        "fine_angle": float(s.fine_angle) if hasattr(s, "fine_angle") else 0.0,
        "rotation_angle": float(s.rotation_angle) if hasattr(s, "rotation_angle") else 0.0,
        "original_filepath": getattr(s, "original_filepath", s.filepath),
    }


class TwoStageRotationDataset(Dataset):
    """
    Now stores a list of PLAIN DICTS, not FiftyOne Sample objects (fixes Windows pickling).
    """
    def __init__(self, entries: List[Dict[str, object]], transform=None, stage: int = 1, use_true_quadrant: bool = True):
        self.entries = entries
        self.transform = transform
        self.stage = stage
        self.use_true_quadrant = use_true_quadrant

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        e = self.entries[idx]
        pil = Image.open(e["filepath"]).convert("RGB")

        if self.stage == 1:
            lab = {
                "quadrant": torch.tensor(e["quadrant_class"], dtype=torch.long),
                "rotation_angle": torch.tensor(float(e["rotation_angle"]), dtype=torch.float32),
            }
            img = self.transform(pil) if self.transform else TF.to_tensor(pil)
            return img, lab, e["filepath"]

        # Stage 2
        q = int(e["quadrant_class"])
        card = float(q * 90)
        orig_pil = pil
        corrected_pil = rotate_image_pil(orig_pil, -card)

        if self.transform:
            orig_img = self.transform(orig_pil)
            corr_img = self.transform(corrected_pil)
        else:
            orig_img = TF.to_tensor(orig_pil)
            corr_img = TF.to_tensor(corrected_pil)

        main_img = corr_img if self.use_true_quadrant else orig_img

        ang_rad = np.deg2rad(float(e["fine_angle"]))
        labels = {
            "quadrant": torch.tensor(q, dtype=torch.long),
            "fine_cos_sin": torch.tensor([np.cos(ang_rad), np.sin(ang_rad)], dtype=torch.float32),
            "fine_angle": torch.tensor(float(e["fine_angle"]), dtype=torch.float32),
            "rotation_angle": torch.tensor(float(e["rotation_angle"]), dtype=torch.float32),
            "orig_image": orig_img,
            "corrected_image": corr_img,
        }
        return main_img, labels, e["filepath"]


class TwoStageRotationModel(nn.Module):
    def __init__(self, dropout_rate: float = 0.3):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        nf = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.quadrant_head = nn.Sequential(nn.Dropout(p=dropout_rate), nn.Linear(nf, 4))
        self.fine_head     = nn.Sequential(nn.Dropout(p=dropout_rate), nn.Linear(nf, 2))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        return self.quadrant_head(feat), self.fine_head(feat)

    @torch.no_grad()
    def predict_angle_two_pass(self, x: torch.Tensor) -> torch.Tensor:
        dev = next(self.parameters()).device
        with amp_autocast("cuda", enabled=(dev.type == "cuda")):
            q_logits, _ = self.forward(x.to(dev, non_blocking=True,
                                            memory_format=torch.channels_last))
        pred_q = q_logits.argmax(dim=1)               # [B]
        card = (pred_q * 90.0).cpu().float()          # degrees
        corrected = torch.stack([
            TF.rotate(img.cpu(), angle=-ang.item(), interpolation=TF.InterpolationMode.BILINEAR)
            for img, ang in zip(x, card)
        ])
        with amp_autocast("cuda", enabled=(dev.type == "cuda")):
            _, fine = self.forward(corrected.to(dev, non_blocking=True,
                                                memory_format=torch.channels_last))
        fine_angles = torch.rad2deg(torch.atan2(fine[:, 1], fine[:, 0])).clamp(-45, 45)
        full = (pred_q.to(dev).float() * 90.0 + fine_angles) % 360.0
        return full


def get_model(stage: int = 1) -> TwoStageRotationModel:
    m = TwoStageRotationModel()
    for p in m.backbone.parameters():
        p.requires_grad = False
    for name, p in m.named_parameters():
        if any(layer in name for layer in CONFIG["UNFROZEN_LAYERS"]):
            p.requires_grad = True
    if CONFIG.get("USE_CHANNELS_LAST", True):
        m = m.to(memory_format=torch.channels_last)
    return m


def _split_samples(stage_view, seed: int, group_by_original: bool) -> Tuple[List, List]:
    view = stage_view.shuffle(seed=seed)
    samples = list(view)

    if not group_by_original:
        val_n = int(0.2 * len(samples))
        return samples[val_n:], samples[:val_n]

    groups: Dict[str, List] = {}
    for s in samples:
        groups.setdefault(getattr(s, "original_filepath", s.filepath), []).append(s)
    keys = sorted(groups.keys())
    rng = random.Random(seed); rng.shuffle(keys)
    val_groups_n = max(1, int(0.2 * len(keys)))
    val_keys = set(keys[:val_groups_n])

    train, val = [], []
    for k, lst in groups.items():
        (val if k in val_keys else train).extend(lst)
    return train, val


def _dl_kwargs(force_num_workers: Optional[int] = None):
    nw = int(CONFIG["NUM_WORKERS"] if force_num_workers is None else force_num_workers)
    kwargs = {
        "num_workers": nw,
        "pin_memory": (CONFIG["DEVICE"] == "cuda") and CONFIG.get("PIN_MEMORY", True),
    }
    if nw > 0:
        kwargs["persistent_workers"] = CONFIG.get("PERSISTENT_WORKERS", True)
        kwargs["prefetch_factor"] = int(CONFIG.get("PREFETCH_FACTOR", 2))
    return kwargs


def get_dataloaders(dataset: fo.Dataset, config: Dict, stage: int = 1) -> Tuple[DataLoader, DataLoader]:
    stage_view = dataset.match_tags(f"stage{stage}")
    if not len(stage_view):
        raise ValueError(f"No samples found for stage {stage}. Run prepare_data.py --stage {stage}")

    train_samples, val_samples = _split_samples(stage_view, config["SEED"], config["GROUP_SPLIT_BY_ORIGINAL"])
    logger.info(f"Stage {stage}: Training on {len(train_samples)} samples, validating on {len(val_samples)} samples.")

    # Convert to picklable entries (CRITICAL for Windows)
    train_entries = [_entry_from_sample(s) for s in train_samples]
    val_entries   = [_entry_from_sample(s) for s in val_samples]

    # Transforms
    if stage == 1:
        train_tf = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.9, 1.0)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=0.05, contrast=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = TwoStageRotationDataset(train_entries, train_tf, stage=stage, use_true_quadrant=True)
    val_ds   = TwoStageRotationDataset(val_entries,   val_tf,   stage=stage, use_true_quadrant=True)

    kwargs = _dl_kwargs()
    return (
        DataLoader(train_ds, batch_size=config["BATCH_SIZE"], shuffle=True,  **kwargs),
        DataLoader(val_ds,   batch_size=config["BATCH_SIZE"], shuffle=False, **kwargs),
    )


# --- Training & Evaluation ---
def _to_device_channels_last(x: torch.Tensor, device: torch.device):
    return x.to(device, non_blocking=True, memory_format=torch.channels_last)


def train_epoch_stage1(model, loader, criterion, optimizer, device, epoch, grad_clip=1.0, scaler: GradScaler = None):
    model.train()
    run_loss = 0.0; corr = 0; tot = 0
    pbar = tqdm(loader, desc=f"Stage 1 Training Epoch {epoch}", unit="batch")

    amp = (device.type == "cuda")
    for imgs, labels, _ in pbar:
        imgs = _to_device_channels_last(imgs, device)
        y = labels["quadrant"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with amp_autocast("cuda", enabled=amp):
            logits, _ = model(imgs)
            loss = criterion(logits, y)

        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        pred = logits.argmax(1)
        corr += pred.eq(y).sum().item(); tot += y.size(0)
        run_loss += loss.item() * y.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}",
                         avg_loss=f"{run_loss/tot:.4f}",
                         acc=f"{100.*corr/tot:.2f}%")
    return run_loss / tot, corr / tot


def train_epoch_stage2(model, loader, mse, ce, optimizer, device, epoch, grad_clip=1.0, quad_w=0.1, scaler: GradScaler = None):
    model.train()
    run_total = 0.0; run_fine = 0.0; q_corr = 0; tot = 0
    pbar = tqdm(loader, desc=f"Stage 2 Training Epoch {epoch}", unit="batch")

    amp = (device.type == "cuda")
    for _, labels, _ in pbar:
        imgs_corr = _to_device_channels_last(labels["corrected_image"], device)
        imgs_orig = _to_device_channels_last(labels["orig_image"], device)
        yq  = labels["quadrant"].to(device, non_blocking=True)
        ycs = labels["fine_cos_sin"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with amp_autocast("cuda", enabled=amp):
            q_logits, _ = model(imgs_orig)
            q_loss = ce(q_logits, yq)

            _, fine_out = model(imgs_corr)
            f_loss = mse(fine_out, ycs)

            loss = f_loss + quad_w * q_loss

        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        pred_q = q_logits.argmax(1)
        q_corr += pred_q.eq(yq).sum().item(); n = yq.size(0)
        run_total += loss.item() * n; run_fine += f_loss.item() * n; tot += n

        pbar.set_postfix(total=f"{loss.item():.4f}",
                         fine=f"{f_loss.item():.4f}",
                         quad=f"{q_loss.item():.4f}",
                         q_acc=f"{100.*q_corr/tot:.1f}%")
    return run_total / tot, run_fine / tot, q_corr / tot


@torch.no_grad()
def evaluate_stage1(model, loader, criterion, device, epoch):
    model.eval()
    run_loss = 0.0; corr = 0; tot = 0
    y_true, y_pred = [], []
    pbar = tqdm(loader, desc=f"Stage 1 Validation Epoch {epoch}", unit="batch")
    amp = (device.type == "cuda")

    for imgs, labels, _ in pbar:
        imgs = _to_device_channels_last(imgs, device)
        y = labels["quadrant"].to(device, non_blocking=True)
        with amp_autocast("cuda", enabled=amp):
            logits, _ = model(imgs)
            loss = criterion(logits, y)
        pred = logits.argmax(1)
        corr += pred.eq(y).sum().item(); n = y.size(0)
        run_loss += loss.item() * n; tot += n
        y_true.extend(y.cpu().numpy()); y_pred.extend(pred.cpu().numpy())
        pbar.set_postfix(loss=f"{loss.item():.4f}",
                         avg_loss=f"{run_loss/tot:.4f}",
                         acc=f"{100.*corr/tot:.2f}%")
    return run_loss / tot, corr / tot, np.array(y_true), np.array(y_pred)


@torch.no_grad()
def evaluate_stage2(model, loader, mse, ce, device, epoch, quad_w=0.1):
    model.eval()
    run_total = 0.0; q_corr = 0; tot = 0
    all_err = []
    pbar = tqdm(loader, desc=f"Stage 2 Validation Epoch {epoch}", unit="batch")
    amp = (device.type == "cuda")

    for _, labels, _ in pbar:
        imgs_orig = _to_device_channels_last(labels["orig_image"], device)
        yq = labels["quadrant"].to(device, non_blocking=True)
        ycs = labels["fine_cos_sin"].to(device, non_blocking=True)
        y_full = labels["rotation_angle"].to(device, non_blocking=True)

        with amp_autocast("cuda", enabled=amp):
            q_logits, _ = model(imgs_orig)
            q_loss = ce(q_logits, yq)

        pred_q = q_logits.argmax(1)
        q_corr += pred_q.eq(yq).sum().item()

        card = (pred_q * 90.0).cpu().float()
        corrected = torch.stack([
            TF.rotate(imgs_orig.cpu()[i], angle=-ang.item(), interpolation=TF.InterpolationMode.BILINEAR)
            for i, ang in enumerate(card)
        ])
        corrected = _to_device_channels_last(corrected, device)

        with amp_autocast("cuda", enabled=amp):
            _, fine_out = model(corrected)
            f_loss = mse(fine_out, ycs)
            total_loss = f_loss + quad_w * q_loss

        n = yq.size(0)
        run_total += total_loss.item() * n; tot += n

        fine_angles = torch.rad2deg(torch.atan2(fine_out[:, 1], fine_out[:, 0])).clamp(-45, 45)
        pred_full = (pred_q.to(device).float() * 90.0 + fine_angles) % 360.0
        diff = torch.abs(pred_full - y_full)
        err = torch.minimum(diff, 360 - diff).cpu().numpy().tolist()
        all_err.extend(err)

        pbar.set_postfix(loss=f"{total_loss.item():.4f}",
                         avg_loss=f"{run_total/tot:.4f}",
                         mae=f"{np.mean(all_err):.2f}°",
                         q_acc=f"{100.*q_corr/tot:.1f}%")

    return run_total / tot, float(np.mean(all_err)), q_corr / tot


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 0.01):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best = None

    def __call__(self, score: float) -> bool:
        if self.best is None:
            self.best = score
            return False
        if score > self.best - self.min_delta:
            self.counter += 1
        else:
            self.best = score
            self.counter = 0
        return self.counter >= self.patience


def run_training(model, train_loader, val_loader, config, stage: int):
    device = torch.device(config["DEVICE"])
    model = model.to(device, memory_format=torch.channels_last if config.get("USE_CHANNELS_LAST", True)
                     else torch.contiguous_format)

    ce = nn.CrossEntropyLoss(); mse = nn.MSELoss()

    if stage == 1:
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                lr=config["LEARNING_RATE"], weight_decay=config["WEIGHT_DECAY"])
    else:
        params = [
            {"params": model.backbone.layer4.parameters(), "lr": config["STAGE2_LR"]["backbone"]},
            {"params": model.quadrant_head.parameters(),  "lr": config["STAGE2_LR"]["quadrant"]},
            {"params": model.fine_head.parameters(),       "lr": config["STAGE2_LR"]["fine"]},
        ]
        optimizer = optim.AdamW(params, weight_decay=config["WEIGHT_DECAY"])

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["NUM_EPOCHS"])
    stopper = EarlyStopping(config["EARLY_STOPPING_PATIENCE"], config["MIN_DELTA"])
    scaler = GradScaler(enabled=(device.type == "cuda"))

    model_path = config["MODEL_PATHS"][stage-1]
    config["CHECKPOINT_DIR"].mkdir(exist_ok=True)

    hist = {"train_loss": [], "val_loss": [], "lr": []}
    if stage == 1:
        hist.update({"train_acc": [], "val_acc": []})
    else:
        hist.update({"train_fine_loss": [], "combined_mae": [], "val_quadrant_acc": []})

    best = 0.0 if stage == 1 else float("inf")
    metric_name = "accuracy" if stage == 1 else "MAE"

    logger.info(f"\n--- Starting Stage {stage} Training ---")
    logger.info(f"Device: {device}, Model save path: {model_path}")
    logger.info(f"Batch size: {config['BATCH_SIZE']}")
    logger.info(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    for epoch in range(config["NUM_EPOCHS"]):
        logger.info(f"\n{'='*60}\nStage {stage} - Epoch {epoch+1}/{config['NUM_EPOCHS']}\n{'='*60}")

        if stage == 1:
            tr_loss, tr_acc = train_epoch_stage1(model, train_loader, ce, optimizer, device, epoch+1,
                                                 config["GRADIENT_CLIP"], scaler)
            va_loss, va_acc, y_true, y_pred = evaluate_stage1(model, val_loader, ce, device, epoch+1)

            hist["train_loss"].append(tr_loss); hist["train_acc"].append(tr_acc*100)
            hist["val_loss"].append(va_loss);   hist["val_acc"].append(va_acc*100)
            current = va_acc

            logger.info(f"\nEpoch Summary:\n  Train Loss: {tr_loss:.4f}, Train Acc: {tr_acc*100:.2f}%\n"
                        f"  Val Loss: {va_loss:.4f}, Val Acc: {va_acc*100:.2f}%")

            if va_acc >= config["STAGE1_THRESHOLD"]:
                logger.info(f"\n✓ Stage 1 complete! Reached {va_acc*100:.2f}% accuracy")
                config["VIZ_DIR"].mkdir(exist_ok=True)
                plot_confusion_matrix(y_true, y_pred, config["VIZ_DIR"] / "stage1_confusion_matrix.png")
                torch.save({"epoch": epoch, "stage": stage, "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(), "best_accuracy": va_acc,
                            "config": to_jsonable(config)}, model_path)
                logger.info(f"  ✓ Stage 1 model saved to: {model_path}")
                break
        else:
            tr_total, tr_fine, tr_qacc = train_epoch_stage2(
                model, train_loader, mse, ce, optimizer, device, epoch+1,
                config["GRADIENT_CLIP"], config["STAGE2_QUADRANT_LOSS_WEIGHT"], scaler
            )
            va_loss, va_mae, va_qacc = evaluate_stage2(
                model, val_loader, mse, ce, device, epoch+1, config["STAGE2_QUADRANT_LOSS_WEIGHT"]
            )

            hist["train_loss"].append(tr_total); hist["train_fine_loss"].append(tr_fine)
            hist["val_loss"].append(va_loss);    hist["combined_mae"].append(va_mae)
            hist["val_quadrant_acc"].append(va_qacc*100)
            current = va_mae

            logger.info(f"\nEpoch Summary:\n  Train Loss: {tr_total:.4f}, Train Fine Loss: {tr_fine:.4f}\n"
                        f"  Val Loss: {va_loss:.4f}\n  Train Q Acc: {tr_qacc*100:.2f}%\n"
                        f"  Val Q Acc: {va_qacc*100:.2f}%, Val MAE: {va_mae:.2f}°")

        hist["lr"].append(optimizer.param_groups[0]["lr"])
        logger.info(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")

        improved = (stage == 1 and current > best) or (stage == 2 and current < best)
        if improved:
            best = current
            torch.save({"epoch": epoch, "stage": stage, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        f"best_{metric_name}": best, "config": to_jsonable(config)}, model_path)
            logger.info(f"  ✓ New best model saved with {metric_name}: {best:.4f}")

        if (epoch + 1) % 5 == 0:
            ckpt = config["CHECKPOINT_DIR"] / f"checkpoint_stage{stage}_epoch_{epoch+1}.pth"
            torch.save({"epoch": epoch, "stage": stage, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(), "history": hist}, ckpt)

        scheduler.step()

        stop = EarlyStopping(patience=config["EARLY_STOPPING_PATIENCE"], min_delta=config["MIN_DELTA"])
        if stop(-current if stage == 1 else current):
            logger.info(f"\n⚠️  Early stopping triggered at epoch {epoch+1}")
            break

    logger.info(f"\n✓ Stage {stage} training complete. Best {metric_name}: {best:.4f}")
    return hist


def generate_visualizations(model, val_loader, history, config, stage: int):
    logger.info(f"\n--- Generating Stage {stage} Visualizations ---")
    viz = config["VIZ_DIR"]; viz.mkdir(exist_ok=True)
    device = torch.device(config["DEVICE"])
    model_path = config["MODEL_PATHS"][stage-1]
    if not model_path.exists():
        logger.warning(f"Model path {model_path} not found. Skipping visualizations.")
        return

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"]); model.to(device, memory_format=torch.channels_last)

    plot_training_history(history, viz / f"stage{stage}_training_history.png", stage)

    if len(val_loader.dataset) > 0:
        logger.info(f"\nGenerating Grad-CAM heatmaps for Stage {stage}...")
        grad_cam = GradCAM(model, target_layer=model.backbone.layer4[-1])
        imgs, titles = [], []
        N = min(config["GRAD_CAM_COUNT"], len(val_loader.dataset))
        for i in tqdm(range(N), desc=f"Generating Stage {stage} GradCAM", unit="image"):
            idx = i * (len(val_loader.dataset) // max(1, N))
            img_tensor, labels, img_path = val_loader.dataset[idx]
            if stage == 2:
                img_tensor = labels["orig_image"]
            heat = grad_cam(img_tensor.unsqueeze(0).to(device, non_blocking=True,
                                                      memory_format=torch.channels_last), stage=stage)
            rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (224, 224))
            hm = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
            hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
            mix = cv2.addWeighted(hm, 0.4, rgb, 0.6, 0)
            if stage == 1:
                with torch.no_grad(), amp_autocast("cuda", enabled=(device.type == "cuda")):
                    q_logits, _ = model(img_tensor.unsqueeze(0).to(device, non_blocking=True,
                                                                   memory_format=torch.channels_last))
                titles.append(f"True Q{labels['quadrant'].item()} / Pred Q{q_logits.argmax().item()}")
            else:
                with torch.no_grad():
                    pred = model.predict_angle_two_pass(img_tensor.unsqueeze(0))
                titles.append(f"True {labels['rotation_angle'].item():.1f}° / Pred {pred.item():.1f}°")
            imgs.append(mix)

        cols = min(3, len(imgs))
        rows = (len(imgs) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
        axes = np.array(axes).reshape(-1) if rows*cols > 1 else [axes]
        for k, (im, t) in enumerate(zip(imgs, titles)):
            axes[k].imshow(im); axes[k].set_title(t); axes[k].axis("off")
        for k in range(len(imgs), len(axes)): axes[k].axis("off")
        plt.tight_layout(); plt.savefig(viz / f"stage{stage}_gradcam_grid.png", dpi=150, bbox_inches='tight'); plt.close()

    summary = {
        "stage": stage,
        "final_train_loss": float(history["train_loss"][-1]),
        "final_val_loss": float(history["val_loss"][-1]),
        "total_epochs": len(history["train_loss"]),
        "config": to_jsonable(config),
    }
    if stage == 1:
        summary.update({
            "final_train_acc": float(history["train_acc"][-1]),
            "final_val_acc": float(history["val_acc"][-1]),
        })
    else:
        summary.update({
            "final_combined_mae": float(history["combined_mae"][-1]),
            "final_val_quadrant_acc": float(history["val_quadrant_acc"][-1]),
        })
    with open(viz / f"stage{stage}_training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def combine_stage_models(config: Dict):
    logger.info("\n--- Combining Stage 1 and Stage 2 Models ---")
    device = torch.device(config["DEVICE"])
    for i, st in enumerate([1, 2]):
        if not config["MODEL_PATHS"][i].exists():
            raise FileNotFoundError(f"Stage {st} model not found at {config['MODEL_PATHS'][i]}")
    ck1 = torch.load(config["MODEL_PATHS"][0], map_location=device, weights_only=False)
    ck2 = torch.load(config["MODEL_PATHS"][1], map_location=device, weights_only=False)
    final = TwoStageRotationModel()
    final.load_state_dict(ck2["model_state_dict"])
    torch.save({
        "stage": "combined",
        "model_state_dict": final.state_dict(),
        "stage1_accuracy": ck1.get("best_accuracy", 0.0),
        "stage2_mae": ck2.get("best_MAE", 0.0),
        "config": to_jsonable(config),
    }, config["MODEL_PATHS"][2])
    logger.info(f"\n✓ Combined model saved to: {config['MODEL_PATHS'][2]}")
    logger.info(f"  Stage 1 Best Accuracy: {ck1.get('best_accuracy', 0)*100:.2f}%")
    logger.info(f"  Stage 2 Best Combined MAE: {ck2.get('best_MAE', 0):.2f}°")
    return final


def load_and_verify_stage1_model(config: Dict) -> TwoStageRotationModel:
    logger.info(f"\nLoading Stage 1 model from: {config['MODEL_PATHS'][0]}")
    ckpt = torch.load(config["MODEL_PATHS"][0], map_location=config["DEVICE"], weights_only=False)
    for key in ["quadrant_head.1.weight", "quadrant_head.1.bias"]:
        if key in ckpt["model_state_dict"]:
            w = ckpt["model_state_dict"][key]
            logger.info(f"  {key}: mean={w.mean():.4f}, std={w.std():.4f}, max={w.abs().max():.4f}")
    model = get_model(stage=2).to(config["DEVICE"], memory_format=torch.channels_last if CONFIG.get("USE_CHANNELS_LAST", True)
                                  else torch.contiguous_format)
    try:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        logger.info("✓ Successfully loaded ALL Stage 1 weights (strict)")
    except RuntimeError as e:
        logger.warning(f"⚠️ Could not load strictly: {e}")
        model.load_state_dict(ckpt["model_state_dict"], strict=False)

    # Quick sanity check — use num_workers=0 to avoid multiprocessing (fast enough for 5 batches)
    ds = fo.load_dataset(config["DATASET_NAME"])
    stage_view = ds.match_tags("stage1")
    val_view = stage_view.shuffle(seed=config["SEED"])
    val_samples = list(val_view)
    val_n = int(0.2 * len(val_samples))
    val_entries = [_entry_from_sample(s) for s in val_samples[:val_n]]

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_ds = TwoStageRotationDataset(val_entries, val_tf, stage=1, use_true_quadrant=True)
    val_loader_quick = DataLoader(
        val_ds, batch_size=config["BATCH_SIZE"], shuffle=False,
        **_dl_kwargs(force_num_workers=0)  # <-- critical for Windows
    )

    model.eval(); corr = tot = 0
    device = torch.device(config["DEVICE"])
    with torch.no_grad():
        for i, (imgs, labels, _) in enumerate(val_loader_quick):
            if i >= 5: break  # quick probe
            imgs = _to_device_channels_last(imgs, device)
            y = labels["quadrant"].to(device, non_blocking=True)
            with amp_autocast("cuda", enabled=(device.type == "cuda")):
                logits, _ = model(imgs)
            pred = logits.argmax(1)
            tot += y.size(0); corr += pred.eq(y).sum().item()
    acc = 100. * corr / max(tot, 1)
    logger.info(f"   Quick Stage 1 validation accuracy: {acc:.2f}%")
    return model


def main():
    seed_everything(CONFIG["SEED"])
    configure_performance()

    logger.info("--- Configuration ---")
    logger.info(json.dumps(to_jsonable(CONFIG), indent=2))

    start = time.time()
    if not fo.dataset_exists(CONFIG["DATASET_NAME"]):
        logger.error(f"Dataset '{CONFIG['DATASET_NAME']}' not found. Run 'prepare_data.py' first.")
        return
    ds = fo.load_dataset(CONFIG["DATASET_NAME"])
    logger.info(f"\nLoaded dataset with {len(ds)} samples")

    # Stage 1
    if CONFIG["TRAINING_STAGE"] in [1, 0]:
        logger.info("\n=== STAGE 1: Quadrant Classification ===")
        m1 = get_model(stage=1)
        tr, va = get_dataloaders(ds, CONFIG, stage=1)
        hist1 = run_training(m1, tr, va, CONFIG, stage=1)
        generate_visualizations(m1, va, hist1, CONFIG, stage=1)
        logger.info("\n✓ Stage 1 complete!")
        if CONFIG["TRAINING_STAGE"] == 1:
            logger.info("\nNext: prepare Stage 2 data and run Stage 2 training.")

    # Stage 2
    if CONFIG["TRAINING_STAGE"] in [2, 0]:
        logger.info("\n=== STAGE 2: Fine-grained Angle Regression ===")
        if not CONFIG["MODEL_PATHS"][0].exists():
            logger.error(f"No Stage 1 model found at {CONFIG['MODEL_PATHS'][0]}. Please run Stage 1 first.")
            return
        m2 = load_and_verify_stage1_model(CONFIG)
        tr2, va2 = get_dataloaders(ds, CONFIG, stage=2)
        hist2 = run_training(m2, tr2, va2, CONFIG, stage=2)
        generate_visualizations(m2, va2, hist2, CONFIG, stage=2)
        combine_stage_models(CONFIG)
        logger.info("\n✓ Two-stage training complete (true two-pass ready).")

    total = time.time() - start
    logger.info(f"\n{'='*60}\n--- Training Summary ---")
    logger.info(f"Total execution time: {total:.2f}s ({total/60:.1f} min)")

    if CONFIG["TEST_MODE"]:
        assert CONFIG["MODEL_PATHS"][0].exists()
        viz = CONFIG["VIZ_DIR"] / f"stage{CONFIG['TRAINING_STAGE'] or 2}_training_history.png"
        assert viz.exists()
        [p.unlink(missing_ok=True) for p in CONFIG["MODEL_PATHS"]]
        shutil.rmtree(CONFIG["VIZ_DIR"], ignore_errors=True)
        shutil.rmtree(CONFIG["CHECKPOINT_DIR"], ignore_errors=True)
        logger.info("--- Test Cleanup Complete ---")


if __name__ == "__main__":
    main()
