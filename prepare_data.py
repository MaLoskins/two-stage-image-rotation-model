# prepare_data.py - Fixed for Proper Two-Stage Training (deterministic workers, clear bounds)
import fiftyone as fo
import fiftyone.zoo as foz
import cv2
import numpy as np
from pathlib import Path
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import time
import shutil
import json
import argparse
import torch
import logging

# Configure OpenCV to use single thread per process to avoid thread explosion
cv2.setNumThreads(0)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Configuration ---
CONFIG = {
    "TEST_MODE": False,
    "SOURCE_DATASET_NAME": "coco-2017-train-TEST-31",
    "FINAL_DATASET_NAME": "coco-2017-rotated-twostage-31",
    "PADDING_STRATEGY": "reflect",  # 'reflect', 'crop', 'random_bg', 'alpha_mask'
    "TRAINING_STAGE": 1,            # 1 for quadrant (full range), 2 for fine (±45°)

    # Stage 1 diversity
    "STAGE1_SAMPLES_PER_QUADRANT": 6,
    "STAGE1_INCLUDE_BOUNDARIES": True,

    # Stage 2 fine sampling
    "STAGE2_SAMPLES_PER_QUADRANT": 6,
    "STAGE2_ANGLE_RANGE": (-45, 45),

    "NUM_WORKERS": min(os.cpu_count() or 1, 8),
    "QUALITY": 95,
    "BATCH_SIZE": 50,
    "SEED": 42,
}

CONFIG.update({
    "SOURCE_MAX_SAMPLES": 3000,
})

def seed_everything(seed: int) -> None:
    """Seed all RNGs deterministically."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"✓ All random generators seeded with: {seed}")

def _seed_worker(local_seed: int) -> None:
    """Seed inside worker process (deterministic per input file)."""
    random.seed(local_seed)
    np.random.seed(local_seed % (2**32 - 1))

def get_quadrant_class(angle: float) -> int:
    """
    Determine quadrant class for any angle (upper bound exclusive):
      Q0: [-45°, 45°) ≡ [315°, 360°) ∪ [0°, 45°)
      Q1: [45°, 135°)
      Q2: [135°, 225°)
      Q3: [225°, 315°)
    """
    angle = angle % 360.0
    if angle < 45 or angle >= 315:
        return 0
    elif angle < 135:
        return 1
    elif angle < 225:
        return 2
    else:
        return 3

def rotate_image(image: np.ndarray, angle: float, strategy: str = "crop",
                 bg_color: tuple = (0, 0, 0)) -> np.ndarray:
    """Rotate image CCW by 'angle' degrees; handle borders per strategy."""
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    if strategy == "crop":
        rotated = cv2.warpAffine(image, M, (new_w, new_h),
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=bg_color)
        y0 = max(0, (new_h - h) // 2)
        x0 = max(0, (new_w - w) // 2)
        y1 = min(new_h, y0 + h)
        x1 = min(new_w, x0 + w)
        cropped = rotated[y0:y1, x0:x1]
        if cropped.shape[:2] != (h, w):
            out = np.full((h, w, 3), bg_color, dtype=np.uint8)
            yo = (h - cropped.shape[0]) // 2
            xo = (w - cropped.shape[1]) // 2
            out[yo:yo+cropped.shape[0], xo:xo+cropped.shape[1]] = cropped
            return out
        return cropped

    if strategy == "reflect":
        return cv2.warpAffine(image, M, (new_w, new_h), borderMode=cv2.BORDER_REFLECT_101)

    if strategy in ["random_bg", "alpha_mask"]:
        if image.shape[2] == 3:
            img_rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        else:
            img_rgba = image
        rotated_rgba = cv2.warpAffine(img_rgba, M, (new_w, new_h),
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        if strategy == "alpha_mask":
            return rotated_rgba
        bg = np.random.randint(0, 256, (new_h, new_w, 3), dtype=np.uint8)
        a = rotated_rgba[:, :, 3] / 255.0
        fg = rotated_rgba[:, :, :3]
        blend = fg * a[..., None] + bg * (1.0 - a[..., None])
        return blend.astype(np.uint8)

    raise ValueError(f"Unknown strategy: {strategy}")

def _rotation_worker_stage1(args: tuple) -> list[dict]:
    """Stage-1 worker: diverse angles across all quadrants."""
    filepath_str, gt_dict, output_dir, config = args
    filepath = Path(filepath_str)
    local_seed = (hash(filepath_str) ^ config["SEED"]) & 0xFFFFFFFF
    _seed_worker(local_seed)

    results = []
    try:
        img = cv2.imread(str(filepath))
        if img is None:
            logger.warning(f"Could not read {filepath}. Skipping.")
            return results
    except Exception as e:
        logger.error(f"Error reading {filepath}: {e}")
        return results

    original_label = None
    if gt_dict:
        if gt_dict.get("_cls") == "fiftyone.core.labels.Classification":
            original_label = gt_dict.get("label")
        elif gt_dict.get("_cls") == "fiftyone.core.labels.Detections" and gt_dict.get("detections"):
            original_label = gt_dict["detections"][0].get("label")

    ext = ".png" if config["PADDING_STRATEGY"] == "alpha_mask" else ".jpg"
    angles = []

    for q in range(4):
        base = q * 90
        angles.append(base)  # exact cardinal
        for i in range(config["STAGE1_SAMPLES_PER_QUADRANT"] - 1):
            if config["STAGE1_INCLUDE_BOUNDARIES"] and i < 2:
                off = random.uniform(-40, -30) if i == 0 else random.uniform(30, 40)
            else:
                off = random.uniform(-40, 40)
            angles.append((base + off) % 360)

    for angle in angles:
        rot = rotate_image(img, angle, strategy=config["PADDING_STRATEGY"])
        q = get_quadrant_class(angle)
        out = output_dir / f"{filepath.stem}_rot{angle:.1f}_q{q}_stage1{ext}"
        if ext == ".jpg":
            cv2.imwrite(str(out), rot, [cv2.IMWRITE_JPEG_QUALITY, config["QUALITY"]])
        else:
            cv2.imwrite(str(out), rot)

        cardinal = q * 90
        fine = angle - cardinal
        if fine > 45:
            fine -= 360
        elif fine < -45:
            fine += 360

        sample = {
            "filepath": str(out),
            "rotation_angle": float(angle),
            "quadrant_class": int(q),
            "fine_angle": float(fine),
            "padding_strategy": config["PADDING_STRATEGY"],
            "is_rotated": True,
            "training_stage": 1,
            "original_filepath": str(filepath),
            "tags": ["rotated", "stage1", f"quadrant_{q}"],
            "rotation_class": fo.Classification(label=f"{angle:.1f}°"),
        }
        if original_label:
            sample["original_label"] = original_label
        results.append(sample)

    return results

def _rotation_worker_stage2(args: tuple) -> list[dict]:
    """Stage-2 worker: fine rotations ±45° around each cardinal."""
    filepath_str, gt_dict, output_dir, config = args
    filepath = Path(filepath_str)
    local_seed = (hash(filepath_str) ^ (config["SEED"] + 1337)) & 0xFFFFFFFF
    _seed_worker(local_seed)

    results = []
    try:
        img = cv2.imread(str(filepath))
        if img is None:
            logger.warning(f"Could not read {filepath}. Skipping.")
            return results
    except Exception as e:
        logger.error(f"Error reading {filepath}: {e}")
        return results

    original_label = None
    if gt_dict:
        if gt_dict.get("_cls") == "fiftyone.core.labels.Classification":
            original_label = gt_dict.get("label")
        elif gt_dict.get("_cls") == "fiftyone.core.labels.Detections" and gt_dict.get("detections"):
            original_label = gt_dict["detections"][0].get("label")

    ext = ".png" if config["PADDING_STRATEGY"] == "alpha_mask" else ".jpg"

    for q in range(4):
        base = q * 90
        for _ in range(config["STAGE2_SAMPLES_PER_QUADRANT"]):
            fine = random.uniform(*config["STAGE2_ANGLE_RANGE"])
            total = (base + fine) % 360
            actual_q = get_quadrant_class(total)
            rot = rotate_image(img, total, strategy=config["PADDING_STRATEGY"])
            out = output_dir / f"{filepath.stem}_rot{total:.1f}_q{actual_q}_stage2{ext}"
            if ext == ".jpg":
                cv2.imwrite(str(out), rot, [cv2.IMWRITE_JPEG_QUALITY, config["QUALITY"]])
            else:
                cv2.imwrite(str(out), rot)

            actual_card = actual_q * 90
            actual_fine = total - actual_card
            if actual_fine > 45:
                actual_fine -= 360
            elif actual_fine < -45:
                actual_fine += 360

            sample = {
                "filepath": str(out),
                "rotation_angle": float(total),
                "quadrant_class": int(actual_q),
                "fine_angle": float(actual_fine),
                "padding_strategy": config["PADDING_STRATEGY"],
                "is_rotated": True,
                "training_stage": 2,
                "original_filepath": str(filepath),
                "tags": ["rotated", "stage2", f"quadrant_{actual_q}"],
                "rotation_class": fo.Classification(label=f"{total:.1f}°"),
            }
            if original_label:
                sample["original_label"] = original_label
            results.append(sample)

    return results

def get_dataset(name: str, split: str = "train", max_samples: int = 1000) -> fo.Dataset:
    """Load or download a FiftyOne dataset."""
    if fo.dataset_exists(name):
        logger.info(f"Loading existing dataset '{name}'.")
        return fo.load_dataset(name)
    logger.info(f"Loading and downloading dataset '{name}' from zoo...")
    return foz.load_zoo_dataset(
        "coco-2017", split=split, max_samples=max_samples,
        dataset_name=name, label_field="ground_truth"
    )

def main(args: argparse.Namespace) -> None:
    seed_everything(args.seed)

    logger.info("--- Configuration ---")
    CONFIG["SEED"] = args.seed
    CONFIG["TRAINING_STAGE"] = args.stage
    logger.info(json.dumps(CONFIG, indent=2, default=str))
    logger.info(f"\n--- Preparing data for Stage {CONFIG['TRAINING_STAGE']} ---")
    logger.info(f"--- Dataset Mode: {args.mode.upper()} ---")

    start_time = time.time()

    # Load source dataset
    source_dataset = get_dataset(
        name=CONFIG["SOURCE_DATASET_NAME"],
        max_samples=CONFIG["SOURCE_MAX_SAMPLES"]
    )
    source_dataset.persistent = True

    # Output dir
    stage_suffix = f"stage{CONFIG['TRAINING_STAGE']}"
    output_dir = Path(f"../rotated-image-model-quadrants-images/rotated_images_{CONFIG['PADDING_STRATEGY']}_{stage_suffix}")
    if output_dir.exists() and CONFIG["TEST_MODE"]:
        shutil.rmtree(output_dir)
    output_dir.mkdir(exist_ok=True)
    logger.info(f"Saving generated images to: {output_dir.resolve()}")

    worker_func = _rotation_worker_stage1 if CONFIG["TRAINING_STAGE"] == 1 else _rotation_worker_stage2
    logger.info(("Stage 1: Generating "
                 f"{CONFIG['STAGE1_SAMPLES_PER_QUADRANT']} samples/quadrant (boundaries included)")
                if CONFIG["TRAINING_STAGE"] == 1
                else (f"Stage 2: Generating {CONFIG['STAGE2_SAMPLES_PER_QUADRANT']} "
                      "fine rotations/quadrant"))

    tasks = [
        (s.filepath, s.ground_truth.to_dict() if s.ground_truth else None, output_dir, CONFIG)
        for s in source_dataset.select_fields("ground_truth")
    ]

    total_samples_created = 0
    failed_samples = 0

    if fo.dataset_exists(CONFIG["FINAL_DATASET_NAME"]):
        logger.info(f"\nDataset '{CONFIG['FINAL_DATASET_NAME']}' already exists.")
        final_dataset = fo.load_dataset(CONFIG["FINAL_DATASET_NAME"])
        stage_tag = f"stage{CONFIG['TRAINING_STAGE']}"
        existing = len(final_dataset.match_tags(stage_tag))
        if existing > 0:
            logger.info(f"Found {existing} existing samples for Stage {CONFIG['TRAINING_STAGE']}")
            if args.mode == "skip":
                logger.info("Skipping data generation (mode=skip).")
                return
            elif args.mode == "replace":
                logger.info(f"Removing existing Stage {CONFIG['TRAINING_STAGE']} samples (mode=replace)...")
                view = final_dataset.match_tags(stage_tag)
                logger.info("Deleting image files...")
                with fo.ProgressBar() as pb:
                    for sample in pb(view):
                        try:
                            Path(sample.filepath).unlink(missing_ok=True)
                        except OSError as e:
                            logger.warning(f"Could not delete {sample.filepath}: {e}")
                final_dataset.delete_samples(view)
            else:
                logger.info("Adding new samples (mode=add)...")
    else:
        logger.info(f"\nCreating new dataset '{CONFIG['FINAL_DATASET_NAME']}'...")
        final_dataset = source_dataset.clone(CONFIG["FINAL_DATASET_NAME"])

    final_dataset.persistent = True

    # Parallel generation
    logger.info(f"\nGenerating rotated samples (stage {CONFIG['TRAINING_STAGE']}) with {CONFIG['NUM_WORKERS']} workers...")
    with ProcessPoolExecutor(max_workers=CONFIG["NUM_WORKERS"]) as executor:
        for b0 in range(0, len(tasks), CONFIG["BATCH_SIZE"]):
            b1 = min(b0 + CONFIG["BATCH_SIZE"], len(tasks))
            batch_tasks = tasks[b0:b1]
            batch_samples = []
            future_to_task = {executor.submit(worker_func, t): t for t in batch_tasks}

            with fo.ProgressBar(total=len(future_to_task),
                                start_msg=f"Processing batch {b0 // CONFIG['BATCH_SIZE'] + 1}") as pb:
                for fut in as_completed(future_to_task):
                    try:
                        out_list = fut.result()
                        if out_list:
                            for data in out_list:
                                try:
                                    batch_samples.append(fo.Sample(**data))
                                    total_samples_created += 1
                                except Exception as e:
                                    logger.error(f"Error creating sample from data: {e}")
                                    failed_samples += 1
                    except Exception as e:
                        src = future_to_task[fut][0]
                        logger.error(f"Error processing {src}: {e}")
                        failed_samples += 1
                    pb.update()

            if batch_samples:
                final_dataset.add_samples(batch_samples)
                logger.info(f"Added {len(batch_samples)} samples from batch {b0 // CONFIG['BATCH_SIZE'] + 1}")

    # Summary
    dt = time.time() - start_time
    logger.info(f"\n--- Summary ---")
    logger.info(f"Training Stage: {CONFIG['TRAINING_STAGE']}")
    logger.info(f"Total samples in dataset: {len(final_dataset)}")
    logger.info(f"Original samples: {CONFIG['SOURCE_MAX_SAMPLES']}")
    logger.info(f"Rotated samples created this run: {total_samples_created}")
    logger.info(f"Failed samples this run: {failed_samples}")

    if CONFIG["TRAINING_STAGE"] == 1:
        logger.info(f"\nTotal Stage 1 samples: {len(final_dataset.match_tags('stage1'))}")
    else:
        logger.info(f"\nTotal Stage 2 samples: {len(final_dataset.match_tags('stage2'))}")

    logger.info(f"\nTotal execution time: {dt:.2f} seconds ({dt/60:.1f} minutes)")

    if CONFIG["TEST_MODE"]:
        logger.info("\n--- Running Self-Contained Test ---")
        test_ds = fo.load_dataset(CONFIG["FINAL_DATASET_NAME"])
        stage_tag = f"stage{CONFIG['TRAINING_STAGE']}"
        assert len(test_ds.match_tags(stage_tag)) >= total_samples_created
        sample_path = Path(test_ds.match_tags(stage_tag).first().filepath)
        assert sample_path.exists()
        logger.info("--- All Tests Passed ---")
        # Cleanup (only in TEST_MODE)
        fo.delete_dataset(CONFIG["SOURCE_DATASET_NAME"])
        fo.delete_dataset(CONFIG["FINAL_DATASET_NAME"])
        shutil.rmtree(output_dir)
        logger.info("--- Test Cleanup Complete ---")
        return

    # Launch app
    logger.info("\nLaunching FiftyOne App to view the final dataset...")
    session = fo.launch_app(final_dataset, auto=False)
    logger.info("App is running. Press Ctrl+C in the console to exit.")
    try:
        session.wait()
    except KeyboardInterrupt:
        logger.info("\nShutting down...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare rotated image data for two-stage model training.")
    parser.add_argument("--mode", type=str, default="replace",
                        choices=["add", "replace", "skip"],
                        help="If stage data exists: add more, replace existing, or skip generation.")
    parser.add_argument("--stage", type=int, default=CONFIG["TRAINING_STAGE"], choices=[1, 2],
                        help=f"Training stage to prepare. Default: {CONFIG['TRAINING_STAGE']}.")
    parser.add_argument("--seed", type=int, default=CONFIG["SEED"],
                        help=f"Random seed. Default: {CONFIG['SEED']}.")
    cli_args = parser.parse_args()
    main(cli_args)
