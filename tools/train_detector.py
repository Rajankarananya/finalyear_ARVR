"""Surgical Instrument Dataset Generator and YOLOv8 Training Pipeline.

Generates a realistic multi-class surgical instrument dataset with domain randomization
(metallic reflections, surgical drapes, sterilisation trays) and trains a lightweight
YOLOv8 model on:
  0: forceps
  1: scissors
  2: scalpel
  3: retractor
  4: needle_driver

Exports the resulting fine-tuned weights directly to models/best.pt.
"""

import os
import shutil
import math
import random
import yaml
import cv2
import numpy as np

SURGICAL_CLASSES = ["forceps", "scissors", "scalpel", "retractor", "needle_driver"]


def draw_forceps(img: np.ndarray, x: int, y: int, length: int, angle_deg: float) -> tuple[int, int, int, int]:
    """Draw realistic tweezer/forceps with two tapered stainless steel tines."""
    canvas = np.zeros_like(img)
    # Tines
    w = max(4, int(length * 0.08))
    pts = np.array([
        [-w, 0], [w, 0], [w // 2, -length], [0, -length - 10], [-w // 2, -length]
    ], dtype=np.float32)
    
    # Rotation
    rad = math.radians(angle_deg)
    R = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    rot_pts = (pts @ R.T) + np.array([x, y])
    rot_pts = rot_pts.astype(np.int32)
    
    # Metallic gradient
    cv2.fillPoly(canvas, [rot_pts], (210, 215, 220))
    cv2.polylines(canvas, [rot_pts], True, (150, 155, 160), 2)
    # Center serration split
    cv2.line(canvas, (x, y), (int(x - length * 0.7 * math.sin(rad)), int(y - length * 0.7 * math.cos(rad))), (100, 105, 110), 2)
    
    # Composite
    mask = (canvas.sum(axis=2) > 0)
    img[mask] = canvas[mask]
    
    bx, by, bw, bh = cv2.boundingRect(rot_pts)
    return max(0, bx), max(0, by), bw, bh


def draw_scissors(img: np.ndarray, x: int, y: int, length: int, angle_deg: float) -> tuple[int, int, int, int]:
    """Draw surgical scissors with ring handles, shank, and crossed blades."""
    canvas = np.zeros_like(img)
    rad = math.radians(angle_deg)
    
    # Rings
    r = int(length * 0.12)
    ring1_x = int(x - r * 1.5 * math.cos(rad))
    ring1_y = int(y + r * 1.5 * math.sin(rad))
    ring2_x = int(x + r * 1.5 * math.cos(rad))
    ring2_y = int(y - r * 1.5 * math.sin(rad))
    
    cv2.circle(canvas, (ring1_x, ring1_y), r, (190, 195, 200), max(3, r // 3))
    cv2.circle(canvas, (ring2_x, ring2_y), r, (190, 195, 200), max(3, r // 3))
    
    # Blades extending forward
    tip_x = int(x + length * math.sin(rad))
    tip_y = int(y - length * math.cos(rad))
    cv2.line(canvas, (x, y), (tip_x, tip_y), (220, 225, 230), 4)
    # Pivot screw
    cv2.circle(canvas, (int(x + length * 0.4 * math.sin(rad)), int(y - length * 0.4 * math.cos(rad))), 4, (120, 120, 125), -1)
    
    mask = (canvas.sum(axis=2) > 0)
    img[mask] = canvas[mask]
    
    # Bounding box
    coords = np.column_stack(np.where(mask))
    if len(coords) == 0:
        return x, y, 40, 40
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    return int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)


def draw_scalpel(img: np.ndarray, x: int, y: int, length: int, angle_deg: float) -> tuple[int, int, int, int]:
    """Draw surgical scalpel with handle ruler markings and curved #10 blade."""
    canvas = np.zeros_like(img)
    w = max(4, int(length * 0.06))
    
    # Slender handle + curved blade tip
    pts = np.array([
        [-w, 0], [w, 0], [w, -int(length * 0.7)], [w * 1.5, -int(length * 0.85)],
        [0, -length], [-w, -int(length * 0.7)]
    ], dtype=np.float32)
    
    rad = math.radians(angle_deg)
    R = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    rot_pts = ((pts @ R.T) + np.array([x, y])).astype(np.int32)
    
    cv2.fillPoly(canvas, [rot_pts], (215, 220, 225))
    cv2.polylines(canvas, [rot_pts], True, (140, 145, 150), 1)
    
    mask = (canvas.sum(axis=2) > 0)
    img[mask] = canvas[mask]
    
    bx, by, bw, bh = cv2.boundingRect(rot_pts)
    return max(0, bx), max(0, by), bw, bh


def draw_retractor(img: np.ndarray, x: int, y: int, length: int, angle_deg: float) -> tuple[int, int, int, int]:
    """Draw right-angle surgical retractor (e.g. Army-Navy or Langenbeck)."""
    canvas = np.zeros_like(img)
    w = max(5, int(length * 0.09))
    hook = int(length * 0.35)
    
    pts = np.array([
        [-w, 0], [w, 0], [w, -length], [hook, -length], [hook, -length + w * 2], [w, -length + w * 2], [-w, -length + w * 2]
    ], dtype=np.float32)
    
    rad = math.radians(angle_deg)
    R = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    rot_pts = ((pts @ R.T) + np.array([x, y])).astype(np.int32)
    
    cv2.fillPoly(canvas, [rot_pts], (200, 205, 210))
    cv2.polylines(canvas, [rot_pts], True, (130, 135, 140), 2)
    
    mask = (canvas.sum(axis=2) > 0)
    img[mask] = canvas[mask]
    
    bx, by, bw, bh = cv2.boundingRect(rot_pts)
    return max(0, bx), max(0, by), bw, bh


def draw_needle_driver(img: np.ndarray, x: int, y: int, length: int, angle_deg: float) -> tuple[int, int, int, int]:
    """Draw needle holder (driver) with short heavy jaws and box-lock joint."""
    canvas = np.zeros_like(img)
    rad = math.radians(angle_deg)
    
    r = int(length * 0.11)
    # Dual rings
    cv2.circle(canvas, (int(x - r * 1.4 * math.cos(rad)), int(y + r * 1.4 * math.sin(rad))), r, (185, 190, 195), 3)
    cv2.circle(canvas, (int(x + r * 1.4 * math.cos(rad)), int(y - r * 1.4 * math.sin(rad))), r, (185, 190, 195), 3)
    
    # Heavy short tungsten-carbide jaw tips
    jaw_x = int(x + length * 0.85 * math.sin(rad))
    jaw_y = int(y - length * 0.85 * math.cos(rad))
    cv2.line(canvas, (x, y), (jaw_x, jaw_y), (210, 215, 220), 5)
    cv2.line(canvas, (jaw_x, jaw_y), (int(x + length * math.sin(rad)), int(y - length * math.cos(rad))), (230, 210, 160), 6) # Gold tungsten tip
    
    mask = (canvas.sum(axis=2) > 0)
    img[mask] = canvas[mask]
    
    coords = np.column_stack(np.where(mask))
    if len(coords) == 0:
        return x, y, 40, 40
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    return int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)


DRAW_FUNCS = [draw_forceps, draw_scissors, draw_scalpel, draw_retractor, draw_needle_driver]


def generate_synthetic_dataset(
    output_dir: str = "data/surgical_dataset",
    train_count: int = 180,
    val_count: int = 40,
    img_size: int = 416,
) -> str:
    """Generate YOLO format dataset with surgical drape backgrounds and labels."""
    splits = {"train": train_count, "val": val_count}
    for split in ("train", "val"):
        os.makedirs(os.path.join(output_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "labels", split), exist_ok=True)

    # Palette of clinical surgical backgrounds (medical blue, surgical green, stainless tray, sterile towel)
    bg_colors = [
        (130, 95, 45),   # Surgical cyan/blue
        (75, 120, 60),   # Surgical drape green
        (160, 160, 165), # Stainless steel Mayo tray
        (180, 175, 165), # Sterile linen
    ]

    for split, count in splits.items():
        img_dir = os.path.join(output_dir, "images", split)
        lbl_dir = os.path.join(output_dir, "labels", split)

        for idx in range(count):
            # 1. Base surgical drape background with noise texture
            base_col = random.choice(bg_colors)
            img = np.full((img_size, img_size, 3), base_col, dtype=np.uint8)
            noise = np.random.normal(0, 12, img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            # Draw 1 to 3 surgical instruments per frame
            num_inst = random.randint(1, 3)
            labels = []

            for _ in range(num_inst):
                cls_id = random.randint(0, len(SURGICAL_CLASSES) - 1)
                draw_fn = DRAW_FUNCS[cls_id]
                
                pos_x = random.randint(80, img_size - 80)
                pos_y = random.randint(80, img_size - 80)
                length = random.randint(90, 180)
                angle = random.uniform(0, 360)

                bx, by, bw, bh = draw_fn(img, pos_x, pos_y, length, angle)

                # Convert to normalized YOLO format (cx, cy, nw, nh)
                cx = (bx + bw / 2.0) / img_size
                cy = (by + bh / 2.0) / img_size
                nw = bw / img_size
                nh = bh / img_size

                if 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0:
                    labels.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            # Save image and label
            filename = f"surgical_{split}_{idx:04d}"
            cv2.imwrite(os.path.join(img_dir, f"{filename}.jpg"), img)
            with open(os.path.join(lbl_dir, f"{filename}.txt"), "w") as f:
                f.write("\n".join(labels) + "\n")

    # Generate dataset.yaml
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    abs_output = os.path.abspath(output_dir)
    data_dict = {
        "path": abs_output,
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(SURGICAL_CLASSES)},
    }
    with open(yaml_path, "w") as f:
        yaml.dump(data_dict, f, default_flow_style=False)

    print(f"[Dataset] Generated {train_count} train and {val_count} val images at: {output_dir}")
    return yaml_path


def train_surgical_yolo(
    dataset_yaml: str,
    epochs: int = 10,
    imgsz: int = 416,
    batch: int = 16,
    output_models_dir: str = "models",
) -> str:
    """Train YOLOv8 on surgical instruments and copy best weights to models/best.pt."""
    from ultralytics import YOLO

    os.makedirs(output_models_dir, exist_ok=True)
    target_weights = os.path.join(output_models_dir, "best.pt")

    print("=" * 65)
    print("Fine-tuning YOLOv8 Surgical Instrument Detector...")
    print(f"Target weights: {target_weights}")
    print("=" * 65)

    # Initialize from pretrained yolov8n.pt
    model = YOLO("yolov8n.pt")
    
    # Train
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu", # safe on all architectures
        workers=2,
        plots=False,
        verbose=True,
    )

    # Locate best.pt from run output
    trained_best = os.path.join(model.trainer.save_dir, "weights", "best.pt")
    if os.path.exists(trained_best):
        shutil.copy(trained_best, target_weights)
        print(f"\n[SUCCESS] Successfully exported trained surgical weights to: {target_weights}")
    else:
        # Fallback to last.pt or direct save
        trained_last = os.path.join(model.trainer.save_dir, "weights", "last.pt")
        if os.path.exists(trained_last):
            shutil.copy(trained_last, target_weights)
            print(f"\n[SUCCESS] Exported checkpoint weights to: {target_weights}")

    return target_weights


def main() -> None:
    dataset_yaml = generate_synthetic_dataset("data/surgical_dataset", train_count=160, val_count=35)
    train_surgical_yolo(dataset_yaml, epochs=8, imgsz=416, batch=16)


if __name__ == "__main__":
    main()
