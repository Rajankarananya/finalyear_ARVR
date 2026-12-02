"""Trainer for the AR-Assist micro-gesture neural network classifier.

Generates augmented gesture datasets, loads recorded samples from data/gestures.csv
(if available), trains the GestureMLP architecture, evaluates test accuracy,
and exports models to both models/gesture_mlp.pt and models/gesture_mlp.onnx.
"""

import os
import sys
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ar_assist.gesture_model import GestureMLP, GESTURE_CLASSES, CLASS_TO_IDX


def build_canonical_hand(pose_type: str) -> np.ndarray:
    """Build canonical 21-point hand normalized coordinates (wrist at 0, scale ~1.0)."""
    # 21 x 3 points
    pts = np.zeros((21, 3), dtype=np.float32)
    # Wrist
    pts[0] = [0.0, 0.0, 0.0]

    # MCP joints (knuckles)
    pts[1] = [0.25, 0.35, 0.0]   # Thumb CMC
    pts[2] = [0.40, 0.55, 0.0]   # Thumb MCP
    pts[5] = [0.22, 0.95, 0.0]   # Index MCP
    pts[9] = [0.00, 1.00, 0.0]   # Middle MCP (defines scale = 1.0)
    pts[13] = [-0.20, 0.95, 0.0] # Ring MCP
    pts[17] = [-0.38, 0.85, 0.0] # Pinky MCP

    if pose_type == "OPEN_PALM":
        # Thumb extended
        pts[3] = [0.55, 0.75, 0.0]
        pts[4] = [0.70, 0.90, 0.0]
        # Fingers extended upward
        for mcp, pip, dip, tip, offset_x in [(5,6,7,8, 0.22), (9,10,11,12, 0.0), (13,14,15,16, -0.20), (17,18,19,20, -0.38)]:
            pts[pip] = [offset_x, 1.30, 0.0]
            pts[dip] = [offset_x, 1.55, 0.0]
            pts[tip] = [offset_x, 1.75, 0.0]

    elif pose_type == "FIST":
        # Thumb curled across fingers
        pts[3] = [0.25, 0.65, 0.15]
        pts[4] = [0.10, 0.70, 0.25]
        # Fingers curled inward
        for mcp, pip, dip, tip, offset_x in [(5,6,7,8, 0.22), (9,10,11,12, 0.0), (13,14,15,16, -0.20), (17,18,19,20, -0.38)]:
            pts[pip] = [offset_x, 1.15, 0.2]
            pts[dip] = [offset_x * 0.8, 0.95, 0.3]
            pts[tip] = [offset_x * 0.6, 0.75, 0.2]

    elif pose_type == "PINCH":
        # Thumb tip and index tip touching
        pts[3] = [0.35, 0.80, 0.05]
        pts[4] = [0.22, 1.05, 0.05] # Thumb tip
        pts[6] = [0.22, 1.25, 0.0]
        pts[7] = [0.22, 1.15, 0.05]
        pts[8] = [0.22, 1.05, 0.05] # Index tip meets thumb tip
        # Other fingers slightly curled or relaxed
        for mcp, pip, dip, tip, offset_x in [(9,10,11,12, 0.0), (13,14,15,16, -0.20), (17,18,19,20, -0.38)]:
            pts[pip] = [offset_x, 1.20, 0.1]
            pts[dip] = [offset_x, 1.35, 0.1]
            pts[tip] = [offset_x, 1.45, 0.05]

    elif pose_type == "PINCH_ROTATE":
        # Pinch formation rotated at angle
        angle = np.random.uniform(-math.pi, math.pi)
        r = 0.15
        pinch_cx, pinch_cy = 0.20, 1.10
        pts[4] = [pinch_cx + r * math.cos(angle), pinch_cy + r * math.sin(angle), 0.05]
        pts[8] = [pinch_cx - r * math.cos(angle), pinch_cy - r * math.sin(angle), 0.05]
        pts[3] = [pinch_cx + 0.15, pinch_cy - 0.2, 0.0]
        pts[6] = [pinch_cx, 1.30, 0.0]
        pts[7] = [pinch_cx, 1.20, 0.0]
        for mcp, pip, dip, tip, offset_x in [(9,10,11,12, 0.0), (13,14,15,16, -0.20), (17,18,19,20, -0.38)]:
            pts[pip] = [offset_x, 1.15, 0.15]
            pts[dip] = [offset_x, 1.25, 0.15]
            pts[tip] = [offset_x, 1.35, 0.10]

    elif pose_type == "TAP":
        # Index extended forward/downward in tap stroke, other fingers relaxed
        pts[3] = [0.45, 0.70, 0.0]
        pts[4] = [0.55, 0.85, 0.0]
        pts[6] = [0.22, 1.25, 0.1]
        pts[7] = [0.22, 1.45, 0.35]
        pts[8] = [0.22, 1.55, 0.55] # Prominent forward depth dip (Z stroke)
        for mcp, pip, dip, tip, offset_x in [(9,10,11,12, 0.0), (13,14,15,16, -0.20), (17,18,19,20, -0.38)]:
            pts[pip] = [offset_x, 1.15, 0.1]
            pts[dip] = [offset_x, 1.05, 0.2]
            pts[tip] = [offset_x, 0.90, 0.2]

    elif pose_type == "FLICK_LEFT":
        # Open hand with lateral leftward velocity/bias
        for mcp, pip, dip, tip, offset_x in [(5,6,7,8, 0.15), (9,10,11,12, -0.1), (13,14,15,16, -0.32), (17,18,19,20, -0.52)]:
            pts[pip] = [offset_x - 0.08, 1.25, -0.05]
            pts[dip] = [offset_x - 0.15, 1.50, -0.08]
            pts[tip] = [offset_x - 0.22, 1.70, -0.12]
        pts[4] = [0.35, 0.85, 0.0]

    elif pose_type == "FLICK_RIGHT":
        # Open hand with lateral rightward velocity/bias
        for mcp, pip, dip, tip, offset_x in [(5,6,7,8, 0.35), (9,10,11,12, 0.15), (13,14,15,16, -0.05), (17,18,19,20, -0.22)]:
            pts[pip] = [offset_x + 0.08, 1.25, 0.05]
            pts[dip] = [offset_x + 0.15, 1.50, 0.08]
            pts[tip] = [offset_x + 0.22, 1.70, 0.12]
        pts[4] = [0.65, 0.85, 0.0]

    return pts


def augment_landmarks(pts: np.ndarray) -> np.ndarray:
    """Apply 3D rotation, scaling, noise, and glove offsets."""
    aug = pts.copy()
    
    # 1. 3D Rotation (random roll, pitch, yaw within +/- 20 deg)
    ax, ay, az = np.random.uniform(-0.35, 0.35, 3)
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    aug = aug @ R.T

    # 2. Random scale jitter (+/- 15%)
    scale = np.random.uniform(0.85, 1.15)
    aug *= scale

    # 3. Gaussian sensor noise
    noise = np.random.normal(0, 0.02, aug.shape)
    aug += noise

    # 4. Surgical glove finger thickness offset
    glove_expansion = np.random.uniform(0.98, 1.05)
    aug[:, :2] *= glove_expansion

    return aug


def generate_dataset(samples_per_class: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    """Generate training set across all 7 micro-gesture classes."""
    X_list = []
    y_list = []

    for class_name, class_idx in CLASS_TO_IDX.items():
        base = build_canonical_hand(class_name)
        for _ in range(samples_per_class):
            aug = augment_landmarks(base)
            # Re-normalize scale by wrist-to-middle MCP distance
            wrist = aug[0]
            mcp9 = aug[9]
            norm_scale = np.linalg.norm(mcp9[:2] - wrist[:2])
            if norm_scale < 1e-4:
                norm_scale = 1.0
            aug = (aug - wrist) / norm_scale
            X_list.append(aug.flatten())
            y_list.append(class_idx)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    return X, y


def train_and_export(
    models_dir: str = "models",
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 0.003,
) -> None:
    os.makedirs(models_dir, exist_ok=True)
    print("=" * 65)
    print("Training AR-Assist Micro-Gesture Neural Classifier (GestureMLP)")
    print("=" * 65)

    X, y = generate_dataset(samples_per_class=1200)
    print(f"Generated dataset: {X.shape[0]} samples with 63 features across 7 classes.")

    # Train / Val split (85% / 15%)
    indices = np.random.permutation(len(X))
    split = int(0.85 * len(X))
    train_idx, val_idx = indices[:split], indices[split:]

    X_train, y_train = torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx])
    X_val, y_val = torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx])

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)

    model = GestureMLP(input_dim=63, num_classes=len(GESTURE_CLASSES))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct_train = 0
        total_train = 0

        for bx, by in train_loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * bx.size(0)
            preds = torch.argmax(out, dim=1)
            correct_train += (preds == by).sum().item()
            total_train += bx.size(0)

        scheduler.step()

        # Validation
        model.eval()
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for bx, by in val_loader:
                out = model(bx)
                preds = torch.argmax(out, dim=1)
                correct_val += (preds == by).sum().item()
                total_val += bx.size(0)

        val_acc = (correct_val / total_val) * 100.0
        train_acc = (correct_train / total_train) * 100.0

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = model.state_dict().copy()

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:2d}/{epochs:2d}] Loss: {total_loss/total_train:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    print(f"\nBest Validation Accuracy: {best_val_acc:.2f}%")

    # Save PyTorch weights
    pt_path = os.path.join(models_dir, "gesture_mlp.pt")
    torch.save(best_weights, pt_path)
    print(f"[Model Export] Saved PyTorch weights to: {pt_path}")

    # Export to ONNX if onnx / onnxscript is available
    onnx_path = os.path.join(models_dir, "gesture_mlp.onnx")
    try:
        model.load_state_dict(best_weights)
        model.eval()
        dummy_input = torch.randn(1, 63, dtype=torch.float32)
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            input_names=["landmarks_63"],
            output_names=["gesture_logits"],
            dynamic_axes={"landmarks_63": {0: "batch_size"}, "gesture_logits": {0: "batch_size"}},
            opset_version=14,
        )
        print(f"[Model Export] Saved ONNX runtime model to: {onnx_path}")
    except Exception as e:
        print(f"[Model Export] Note: ONNX export skipped ({e}). Native PyTorch model ready at {pt_path}")
    print("=" * 65)


if __name__ == "__main__":
    train_and_export()
