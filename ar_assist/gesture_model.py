"""PyTorch neural network architecture for micro-gesture classification.

Input: 63 normalized landmark coordinates (21 hand points x [x, y, z])
Output: 7 micro-gesture classes:
  0: FIST
  1: OPEN_PALM
  2: PINCH
  3: PINCH_ROTATE
  4: TAP
  5: FLICK_LEFT
  6: FLICK_RIGHT
"""

import os
import torch
import torch.nn as nn
import numpy as np

GESTURE_CLASSES = [
    "FIST",
    "OPEN_PALM",
    "PINCH",
    "PINCH_ROTATE",
    "TAP",
    "FLICK_LEFT",
    "FLICK_RIGHT",
]

CLASS_TO_IDX = {name: idx for idx, name in enumerate(GESTURE_CLASSES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(GESTURE_CLASSES)}


class GestureMLP(nn.Module):
    """Fast Multi-Layer Perceptron for real-time landmark gesture classification."""

    def __init__(self, input_dim: int = 63, num_classes: int = 7) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GestureClassifierInference:
    """Inference wrapper for GestureMLP supporting PyTorch and ONNX backends."""

    def __init__(self, model_path: str = "models/gesture_mlp.pt") -> None:
        self.model_path = model_path
        self.backend = None
        self.device = torch.device("cpu")
        self.model = None
        self.ort_session = None

        if not os.path.exists(model_path):
            onnx_path = model_path.replace(".pt", ".onnx")
            if os.path.exists(onnx_path):
                self.model_path = onnx_path

        if os.path.exists(self.model_path):
            try:
                if self.model_path.endswith(".onnx"):
                    import onnxruntime as ort
                    self.ort_session = ort.InferenceSession(self.model_path)
                    self.backend = "onnx"
                    print(f"[GestureML] Loaded ONNX model from {self.model_path}")
                else:
                    self.model = GestureMLP(input_dim=63, num_classes=len(GESTURE_CLASSES))
                    state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
                    self.model.load_state_dict(state_dict)
                    self.model.eval()
                    self.backend = "torch"
                    print(f"[GestureML] Loaded PyTorch model from {self.model_path}")
            except Exception as e:
                print(f"[GestureML] Warning: Could not load {self.model_path}: {e}")
                self.backend = None

    def is_available(self) -> bool:
        return self.backend is not None

    def predict(self, norm_landmarks_63: np.ndarray) -> tuple[str, float]:
        """Predict gesture from 63-element normalized array.
        
        Returns:
            (predicted_class_name, confidence)
        """
        if not self.is_available():
            return "NONE", 0.0

        feat = norm_landmarks_63.astype(np.float32).reshape(1, 63)

        if self.backend == "onnx":
            ort_inputs = {self.ort_session.get_inputs()[0].name: feat}
            ort_outs = self.ort_session.run(None, ort_inputs)
            logits = ort_outs[0][0]
            # Softmax
            exp_logits = np.exp(logits - np.max(logits))
            probs = exp_logits / np.sum(exp_logits)
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx])
            return IDX_TO_CLASS[pred_idx], conf

        elif self.backend == "torch":
            with torch.no_grad():
                tensor_in = torch.from_numpy(feat)
                # Set model to eval mode (BatchNorm expects batch size > 1 in train mode)
                self.model.eval()
                logits = self.model(tensor_in)[0]
                probs = torch.softmax(logits, dim=0).cpu().numpy()
                pred_idx = int(np.argmax(probs))
                conf = float(probs[pred_idx])
                return IDX_TO_CLASS[pred_idx], conf

        return "NONE", 0.0
