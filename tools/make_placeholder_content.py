"""Generate placeholder assets for AR-Assist HUD testing.

Creates:
- content/forceps: 20 synthetic CT/MR slices with progress markings
- content/skull_model: 36 synthetic rotating 3D preview frames
- content/scissors: 5-step surgical safety checklist
- content/README.md: documentation on replacing placeholders with real data
"""

import os
import math
import cv2
import numpy as np


def make_slice_series(output_dir: str, num_slices: int = 20) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for i in range(1, num_slices + 1):
        # 512x512 grayscale canvas
        img = np.full((512, 512, 3), 40, dtype=np.uint8)
        
        # Draw simulated anatomical structure (concentric anatomical rings)
        center = (256, 256)
        radius = int(80 + 70 * math.sin(i / num_slices * math.pi))
        cv2.circle(img, center, radius, (110, 110, 110), -1)
        cv2.circle(img, center, int(radius * 0.7), (70, 70, 70), -1)
        cv2.circle(img, center, int(radius * 0.4), (160, 160, 160), 2)
        
        # Grid lines simulating scan coordinates
        for grid_y in range(64, 512, 64):
            cv2.line(img, (32, grid_y), (480, grid_y), (55, 55, 55), 1)
        for grid_x in range(64, 512, 64):
            cv2.line(img, (grid_x, 32), (grid_x, 480), (55, 55, 55), 1)
            
        # Labeling
        label = f"PLACEHOLDER SLICE {i:02d}/{num_slices:02d}"
        cv2.putText(img, label, (30, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"Z: {i * 2.5:.1f} mm", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
        
        filepath = os.path.join(output_dir, f"slice_{i:03d}.png")
        cv2.imwrite(filepath, img)
    print(f"Generated {num_slices} slice placeholders in {output_dir}")


def make_model_frames(output_dir: str, num_frames: int = 36) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for i in range(num_frames):
        img = np.full((512, 512, 3), 30, dtype=np.uint8)
        angle_deg = (360.0 / num_frames) * i
        angle_rad = math.radians(angle_deg)
        
        center_x, center_y = 256, 256
        axes_major = 140
        axes_minor = int(50 + 40 * abs(math.cos(angle_rad)))
        
        # Draw rotating wireframe ellipse / simulated skull outline
        cv2.ellipse(img, (center_x, center_y), (axes_major, axes_minor), int(angle_deg), 0, 360, (0, 200, 120), 2)
        cv2.ellipse(img, (center_x, center_y), (int(axes_major * 0.7), int(axes_minor * 0.7)), int(angle_deg), 0, 360, (0, 140, 80), 1)
        
        # Orbiting marker dot
        orbit_r = 160
        dot_x = int(center_x + orbit_r * math.cos(angle_rad))
        dot_y = int(center_y + orbit_r * math.sin(angle_rad) * 0.4)
        cv2.circle(img, (dot_x, dot_y), 8, (0, 255, 255), -1)
        
        label = f"PLACEHOLDER 3D {i + 1:02d}/{num_frames:02d}"
        cv2.putText(img, label, (30, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"ROTATION: {int(angle_deg)} deg", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
        
        filepath = os.path.join(output_dir, f"skull_preview_{i:03d}.png")
        cv2.imwrite(filepath, img)
    print(f"Generated {num_frames} 3D rotation frames in {output_dir}")


def make_checklist(output_file: str) -> None:
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    items = [
        "verify patient identity",
        "confirm procedure site",
        "count instruments",
        "confirm imaging available",
        "begin procedure",
    ]
    with open(output_file, "w", encoding="utf-8") as f:
        for item in items:
            f.write(f"{item}\n")
    print(f"Generated checklist with {len(items)} items at {output_file}")


def make_readme(content_dir: str) -> None:
    readme_path = os.path.join(content_dir, "README.md")
    content = """# AR-Assist Content Directory

These assets are simulated placeholders for testing the HUD interaction pipelines:
- `forceps/`: Simulated slice series (CT/MRI axial views).
- `skull_model/`: Simulated 360-degree rotation preview frames.
- `scissors/`: Surgical safety checklist steps.

### Replacing With Real Data
1. **Slice Series**: Export 20-50 axial slices from 3D Slicer sample volumes (MRHead or CTChest) as PNGs into `content/forceps/`.
2. **3D Model Frames**: Render 36 frames (10-degree increments) of an STL/OBJ anatomical model into `content/skull_model/`.
3. **Checklists**: Provide step-by-step procedure text in `content/<instrument>/checklist.txt`.
"""
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Created content documentation at {readme_path}")


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    content_dir = os.path.join(base_dir, "content")
    
    make_slice_series(os.path.join(content_dir, "forceps"), 20)
    make_model_frames(os.path.join(content_dir, "skull_model"), 36)
    make_checklist(os.path.join(content_dir, "scissors", "checklist.txt"))
    make_readme(content_dir)


if __name__ == "__main__":
    main()
