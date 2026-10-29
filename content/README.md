# AR-Assist Content Directory

These assets are simulated placeholders for testing the HUD interaction pipelines:
- `forceps/`: Simulated slice series (CT/MRI axial views).
- `skull_model/`: Simulated 360-degree rotation preview frames.
- `scissors/`: Surgical safety checklist steps.

### Replacing With Real Data
1. **Slice Series**: Export 20-50 axial slices from 3D Slicer sample volumes (MRHead or CTChest) as PNGs into `content/forceps/`.
2. **3D Model Frames**: Render 36 frames (10-degree increments) of an STL/OBJ anatomical model into `content/skull_model/`.
3. **Checklists**: Provide step-by-step procedure text in `content/<instrument>/checklist.txt`.
