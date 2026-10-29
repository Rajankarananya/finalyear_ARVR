"""Environment verification script for AR-Assist.

Performs verification of:
1. Python version (3.10 or 3.11 requirement)
2. Core package imports & versions: cv2, mediapipe, ultralytics, onnxruntime, numpy, yaml, pytest
3. MediaPipe solutions API availability (`mp.solutions.hands`)
4. Camera accessibility (VideoCapture index 0)
"""

import sys
import platform


def check_python() -> bool:
    print("=" * 60)
    print("AR-Assist: Environment Verification")
    print("=" * 60)
    py_ver = sys.version_info
    py_str = platform.python_version()
    print(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {py_str}")

    if py_ver.major == 3 and py_ver.minor in (10, 11):
        print("  [PASS] Python version is compatible (3.10 / 3.11)")
        return True
    else:
        print(f"  [FAIL] Python version {py_str} is NOT 3.10 or 3.11. MediaPipe requires 3.10 or 3.11.")
        return False


def check_packages() -> dict:
    results = {}

    # Check numpy
    try:
        import numpy as np
        print(f"numpy: {np.__version__}")
        results["numpy"] = True
    except Exception as e:
        print(f"numpy: FAIL ({e})")
        results["numpy"] = False

    # Check cv2
    try:
        import cv2
        print(f"opencv-python (cv2): {cv2.__version__}")
        results["cv2"] = True
    except Exception as e:
        print(f"opencv-python: FAIL ({e})")
        results["cv2"] = False

    # Check mediapipe & mp.solutions.hands
    try:
        import mediapipe as mp
        mp_ver = getattr(mp, "__version__", "unknown")
        print(f"mediapipe: {mp_ver}")
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            print("  [PASS] mp.solutions.hands is available")
            results["mediapipe"] = True
        else:
            print("  [FAIL] mp.solutions.hands is MISSING in this mediapipe build")
            results["mediapipe"] = False
    except Exception as e:
        print(f"mediapipe: FAIL ({e})")
        results["mediapipe"] = False

    # Check ultralytics
    try:
        import ultralytics
        print(f"ultralytics: {ultralytics.__version__}")
        results["ultralytics"] = True
    except Exception as e:
        print(f"ultralytics: FAIL ({e})")
        results["ultralytics"] = False

    # Check onnxruntime
    try:
        import onnxruntime as ort
        print(f"onnxruntime: {ort.__version__}")
        results["onnxruntime"] = True
    except Exception as e:
        print(f"onnxruntime: FAIL ({e})")
        results["onnxruntime"] = False

    # Check pyyaml
    try:
        import yaml
        print(f"pyyaml: {yaml.__version__}")
        results["pyyaml"] = True
    except Exception as e:
        print(f"pyyaml: FAIL ({e})")
        results["pyyaml"] = False

    # Check pytest
    try:
        import pytest
        print(f"pytest: {pytest.__version__}")
        results["pytest"] = True
    except Exception as e:
        print(f"pytest: FAIL ({e})")
        results["pytest"] = False

    return results


def check_camera() -> bool:
    print("-" * 60)
    print("Checking Camera Access (Index 0)...")
    try:
        import sys
        import cv2
        if sys.platform == "darwin":
            cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        else:
            cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("  [WARN/FAIL] Camera 0 could not be opened (no camera or OS permission denied).")
            cap.release()
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
        print(f"  Camera reported: {actual_w}x{actual_h} @ {actual_fps:.1f} FPS (Target: 640x480 @ 30 FPS)")

        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            print(f"  [PASS] Camera successfully captured 1 frame: shape={frame.shape}, dtype={frame.dtype}")
            return True
        else:
            print("  [WARN/FAIL] Camera device opened but failed to return a frame.")
            return False
    except Exception as e:
        print(f"  [WARN/FAIL] Camera test exception: {e}")
        return False


def main() -> int:
    py_ok = check_python()
    print("-" * 60)
    print("Checking Package Imports...")
    pkg_results = check_packages()
    cam_ok = check_camera()

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Python 3.10/3.11 Check: {'PASS' if py_ok else 'FAIL'}")
    all_pkgs_ok = all(pkg_results.values())
    for k, v in pkg_results.items():
        print(f"Package {k:15s}: {'PASS' if v else 'FAIL'}")

    print(f"Camera 0 Accessible   : {'PASS' if cam_ok else 'NOT DETECTED / PERMISSION NEEDED'}")

    if py_ok and all_pkgs_ok:
        print("\nAll core dependencies and Python version are ready!")
        return 0
    else:
        print("\nOne or more core checks failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
