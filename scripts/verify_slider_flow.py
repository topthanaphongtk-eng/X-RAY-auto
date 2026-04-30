"""Simulate the slider-change flow without opening the GUI.

Proves that moving a slider really updates VoidClassifier.thresholds
and that classify() picks up the new value on the next call.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from approaches.void_classifier import VoidClassifier
from approaches.traditional_cv import TraditionalCVClassifier
import gui.main_window as mw


# Fake a main-window stub that has _classifiers + _push_params_to_classifiers
class _Stub:
    _classifiers = {"Void": VoidClassifier(),
                    "Tradi": TraditionalCVClassifier()}
    # copy the real method
    _push_params_to_classifiers = mw.MainWindow._push_params_to_classifiers
    def _update_params_label(self): pass


stub = _Stub()
vclf = stub._classifiers["Void"]

print("Initial VoidClassifier thresholds (BVD-related):")
for k in ("bvd_delta", "bvd_max_reject", "bvd_tot_reject"):
    print(f"  {k:<20} = {vclf.thresholds[k]}")

# Simulate slider move: set BVD area threshold to 9999
sim_params = {
    "bvd_delta": 42,
    "bvd_max_reject": 9999,
    "bvd_tot_reject": 5555,
    "void_area_reject": 50000,
    "void_verydark_reject": 7000,
}
print("\nSimulating slider move with:")
for k, v in sim_params.items():
    print(f"  {k:<20} = {v}")

stub._push_params_to_classifiers(sim_params)

print("\nAfter push — VoidClassifier thresholds:")
for k in ("bvd_delta", "bvd_max_reject", "bvd_tot_reject",
          "void_area_reject", "void_verydark_reject"):
    print(f"  {k:<20} = {vclf.thresholds[k]}")

# Confirm classify() uses the new values
img = cv2.imread(r"D:\python\X-ray\X-Ray image inspection\Reject_Seal void\183.bmp",
                 cv2.IMREAD_GRAYSCALE)
r = vclf.classify(img)
print(f"\nclassify(183.bmp) with new thresholds:")
print(f"  verdict   = {r.label}")
print(f"  bvd_max   = {vclf._last_features['bvd_max']}")
print(f"  bvd_total = {vclf._last_features['bvd_total']}")
print(f"  (bvd_max_reject is now 9999 so BVD should NOT reject 183)")
