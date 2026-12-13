"""RTMW-l hand points (COCO-WholeBody 133 points; 21 per hand) on the target box, ONNX Runtime.

Uses rtmlib's RTMPose pre/post-processing, with our own ONNX Runtime session so the provider can be chosen:
TensorRT (FP16, engine cached on disk - first run on the Orin builds it, takes minutes), CUDA, or CPU.
Scores are rescaled so 0.3 means RTMW's own 3.0 (research/pose_zoo.py kp_threshold/norm_conf), so the
cross-arms rule can use its usual kp_conf 0.3."""
import os
import time

import numpy as np

from .config import resolve

PROVIDERS = {"tensorrt": "TensorrtExecutionProvider", "cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}


class Hands:
    def __init__(self, cfg, log=print):
        import onnxruntime as ort
        import rtmlib
        self.scale = 0.3 / float(cfg["min_score"])
        want = [p for p in cfg["providers"]]
        if any(p in ("cuda", "tensorrt") for p in want) and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()                     # CUDA/cuDNN from pip wheels (PC); harmless otherwise
            except Exception:
                pass
        ort.set_default_logger_severity(3)             # no "Removing initializer" warnings
        avail = ort.get_available_providers()
        prov = []
        for p in want:
            name = PROVIDERS[p]
            if name not in avail:
                continue
            if p == "tensorrt":
                cache = resolve(cfg["trt_cache"])
                cache.mkdir(parents=True, exist_ok=True)
                prov.append((name, {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                    "trt_engine_cache_path": str(cache)}))
            else:
                prov.append(name)
        if not prov:
            prov = ["CPUExecutionProvider"]
        model = resolve(cfg["onnx"])
        src = str(model) if model.exists() else cfg["url"]
        # rtmlib builds a CPU session (and downloads the model if needed); then we swap in ours
        self.m = rtmlib.RTMPose(src, model_input_size=tuple(cfg["input_size"]), backend="onnxruntime", device="cpu")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        try:
            self.m.session = ort.InferenceSession(self.m.onnx_model, sess_options=so, providers=prov)
        except Exception as e:                         # e.g. TensorRT build failure -> next providers
            log(f"hands: providers {prov} failed ({e}); falling back")
            prov = [p for p in prov if (p[0] if isinstance(p, tuple) else p) != PROVIDERS["tensorrt"]]
            self.m.session = ort.InferenceSession(self.m.onnx_model, sess_options=so, providers=prov or
                                                  ["CPUExecutionProvider"])
        self.providers = self.m.session.get_providers()
        log(f"hands: RTMW {os.path.basename(self.m.onnx_model)} on {self.providers[0]}")

    def __call__(self, frame, box):
        """-> dict(kps (17,2), conf (17,), hands (2,21,2) [person's left, right], hand_conf (2,21), ms).
        The cross-arms 'rtmw_hands_either' source uses RTMW's own body points + hand centres (as validated)."""
        t0 = time.perf_counter()
        k, s = self.m(frame, bboxes=[list(map(float, box))])
        k, s = k[0].astype(float), s[0].astype(float) * self.scale
        hands = np.stack([k[91:112], k[112:133]])
        conf = np.stack([s[91:112], s[112:133]])
        return dict(kps=k[:17], conf=s[:17], hands=hands, hand_conf=conf, ms=(time.perf_counter() - t0) * 1000)


def hand_centres(kps, conf, hands, hconf, kp_conf=0.3):
    """Copy of the keypoints with each wrist replaced by the centre of that hand's confident points
    (>= 2 points), as research/pose_zoo.py with_hands.  kps (17,2), conf (17,), hands (2,21,2), hconf (2,21)."""
    k, c = kps.copy(), conf.copy()
    for side, w in ((0, 9), (1, 10)):
        ok = (hconf[side] >= kp_conf) & np.isfinite(hands[side, :, 0])
        if ok.sum() >= 2:
            k[w] = hands[side][ok].mean(0)
            c[w] = max(c[w], float(hconf[side][ok].mean()))
    return k, c
