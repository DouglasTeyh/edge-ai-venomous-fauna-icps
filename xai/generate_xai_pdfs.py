"""Generate IEEE INDIN 2027 EigenCAM & Grad-CAM PDF figures for Overleaf."""

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from ultralytics import YOLO

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})

BASE = os.environ.get("XAI_BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = {
    "YOLOv8n": os.path.join(BASE, "weights", "yolov8n_640_best.pt"),
    "YOLO11n": os.path.join(BASE, "weights", "yolo11n_640_best.pt"),
    "YOLO26n": os.path.join(BASE, "weights", "yolo26n_640_best.pt"),
}
SAMPLES = [
    ("Snake", 0, os.path.join(BASE, "images", "c0_test_00003.jpg")),
    ("Scorpion", 1, os.path.join(BASE, "images", "c1_test_00004.jpg")),
    ("Spider", 2, os.path.join(BASE, "images", "c2_test_00004.jpg")),
]
CLASS_NAMES = {0: "snake", 1: "scorpion", 2: "spider"}


def letterbox(img_bgr: np.ndarray, new_shape: int = 640):
    """Resize and pad image to square while preserving aspect ratio."""
    h, w = img_bgr.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (new_shape - nw) / 2.0, (new_shape - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, (left, top, nw, nh)


def unletterbox_cam(cam_640: np.ndarray, pad_info: tuple, orig_hw: tuple) -> np.ndarray:
    """Crop letterbox padding from (640,640) CAM and resize to original (H, W)."""
    left, top, nw, nh = pad_info
    cropped = cam_640[top:top + nh, left:left + nw]
    oh, ow = orig_hw
    return cv2.resize(cropped, (ow, oh), interpolation=cv2.INTER_LINEAR)


def norm_01(arr: np.ndarray) -> np.ndarray:
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


def overlay_cam(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend jet heatmap onto RGB float [0, 1] image."""
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blended = (1.0 - alpha) * img_rgb + alpha * heatmap_rgb
    return np.clip(blended, 0.0, 1.0)


def compute_eigencam(yolo_model: YOLO, img_bgr: np.ndarray, imgsz: int = 640) -> np.ndarray:
    """Compute multi-scale EigenCAM over Detect neck layers."""
    padded, pad_info = letterbox(img_bgr, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)

    nn_model = yolo_model.model
    nn_model.eval()
    target_indices = nn_model.model[-1].f
    acts = {}
    handles = []

    for idx in target_indices:
        def _fwd(mod, inp, out, i=idx):
            acts[i] = out.detach()
        handles.append(nn_model.model[idx].register_forward_hook(_fwd))

    try:
        with torch.no_grad():
            _ = nn_model(tensor)
    finally:
        for h in handles:
            h.remove()

    fused = np.zeros((imgsz, imgsz), dtype=np.float32)
    for idx in target_indices:
        a = acts[idx][0]
        c, h, w = a.shape
        flat = a.reshape(c, h * w)
        u, _, _ = torch.linalg.svd(flat, full_matrices=False)
        proj = (u[:, 0:1].T @ flat).reshape(h, w)
        if torch.sum(proj * a.mean(dim=0)) < 0:
            proj = -proj
        proj = torch.relu(proj).unsqueeze(0).unsqueeze(0)
        up = F.interpolate(proj, size=(imgsz, imgsz), mode="bilinear", align_corners=False)
        fused += norm_01(up[0, 0].cpu().numpy())

    fused = norm_01(fused / len(target_indices))
    return unletterbox_cam(fused, pad_info, img_bgr.shape[:2])


def compute_gradcam(yolo_model: YOLO, img_bgr: np.ndarray, target_cls: int, imgsz: int = 640) -> np.ndarray:
    """Compute multi-scale Grad-CAM over Detect neck layers for target_cls."""
    padded, pad_info = letterbox(img_bgr, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).requires_grad_(True)

    nn_model = yolo_model.model
    nn_model.eval()
    for p in nn_model.parameters():
        p.requires_grad_(True)

    target_indices = nn_model.model[-1].f
    acts, grads = {}, {}
    handles = []

    for idx in target_indices:
        def _fwd(mod, inp, out, i=idx):
            acts[i] = out
        def _bwd(mod, gin, gout, i=idx):
            grads[i] = gout[0]
        handles.append(nn_model.model[idx].register_forward_hook(_fwd))
        handles.append(nn_model.model[idx].register_full_backward_hook(_bwd))

    try:
        nn_model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            preds = nn_model(tensor)
            raw = preds[0] if isinstance(preds, (tuple, list)) else preds
            cls_scores = raw[0, 4 + target_cls, :]
            score = cls_scores.topk(k=5).values.sum()
            score.backward()
    finally:
        for h in handles:
            h.remove()

    fused = np.zeros((imgsz, imgsz), dtype=np.float32)
    valid = 0
    for idx in target_indices:
        if idx not in grads or grads[idx] is None:
            continue
        a = acts[idx][0].detach()
        g = grads[idx][0].detach()
        weights = g.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * a).sum(dim=0, keepdim=True)).unsqueeze(0)
        up = F.interpolate(cam, size=(imgsz, imgsz), mode="bilinear", align_corners=False)
        fused += norm_01(up[0, 0].cpu().numpy())
        valid += 1

    if valid > 0:
        fused = norm_01(fused / valid)
    return unletterbox_cam(fused, pad_info, img_bgr.shape[:2])


def draw_detection(img_rgb: np.ndarray, yolo_model: YOLO, img_path: str) -> np.ndarray:
    """Draw top detection bbox and label/conf on RGB float [0, 1] image."""
    res = yolo_model.predict(img_path, imgsz=640, verbose=False)[0]
    canvas = (img_rgb * 255).astype(np.uint8).copy()
    h, w = canvas.shape[:2]
    thick = max(2, int(round(min(h, w) / 220)))
    font_scale = max(0.5, min(h, w) / 700.0)
    if len(res.boxes) > 0:
        box = res.boxes[0]
        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 90), thick)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(canvas, (x1, ty1), (x1 + tw + 8, ty1 + th + 8), (0, 220, 90), -1)
        cv2.putText(canvas, label, (x1 + 4, ty1 + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 2, cv2.LINE_AA)
    return canvas.astype(np.float32) / 255.0


def add_shared_colorbar(fig):
    sm = plt.cm.ScalarMappable(cmap="jet", norm=Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.92, 0.12, 0.015, 0.76])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Normalized Activation", fontsize=8)
    cbar.set_ticks([0.0, 0.5, 1.0])


def save_fig(fig, stem: str):
    pdf_path = os.path.join(BASE, "pdf", f"{stem}.pdf")
    png_path = os.path.join(BASE, "preview", f"{stem}.png")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", pdf_path)


def main():
    models = {name: YOLO(path) for name, path in WEIGHTS.items()}

    cache = {}
    for cls_label, cls_id, img_path in SAMPLES:
        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        cache[cls_label] = {"rgb": img_rgb, "det": {}, "eigen": {}, "grad": {}}
        for mname, m in models.items():
            cache[cls_label]["det"][mname] = draw_detection(img_rgb, m, img_path)
            ecam = compute_eigencam(m, img_bgr)
            gcam = compute_gradcam(m, img_bgr, cls_id)
            cache[cls_label]["eigen"][mname] = overlay_cam(img_rgb, ecam)
            cache[cls_label]["grad"][mname] = overlay_cam(img_rgb, gcam)

    fig, axes = plt.subplots(3, 3, figsize=(7.16, 5.4), gridspec_kw={"wspace": 0.05, "hspace": 0.08})
    cols = ["Detection (YOLO26n)", "EigenCAM", "Grad-CAM"]
    for r, (cls_label, _, _) in enumerate(SAMPLES):
        panels = [
            cache[cls_label]["det"]["YOLO26n"],
            cache[cls_label]["eigen"]["YOLO26n"],
            cache[cls_label]["grad"]["YOLO26n"],
        ]
        for c, panel in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontweight="bold", pad=4)
            if c == 0:
                ax.set_ylabel(cls_label, fontweight="bold", labelpad=5)
    fig.subplots_adjust(right=0.90)
    add_shared_colorbar(fig)
    save_fig(fig, "fig_xai_yolo26n_eigencam_gradcam")

    for mode, title_tag, stem in [
        ("eigen", "EigenCAM", "fig_xai_models_eigencam"),
        ("grad", "Grad-CAM", "fig_xai_models_gradcam"),
    ]:
        fig, axes = plt.subplots(3, 4, figsize=(7.16, 4.3), gridspec_kw={"wspace": 0.05, "hspace": 0.08})
        cols = ["Input (YOLO26n Det.)", f"YOLOv8n ({title_tag})", f"YOLO11n ({title_tag})", f"YOLO26n ({title_tag})"]
        for r, (cls_label, _, _) in enumerate(SAMPLES):
            panels = [
                cache[cls_label]["det"]["YOLO26n"],
                cache[cls_label][mode]["YOLOv8n"],
                cache[cls_label][mode]["YOLO11n"],
                cache[cls_label][mode]["YOLO26n"],
            ]
            for c, panel in enumerate(panels):
                ax = axes[r, c]
                ax.imshow(panel)
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(cols[c], fontweight="bold", pad=4)
                if c == 0:
                    ax.set_ylabel(cls_label, fontweight="bold", labelpad=5)
        fig.subplots_adjust(right=0.90)
        add_shared_colorbar(fig)
        save_fig(fig, stem)


if __name__ == "__main__":
    main()
