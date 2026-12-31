import json
import os
import sys
import cv2
import numpy as np
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from modules.m01_quality import calc_metrics_numpy
from modules.m02_point_piecewise import otsu_threshold
from modules.m04_spatial_filter import conv2d_numpy, gaussian_kernel_1d, conv2d_separable_numpy

C_SHARP = 0.5            # do manh lam net
T_LOW, T_HIGH = 50, 100  # nguong Canny

LAPLACE = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
ROBERTS = (np.array([[1, 0], [0, -1]]), np.array([[0, 1], [-1, 0]]))


def sharpen_laplacian(img, c=C_SHARP):
    """g = f - c * Laplacian(f)."""
    g = img.astype(float) - c * conv2d_numpy(img, LAPLACE)
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)


def kirsch_kernels():
    """8 huong: xoay vong 8 o bien cua mat na."""
    ring = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    base = [5, 5, 5, -3, -3, -3, -3, -3]
    out = []
    for r in range(8):
        k = np.zeros((3, 3))
        for i, (y, x) in enumerate(ring):
            k[y, x] = base[(i - r) % 8]
        out.append(k)
    return out


def magnitude(img, name):
    """Do lon bien (float) theo toan tu."""
    if name == "kirsch":
        return np.max([conv2d_numpy(img, k) for k in kirsch_kernels()], axis=0)
    if name == "laplace":
        return np.abs(conv2d_numpy(img, LAPLACE))
    kx, ky = {"roberts": ROBERTS, "sobel": (SOBEL_X, SOBEL_X.T),
              "prewitt": (PREWITT_X, PREWITT_X.T)}[name]
    return np.hypot(conv2d_numpy(img, kx), conv2d_numpy(img, ky))


def canny_numpy(img, low=T_LOW, high=T_HIGH, sigma=1.0):
    """Gaussian -> Sobel -> triet tieu khong cuc dai -> nguong kep -> noi bien."""
    k = gaussian_kernel_1d(5, sigma)
    f = conv2d_separable_numpy(img, k, k)
    gx, gy = conv2d_numpy(f, SOBEL_X), conv2d_numpy(f, SOBEL_X.T)
    mag = np.hypot(gx, gy)
    angle = (np.rad2deg(np.arctan2(gy, gx)) + 180) % 180
    sector = ((angle + 22.5) // 45).astype(int) % 4
    p = np.pad(mag, 1)
    H, W = mag.shape
    keep = np.zeros(mag.shape, bool)
    for s, (dy, dx) in enumerate([(0, 1), (1, 1), (1, 0), (1, -1)]):
        a = p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        b = p[1 - dy:1 - dy + H, 1 - dx:1 - dx + W]
        keep |= (sector == s) & (mag > a) & (mag >= b)
    thin = np.where(keep, mag, 0)
    labels, _ = ndimage.label(thin >= low, structure=np.ones((3, 3)))
    strong = np.unique(labels[thin >= high])
    return (np.isin(labels, strong[strong > 0]) * 255).astype(np.uint8)


def edge_map(img, name):
    if name == "canny":
        return canny_numpy(img)
    m = magnitude(img, name)
    m8 = np.rint(255 * m / max(m.max(), 1e-12)).astype(np.uint8)
    return ((m8 > otsu_threshold(m8)) * 255).astype(np.uint8)


def verify_whitebox():
    step = np.array([[10, 10, 200, 200]] * 4, np.uint8)
    assert conv2d_numpy(step, LAPLACE)[1, 1] == 190
    assert magnitude(step, "sobel")[1, 1] == 760
    assert magnitude(step, "prewitt")[1, 1] == 570
    assert len(kirsch_kernels()) == 8 and all(k.sum() == 0 for k in kirsch_kernels())
    assert canny_numpy(np.full((8, 8), 90, np.uint8)).sum() == 0
    print("Module 6: kiem chung OK")


def run_module_6(input_path="outputs/05_freq_clean.npy", output_dir="outputs",
                 c=C_SHARP, chosen="canny"):
    os.makedirs(output_dir, exist_ok=True)
    img = np.load(input_path)
    sharp = sharpen_laplacian(img, c)
    np.save(os.path.join(output_dir, "06_sharpened.npy"), sharp)
    cv2.imwrite(os.path.join(output_dir, "06_sharpened.png"), sharp)

    stats = {}
    for name in ("roberts", "sobel", "prewitt", "kirsch", "laplace", "canny"):
        e = edge_map(img, name)
        cv2.imwrite(os.path.join(output_dir, f"06_edges_{name}.png"), e)
        _, count = ndimage.label(e, structure=np.ones((3, 3)))
        stats[name] = {"edge_percent": round(float((e > 0).mean() * 100), 2),
                       "components": int(count)}
        if name == chosen:
            cv2.imwrite(os.path.join(output_dir, "06_edges.png"), e)

    # Vung mau (x, y) do Module 4 dinh vi
    rep = os.path.join(output_dir, "04_report.json")
    if os.path.exists(rep):
        with open(rep, encoding="utf-8") as f:
            t = json.load(f)["template_pos"]
        cv2.imwrite(os.path.join(output_dir, "06_match_region.png"),
                    sharp[t["y"]:t["y"] + t["h"], t["x"]:t["x"] + t["w"]])

    report = {"G_before": calc_metrics_numpy(img)["sharpness"],
              "G_after": calc_metrics_numpy(sharp)["sharpness"], "operators": stats}
    with open(os.path.join(output_dir, "06_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
    print("[Module 6]", report)
    return sharp


if __name__ == "__main__":
    verify_whitebox()
    run_module_6()
