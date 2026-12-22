import cv2
import numpy as np
import json
import os
import time

try:
    from modules.m01_quality import calc_metrics_numpy, diagnose_image
except ImportError:
    from m01_quality import calc_metrics_numpy, diagnose_image

# Nhãn chẩn đoán của Module 1 (phải trùng chữ với diagnose_image)
LABEL_DARK = "Quá tối"
LABEL_BRIGHT = "Quá sáng"
LABEL_LOW_CONTRAST = "Tương phản kém"

# Tham số chỉnh trực tiếp khi vấn đáp
GAMMA_DARK = 0.6
GAMMA_BRIGHT = 1.5
P_LOW, P_HIGH = 2, 98

LEVELS = np.arange(256, dtype=np.float64)


def _to_lut(values):
    return np.clip(np.round(values), 0, 255).astype(np.uint8)

def lut_negative():
    """Âm bản: s = 255 - r."""
    return _to_lut(255 - LEVELS)

def lut_log(c=None):
    """Logarit: s = c * log(1 + r), mặc định c = 255 / log(256)."""
    if c is None:
        c = 255.0 / np.log(256.0)
    return _to_lut(c * np.log1p(LEVELS))

def lut_gamma(gamma):
    """Gamma: s = 255 * (r / 255) ** gamma."""
    return _to_lut(255.0 * (LEVELS / 255.0) ** gamma)

def lut_stretch(a, b):
    """Kéo dãn tương phản: a -> 0, b -> 255, ngoài [a, b] bị cắt."""
    if b <= a:
        return _to_lut(LEVELS)
    return _to_lut((LEVELS - a) / (b - a) * 255.0)

def apply_lut(img, lut):
    """Tra bảng LUT cho toàn bộ ảnh uint8."""
    return lut[img]

def contrast_stretch(img, p_low=P_LOW, p_high=P_HIGH):
    """Kéo dãn tương phản theo phân vị. Trả về (ảnh, a, b)."""
    a, b = np.percentile(img, [p_low, p_high])
    return apply_lut(img, lut_stretch(a, b)), float(a), float(b)

def intensity_slice_1(img, A, B, high=255, low=0):
    """Cắt cường độ loại 1: trong [A, B] lên mức cao, còn lại về mức thấp."""
    inside = (img >= A) & (img <= B)
    return np.where(inside, high, low).astype(np.uint8)

def intensity_slice_2(img, A, B, high=255):
    """Cắt cường độ loại 2: trong [A, B] lên mức cao, còn lại giữ nguyên."""
    inside = (img >= A) & (img <= B)
    return np.where(inside, high, img).astype(np.uint8)

def otsu_threshold(img):
    """Ngưỡng Otsu: chọn t làm cực đại phương sai giữa hai lớp."""
    hist = np.bincount(img.flatten(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * LEVELS)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = (mu[-1] * omega - mu) ** 2 / (omega * (1.0 - omega))
    return int(np.argmax(np.nan_to_num(sigma_b2)))

def make_roi_mask(photo, threshold=None):
    """Mặt nạ ROI: 255 tại pixel chữ (mức xám <= ngưỡng), 0 tại nền giấy."""
    if threshold is None:
        threshold = otsu_threshold(photo)
    return intensity_slice_1(photo, 0, threshold), threshold

def roi_ratio(mask):
    """Tỷ lệ phần trăm diện tích ROI."""
    return float(np.count_nonzero(mask) / mask.size * 100.0)

def choose_steps(diagnosis):
    """Chọn bước xử lý theo nhãn. Nhãn 'Bị mờ' để Module 6 xử lý."""
    steps = []
    if LABEL_DARK in diagnosis:
        steps.append(("gamma", GAMMA_DARK))
    if LABEL_BRIGHT in diagnosis:
        steps.append(("gamma", GAMMA_BRIGHT))
    if LABEL_LOW_CONTRAST in diagnosis or not steps:
        steps.append(("stretch", (P_LOW, P_HIGH)))
    return steps

def apply_steps(gray, steps):
    """Áp dụng lần lượt các bước, trả về (ảnh, danh sách mô tả bước)."""
    photo, log = gray, []
    for name, param in steps:
        if name == "gamma":
            photo = apply_lut(photo, lut_gamma(param))
            log.append(f"gamma(g={param})")
        else:
            photo, a, b = contrast_stretch(photo, *param)
            log.append(f"stretch({param[0]}-{param[1]}%, a={a:.1f}, b={b:.1f})")
    return photo, log

def benchmark_lut(img, gamma=GAMMA_DARK, repeat=20):
    """Đo thời gian gamma tính trực tiếp so với tra LUT."""
    t0 = time.perf_counter()
    for _ in range(repeat):
        direct = _to_lut(255.0 * (img / 255.0) ** gamma)
    t_direct = (time.perf_counter() - t0) / repeat

    lut = lut_gamma(gamma)
    t0 = time.perf_counter()
    for _ in range(repeat):
        via_lut = apply_lut(img, lut)
    t_lut = (time.perf_counter() - t0) / repeat
    return t_direct, t_lut, bool(np.array_equal(direct, via_lut))

def verify_whitebox():
    """Kiểm chứng các hàm NumPy trên ma trận ví dụ nhỏ."""
    sample = np.array([
        [0, 50, 100, 150],
        [200, 250, 255, 10],
        [20, 60, 120, 180],
        [30, 90, 150, 210]
    ], dtype=np.uint8)

    assert np.array_equal(apply_lut(sample, lut_negative()), 255 - sample)

    for g in (0.5, 2.0):
        direct = np.empty_like(sample)
        for i in range(4):
            for j in range(4):
                direct[i, j] = np.clip(round(255.0 * (sample[i, j] / 255.0) ** g), 0, 255)
        assert np.array_equal(apply_lut(sample, lut_gamma(g)), direct)

    small = np.array([[50, 100], [150, 200]], dtype=np.uint8)
    out, a, b = contrast_stretch(small, 0, 100)
    assert (a, b) == (50.0, 200.0)
    assert np.array_equal(out, np.array([[0, 85], [170, 255]], dtype=np.uint8))

    mask1 = intensity_slice_1(sample, 100, 150)
    mask2 = intensity_slice_2(sample, 100, 150)
    outside = ~((sample >= 100) & (sample <= 150))
    assert np.count_nonzero(mask1) == 4
    assert np.array_equal(mask2[outside], sample[outside])

    two_levels = np.array([[10] * 4 + [200] * 4] * 4, dtype=np.uint8)
    assert 10 <= otsu_threshold(two_levels) < 200

    print("=== KIỂM CHỨNG HỘP TRẮNG MODULE 2 (MA TRẬN NHỎ) ===")
    print("Âm bản, Gamma (LUT = tính từng pixel): OK")
    print(f"Kéo dãn [50,100,150,200] -> {out.flatten().tolist()} (kỳ vọng [0, 85, 170, 255]): OK")
    print(f"Cắt cường độ [100,150]: loại 1 có {np.count_nonzero(mask1)} pixel (kỳ vọng 4), loại 2 giữ nguyên phần ngoài: OK")
    print("Otsu trên ảnh hai mức 10/200: ngưỡng nằm giữa hai mức: OK")
    print("====================================================\n")

def run_module_2(gray_path="outputs/01_gray.npy",
                 baseline_path="outputs/qa_baseline.json",
                 output_dir="outputs",
                 roi_threshold=None):
    os.makedirs(output_dir, exist_ok=True)
    gray = np.load(gray_path)
    with open(baseline_path, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    steps = choose_steps(baseline["diagnosis"])
    photo, log = apply_steps(gray, steps)
    mask, threshold = make_roi_mask(photo, roi_threshold)
    ratio = roi_ratio(mask)

    after = calc_metrics_numpy(photo)
    after["diagnosis"] = diagnose_image(after)

    # Lưu Output Artifacts đúng yêu cầu đề cương
    np.save(os.path.join(output_dir, "02_photo.npy"), photo)
    cv2.imwrite(os.path.join(output_dir, "02_photo.png"), photo)
    cv2.imwrite(os.path.join(output_dir, "02_roi_mask.png"), mask)
    report = {
        "steps": log,
        "roi_threshold": threshold,
        "roi_percent": round(ratio, 2),
        "before": baseline,
        "after": after
    }
    with open(os.path.join(output_dir, "02_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    print(f"[Module 2] Hoàn tất! Đã áp dụng: {log}")
    print(f"ROI: ngưỡng {threshold}, chiếm {ratio:.2f}% diện tích")
    print(f"Trước: {baseline}")
    print(f"Sau  : {after}")
    return photo, mask, report

if __name__ == "__main__":
    verify_whitebox()
    if os.path.exists("outputs/01_gray.npy") and os.path.exists("outputs/qa_baseline.json"):
        run_module_2()
        t_direct, t_lut, same = benchmark_lut(np.load("outputs/01_gray.npy"))
        print(f"Gamma: trực tiếp {t_direct*1000:.2f} ms | LUT {t_lut*1000:.2f} ms | giống nhau: {same}")