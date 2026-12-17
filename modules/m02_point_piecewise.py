"""
Module 2: Hiệu chỉnh quang học & ROI (DocRestore)

Đầu vào : outputs/01_gray.npy, outputs/qa_baseline.json  
Đầu ra  : outputs/02_photo.npy, outputs/02_roi_mask.png   

Ý tưởng: ảnh xám 8-bit chỉ có 256 mức, nên mọi phép biến đổi điểm s = T(r)
đều tính trước một bảng 256 phần tử (LUT) rồi tra bảng: out = lut[img].
"""
import json
import os
import time

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Hằng số: nhãn của Module 1 (phải trùng chữ với diagnose_image trong m01)
# ---------------------------------------------------------------------------
LABEL_DARK = "Quá tối"
LABEL_BRIGHT = "Quá sáng"
LABEL_LOW_CONTRAST = "Tương phản kém"
LABEL_BLUR = "Bị mờ"          # Module 2 không xử lý, để Module 6 (làm nét)
LABEL_OK = "Đạt chuẩn"

# Tham số có thể chỉnh trực tiếp khi vấn đáp (Live Tuning)
GAMMA_DARK = 0.6               # gamma < 1: làm sáng ảnh tối
GAMMA_BRIGHT = 1.5             # gamma > 1: làm tối ảnh chói
P_LOW, P_HIGH = 2, 98          # phân vị cho kéo dãn tương phản (%)

LEVELS = np.arange(256, dtype=np.float64)   # các mức xám r = 0..255


# ---------------------------------------------------------------------------
# 1. Các bảng tra LUT: mỗi hàm trả về mảng uint8 gồm 256 phần tử
# ---------------------------------------------------------------------------
def _to_lut(values):
    """Làm tròn, chặn về [0, 255], ép kiểu uint8."""
    return np.clip(np.round(values), 0, 255).astype(np.uint8)


def lut_negative():
    """Âm bản: s = 255 - r."""
    return _to_lut(255 - LEVELS)


def lut_log(c=None):
    """Logarit: s = c * log(1 + r). Mặc định c = 255 / log(256) để r=255 -> s=255."""
    if c is None:
        c = 255.0 / np.log(256.0)
    return _to_lut(c * np.log1p(LEVELS))


def lut_gamma(gamma):
    """Gamma: s = 255 * (r / 255) ** gamma."""
    return _to_lut(255.0 * (LEVELS / 255.0) ** gamma)


def lut_stretch(a, b):
    """Kéo dãn tương phản: a -> 0, b -> 255, tuyến tính ở giữa, ngoài [a, b] bị cắt."""
    if b <= a:                                   # tránh chia cho 0 (ảnh phẳng)
        return _to_lut(LEVELS)
    return _to_lut((LEVELS - a) / (b - a) * 255.0)


def apply_lut(img, lut):
    """Tra bảng: mỗi pixel r được thay bằng lut[r]. img phải là uint8."""
    return lut[img]


def contrast_stretch(img, p_low=P_LOW, p_high=P_HIGH):
    """Kéo dãn tương phản theo phân vị p_low%..p_high%. Trả về (ảnh mới, a, b)."""
    a, b = np.percentile(img, [p_low, p_high])
    return apply_lut(img, lut_stretch(a, b)), float(a), float(b)


# ---------------------------------------------------------------------------
# 2. Cắt cường độ (intensity-level slicing)
#    Loại 1: vùng [A, B] lên mức cao, phần còn lại về mức thấp (nhị phân).
#    Loại 2: vùng [A, B] lên mức cao, phần còn lại GIỮ NGUYÊN.
#    (Đối chiếu định nghĩa hai loại với giáo trình của lớp.)
# ---------------------------------------------------------------------------
def intensity_slice_1(img, A, B, high=255, low=0):
    inside = (img >= A) & (img <= B)
    return np.where(inside, high, low).astype(np.uint8)


def intensity_slice_2(img, A, B, high=255):
    inside = (img >= A) & (img <= B)
    return np.where(inside, high, img).astype(np.uint8)


# ---------------------------------------------------------------------------
# 3. ROI = vùng chữ/mực (tối hơn nền giấy)
# ---------------------------------------------------------------------------
def otsu_threshold(img):
    """Ngưỡng Otsu tự cài: chọn t làm cực đại phương sai giữa hai lớp (tối / sáng)."""
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)                 # xác suất lớp tối (mức <= t)
    mu = np.cumsum(p * LEVELS)           # trung bình tích lũy
    mu_total = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = (mu_total * omega - mu) ** 2 / (omega * (1.0 - omega))
    sigma_b2 = np.nan_to_num(sigma_b2)
    return int(np.argmax(sigma_b2))


def make_roi_mask(photo, threshold=None):
    """Mặt nạ ROI: 255 tại pixel chữ (mức xám <= threshold), 0 tại nền."""
    if threshold is None:
        threshold = otsu_threshold(photo)
    return intensity_slice_1(photo, 0, threshold), threshold


def roi_ratio(mask):
    """Phần trăm diện tích ROI = số pixel trắng / tổng số pixel * 100."""
    return float(np.count_nonzero(mask) / mask.size * 100.0)


# ---------------------------------------------------------------------------
# 4. Chọn kỹ thuật theo chẩn đoán của Module 1
# ---------------------------------------------------------------------------
def choose_steps(diagnosis):
    """Trả về danh sách bước xử lý theo nhãn chẩn đoán."""
    steps = []
    if LABEL_DARK in diagnosis:
        steps.append(("gamma", GAMMA_DARK))
    if LABEL_BRIGHT in diagnosis:
        steps.append(("gamma", GAMMA_BRIGHT))
    # Kéo dãn khi tương phản kém; cũng dùng làm bước mặc định cho ảnh đạt chuẩn
    # hoặc chỉ bị mờ, vì ảnh tài liệu hầu như luôn hưởng lợi từ việc giãn mức xám.
    if LABEL_LOW_CONTRAST in diagnosis or not steps:
        steps.append(("stretch", (P_LOW, P_HIGH)))
    return steps


def apply_steps(gray, steps):
    """Áp dụng lần lượt các bước (bước sau dùng kết quả bước trước)."""
    photo = gray
    log = []
    for name, param in steps:
        if name == "gamma":
            photo = apply_lut(photo, lut_gamma(param))
            log.append(f"gamma(g={param})")
        elif name == "stretch":
            photo, a, b = contrast_stretch(photo, *param)
            log.append(f"stretch({param[0]}%-{param[1]}%: a={a:.1f}, b={b:.1f})")
    return photo, log


# ---------------------------------------------------------------------------
# 5. Đo tốc độ LUT so với tính trực tiếp (số liệu cho báo cáo)
# ---------------------------------------------------------------------------
def benchmark_lut(img, gamma=0.6, repeat=20):
    t0 = time.perf_counter()
    for _ in range(repeat):
        direct = np.clip(np.round(255.0 * (img / 255.0) ** gamma), 0, 255).astype(np.uint8)
    t_direct = (time.perf_counter() - t0) / repeat

    lut = lut_gamma(gamma)
    t0 = time.perf_counter()
    for _ in range(repeat):
        via_lut = apply_lut(img, lut)
    t_lut = (time.perf_counter() - t0) / repeat

    return t_direct, t_lut, bool(np.array_equal(direct, via_lut))


# ---------------------------------------------------------------------------
# 6. Kiểm chứng hộp trắng trên ma trận nhỏ
# ---------------------------------------------------------------------------
def verify_whitebox():
    sample = np.array([[0, 50, 100, 150],
                       [200, 250, 255, 10],
                       [20, 60, 120, 180],
                       [30, 90, 150, 210]], dtype=np.uint8)
    print("=== KIỂM CHỨNG HỘP TRẮNG MODULE 2 (MA TRẬN 4x4) ===")

    # (a) Âm bản
    assert np.array_equal(apply_lut(sample, lut_negative()), 255 - sample)
    print("Âm bản: LUT khớp 255 - r: OK")

    # (b) Gamma: LUT phải khớp tính từng pixel bằng vòng lặp
    for g in (0.5, 2.0):
        direct = np.empty_like(sample)
        for i in range(sample.shape[0]):
            for j in range(sample.shape[1]):
                direct[i, j] = np.clip(round(255.0 * (sample[i, j] / 255.0) ** g), 0, 255)
        assert np.array_equal(apply_lut(sample, lut_gamma(g)), direct)
        print(f"Gamma g={g}: LUT khớp tính từng pixel: OK")

    # (c) Kéo dãn: ví dụ tính tay, a=50, b=200 -> 50:0, 100:85, 150:170, 200:255
    small = np.array([[50, 100], [150, 200]], dtype=np.uint8)
    out, a, b = contrast_stretch(small, 0, 100)
    assert (a, b) == (50.0, 200.0)
    assert np.array_equal(out, np.array([[0, 85], [170, 255]], dtype=np.uint8))
    print("Kéo dãn [50,200] -> [[0,85],[170,255]]: OK")

    # (d) Cắt cường độ [100, 150]: có 4 pixel nằm trong khoảng (100, 150, 120, 150)
    m1 = intensity_slice_1(sample, 100, 150)
    assert np.count_nonzero(m1) == 4
    m2 = intensity_slice_2(sample, 100, 150)
    outside = ~((sample >= 100) & (sample <= 150))
    assert np.array_equal(m2[outside], sample[outside])
    print("Cắt cường độ loại 1 (4 pixel) và loại 2 (giữ nguyên ngoài vùng): OK")

    # (e) Otsu trên ảnh hai mức 10 / 200: ngưỡng phải nằm giữa hai mức
    two = np.array([[10] * 4 + [200] * 4] * 4, dtype=np.uint8)
    t = otsu_threshold(two)
    assert 10 <= t < 200
    print(f"Otsu trên ảnh hai mức 10/200: t = {t} nằm giữa hai mức: OK")
    print("====================================================\n")


# ---------------------------------------------------------------------------
# 7. Hàm điều phối Module 2
# ---------------------------------------------------------------------------
def run_module_2(gray_path="outputs/01_gray.npy",
                 baseline_path="outputs/qa_baseline.json",
                 output_dir="outputs",
                 roi_threshold=None):
    os.makedirs(output_dir, exist_ok=True)

    gray = np.load(gray_path)
    assert gray.dtype == np.uint8 and gray.ndim == 2, "01_gray.npy phải là uint8 2 chiều"
    with open(baseline_path, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    steps = choose_steps(baseline["diagnosis"])
    photo, log = apply_steps(gray, steps)
    mask, thr = make_roi_mask(photo, roi_threshold)
    ratio = roi_ratio(mask)

    np.save(os.path.join(output_dir, "02_photo.npy"), photo)
    cv2.imwrite(os.path.join(output_dir, "02_photo.png"), photo)
    cv2.imwrite(os.path.join(output_dir, "02_roi_mask.png"), mask)

    report = {
        "diagnosis_in": baseline["diagnosis"],
        "steps": log,
        "roi_threshold": thr,
        "roi_percent": round(ratio, 2),
        "mu_before": baseline["mu"],
        "mu_after": round(float(photo.mean()), 2),
        "var_before": baseline["var"],
        "var_after": round(float(photo.var()), 2),
    }
    with open(os.path.join(output_dir, "02_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    print(f"[Module 2] Chẩn đoán đầu vào: {baseline['diagnosis']}")
    print(f"[Module 2] Đã áp dụng: {log}")
    print(f"[Module 2] ROI: ngưỡng {thr}, chiếm {ratio:.2f}% diện tích")
    return photo, mask, report


if __name__ == "__main__":
    verify_whitebox()
    if os.path.exists("outputs/01_gray.npy") and os.path.exists("outputs/qa_baseline.json"):
        photo, mask, report = run_module_2()
        t_direct, t_lut, same = benchmark_lut(np.load("outputs/01_gray.npy"))
        print(f"Tốc độ gamma: trực tiếp {t_direct*1000:.2f} ms, LUT {t_lut*1000:.2f} ms, "
              f"kết quả giống nhau: {same}")
    else:
        print("Chưa có outputs/01_gray.npy và qa_baseline.json: chạy Module 1 trước.")
