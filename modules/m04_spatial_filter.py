import json
import os
import time
import cv2
import numpy as np


def pad_edge(img, kh, kw):
    """Đệm biên kiểu lặp pixel biên để giữ nguyên kích thước ảnh."""
    ph, pw = kh // 2, kw // 2
    return np.pad(img, ((ph, ph), (pw, pw)), mode="edge")


def conv2d_numpy(img, kernel):
    """Tích chập 2D (tương quan với kernel đối xứng) bằng NumPy - Hộp trắng."""
    img_f = img.astype(np.float64)
    k = kernel.astype(np.float64)
    kh, kw = k.shape
    padded = pad_edge(img_f, kh, kw)
    h, w = img_f.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * padded[i:i + h, j:j + w]
    return out


def conv2d_separable_numpy(img, k_col, k_row):
    """Tích chập phân tách: lọc dọc (m x 1) rồi lọc ngang (1 x n)."""
    img_f = img.astype(np.float64)
    m, n = len(k_col), len(k_row)
    ph, pw = m // 2, n // 2
    h, w = img_f.shape

    # Bước 1: lọc theo cột (m x 1)
    pad_v = np.pad(img_f, ((ph, ph), (0, 0)), mode="edge")
    temp = np.zeros((h, w), dtype=np.float64)
    for i in range(m):
        temp += k_col[i] * pad_v[i:i + h, :]

    # Bước 2: lọc theo hàng (1 x n)
    pad_h = np.pad(temp, ((0, 0), (pw, pw)), mode="edge")
    out = np.zeros((h, w), dtype=np.float64)
    for j in range(n):
        out += k_row[j] * pad_h[:, j:j + w]
    return out


def _to_uint8(arr):
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def mean_kernel_1d(ksize):
    return np.ones(ksize, dtype=np.float64) / ksize


def binomial_kernel_1d(ksize):
    """Hàng tam giác Pascal chuẩn hóa (tổng bằng 1)."""
    row = np.array([1.0], dtype=np.float64)
    for _ in range(ksize - 1):
        row = np.convolve(row, [1.0, 1.0])
    return row / row.sum()


def gaussian_kernel_1d(ksize, sigma=1.0):
    r = ksize // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def median_filter_numpy(img, ksize=3):
    """Lọc trung vị phi tuyến bằng NumPy (Hộp trắng)."""
    padded = pad_edge(img, ksize, ksize)
    h, w = img.shape
    windows = np.lib.stride_tricks.sliding_window_view(padded, (ksize, ksize))
    return np.median(windows.reshape(h, w, -1), axis=2).astype(np.uint8)


def add_salt_pepper_noise(img, amount=0.05, seed=42):
    rng = np.random.default_rng(seed)
    noisy = img.copy()
    mask = rng.random(img.shape)
    noisy[mask < amount / 2] = 0
    noisy[mask > 1.0 - amount / 2] = 255
    return noisy


def add_gaussian_noise(img, sigma=15.0, seed=42):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=img.shape)
    return _to_uint8(img.astype(np.float64) + noise)


def calc_psnr(original, test):
    """PSNR = 10 * log10(255^2 / MSE)."""
    mse = np.mean((original.astype(np.float64) - test.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def apply_all_filters(img, ksize=3, sigma=1.0):
    """Áp dụng 4 bộ lọc không gian và trả về dict tên -> ảnh uint8."""
    k_mean = mean_kernel_1d(ksize)
    k_bino = binomial_kernel_1d(ksize)
    k_gauss = gaussian_kernel_1d(ksize, sigma=sigma)

    return {
        "mean": _to_uint8(conv2d_separable_numpy(img, k_mean, k_mean)),
        "binomial": _to_uint8(conv2d_separable_numpy(img, k_bino, k_bino)),
        "gaussian": _to_uint8(conv2d_separable_numpy(img, k_gauss, k_gauss)),
        "median": median_filter_numpy(img, ksize=ksize),
    }


def benchmark_separability(img, ksize=5, repeat=10):
    """So sánh thời gian tích chập 2D đầy đủ và phân tách (m x 1)*(1 x n)."""
    k1 = binomial_kernel_1d(ksize)
    k2 = np.outer(k1, k1)

    t0 = time.perf_counter()
    for _ in range(repeat):
        full = _to_uint8(conv2d_numpy(img, k2))
    t_full = (time.perf_counter() - t0) / repeat

    t0 = time.perf_counter()
    for _ in range(repeat):
        sep = _to_uint8(conv2d_separable_numpy(img, k1, k1))
    t_sep = (time.perf_counter() - t0) / repeat

    theory_c = (ksize * ksize) / (2.0 * ksize)
    return {
        "ksize": ksize,
        "theoretical_speedup": round(theory_c, 2),
        "t_full_ms": round(t_full * 1000.0, 2),
        "t_sep_ms": round(t_sep * 1000.0, 2),
        "measured_speedup": round(t_full / t_sep, 2) if t_sep > 0 else 0.0,
        "max_diff": int(np.max(np.abs(full.astype(np.int16) - sep.astype(np.int16)))),
    }


def cosine_template_match(img, template):
    """Tương quan chuẩn hóa Cosin: <f, t> / (||f|| * ||t||) bằng NumPy."""
    f = img.astype(np.float64)
    t = template.astype(np.float64)
    th, tw = t.shape
    if th > f.shape[0] or tw > f.shape[1]:
        raise ValueError("Template lớn hơn ảnh cần tìm.")

    t_norm = np.linalg.norm(t)
    if t_norm == 0:
        raise ValueError("Template toàn 0, không tính được tương quan Cosin.")

    H, W = f.shape
    out_h, out_w = H - th + 1, W - tw + 1
    # Tử số <f, t>: tương quan tính qua FFT (nhân với liên hợp phức)
    F = np.fft.rfft2(f)
    T = np.fft.rfft2(t, s=f.shape)
    dot = np.fft.irfft2(F * np.conj(T), s=f.shape)[:out_h, :out_w]
    # Mẫu số ||f|| của từng cửa sổ: dùng ảnh tích phân của f^2
    S = np.pad(np.cumsum(np.cumsum(f ** 2, axis=0), axis=1), ((1, 0), (1, 0)))
    sq_sum = S[th:, tw:] - S[:-th, tw:] - S[th:, :-tw] + S[:-th, :-tw]
    denom = np.sqrt(np.maximum(sq_sum, 0.0)) * t_norm
    score_map = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)

    best_y, best_x = np.unravel_index(np.argmax(score_map), score_map.shape)
    best_score = float(score_map[best_y, best_x])
    return (int(best_x), int(best_y)), best_score, score_map


def cosine_template_match_numpy(img, template):
    """Phiên bản hộp trắng thuần NumPy để kiểm chứng trên ma trận nhỏ."""
    f = img.astype(np.float64)
    t = template.astype(np.float64)
    th, tw = t.shape
    t_norm = np.linalg.norm(t)
    scores = np.zeros((f.shape[0] - th + 1, f.shape[1] - tw + 1), dtype=np.float64)
    for y in range(scores.shape[0]):
        for x in range(scores.shape[1]):
            patch = f[y:y + th, x:x + tw]
            denom = np.linalg.norm(patch) * t_norm
            scores[y, x] = np.sum(patch * t) / denom if denom > 0 else 0.0
    best_y, best_x = np.unravel_index(np.argmax(scores), scores.shape)
    return (int(best_x), int(best_y)), float(scores[best_y, best_x]), scores


def verify_whitebox():
    """Kiểm chứng hộp trắng trên ma trận ví dụ nhỏ."""
    sample = np.array([
        [10, 20, 30, 40, 50],
        [15, 25, 35, 45, 55],
        [20, 30, 250, 50, 60],
        [25, 35, 45, 55, 65],
        [30, 40, 50, 60, 70],
    ], dtype=np.uint8)

    # 1. Phân tách mặt nạ khớp tích chập 2D đầy đủ
    k1 = binomial_kernel_1d(3)
    assert np.allclose(k1, [0.25, 0.5, 0.25])
    full = conv2d_numpy(sample, np.outer(k1, k1))
    sep = conv2d_separable_numpy(sample, k1, k1)
    assert np.allclose(full, sep, atol=1e-9)

    # 2. Lọc trung vị loại bỏ điểm nhiễu cực đoan 250 tại (2, 2)
    med = median_filter_numpy(sample, ksize=3)
    assert med[2, 2] < 100

    # 3. PSNR giữa hai ảnh giống hệt là inf
    assert calc_psnr(sample, sample) == float("inf")

    # 4. Tương quan Cosin thuần NumPy khớp bản FFT
    tpl = sample[1:4, 1:4]
    pos_np, score_np, map_np = cosine_template_match_numpy(sample, tpl)
    pos_cv, score_cv, map_cv = cosine_template_match(sample, tpl)
    assert pos_np == (1, 1) and pos_cv == (1, 1)
    assert np.isclose(score_np, 1.0, atol=1e-6)
    assert np.allclose(map_np, map_cv, atol=1e-5)

    print("=== KIỂM CHỨNG HỘP TRẮNG MODULE 4 (MA TRẬN 5x5) ===")
    print("Phân tách mặt nạ nhị thức [1,2,1]/4 khớp 2D đầy đủ: OK")
    print(f"Lọc trung vị khử điểm nhiễu 250 -> {int(med[2, 2])}: OK")
    print(f"Tương quan Cosin tìm đúng ({pos_np[0]}, {pos_np[1]}), score={score_np:.4f}: OK")
    print("=====================================================\n")


def run_module_4(input_path="outputs/03_norm_local.npy",
                 template_path="data/template.png",
                 output_dir="outputs",
                 ksize=3,
                 sigma=1.0,
                 clean_filter="median"):
    os.makedirs(output_dir, exist_ok=True)
    img = np.load(input_path)

    # 1. Giả lập nhiễu & lập bảng PSNR giữa 4 bộ lọc
    sp_noisy = add_salt_pepper_noise(img, amount=0.05)
    gn_noisy = add_gaussian_noise(img, sigma=15.0)

    sp_results = apply_all_filters(sp_noisy, ksize=ksize, sigma=sigma)
    gn_results = apply_all_filters(gn_noisy, ksize=ksize, sigma=sigma)

    psnr_table = {
        "salt_pepper": {
            "noisy": round(calc_psnr(img, sp_noisy), 2),
            **{name: round(calc_psnr(img, out), 2) for name, out in sp_results.items()},
        },
        "gaussian": {
            "noisy": round(calc_psnr(img, gn_noisy), 2),
            **{name: round(calc_psnr(img, out), 2) for name, out in gn_results.items()},
        },
    }

    # 2. Lọc ảnh sạch thật để chuyển sang Module 5
    clean_outputs = apply_all_filters(img, ksize=ksize, sigma=sigma)
    if clean_filter not in clean_outputs:
        raise ValueError(f"clean_filter không hợp lệ: {clean_filter}")
    spatial_clean = clean_outputs[clean_filter]

    # 3. Chứng minh hiệu quả tăng tốc phân tách mặt nạ
    sep_bench = benchmark_separability(img, ksize=ksize, repeat=5)

    # 4. Định vị template bằng tương quan Cosin
    used_temp_tpl = False
    if os.path.exists(template_path):
        tpl = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
    else:
        print(f"[Cảnh báo] Không tìm thấy {template_path}, tạm cắt vùng giữa ảnh để kiểm chứng.")
        h, w = img.shape
        th, tw = max(32, h // 10), max(32, w // 6)
        cy, cx = h // 2, w // 2
        tpl = spatial_clean[cy - th // 2:cy + th // 2, cx - tw // 2:cx + tw // 2]
        used_temp_tpl = True

    (x, y), score, _ = cosine_template_match(spatial_clean, tpl)

    # Vẽ khung vị trí khớp để quan sát bằng mắt
    vis = cv2.cvtColor(spatial_clean, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, (x, y), (x + tpl.shape[1], y + tpl.shape[0]), (0, 0, 255), 2)
    cv2.putText(vis, f"({x},{y}) {score:.3f}", (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Lưu Output Artifacts đúng yêu cầu đề cương
    np.save(os.path.join(output_dir, "04_spatial_clean.npy"), spatial_clean)
    cv2.imwrite(os.path.join(output_dir, "04_spatial_clean.png"), spatial_clean)
    cv2.imwrite(os.path.join(output_dir, "04_match_vis.png"), vis)

    report = {
        "clean_filter": clean_filter,
        "ksize": ksize,
        "sigma": sigma,
        "template_pos": {"x": x, "y": y, "w": int(tpl.shape[1]), "h": int(tpl.shape[0])},
        "cosine_score": round(score, 4),
        "used_temp_template": used_temp_tpl,
        "psnr_db": psnr_table,
        "separability": sep_bench,
    }
    with open(os.path.join(output_dir, "04_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    print(f"[Module 4] Hoàn tất! Bộ lọc đầu ra: {clean_filter} (ksize={ksize})")
    print(f" - PSNR muối tiêu (dB): {psnr_table['salt_pepper']}")
    print(f" - PSNR Gaussian  (dB): {psnr_table['gaussian']}")
    print(f" - Phân tách {ksize}x{ksize}: lý thuyết C={sep_bench['theoretical_speedup']}x | "
          f"thực tế {sep_bench['measured_speedup']}x ({sep_bench['t_full_ms']} ms -> {sep_bench['t_sep_ms']} ms)")
    print(f" - Tọa độ mẫu Cosin: ({x}, {y}), score={score:.4f}")
    return spatial_clean, (x, y), report


if __name__ == "__main__":
    verify_whitebox()
    if os.path.exists("outputs/03_norm_local.npy"):
        run_module_4()