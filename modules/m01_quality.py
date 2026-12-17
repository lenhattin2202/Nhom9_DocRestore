import cv2
import numpy as np
import json
import os

def rgb_to_gray_numpy(img_bgr):
    """Tự chuyển ảnh màu BGR sang ảnh xám 8-bit bằng NumPy (Hộp trắng)."""
    b = img_bgr[:, :, 0].astype(np.float64)
    g = img_bgr[:, :, 1].astype(np.float64)
    r = img_bgr[:, :, 2].astype(np.float64)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)

def calc_metrics_numpy(gray_img):
    """Tự tính 4 chỉ số chất lượng ảnh: mu, var, entropy (E), sharpness (G)."""
    img_f = gray_img.astype(np.float64)
    
    # 1. Độ sáng trung bình (mu)
    mu = np.mean(img_f)
    
    # 2. Phương sai (sigma^2) - đo độ tương phản
    var = np.mean((img_f - mu) ** 2)
    
    # 3. Entropy (E) - đo lượng thông tin mức xám
    hist = np.bincount(gray_img.flatten(), minlength=256)
    p = hist / hist.sum()
    p_nonzero = p[p > 0]
    entropy = -np.sum(p_nonzero * np.log2(p_nonzero))
    
    # 4. Độ sắc nét (G) - trung bình độ lớn gradient ngang/dọc
    gx = np.diff(img_f, axis=1, append=img_f[:, -1:])
    gy = np.diff(img_f, axis=0, append=img_f[-1:, :])
    sharpness = np.mean(np.sqrt(gx**2 + gy**2))
    
    return {
        "mu": round(float(mu), 2),
        "var": round(float(var), 2),
        "entropy": round(float(entropy), 4),
        "sharpness": round(float(sharpness), 2)
    }

def diagnose_image(metrics):
    """Tự động gán nhãn tình trạng ảnh đầu vào dựa trên ngưỡng."""
    labels = []
    if metrics["mu"] < 85:
        labels.append("Quá tối")
    elif metrics["mu"] > 170:
        labels.append("Quá sáng")
    if metrics["var"] < 500:
        labels.append("Tương phản kém")
    if metrics["sharpness"] < 10:
        labels.append("Bị mờ")
    if not labels:
        labels.append("Đạt chuẩn")
    return labels

def verify_whitebox():
    """Kiểm chứng hàm NumPy trên ma trận ví dụ nhỏ 4x4."""
    sample = np.array([
        [10, 10, 200, 200],
        [10, 10, 200, 200],
        [10, 10, 200, 200],
        [10, 10, 200, 200]
    ], dtype=np.uint8)
    res = calc_metrics_numpy(sample)
    print("=== KIỂM CHỨNG HỘP TRẮNG (MA TRẬN 4x4) ===")
    print(f"Kỳ vọng mu = 105.0  | Thực tế: {res['mu']}")
    print(f"Kỳ vọng E  = 1.0    | Thực tế: {res['entropy']}")
    print(f"Var: {res['var']}   | Sharpness G: {res['sharpness']}")
    print("==========================================\n")

def run_module_1(input_path, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    img_bgr = cv2.imread(input_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Không tìm thấy ảnh tại: {input_path}")
    
    # Chuyển sang ảnh xám & tính toán
    gray = rgb_to_gray_numpy(img_bgr)
    metrics = calc_metrics_numpy(gray)
    metrics["diagnosis"] = diagnose_image(metrics)
    
    # Lưu Output Artifacts đúng yêu cầu đề cương
    np.save(os.path.join(output_dir, "01_gray.npy"), gray)
    cv2.imwrite(os.path.join(output_dir, "01_gray.png"), gray)
    with open(os.path.join(output_dir, "qa_baseline.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)
        
    print(f"[Module 1] Hoàn tất! Chẩn đoán: {metrics['diagnosis']}")
    print(f"Chỉ số Baseline: {metrics}")
    return gray, metrics

if __name__ == "__main__":
    verify_whitebox()
    # Thay bằng đường dẫn ảnh thật khi bạn đã upload ảnh lên data/raw/
    # run_module_1("data/raw/img1_shadow.jpg")
