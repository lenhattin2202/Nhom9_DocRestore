import cv2
import numpy as np
import os

def compute_histogram_and_cdf(img):
    """Tự tính Histogram và hàm phân phối tích lũy CDF bằng NumPy (Hộp trắng)."""
    hist = np.bincount(img.flatten(), minlength=256)
    pdf = hist / hist.sum()
    cdf = np.cumsum(pdf)
    return hist, cdf

def histogram_equalization_numpy(img):
    """1. Cân bằng Histogram toàn cục từ CDF bằng NumPy."""
    _, cdf = compute_histogram_and_cdf(img)
    # Ánh xạ mức xám mới: s_k = round((L - 1) * CDF(r_k))
    lut = np.round(cdf * 255.0).astype(np.uint8)
    return lut[img]

def histogram_matching_numpy(source, reference):
    """2. Khớp Histogram (Matching) của ảnh source theo ảnh chuẩn reference."""
    _, cdf_src = compute_histogram_and_cdf(source)
    _, cdf_ref = compute_histogram_and_cdf(reference)
    
    # Với mỗi mức xám của source, tìm mức xám bên reference có CDF gần nhất
    lut = np.zeros(256, dtype=np.uint8)
    for r in range(256):
        diff = np.abs(cdf_ref - cdf_src[r])
        lut[r] = np.argmin(diff)
    return lut[source]

def local_histogram_equalization_numpy(img, grid_size=(8, 8)):
    """3. Xử lý Histogram cục bộ (chia lưới ô và cân bằng từng ô)."""
    h, w = img.shape
    gh, gw = grid_size
    tile_h = h // gh
    tile_w = w // gw
    out = img.copy()
    
    for i in range(gh):
        for j in range(gw):
            y1 = i * tile_h
            y2 = (i + 1) * tile_h if i < gh - 1 else h
            x1 = j * tile_w
            x2 = (j + 1) * tile_w if j < gw - 1 else w
            
            tile = img[y1:y2, x1:x2]
            out[y1:y2, x1:x2] = histogram_equalization_numpy(tile)
    return out

def clahe_enhance(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    """So sánh với CLAHE của OpenCV (giúp khử bóng đè mượt, không bị đường nối ô)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(img)

def verify_whitebox():
    """Kiểm chứng hàm cân bằng Histogram bằng NumPy trên ma trận nhỏ 4x4."""
    sample = np.array([
        [0, 0, 1, 1],
        [1, 2, 2, 2],
        [2, 3, 3, 4],
        [4, 4, 5, 5]
    ], dtype=np.uint8)
    
    hist, cdf = compute_histogram_and_cdf(sample)
    eq = histogram_equalization_numpy(sample)
    
    print("=== KIỂM CHỨNG HỘP TRẮNG MODULE 3 (MA TRẬN 4x4) ===")
    print(f"Tổng pixel: {hist.sum()} | CDF tại mức xám 5: {cdf[5]:.2f} (Kỳ vọng: 1.00)")
    print(f"Ảnh gốc [0,0]={sample[0,0]} -> Sau cân bằng: {eq[0,0]}")
    print(f"Ảnh gốc [3,3]={sample[3,3]} -> Sau cân bằng: {eq[3,3]} (Kỳ vọng: 255)")
    print("=====================================================\n")

def run_module_3(photo_path="outputs/02_photo.npy",
                 ref_path="data/golden_ref.png",
                 output_dir="outputs",
                 clip_limit=2.0,
                 grid_size=(8, 8)):
    os.makedirs(output_dir, exist_ok=True)
    photo = np.load(photo_path)
    
    # 1. Cân bằng Histogram toàn cục
    he_global = histogram_equalization_numpy(photo)
    
    # 2. Histogram Matching với golden_ref.png
    if os.path.exists(ref_path):
        ref_img = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
        matched = histogram_matching_numpy(photo, ref_img)
    else:
        print(f"[Cảnh báo] Không tìm thấy {ref_path}, tạm dùng ảnh photo làm matched.")
        matched = photo.copy()
        
    # 3. Histogram cục bộ (tự code NumPy) & CLAHE (OpenCV)
    local_he = local_histogram_equalization_numpy(photo, grid_size=grid_size)
    norm_local = clahe_enhance(matched, clip_limit=clip_limit, tile_grid_size=grid_size)
    
    # Lưu Output Artifacts đúng yêu cầu đề cương
    np.save(os.path.join(output_dir, "03_norm_local.npy"), norm_local)
    cv2.imwrite(os.path.join(output_dir, "03_norm_local.png"), norm_local)
    cv2.imwrite(os.path.join(output_dir, "03_he_global.png"), he_global)
    cv2.imwrite(os.path.join(output_dir, "03_matched.png"), matched)
    cv2.imwrite(os.path.join(output_dir, "03_local_he_numpy.png"), local_he)
    
    print("[Module 3] Hoàn tất!")
    print(f" - Đã lưu 03_norm_local.npy (CLAHE clip_limit={clip_limit}, grid={grid_size})")
    return norm_local, he_global, matched, local_he

if __name__ == "__main__":
    verify_whitebox()
    if os.path.exists("outputs/02_photo.npy"):
        run_module_3()
