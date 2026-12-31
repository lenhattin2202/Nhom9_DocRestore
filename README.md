# 📄 DocRestore — Hệ Thống Phục Chế & Số Hóa Tài Liệu Mờ

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/Core-NumPy%20White--Box-013243?logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/Library-OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/Tiến%20độ-6%2F7%20Modules-success)

> **Đồ án môn học:** Xử lý Ảnh số (Digital Image Processing) — **Đề tài 6: DocRestore**  
> **Nguyên tắc thiết kế:** Tích lũy dữ liệu tuần tự (*Pipeline*) & Lập trình **Hộp trắng (*White-Box*)** tự xây dựng công thức toán học bằng NumPy thuần trước khi đối chiếu với thư viện.

---

## 📌 1. Tổng Quan & Kiến Trúc Pipeline

Hệ thống tiếp nhận ảnh chụp hóa đơn, biên lai hoặc tài liệu cũ bị lỗi (thiếu sáng, bóng đè không đều, nhiễu hạt, mờ nét chữ) và phục chế qua **7 giai đoạn xử lý nối tiếp**:

```text
[Ảnh gốc raw/] 
   │
   ▼ (M1: Chẩn đoán 4 chỉ số QA)
01_gray.npy ──► [M2: Hiệu chỉnh Gamma (LUT) & Tách ROI] ──► 02_photo.npy + 02_roi_mask.png
                                                                 │
   ┌─────────────────────────────────────────────────────────────┘
   ▼ (M3: Cân bằng CDF, Histogram Matching & CLAHE khử bóng)
03_norm_local.npy ──► [M4: Lọc Trung vị 3x3 & Định vị NCC] ──► 04_spatial_clean.npy
                                                                 │
   ┌─────────────────────────────────────────────────────────────┘
   ▼ (M5: Biến đổi Fourier 2D & Lọc Butterworth bậc n=2)
05_freq_clean.npy ──► [M6: Làm nét Laplacian & Dò biên Canny] ──► 06_sharpened.npy + 06_edges.png
                                                                 │
   ┌─────────────────────────────────────────────────────────────┘
   ▼ (M7: Nén không mất mát RLE & Huffman/LZW)
07_archive.bin (Kiểm chứng giải nén toàn vẹn 100%)
