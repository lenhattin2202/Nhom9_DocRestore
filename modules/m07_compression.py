import os
import json
import heapq
import pickle
import numpy as np
import cv2


# ==============================================================================
# PHẦN 1: THUẬT TOÁN HỘP TRẮNG (TỰ VIẾT BẰNG PYTHON / NUMPY THUẦN)
# ==============================================================================

def rle_encode(binary_img: np.ndarray):
    """
    Nén RLE (Run-Length Encoding) cho ảnh nhị phân (0 và 255 hoặc 0 và 1).
    Trả về: (shape, danh sách các cặp (giá_trị, số_lần_lặp))
    """
    shape = binary_img.shape
    flat = binary_img.flatten()
    if flat.size == 0:
        return shape, []

    encoded = []
    current_val = int(flat[0])
    count = 1

    for val in flat[1:]:
        val = int(val)
        if val == current_val:
            count += 1
        else:
            encoded.append((current_val, count))
            current_val = val
            count = 1
    encoded.append((current_val, count))
    return shape, encoded


def rle_decode(shape, encoded):
    """Giải nén RLE khôi phục lại mảng 2D gốc."""
    flat = []
    for val, count in encoded:
        flat.extend([val] * count)
    return np.array(flat, dtype=np.uint8).reshape(shape)


class _HuffmanNode:
    def __init__(self, symbol=None, freq=0, left=None, right=None):
        self.symbol = symbol
        self.freq = freq
        self.left = left
        self.right = right

    def __lt__(self, other):
        return self.freq < other.freq


def huffman_encode(gray_img: np.ndarray):
    """
    Nén Huffman không mất mát cho ảnh xám 8-bit.
    Trả về: (shape, bảng_mã_dict, chuỗi_bit_đã_nén)
    """
    shape = gray_img.shape
    flat = gray_img.flatten().tolist()
    if not flat:
        return shape, {}, ""

    # 1. Thống kê tần suất xuất hiện mức xám
    freq_map = {}
    for px in flat:
        freq_map[px] = freq_map.get(px, 0) + 1

    # 2. Xây dựng cây Huffman bằng hàng đợi ưu tiên (Min-Heap)
    heap = [_HuffmanNode(symbol=sym, freq=fr) for sym, fr in freq_map.items()]
    heapq.heapify(heap)

    if len(heap) == 1:
        only_node = heapq.heappop(heap)
        codes = {only_node.symbol: "0"}
    else:
        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            merged = _HuffmanNode(freq=left.freq + right.freq, left=left, right=right)
            heapq.heappush(heap, merged)

        root = heap[0]
        codes = {}

        def _build_codes(node, prefix):
            if node is None:
                return
            if node.symbol is not None:
                codes[node.symbol] = prefix
                return
            _build_codes(node.left, prefix + "0")
            _build_codes(node.right, prefix + "1")

        _build_codes(root, "")

    # 3. Mã hóa toàn bộ ảnh thành chuỗi bit
    bitstring = "".join(codes[px] for px in flat)
    return shape, codes, bitstring


def huffman_decode(shape, codes, bitstring):
    """Giải nén chuỗi bit Huffman khôi phục lại ảnh xám 8-bit."""
    if not bitstring:
        return np.zeros(shape, dtype=np.uint8)

    reverse_codes = {code: sym for sym, code in codes.items()}
    decoded = []
    buffer = ""

    for bit in bitstring:
        buffer += bit
        if buffer in reverse_codes:
            decoded.append(reverse_codes[buffer])
            buffer = ""

    return np.array(decoded, dtype=np.uint8).reshape(shape)


def verify_whitebox():
    """Hàm kiểm chứng Hộp trắng trên ma trận nhỏ 4x4 trước khi chạy ảnh thật."""
    print("=== KIỂM CHỨNG HỘP TRẮNG MODULE 7 (MA TRẬN 4x4) ===")
    sample_bin = np.array([
        [0, 0, 0, 0],
        [0, 255, 255, 0],
        [0, 255, 255, 0],
        [0, 0, 0, 0]
    ], dtype=np.uint8)

    shape_rle, enc_rle = rle_encode(sample_bin)
    dec_rle = rle_decode(shape_rle, enc_rle)
    assert np.array_equal(sample_bin, dec_rle), "Lỗi giải nén RLE!"
    print(f"[RLE] Chuỗi nén: {enc_rle}")
    print(f"[RLE] Toàn vẹn dữ liệu: {np.array_equal(sample_bin, dec_rle)}")

    shape_huf, codes_huf, bits_huf = huffman_encode(sample_bin)
    dec_huf = huffman_decode(shape_huf, codes_huf, bits_huf)
    assert np.array_equal(sample_bin, dec_huf), "Lỗi giải nén Huffman!"
    print(f"[Huffman] Bảng mã: {codes_huf} | Độ dài bit: {len(bits_huf)} bits")
    print(f"[Huffman] Toàn vẹn dữ liệu: {np.array_equal(sample_bin, dec_huf)}\n")


# ==============================================================================
# PHẦN 2: CHẠY TRÊN DỮ LIỆU THẬT CỦA PIPELINE DOCRESTORE
# ==============================================================================

def run_module_7(outputs_dir="outputs"):
    os.makedirs(outputs_dir, exist_ok=True)

    edges_path = os.path.join(outputs_dir, "06_edges.png")
    sharpened_path = os.path.join(outputs_dir, "06_sharpened.npy")

    if not os.path.exists(edges_path) or not os.path.exists(sharpened_path):
        raise FileNotFoundError("Thiếu đầu ra từ Module 6 (06_edges.png hoặc 06_sharpened.npy).")

    edges_img = cv2.imread(edges_path, cv2.IMREAD_GRAYSCALE)
    sharpened_img = np.load(sharpened_path).astype(np.uint8)

    # 1. Nén RLE cho ảnh biên nhị phân (06_edges.png)
    rle_shape, rle_data = rle_encode(edges_img)
    rle_decoded = rle_decode(rle_shape, rle_data)
    rle_lossless = bool(np.array_equal(edges_img, rle_decoded))

    orig_edges_bytes = edges_img.nbytes
    # Mỗi cặp (val: 1 byte, count: 2 bytes) ~ 3 bytes
    comp_edges_bytes = len(rle_data) * 3
    cr_rle = round(orig_edges_bytes / max(comp_edges_bytes, 1), 2)

    # 2. Nén Huffman cho ảnh xám làm nét (06_sharpened.npy)
    huf_shape, huf_codes, huf_bits = huffman_encode(sharpened_img)
    huf_decoded = huffman_decode(huf_shape, huf_codes, huf_bits)
    huf_lossless = bool(np.array_equal(sharpened_img, huf_decoded))

    orig_sharp_bytes = sharpened_img.nbytes
    comp_sharp_bytes = (len(huf_bits) + 7) // 8
    cr_huffman = round(orig_sharp_bytes / max(comp_sharp_bytes, 1), 2)

    # 3. Đóng gói lưu trữ nhị phân 07_archive.bin
    archive_payload = {
        "rle_edges": {"shape": rle_shape, "data": rle_data},
        "huffman_sharpened": {"shape": huf_shape, "codes": huf_codes, "bits": huf_bits},
    }
    archive_path = os.path.join(outputs_dir, "07_archive.bin")
    with open(archive_path, "wb") as f:
        pickle.dump(archive_payload, f)

    stats = {
        "RLE_edges": {
            "original_bytes": orig_edges_bytes,
            "compressed_bytes": comp_edges_bytes,
            "compression_ratio_Cr": cr_rle,
            "lossless_verified": rle_lossless,
        },
        "Huffman_sharpened": {
            "original_bytes": orig_sharp_bytes,
            "compressed_bytes": comp_sharp_bytes,
            "compression_ratio_Cr": cr_huffman,
            "lossless_verified": huf_lossless,
        },
    }

    stats_path = os.path.join(outputs_dir, "07_compression_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4, ensure_ascii=False)

    print("=== KẾT QUẢ MODULE 7 (NÉN KHÔNG MẤT MÁT) ===")
    print(json.dumps(stats, indent=4, ensure_ascii=False))
    return stats


if __name__ == "__main__":
    verify_whitebox()
    run_module_7()
