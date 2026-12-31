"""Module 5: loc mien tan so. Dau vao 04_spatial_clean.npy, dau ra 05_freq_clean.npy + pho."""
import os
import cv2
import numpy as np

try:
    from modules.m01_quality import calc_metrics_numpy
except ImportError:
    from m01_quality import calc_metrics_numpy

# Tham so chinh truc tiep khi van dap
KIND = "gaussian"   # ideal | gaussian | butterworth
D0 = 200            # ban kinh cat (thu tren 25.jpg da cat, 890x340)
ORDER = 2           # bac Butterworth


def distance_map(M, N):
    """D(u,v): khoang cach tu moi o den tam pho (M//2, N//2)."""
    u = np.arange(M) - M // 2
    v = np.arange(N) - N // 2
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def make_mask(shape, d0, kind="gaussian", n=2, highpass=False):
    """Mat na H. d0: ban kinh cat (>0), n: bac Butterworth."""
    D = distance_map(*shape)
    if kind == "ideal":
        H = (D <= d0).astype(float)
    elif kind == "gaussian":
        H = np.exp(-D ** 2 / (2 * d0 ** 2))
    elif kind == "butterworth":
        H = 1 / (1 + (D / d0) ** (2 * n))
    else:
        raise ValueError("kind: ideal | gaussian | butterworth")
    return 1 - H if highpass else H


def apply_filter(img, H):
    """FFT -> dua tan so 0 ve tam -> nhan H -> bien doi nguoc (khong dem)."""
    F = np.fft.fftshift(np.fft.fft2(img.astype(float)))
    g = np.fft.ifft2(np.fft.ifftshift(F * H))
    return np.real(g)                      # float, co the am


def filter_6_steps(img, d0, kind="gaussian", n=2, highpass=False):
    """1 dem 2M x 2N, 2-3 FFT va dich tam, 4 tao H, 5 nhan va IFFT, 6 cat M x N."""
    M, N = img.shape
    padded = np.pad(img.astype(float), ((0, M), (0, N)), mode="symmetric")
    # D0 tinh theo anh goc, pho dem rong gap doi nen nhan 2
    H = make_mask(padded.shape, 2 * d0, kind, n, highpass)
    return apply_filter(padded, H)[:M, :N], H


def spectrum_image(img):
    """Pho bien do thang log, dua ve 0..255 de xem."""
    F = np.fft.fftshift(np.fft.fft2(img.astype(float)))
    S = np.log1p(np.abs(F))
    return (255 * S / max(S.max(), 1e-12)).astype(np.uint8)


def dft2_naive(img):
    """DFT tu cai, chi dung de kiem tra tren ma tran nho."""
    M, N = img.shape
    Wm = np.exp(-2j * np.pi * np.outer(np.arange(M), np.arange(M)) / M)
    Wn = np.exp(-2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N)
    return Wm @ img @ Wn


def verify_whitebox():
    """Kiem chung tren dung hang 90 110 90 110."""
    x = np.array([[90, 110, 90, 110]], float)
    assert np.allclose(dft2_naive(x), np.fft.fft2(x))
    H = np.array([[0.5, 0, 1, 0]])
    assert np.allclose(apply_filter(x, H), [[95, 105, 95, 105]])
    H = np.array([[1, 0, 0, 0]])
    assert np.allclose(apply_filter(x, H), [[-10, 10, -10, 10]])
    print("Module 5: kiem chung OK")


def run_module_5(input_path="outputs/04_spatial_clean.npy", output_dir="outputs",
                 kind=KIND, d0=D0, n=ORDER):
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(input_path):
        input_path = os.path.join(output_dir, "03_norm_local.npy")
        print(f"[Canh bao] Chua co ket qua M4, tam dung {input_path}")
    img = np.load(input_path)

    g, H = filter_6_steps(img, d0, kind, n)
    out = np.clip(np.rint(g), 0, 255).astype(np.uint8)

    # So sanh ringing (ban kinh nho de de thay) va thong cao
    cmp = [np.clip(filter_6_steps(img, 40, k, n)[0], 0, 255).astype(np.uint8)
           for k in ("ideal", "gaussian", "butterworth")]
    cv2.imwrite(os.path.join(output_dir, "05_ringing_ideal_gauss_butter.png"), np.hstack(cmp))
    hp = filter_6_steps(img, 40, "gaussian", highpass=True)[0]
    cv2.imwrite(os.path.join(output_dir, "05_highpass.png"),
                np.clip(hp + 128, 0, 255).astype(np.uint8))

    np.save(os.path.join(output_dir, "05_freq_clean.npy"), out)
    cv2.imwrite(os.path.join(output_dir, "05_freq_clean.png"), out)
    cv2.imwrite(os.path.join(output_dir, "05_spectrum.png"), spectrum_image(img))
    cv2.imwrite(os.path.join(output_dir, "05_mask.png"), np.rint(255 * H).astype(np.uint8))

    print(f"[Module 5] {kind}, D0={d0}")
    print("Truoc:", calc_metrics_numpy(img))
    print("Sau  :", calc_metrics_numpy(out))
    return out


if __name__ == "__main__":
    verify_whitebox()
    run_module_5()
