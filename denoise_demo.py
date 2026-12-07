# -*- coding: utf-8 -*-
"""
denoise_demo.py - ỨNG DỤNG DEMO CÓ GIAO DIỆN (tkinter): xem kết quả khử nhiễu trực tiếp.
Chạy:  python de7_khu_nhieu.py demo

Tính năng:
  - 5 loại nhiễu (muối tiêu, Gauss, đồng nhất, speckle, Poisson), kéo thanh trượt đổi mức nhiễu
  - Chọn 2 bộ lọc bất kỳ trong 7 bộ lọc (trung bình, trung vị, Gauss, song phương, trung bình cắt α,
    trung vị thích nghi, Non-local means) để so sánh, cùng kích thước cửa sổ 3..9
  - 3 chế độ xem: lưới 4 ảnh (kèm biên Sobel hoặc histogram), kéo thanh so sánh trước/sau,
    hồ sơ mức xám theo từng dòng ảnh
  - Bảng PSNR / MSE / SSIM / F1 biên / thời gian, tóm tắt so sánh bằng lời
  - Ảnh xám hoặc ảnh màu RGB: nút "Xám | Màu" ở mục Ảnh đầu vào; bộ lọc áp dụng từng kênh màu
    (Non-local means tính chung cả 3 kênh); histogram và hồ sơ dòng vẽ theo độ sáng
  - Ước lượng nhiễu của ảnh nhiễu (tỉ lệ xung, σ) và gợi ý bộ lọc; nút "Dùng gợi ý" chọn sẵn bộ lọc A
  - "Lưu ảnh lọc": ghi ảnh nhiễu và hai ảnh đã lọc ra thư mục tuỳ chọn (PNG, đủ độ phân giải)
"""
import os
import queue
import threading
import time

import numpy as np

import denoise_core as dc

MAXSIDE = 512      # ảnh lớn hơn được thu nhỏ để bộ lọc không quá chậm

# Cấu hình thanh trượt cho từng loại nhiễu
NOISE_ORDER = ("given", "sp", "gauss", "uniform", "speckle", "poisson", "none")
NOISE_CFG = {
    "given": dict(label="Có sẵn", rng=(50, 250), default=100, name="Cường độ khử nhiễu",
                  fmt=lambda v: f"{v} %", sub=lambda v: "Ảnh đầu vào", param=lambda v: v / 100.0,
                  hint="Ảnh bạn mở đã bị nhiễu: chỉ lọc, không thêm nhiễu. Kéo sang phải để khử mạnh và mịn hơn "
                       "(áp dụng cho bộ lọc tự chọn khi đó là Non-local means). Không có ảnh gốc nên so bằng σ ước lượng."),
    "sp": dict(label="Muối tiêu", rng=(0, 40), default=10, name="Mật độ nhiễu",
               fmt=lambda v: f"{v} %", sub=lambda v: f"Muối tiêu, {v}%", param=lambda v: v / 100.0,
               hint="Tỉ lệ pixel bị thay bằng 0 (tiêu) hoặc 255 (muối)."),
    "gauss": dict(label="Gauss", rng=(0, 60), default=20, name="Độ lệch chuẩn σ",
                  fmt=lambda v: f"σ = {v}", sub=lambda v: f"Gauss, σ = {v}", param=float,
                  hint="Nhiễu cộng: g = f + n, với n ~ N(0, σ²)."),
    "uniform": dict(label="Đồng nhất", rng=(0, 80), default=30, name="Biên độ a",
                    fmt=lambda v: f"± {v}", sub=lambda v: f"Đồng nhất, ±{v}", param=float,
                    hint="Nhiễu cộng: g = f + n, với n ~ U(−a, a)."),
    "speckle": dict(label="Speckle", rng=(0, 50), default=20, name="Độ lệch chuẩn σ",
                    fmt=lambda v: f"σ = {v / 100:.2f}", sub=lambda v: f"Speckle, σ = {v / 100:.2f}",
                    param=lambda v: v / 100.0, hint="Nhiễu nhân: g = f + f·n, với n ~ N(0, σ²)."),
    "poisson": dict(label="Poisson", rng=(5, 100), default=30, name="Peak photon",
                    fmt=lambda v: f"peak = {v}", sub=lambda v: f"Poisson, peak = {v}", param=float,
                    hint="Peak càng nhỏ thì nhiễu càng mạnh. Phương sai tỉ lệ với độ sáng."),
    "none": dict(label="Không", rng=(0, 40), default=0, name="Mức nhiễu",
                 fmt=lambda v: "—", sub=lambda v: "Không thêm nhiễu", param=float,
                 hint="Dùng ảnh gốc để quan sát độ mờ do bộ lọc gây ra."),
}


# ============================================================================
# CÁC HÀM THUẦN (không cần giao diện, có thể kiểm thử riêng)
# ============================================================================
def make_noisy(img, noise, value, seed):
    """Tạo ảnh nhiễu từ giá trị thanh trượt `value` của loại nhiễu `noise`."""
    if noise in ("none", "given"):
        return img.copy()
    rng = np.random.default_rng(seed)
    return dc.NOISE_FUNCS[noise](img, NOISE_CFG[noise]["param"](value), rng)


def filter_sub(name, k):
    """Dòng chú thích dưới tiêu đề thẻ ảnh."""
    if dc.uses_k(name):
        return f"Cửa sổ {k}×{k}"
    if name == "adaptive":
        s = dc.adaptive_smax(k)
        return f"Cửa sổ tối đa {s}×{s}"
    if name == "perona":
        return f"{dc.PM_ITERATIONS} vòng lặp, κ = 0.8σ"
    return "Tìm kiếm 11×11, patch 7×7, h = 0.8σ"


def residual_image(noisy, out, gain=2.0):
    """'Phần bị loại bỏ' (method noise, Buades 2005) = ảnh nhiễu - ảnh đã lọc, dời về xám trung tính 128 để thấy cả dấu:
    bộ lọc tốt chỉ loại phần giống nhiễu; nếu thấy đường nét, biên của ảnh trong phần này thì bộ lọc đã làm mất chi tiết."""
    d = noisy.astype(np.float64) - out.astype(np.float64)
    return np.clip(128.0 + gain * d, 0, 255).astype(np.uint8)


def add_noise_maps(rows, ref_idx):
    """Gắn rows[i]["nmap"] = bản đồ nhiễu (xanh lam = nhiễu thấp, vàng = cao, đỏ = xung). Mọi thẻ dùng CHUNG thang màu
    (lấy từ ảnh nhiễu rows[ref_idx]) để so sánh trực tiếp: sau khi lọc, mảng màu phải nhạt đi."""
    sg = dc.noise_map(rows[ref_idx]["img"])["sigma"]
    vmax = max(float(np.percentile(sg, 98)), 4.0)
    for r in rows:
        r["nmap"] = dc.noise_map_image(r["img"], vmax)
    return rows


def roi_box(h, w, cx, cy, side):
    """Khung vuông cạnh `side` pixel tâm (cx, cy) (toạ độ 0-1 theo ảnh), kẹp trong ảnh: (y0, y1, x0, x1)."""
    side = max(1, min(int(side), h, w))
    x0 = int(round(min(max(cx * w - side / 2.0, 0), w - side)))
    y0 = int(round(min(max(cy * h - side / 2.0, 0), h - side)))
    return y0, y0 + side, x0, x0 + side


def compute_rows_given(img, fa, fb, k, strength=1.0):
    """Chế độ 'ảnh có sẵn nhiễu': img là ẢNH NHIỄU của người dùng (không có ảnh gốc).
    4 thẻ: ảnh đầu vào, kết quả bộ lọc tự chọn, bộ lọc A, bộ lọc B. Độ đo không cần ảnh gốc:
    σ ước lượng (Immerkaer) trước và sau khi lọc, cùng thời gian."""
    an = dc.analyze_noise(img)
    t0 = time.perf_counter()
    auto_img, auto, _ = dc.denoise_auto(img, k, strength, analysis=an)
    outs = [(auto_img, (time.perf_counter() - t0) * 1000)]
    for name in (fa, fb):
        t0 = time.perf_counter()
        o = dc.apply_filter(name, img, k)
        outs.append((o, (time.perf_counter() - t0) * 1000))
    h, w = img.shape[:2]
    mags = [dc.sobel_magnitude(a) for a in [img] + [o for o, _ in outs]]
    scale_v = max(float(np.percentile(mags[0], 99)), 1.0)
    items = [("Ảnh đầu vào (nhiễu)", f"{w}×{h} px", img, None, None),
             ("Ảnh đã khử nhiễu", "Tự chọn: " + dc.filter_label(auto, k, "×") + (" + biến đổi căn" if an.get("stabilize") else ""), outs[0][0], outs[0][1], auto),
             (dc.filter_label(fa, k, "×"), filter_sub(fa, k), outs[1][0], outs[1][1], fa),
             (dc.filter_label(fb, k, "×"), filter_sub(fb, k), outs[2][0], outs[2][1], fb)]
    rows = []
    for (ttl, sub, a, ms, nm), mag in zip(items, mags):
        rows.append({"title": ttl, "sub": sub, "img": a, "sob": np.clip(mag / scale_v * 255.0, 0, 255).astype(np.uint8),
                     "res": residual_image(img, a), "ms": ms, "name": nm, "mse": None, "psnr": None, "ssim": None,
                     "f1": None, "sigma": dc.estimate_noise_sigma(a)})
    rows[0]["analysis"] = an
    rows[0]["given"] = True
    return add_noise_maps(rows, 0)


def compute_rows(img, noise, value, fa, fb, k, seed):
    """Tính 4 kết quả (ảnh gốc, ảnh nhiễu, bộ lọc A, bộ lọc B) kèm các độ đo."""
    if noise == "given":
        return compute_rows_given(img, fa, fb, k, NOISE_CFG["given"]["param"](value))
    noisy = make_noisy(img, noise, value, seed)
    outs = []
    for name in (fa, fb):
        t0 = time.perf_counter()
        o = dc.apply_filter(name, noisy, k)
        outs.append((o, (time.perf_counter() - t0) * 1000))

    ref_mag = dc.sobel_magnitude(img)
    scale_v = max(float(np.percentile(ref_mag, 99)), 1.0)
    thr = dc.edge_threshold(img)
    ref_e = ref_mag > thr

    h, w = img.shape[:2]
    items = [("Ảnh gốc", f"{w}×{h} px", img, None, None),
             ("Ảnh nhiễu", NOISE_CFG[noise]["sub"](value), noisy, None, None),
             (dc.filter_label(fa, k, "×"), filter_sub(fa, k), outs[0][0], outs[0][1], fa),
             (dc.filter_label(fb, k, "×"), filter_sub(fb, k), outs[1][0], outs[1][1], fb)]
    rows = []
    for idx, (ttl, sub, a, ms, nm) in enumerate(items):
        mag = dc.sobel_magnitude(a)
        sob = np.clip(mag / scale_v * 255.0, 0, 255).astype(np.uint8)
        r = {"title": ttl, "sub": sub, "img": a, "sob": sob, "res": residual_image(noisy, a), "ms": ms, "name": nm,
             "mse": None, "psnr": None, "ssim": None, "f1": None}
        if idx > 0:
            r["mse"], r["psnr"], r["ssim"] = dc.mse(img, a), dc.psnr(img, a), dc.ssim(img, a)
            r["f1"] = dc.edge_scores(ref_e, mag > thr)[2]
        rows.append(r)
    # Ước lượng nhiễu chỉ từ ảnh nhiễu (không dùng ảnh gốc), kèm gợi ý bộ lọc
    rows[1]["analysis"] = dc.analyze_noise(noisy) if noise != "none" else None
    return add_noise_maps(rows, 1)


def histogram_counts(arr, bins=64):
    """Số pixel trong mỗi nhóm mức xám (0..255)."""
    return np.histogram(arr, bins=bins, range=(0, 256))[0]


def compose_split(left, right, xs):
    """Ghép: cột < xs lấy từ `left`, còn lại lấy từ `right` (cùng kích thước)."""
    return np.concatenate([left[:, :xs], right[:, xs:]], axis=1)


def fit_size(w, h, cw, ch):
    """Kích thước (nw, nh) vừa khung cw x ch, giữ tỉ lệ."""
    s = min(cw / w, ch / h)
    return max(1, int(w * s)), max(1, int(h * s))


def verdict_text(rows, noise):
    """Câu tóm tắt so sánh hai bộ lọc."""
    a, b = rows[2], rows[3]
    if noise == "given":
        best = min(rows[1:], key=lambda r: r["sigma"])
        return (f"σ ước lượng của ảnh đầu vào: {rows[0]['sigma']:.1f}. Sau khi lọc, thấp nhất là {best['title']} "
                f"(σ ≈ {best['sigma']:.1f}). σ thấp nghĩa là ít nhiễu hơn nhưng cũng có thể do ảnh bị mờ; "
                "hãy nhìn ảnh và biên Sobel để kiểm tra chi tiết còn giữ được không.")
    if noise == "none":
        return "Chưa có nhiễu. Chọn một loại nhiễu để so sánh khả năng khử nhiễu của hai bộ lọc."
    if a["title"] == b["title"]:
        return "Hai bên đang dùng cùng một bộ lọc. Hãy chọn hai bộ lọc khác nhau để so sánh."
    if a["psnr"] == float("inf") or b["psnr"] == float("inf"):
        return ""
    def order(key):
        """(bên tốt hơn, bên còn lại) theo độ đo `key`."""
        return (a, b) if a[key] >= b[key] else (b, a)

    hi, lo = order("psnr")
    bs, os_ = order("ssim")
    be, oe = order("f1")
    return (f"{hi['title']} cho PSNR cao hơn {hi['psnr'] - lo['psnr']:.2f} dB so với {lo['title']}. "
            f"Về cấu trúc (SSIM), {bs['title']} tốt hơn ({bs['ssim']:.3f} so với {os_['ssim']:.3f}). "
            f"Về giữ biên Sobel (F1), {be['title']} tốt hơn ({be['f1']:.3f} so với {oe['f1']:.3f}).")


def sample_image():
    from skimage import data
    return data.camera()


def gray_to_rgb(g):
    """Ảnh xám (H, W) -> RGB (H, W, 3) với ba kênh bằng nhau."""
    return np.stack([g, g, g], axis=2)


def is_gray_rgb(a):
    """True nếu ảnh RGB thực chất là ảnh xám (ba kênh giống hệt nhau)."""
    return a.ndim == 2 or (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2]))


def sample_sources(maxside=MAXSIDE):
    """Các ảnh mẫu (tên, ảnh RGB). Nút 'Ảnh mẫu' lần lượt chuyển qua từng ảnh."""
    from PIL import Image
    from skimage import data
    coffee = Image.fromarray(data.coffee())
    s = min(1.0, maxside / max(coffee.size))
    coffee = np.array(coffee.resize((max(1, round(coffee.size[0] * s)), max(1, round(coffee.size[1] * s))), Image.LANCZOS))
    return [("Ảnh mẫu: camera", gray_to_rgb(data.camera())),
            ("Ảnh mẫu: astronaut", data.astronaut()),
            ("Ảnh mẫu: coffee", coffee)]


SAMPLE_NOISE = (("sp", 10), ("gauss", 20), ("gauss", 25))      # nhiễu dựng sẵn cho 3 ảnh mẫu (camera, astronaut, coffee)


def noisy_sample(i, samples):
    """Ảnh mẫu thứ i kèm nhiễu dựng sẵn, dùng làm ảnh ĐẦU VÀO đã bị nhiễu của chế độ 'Có sẵn'."""
    name, rgb = samples[i]
    kind, val = SAMPLE_NOISE[i % len(SAMPLE_NOISE)]
    return name.replace("Ảnh mẫu", "Ảnh mẫu nhiễu") + f" ({NOISE_CFG[kind]['label']})", make_noisy(rgb, kind, val, 7)


def compose_panel(rows, with_sobel):
    """Ảnh so sánh ghép ngang 4 ảnh (hàng trên), kèm hàng biên Sobel nếu with_sobel. Hỗ trợ ảnh màu."""
    def as_rgb(a):
        return a if a.ndim == 3 else gray_to_rgb(a)
    color = rows[0]["img"].ndim == 3
    top = np.hstack([r["img"] for r in rows])
    if not with_sobel:
        return top
    bottom = np.hstack([r["sob"] for r in rows])
    return np.vstack([top, as_rgb(bottom) if color else bottom])


def cell_tooltip(rows, noise, ti, c):
    """Chú thích công thức + cách tính (kèm số thật) cho ô (dòng ti = 1..3, cột c = 1..6) của bảng so sánh.
    ti = 0 hoặc c = 0 trả về chuỗi rỗng."""
    if not rows or ti < 1 or c < 1:
        return ""
    r, nz = rows[ti], rows[1]
    if noise == "given":
        if c == 1:
            return ("σ ước lượng (Immerkaer 1996)\n"
                    "σ = √(π/2) / (6·(W−2)·(H−2)) · Σ |I ∗ N|\n"
                    "N = [[1,−2,1],[−2,4,−2],[1,−2,1]] (mặt nạ Laplace, triệt tiêu cấu trúc ảnh, chỉ còn nhiễu)\n"
                    f"Ô này: σ ≈ {r['sigma']:.2f}")
        if c == 2:
            return ("Giảm σ = σ ảnh đầu vào − σ sau lọc\n"
                    f"= {rows[0]['sigma']:.2f} − {r['sigma']:.2f} = {rows[0]['sigma'] - r['sigma']:+.2f}")
        if c == 6:
            return "Thời gian chạy bộ lọc (ms), đo bằng time.perf_counter()."
        return ""
    inf = float("inf")
    if c == 1:
        t = ("PSNR = 10·log10(255² / MSE)  (dB)\n"
             "255 = mức xám lớn nhất. MSE càng nhỏ thì PSNR càng lớn.\n")
        t += ("Ảnh giống hệt gốc: MSE = 0 nên PSNR vô cực." if r["psnr"] == inf
              else f"Ô này: 10·log10(65025 / {r['mse']:.1f}) = {r['psnr']:.2f} dB")
        return t
    if c == 2:
        if ti == 1:
            return "Ảnh nhiễu là mốc so sánh nên không có mục 'cải thiện'."
        return ("Cải thiện = PSNR sau lọc − PSNR ảnh nhiễu  (dB)\n"
                f"Ô này: {r['psnr']:.2f} − {nz['psnr']:.2f} = {r['psnr'] - nz['psnr']:+.2f} dB")
    if c == 3:
        return ("MSE = (1 / (M·N)) · Σ (f(x,y) − g(x,y))²\n"
                "f: ảnh gốc, g: ảnh đang xét, M×N: số pixel (ảnh màu: trung bình cả 3 kênh).\n"
                f"Ô này: MSE = {r['mse']:.1f}, tức lệch trung bình √MSE ≈ {r['mse'] ** 0.5:.1f} mức xám.")
    if c == 4:
        return ("SSIM = (2·μf·μg + C1)(2·σfg + C2) / ((μf² + μg² + C1)(σf² + σg² + C2))\n"
                "μ: trung bình, σ²: phương sai, σfg: hiệp phương sai, tính trong cửa sổ Gauss 11×11 (σ = 1,5).\n"
                "C1 = (0,01·255)², C2 = (0,03·255)². Lấy trung bình trên toàn ảnh: 1 = giống hệt gốc.\n"
                f"Ô này: SSIM = {r['ssim']:.3f}")
    if c == 5:
        return ("Biên F1 = 2·P·R / (P + R)\n"
                "Biên = pixel có độ lớn Sobel √(Gx² + Gy²) vượt ngưỡng (ngưỡng tính trên ảnh gốc).\n"
                "P (precision) = TP / (TP + FP): trong biên tìm được, bao nhiêu là biên thật.\n"
                "R (recall) = TP / (TP + FN): trong biên thật, tìm được bao nhiêu.\n"
                f"Ô này: F1 = {r['f1']:.3f}")
    if c == 6:
        return "Thời gian chạy riêng bộ lọc (ms), đo bằng time.perf_counter(). Ảnh nhiễu không phải lọc nên không có."
    return ""


FILTER_WHY = {
    "mean": "thay mỗi pixel bằng trung bình của cửa sổ nên nhiễu bị trộn và làm nhạt đi, nhưng biên cũng bị mờ theo",
    "median": "thay mỗi pixel bằng trung vị của cửa sổ nên điểm sáng/tối cực đoan bị loại hẳn mà biên vẫn khá sắc",
    "adaptive": "tự tăng cỡ cửa sổ khi trung vị còn là xung, và chỉ sửa pixel nào thật sự là xung nên giữ chi tiết tốt",
    "gaussian": "lấy trung bình có trọng số (giữa nặng, rìa nhẹ) nên mịn hơn trung bình thường và ít méo biên hơn",
    "bilateral": "trọng số phụ thuộc cả khoảng cách lẫn độ giống mức xám nên giữ biên tốt, "
                 "nhưng pixel xung lệch xa hàng xóm thì gần như không được sửa",
    "nlm": "so sánh cả mảng ảnh (patch) rồi lấy trung bình các mảng giống nhau trong vùng tìm kiếm nên khử nhiễu cộng rất tốt",
}


def explain_text(rows, noise, value, k):
    """Bài giải thích bằng tiếng Việt, dựng từ chính số liệu của lần chạy hiện tại (để thuyết trình)."""
    if noise in ("given", "none"):
        return ("Chưa có ảnh gốc sạch để so sánh nên không tính được MSE/PSNR. Hãy chọn một loại nhiễu (muối tiêu, "
                "Gauss...) để demo tạo ảnh nhiễu từ ảnh gốc, khi đó mới có bảng thông số đầy đủ.")
    gt, nz, a, b = rows[0], rows[1], rows[2], rows[3]
    inf = float("inf")
    def p(r):
        return "vô cực" if r["psnr"] == inf else f"{r['psnr']:.2f} dB"
    L = []
    L.append("1. NHIỄU ĐÃ THÊM")
    L.append(f"   Loại nhiễu: {NOISE_CFG[noise]['sub'](value)}. {NOISE_CFG[noise]['hint']}")
    L.append(f"   Ảnh nhiễu so với ảnh gốc: MSE = {nz['mse']:.1f}, tức mỗi pixel lệch trung bình khoảng "
             f"√{nz['mse']:.1f} ≈ {nz['mse'] ** 0.5:.0f} mức xám (thang 0-255); PSNR = {p(nz)}.")
    L.append("   MSE là trung bình của (pixel ảnh xử lý − pixel ảnh gốc)². PSNR = 10·log10(255² / MSE): "
             "MSE càng nhỏ thì PSNR càng lớn.")
    an = nz.get("analysis")
    if an:
        L.append(f"   Chương trình tự ước lượng (không nhìn ảnh gốc): {an['text']}")
    L.append("")
    L.append("2. KẾT QUẢ HAI BỘ LỌC")
    for tag, r in (("A", a), ("B", b)):
        gain = "" if r["psnr"] == inf or nz["psnr"] == inf else f", cải thiện {r['psnr'] - nz['psnr']:+.2f} dB"
        L.append(f"   Bộ lọc {tag} - {r['title']}: MSE {r['mse']:.1f} (lệch ≈ {r['mse'] ** 0.5:.0f} mức xám), "
                 f"PSNR {p(r)}{gain}, SSIM {r['ssim']:.3f}, Biên F1 {r['f1']:.3f}, thời gian {r['ms']:.1f} ms.")
    L.append(f"   Mốc để so: ảnh nhiễu có SSIM {nz['ssim']:.3f}, Biên F1 {nz['f1']:.3f}.")
    L.append("")
    L.append("3. ĐỌC CÁC CỘT")
    L.append("   - MSE/PSNR: sai khác từng pixel so với ảnh gốc (PSNR cao = gần ảnh gốc).")
    L.append("   - SSIM (0-1): độ giống về cấu trúc (độ sáng, tương phản, hình dạng), gần cảm nhận của mắt hơn PSNR.")
    L.append("   - Biên F1 (0-1): chạy Sobel trên ảnh gốc và ảnh đã lọc rồi so hai bản đồ biên; cao = giữ biên thật, ít biên giả do nhiễu.")
    L.append("   - Thời gian: chi phí tính toán của bộ lọc.")
    L.append("")
    L.append("4. KẾT LUẬN")
    if a["title"] == b["title"]:
        L.append("   Hai bên đang dùng cùng một bộ lọc nên chưa có gì để so sánh.")
    else:
        w, l = (a, b) if a["psnr"] >= b["psnr"] else (b, a)
        L.append("   " + verdict_text(rows, noise))
        if w["psnr"] != inf and l["psnr"] != inf:
            L.append(f"   Vì sao {w['title']} tốt hơn: nó {FILTER_WHY.get(w['name'], 'xử lý khác bộ lọc còn lại')}. "
                     f"Còn {l['title']} {FILTER_WHY.get(l['name'], 'xử lý khác')}.")
    L.append("   Lưu ý: số liệu phụ thuộc loại nhiễu, mức nhiễu, cỡ cửa sổ và ảnh; đổi một trong các yếu tố này kết quả có thể đảo ngược.")
    return "\n".join(L)


def save_outputs(rows, folder, stem, k):
    """Ghi ảnh nhiễu và hai ảnh đã lọc (PNG, đúng kích thước đang xử lý) vào `folder`.
    Trả về danh sách đường dẫn đã ghi. Tên tệp chỉ dùng ký tự ASCII."""
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    import unicodedata
    ascii_stem = unicodedata.normalize("NFKD", stem.replace("đ", "d").replace("Đ", "D")).encode("ascii", "ignore").decode()
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in ascii_stem).strip("_") or "anh"
    if rows[0].get("given"):
        items = [(f"{safe}_tu_chon_{rows[1]['name']}.png", rows[1]["img"])]
    else:
        items = [(f"{safe}_nhieu.png", rows[1]["img"])]
    items += [(f"{safe}_loc_A_{rows[2]['name']}{'_k%d' % k if dc.uses_k(rows[2]['name']) else ''}.png", rows[2]["img"]),
              (f"{safe}_loc_B_{rows[3]['name']}{'_k%d' % k if dc.uses_k(rows[3]['name']) else ''}.png", rows[3]["img"])]
    paths = []
    for fn, arr in items:
        p = os.path.join(folder, fn)
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths


# ============================================================================
# GIAO DIỆN
# ============================================================================
def run_demo():
    import tkinter as tk
    import tkinter.font as tkfont
    from tkinter import ttk, filedialog, messagebox
    from PIL import Image, ImageTk

    # Làm nét chữ trên Windows (màn hình DPI cao)
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    # ---------------- Bảng màu (giao diện sáng kiểu SaaS) ----------------
    C = {
        "bg": "#f4f5f7", "surface": "#ffffff", "track": "#eef0f3",
        "border": "#e4e7ec", "border2": "#d0d5dd", "hover": "#f9fafb",
        "text": "#101828", "muted": "#667085", "subtle": "#98a2b3",
        "accent": "#2f5bea", "accent_h": "#2549c7",
        "good": "#067647", "warn": "#b54708",
        "orig": "#98a2b3", "noisy": "#f79009", "mean": "#2f5bea", "median": "#d92d6a",
    }
    CARD_COLORS = (C["orig"], C["noisy"], C["mean"], C["median"])

    # ---------------- Cửa sổ chính ----------------
    root = tk.Tk()
    root.title("Khử nhiễu ảnh - Đề tài 7")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    ww, wh = min(1400, int(sw * 0.94)), min(900, int(sh * 0.92))
    root.geometry(f"{ww}x{wh}+{max(0, (sw - ww) // 2)}+{max(0, (sh - wh) // 2 - 20)}")
    root.minsize(min(1120, ww), min(700, wh))
    root.configure(bg=C["bg"])

    avail = set(tkfont.families(root))

    def pick(names, fallback):
        for n in names:
            if n in avail:
                return n
        return fallback

    UI = pick(("Segoe UI", "SF Pro Text", "Helvetica Neue", "Inter", "Ubuntu", "Noto Sans", "DejaVu Sans"), "Helvetica")
    MONO = pick(("Consolas", "SF Mono", "Menlo", "DejaVu Sans Mono", "Courier New"), "Courier")

    def F(size, bold=False):
        return (UI, size, "bold") if bold else (UI, size)

    def FM(size, bold=False):
        return (MONO, size, "bold") if bold else (MONO, size)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("S.Horizontal.TScale", background=C["accent"], troughcolor=C["track"],
                    bordercolor=C["track"], lightcolor=C["accent"], darkcolor=C["accent"], gripcount=0)
    style.map("S.Horizontal.TScale", background=[("disabled", C["border2"]), ("active", C["accent_h"])],
              lightcolor=[("disabled", C["border2"])], darkcolor=[("disabled", C["border2"])])
    style.configure("S.TCombobox", fieldbackground=C["surface"], background=C["surface"], foreground=C["text"],
                    bordercolor=C["border2"], lightcolor=C["surface"], darkcolor=C["surface"],
                    arrowcolor=C["muted"], padding=4)
    style.map("S.TCombobox", fieldbackground=[("readonly", C["surface"])], foreground=[("readonly", C["text"])],
              selectbackground=[("readonly", C["surface"])], selectforeground=[("readonly", C["text"])])
    root.option_add("*TCombobox*Listbox.font", f"{{{UI}}} 10")

    samples = sample_sources()
    first_name, first_src = noisy_sample(0, samples)
    state = {"src": first_src, "color": False, "name": first_name, "sample_i": 0,
             "seed": 1, "rows": None, "refs": [], "ver": 0, "suggest": None,
             "noise": "given", "level": {k: v["default"] for k, v in NOISE_CFG.items()}, "k": 3,
             "fa": "mean", "fb": "median", "view": "slider", "aux": "sobel", "split": 0.5, "cmp": (0, 1), "auto_ab": True,
             "prof_y": None, "slider_geo": (0, 1), "slider_ref": None,
             "busy": False, "pending": False, "silent": False, "prof_silent": False}

    # ---------------- Widget dùng chung ----------------
    def make_button(parent, text, command, primary=False):
        bg = C["accent"] if primary else C["surface"]
        hov = C["accent_h"] if primary else C["hover"]
        b = tk.Label(parent, text=text, bg=bg, fg="#ffffff" if primary else C["text"], font=F(10, True),
                     padx=14, pady=7, cursor="hand2", highlightthickness=1,
                     highlightbackground=C["accent"] if primary else C["border2"])
        b.bind("<Enter>", lambda e: b.config(bg=hov))
        b.bind("<Leave>", lambda e: b.config(bg=bg))
        b.bind("<Button-1>", lambda e: command())
        return b

    class Segmented(tk.Frame):
        """Nhóm nút chọn một (segmented control kiểu SaaS); columns: số cột trước khi xuống dòng."""
        def __init__(self, parent, options, value, command, columns=None):
            super().__init__(parent, bg=C["track"], padx=2, pady=2)
            self.command, self.value, self.btns = command, value, {}
            cols = columns or len(options)
            for i, (key, text) in enumerate(options):
                b = tk.Label(self, text=text, font=F(9, True), cursor="hand2", pady=5, padx=2, highlightthickness=1)
                b.grid(row=i // cols, column=i % cols, sticky="we", padx=1, pady=1)
                b.bind("<Button-1>", lambda e, k=key: self.set(k, True))
                b.bind("<Enter>", lambda e, k=key: self._hover(k, True))
                b.bind("<Leave>", lambda e, k=key: self._hover(k, False))
                self.btns[key] = b
            for c in range(cols):
                self.columnconfigure(c, weight=1, uniform="seg")
            self.set(value, False)

        def _hover(self, key, on):
            if key != self.value:
                self.btns[key].config(fg=C["text"] if on else C["muted"])

        def set(self, key, notify=True):
            self.value = key
            for k, b in self.btns.items():
                if k == key:
                    b.config(bg=C["surface"], fg=C["text"], highlightbackground=C["border2"])
                else:
                    b.config(bg=C["track"], fg=C["muted"], highlightbackground=C["track"])
            if notify and self.command:
                self.command(key)

    # ---------------- Thanh trên cùng ----------------
    topbar = tk.Frame(root, bg=C["surface"])
    topbar.grid(row=0, column=0, columnspan=3, sticky="we")
    tk.Label(topbar, text="Khử nhiễu ảnh", bg=C["surface"], fg=C["text"], font=F(13, True)
             ).pack(side="left", padx=(24, 8), pady=14)
    tk.Label(topbar, text="Đề tài 7  /  IT3243", bg=C["surface"], fg=C["subtle"],
             font=F(10)).pack(side="left", pady=14)
    make_button(topbar, "Lưu ảnh lọc", lambda: save_filtered(), primary=True).pack(side="right", padx=(8, 24), pady=10)
    make_button(topbar, "Lưu so sánh", lambda: save_result()).pack(side="right", padx=4, pady=10)
    make_button(topbar, "Xem vùng", lambda: open_roi()).pack(side="right", padx=4, pady=10)
    make_button(topbar, "Ảnh mẫu", lambda: use_sample()).pack(side="right", padx=4, pady=10)
    make_button(topbar, "Mở ảnh…", lambda: open_image()).pack(side="right", padx=4, pady=10)
    status = tk.Label(topbar, text="", bg=C["surface"], fg=C["muted"], font=F(10))
    status.pack(side="right", padx=16)
    tk.Frame(root, bg=C["border"], height=1).grid(row=1, column=0, columnspan=3, sticky="we")

    # ---------------- Thanh bên (cuộn được khi cửa sổ thấp) ----------------
    sidebar = tk.Frame(root, bg=C["surface"], width=340)
    sidebar.grid(row=2, column=0, sticky="ns")
    sidebar.pack_propagate(False)
    tk.Frame(root, bg=C["border"], width=1).grid(row=2, column=1, sticky="ns")
    sb_canvas = tk.Canvas(sidebar, bg=C["surface"], highlightthickness=0)
    sb_scroll = ttk.Scrollbar(sidebar, orient="vertical", command=sb_canvas.yview)
    sb_canvas.configure(yscrollcommand=sb_scroll.set)
    sb_scroll.pack(side="right", fill="y")
    sb_canvas.pack(side="left", fill="both", expand=True)
    side_outer = tk.Frame(sb_canvas, bg=C["surface"])
    side_win = sb_canvas.create_window((0, 0), window=side_outer, anchor="nw")
    side_outer.bind("<Configure>", lambda e: sb_canvas.configure(scrollregion=sb_canvas.bbox("all")))
    sb_canvas.bind("<Configure>", lambda e: sb_canvas.itemconfigure(side_win, width=e.width))
    side_in = tk.Frame(side_outer, bg=C["surface"])
    side_in.pack(fill="both", expand=True, padx=20, pady=18)

    def inside_sidebar(w):
        while w is not None:
            if w is sidebar:
                return True
            w = getattr(w, "master", None)
        return False

    def on_wheel(e):
        try:
            w = root.winfo_containing(*root.winfo_pointerxy())
        except Exception:
            return
        if not inside_sidebar(w):
            return
        d = -1 if (getattr(e, "num", 0) == 4 or getattr(e, "delta", 0) > 0) else 1
        sb_canvas.yview_scroll(d, "units")

    root.bind_all("<MouseWheel>", on_wheel)
    root.bind_all("<Button-4>", on_wheel)
    root.bind_all("<Button-5>", on_wheel)

    def section(title, first=False):
        if not first:
            tk.Frame(side_in, bg=C["border"], height=1).pack(fill="x", pady=14)
        tk.Label(side_in, text=title, bg=C["surface"], fg=C["text"], font=F(10, True)).pack(anchor="w", pady=(0, 8))
        body = tk.Frame(side_in, bg=C["surface"])
        body.pack(fill="x")
        return body

    def small_label(parent, text, pady=(0, 4)):
        lbl = tk.Label(parent, text=text, bg=C["surface"], fg=C["muted"], font=F(10), anchor="w")
        lbl.pack(fill="x", pady=pady)
        return lbl

    # -- Ảnh đầu vào
    b1 = section("Ảnh đầu vào", first=True)
    info_name = tk.Label(b1, text="", bg=C["surface"], fg=C["text"], font=F(10), anchor="w", wraplength=268, justify="left")
    info_name.pack(fill="x")
    info_meta = tk.Label(b1, text="", bg=C["surface"], fg=C["muted"], font=F(9), anchor="w")
    info_meta.pack(fill="x", pady=(2, 8))
    mode_seg = Segmented(b1, [("gray", "Ảnh xám"), ("rgb", "Ảnh màu RGB")], "gray", lambda key: on_mode(key))
    mode_seg.pack(fill="x")

    # -- Nhiễu
    b2 = section("Nhiễu")
    noise_seg = Segmented(b2, [(k, NOISE_CFG[k]["label"]) for k in NOISE_ORDER], state["noise"],
                          lambda key: on_noise(key), columns=3)
    noise_seg.pack(fill="x")
    lv_row = tk.Frame(b2, bg=C["surface"])
    lv_row.pack(fill="x", pady=(14, 4))
    # Đặt giá trị bên phải TRƯỚC để nó luôn có chỗ; nhãn bên trái co lại nếu thiếu chỗ
    level_val = tk.Label(lv_row, text="", bg=C["surface"], fg=C["text"], font=FM(10, True), anchor="e")
    level_val.pack(side="right", padx=(8, 0))
    level_name = tk.Label(lv_row, text="", bg=C["surface"], fg=C["muted"], font=F(10), anchor="w")
    level_name.pack(side="left", fill="x", expand=True)
    scale = ttk.Scale(b2, from_=0, to=40, orient="horizontal", style="S.Horizontal.TScale",
                      command=lambda v: on_scale(v))
    scale.pack(fill="x", pady=(2, 6))
    level_hint = tk.Label(b2, text="", bg=C["surface"], fg=C["subtle"], font=F(9), anchor="w", wraplength=268, justify="left")
    level_hint.pack(fill="x")
    # Ước lượng nhiễu từ ảnh nhiễu (không dùng ảnh gốc) và gợi ý bộ lọc
    tk.Label(b2, text="Ước lượng từ ảnh nhiễu", bg=C["surface"], fg=C["muted"], font=F(9, True), anchor="w"
             ).pack(fill="x", pady=(12, 2))
    analysis_lbl = tk.Label(b2, text="—", bg=C["surface"], fg=C["text"], font=F(9), anchor="w", wraplength=268, justify="left")
    analysis_lbl.pack(fill="x")
    suggest_btn = make_button(b2, "Dùng gợi ý cho bộ lọc A", lambda: use_suggestion())
    suggest_btn.pack(fill="x", pady=(8, 0))
    make_button(b2, "Giải thích kết quả", lambda: show_explain()).pack(fill="x", pady=(8, 0))

    # -- Bộ lọc
    b3 = section("Bộ lọc")
    title_to_key = {dc.FILTER_TITLES[n]: n for n in dc.EVERY_FILTER_NAMES}
    filter_titles = [dc.FILTER_TITLES[n] for n in dc.EVERY_FILTER_NAMES]
    small_label(b3, "Bộ lọc A (màu xanh)")
    combo_a = ttk.Combobox(b3, values=filter_titles, state="readonly", style="S.TCombobox", font=F(10))
    combo_a.set(dc.FILTER_TITLES[state["fa"]])
    combo_a.pack(fill="x", pady=(0, 8))
    small_label(b3, "Bộ lọc B (màu hồng)")
    combo_b = ttk.Combobox(b3, values=filter_titles, state="readonly", style="S.TCombobox", font=F(10))
    combo_b.set(dc.FILTER_TITLES[state["fb"]])
    combo_b.pack(fill="x", pady=(0, 8))
    for cb in (combo_a, combo_b):
        cb.bind("<<ComboboxSelected>>", lambda e: on_filter())
        cb.bind("<MouseWheel>", lambda e: "break")        # tránh đổi bộ lọc khi cuộn thanh bên
    small_label(b3, "Kích thước cửa sổ")
    k_seg = Segmented(b3, [(3, "3×3"), (5, "5×5"), (7, "7×7"), (9, "9×9")], state["k"], lambda key: on_k(key))
    k_seg.pack(fill="x")
    filter_hint = tk.Label(b3, text="", bg=C["surface"], fg=C["subtle"], font=F(9), anchor="w", wraplength=268, justify="left")
    filter_hint.pack(fill="x", pady=(8, 0))

    # -- Hiển thị
    b4 = section("Hiển thị")
    small_label(b4, "Chế độ xem")
    view_seg = Segmented(b4, [("grid", "Lưới"), ("slider", "Kéo thanh"), ("profile", "Hồ sơ")],
                         state["view"], lambda key: on_view(key))
    view_seg.pack(fill="x")
    aux_wrap = tk.Frame(b4, bg=C["surface"])
    aux_wrap.pack(fill="x", pady=(10, 0))
    small_label(aux_wrap, "Hình phụ dưới mỗi ảnh")
    aux_seg = Segmented(aux_wrap, [("sobel", "Sobel"), ("hist", "Histogram"), ("resid", "Bị loại"), ("nmap", "Bản đồ nhiễu"), ("none", "Không")],
                        state["aux"], lambda key: on_aux(key))
    aux_seg.pack(fill="x")
    view_hint = tk.Label(b4, text="", bg=C["surface"], fg=C["subtle"], font=F(9), anchor="w", wraplength=268, justify="left")
    view_hint.pack(fill="x", pady=(8, 0))

    tk.Frame(side_in, bg=C["border"], height=1).pack(fill="x", pady=14)
    make_button(side_in, "Tạo nhiễu mới", lambda: new_noise()).pack(fill="x")
    seed_lbl = tk.Label(side_in, text="", bg=C["surface"], fg=C["subtle"], font=F(9))
    seed_lbl.pack(anchor="w", pady=(8, 0))
    tk.Label(side_in, text="Ctrl+O mở ảnh · N nhiễu mới · Z xem vùng · Ctrl+S lưu", bg=C["surface"], fg=C["subtle"],
             font=F(8)).pack(anchor="w", pady=(10, 0))

    # ---------------- Vùng chính ----------------
    main = tk.Frame(root, bg=C["bg"])
    main.grid(row=2, column=2, sticky="nsew", padx=22, pady=20)
    root.rowconfigure(2, weight=1)
    root.columnconfigure(2, weight=1)

    # Bảng so sánh (đặt dưới cùng)
    tcard = tk.Frame(main, bg=C["surface"], highlightthickness=1, highlightbackground=C["border"])
    tcard.pack(side="bottom", fill="x", pady=(16, 0))
    tk.Label(tcard, text="So sánh kết quả", bg=C["surface"], fg=C["text"], font=F(11, True)
             ).pack(anchor="w", padx=18, pady=(14, 8))
    table = tk.Frame(tcard, bg=C["surface"])
    table.pack(fill="x", padx=18)
    for c, wgt in enumerate((4, 2, 2, 2, 2, 2, 2)):
        table.columnconfigure(c, weight=wgt, uniform="t")
    heads = ("", "PSNR", "Cải thiện", "MSE", "SSIM", "Biên F1", "Thời gian")
    head_lbls = []
    for c, h in enumerate(heads):
        hl = tk.Label(table, text=h, bg=C["surface"], fg=C["muted"], font=F(9, True), anchor="e" if c else "w")
        hl.grid(row=0, column=c, sticky="we", pady=(0, 6))
        head_lbls.append(hl)
    class Tip:
        """Khung chú thích nổi khi rê chuột vào một widget; nội dung lấy từ hàm `get` mỗi lần rê."""
        def __init__(self, widget, get):
            self.get, self.win = get, None
            widget.bind("<Enter>", self.show, add="+")
            widget.bind("<Leave>", self.hide, add="+")

        def show(self, e):
            self.hide()
            txt = self.get()
            if not txt:
                return
            self.win = tw = tk.Toplevel(root)
            tw.wm_overrideredirect(True)
            lb = tk.Label(tw, text=txt, bg="#101828", fg="#ffffff", font=F(9), justify="left", padx=12, pady=9,
                          wraplength=460)
            lb.pack()
            tw.update_idletasks()
            x = min(e.x_root + 14, root.winfo_screenwidth() - tw.winfo_width() - 8)
            y = e.y_root - tw.winfo_height() - 12
            if y < 0:
                y = e.y_root + 18
            tw.wm_geometry(f"+{max(0, x)}+{y}")

        def hide(self, _e=None):
            if self.win is not None:
                self.win.destroy()
                self.win = None

    tcells = {}
    row_defs = (("Ảnh nhiễu", C["noisy"]), ("Bộ lọc A", C["mean"]), ("Bộ lọc B", C["median"]))
    for i, (nm, col) in enumerate(row_defs, start=1):
        tk.Frame(table, bg=C["border"], height=1).grid(row=2 * i - 1, column=0, columnspan=7, sticky="we")
        first = tk.Frame(table, bg=C["surface"])
        first.grid(row=2 * i, column=0, sticky="we", pady=8)
        tk.Frame(first, bg=col, width=10, height=10).pack(side="left", padx=(0, 10))
        name_lbl = tk.Label(first, text=nm, bg=C["surface"], fg=C["text"], font=F(10, True))
        name_lbl.pack(side="left")
        tcells[(i, 0)] = name_lbl
        for c in range(1, 7):
            lbl = tk.Label(table, text="—", bg=C["surface"], fg=C["text"], font=FM(10), anchor="e")
            lbl.grid(row=2 * i, column=c, sticky="we")
            tcells[(i, c)] = lbl
            Tip(lbl, lambda i=i, c=c: cell_tooltip(state["rows"], state["noise"], i, c))
    for c in range(1, 7):
        Tip(head_lbls[c], lambda c=c: cell_tooltip(state["rows"], state["noise"], 2, c).split("\n", 1)[0]
            if state["rows"] else "")
    tk.Frame(tcard, bg=C["border"], height=1).pack(fill="x", padx=18, pady=(4, 0))
    verdict = tk.Label(tcard, text="", bg=C["surface"], fg=C["text"], font=F(10), anchor="w", justify="left")
    verdict.pack(fill="x", padx=18, pady=(10, 14))
    tcard.bind("<Configure>", lambda e: verdict.config(wraplength=max(300, e.width - 40)))

    view_host = tk.Frame(main, bg=C["bg"])
    view_host.pack(side="top", fill="both", expand=True)

    # ---- Chế độ 1: lưới 4 thẻ ảnh
    grid_frame = tk.Frame(view_host, bg=C["bg"])
    grid_frame.rowconfigure(0, weight=1)
    cards = []
    specs = ("Ảnh gốc", "Ảnh nhiễu", "Bộ lọc A", "Bộ lọc B")
    for col, ttl in enumerate(specs):
        color = CARD_COLORS[col]
        grid_frame.columnconfigure(col, weight=1, uniform="card")
        card = tk.Frame(grid_frame, bg=C["surface"], highlightthickness=1, highlightbackground=C["border"])
        card.grid(row=0, column=col, sticky="new", padx=(0 if col == 0 else 6, 0 if col == 3 else 6))
        inner = tk.Frame(card, bg=C["surface"])
        inner.pack(fill="x", padx=14, pady=14)
        head = tk.Frame(inner, bg=C["surface"])
        head.pack(fill="x")
        tk.Frame(head, bg=color, width=10, height=10).pack(side="left", padx=(0, 8))
        title = tk.Label(head, text=ttl, bg=C["surface"], fg=C["text"], font=F(11, True))
        title.pack(side="left")
        sub = tk.Label(inner, text="", bg=C["surface"], fg=C["muted"], font=F(9), anchor="w")
        sub.pack(fill="x", pady=(2, 10))
        img_cv = tk.Canvas(inner, bg=C["track"], highlightthickness=1, highlightbackground=C["border"],
                           cursor="hand2", width=200, height=200)
        img_cv.pack()
        aux_frame = tk.Frame(inner, bg=C["surface"])
        aux_frame.pack(fill="x", pady=(12, 0))
        aux_title = tk.Label(aux_frame, text="Biên Sobel", bg=C["surface"], fg=C["muted"], font=F(9, True))
        aux_title.pack(anchor="w", pady=(0, 6))
        aux_cv = tk.Canvas(aux_frame, bg=C["track"], highlightthickness=1, highlightbackground=C["border"],
                           cursor="hand2", width=200, height=200)
        aux_cv.pack()
        img_cv.bind("<Button-1>", lambda e, i=col: open_zoom(i, "img"))
        aux_cv.bind("<Button-1>", lambda e, i=col: open_zoom(i, {"sobel": "sob", "resid": "res", "nmap": "nmap"}.get(state["aux"], "img")))
        cards.append({"title": title, "sub": sub, "img": img_cv, "aux": aux_cv, "aux_frame": aux_frame, "aux_title": aux_title})

    # ---- Chế độ 2: kéo thanh so sánh trước/sau
    slider_frame = tk.Frame(view_host, bg=C["bg"])
    sctrl = tk.Frame(slider_frame, bg=C["bg"])
    sctrl.pack(fill="x", pady=(0, 10))
    tk.Label(sctrl, text="Bên trái", bg=C["bg"], fg=C["muted"], font=F(10)).pack(side="left")
    cmp_left = ttk.Combobox(sctrl, state="readonly", style="S.TCombobox", font=F(10), width=30)
    cmp_left.pack(side="left", padx=(8, 20))
    tk.Label(sctrl, text="Bên phải", bg=C["bg"], fg=C["muted"], font=F(10)).pack(side="left")
    cmp_right = ttk.Combobox(sctrl, state="readonly", style="S.TCombobox", font=F(10), width=30)
    cmp_right.pack(side="left", padx=8)
    slider_cv = tk.Canvas(slider_frame, bg=C["track"], highlightthickness=1, highlightbackground=C["border"],
                          cursor="sb_h_double_arrow")
    slider_cv.pack(fill="both", expand=True)
    slider_cache = {}

    # ---- Chế độ 3: hồ sơ mức xám theo dòng
    profile_frame = tk.Frame(view_host, bg=C["bg"])
    pctrl = tk.Frame(profile_frame, bg=C["bg"])
    pctrl.pack(fill="x", pady=(0, 10))
    tk.Label(pctrl, text="Dòng ảnh", bg=C["bg"], fg=C["muted"], font=F(10)).pack(side="left")
    prof_val = tk.Label(pctrl, text="y = —", bg=C["bg"], fg=C["text"], font=FM(10, True))
    prof_val.pack(side="right")
    prof_scale = ttk.Scale(pctrl, from_=0, to=100, orient="horizontal", style="S.Horizontal.TScale",
                           command=lambda v: on_prof_row(v))
    prof_scale.pack(side="left", fill="x", expand=True, padx=14)
    profile_cv = tk.Canvas(profile_frame, bg=C["surface"], highlightthickness=1, highlightbackground=C["border"])
    profile_cv.pack(fill="both", expand=True)

    # ---------------- Vẽ ----------------
    def layout_side():
        cw, ch = grid_frame.winfo_width(), grid_frame.winfo_height()
        if cw < 50 or ch < 50:
            return 200
        n = 2 if state["aux"] != "none" else 1
        side_w = cw / 4 - 12 - 32
        overhead = 90 + (38 if n == 2 else 0)
        side_h = (ch - overhead) / n
        return int(max(100, min(side_w, side_h, 420)))

    def draw(cv, arr, side):
        h, w = arr.shape[:2]
        s = side / max(h, w)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        im = Image.fromarray(arr).resize((nw, nh), Image.LANCZOS if s < 1 else Image.BILINEAR)
        ph = ImageTk.PhotoImage(im)
        state["refs"].append(ph)
        cv.config(width=side, height=side)
        cv.delete("all")
        cv.create_image(side // 2 + 1, side // 2 + 1, image=ph)

    def draw_hist(cv, arr, side, color):
        cv.config(width=side, height=side)
        cv.delete("all")
        vals = np.log1p(histogram_counts(dc.to_gray(arr), 64))   # thang log để thấy cả đỉnh muối tiêu lẫn phần thân
        vmax = max(float(vals.max()), 1e-9)
        pad_l, pad_t, pad_b = 8, 10, 20
        pw, ph = side - 2 * pad_l, side - pad_t - pad_b
        bw = pw / len(vals)
        for i, v in enumerate(vals):
            hh = ph * float(v) / vmax
            x0 = pad_l + i * bw
            cv.create_rectangle(x0, pad_t + ph - hh, x0 + bw, pad_t + ph, fill=color, outline="")
        cv.create_line(pad_l, pad_t + ph, pad_l + pw, pad_t + ph, fill=C["border2"])
        for v, anc in ((0, "w"), (128, "center"), (255, "e")):
            cv.create_text(pad_l + pw * v / 255.0, side - 9, text=str(v), fill=C["muted"], font=F(8), anchor=anc)

    def render_grid():
        rows = state["rows"]
        if not rows:
            return
        side = layout_side()
        state["refs"] = []
        for i, r in enumerate(rows):
            draw(cards[i]["img"], r["img"], side)
            if state["aux"] == "sobel":
                draw(cards[i]["aux"], r["sob"], side)
            elif state["aux"] == "hist":
                draw_hist(cards[i]["aux"], r["img"], side, CARD_COLORS[i])
            elif state["aux"] == "resid":
                draw(cards[i]["aux"], r["res"], side)
            elif state["aux"] == "nmap":
                draw(cards[i]["aux"], r["nmap"], side)

    def draw_slider():
        rows = state["rows"]
        if not rows:
            return
        cw, ch = slider_cv.winfo_width(), slider_cv.winfo_height()
        if cw < 60 or ch < 60:
            return
        li, ri = state["cmp"]
        left, right = rows[li]["img"], rows[ri]["img"]
        h, w = left.shape[:2]
        nw, nh = fit_size(w, h, cw - 4, ch - 4)
        key = (state["ver"], li, ri, nw, nh)
        if slider_cache.get("key") != key:
            rs = Image.LANCZOS if nw < w else Image.NEAREST
            slider_cache.update(key=key,
                                L=np.array(Image.fromarray(left).resize((nw, nh), rs)),
                                R=np.array(Image.fromarray(right).resize((nw, nh), rs)))
        xs = int(round(state["split"] * nw))
        ox, oy = (cw - nw) // 2, (ch - nh) // 2
        ph = ImageTk.PhotoImage(Image.fromarray(compose_split(slider_cache["L"], slider_cache["R"], xs)))
        state["slider_ref"] = ph
        state["slider_geo"] = (ox, nw)
        slider_cv.delete("all")
        slider_cv.create_image(ox, oy, image=ph, anchor="nw")
        x, cy = ox + xs, oy + nh // 2
        slider_cv.create_line(x, oy, x, oy + nh, fill="#ffffff", width=3)
        slider_cv.create_line(x, oy, x, oy + nh, fill=C["accent"], width=1)
        slider_cv.create_oval(x - 15, cy - 15, x + 15, cy + 15, fill="#ffffff", outline=C["accent"], width=2)
        slider_cv.create_text(x, cy, text="‹ ›", font=F(11, True), fill=C["accent"])
        for txt, px, anc in ((rows[li]["title"], ox + 10, "nw"), (rows[ri]["title"], ox + nw - 10, "ne")):
            t = slider_cv.create_text(px, oy + 10, text=txt, anchor=anc, font=F(10, True), fill=C["text"])
            x0, y0, x1, y1 = slider_cv.bbox(t)
            bg_r = slider_cv.create_rectangle(x0 - 6, y0 - 3, x1 + 6, y1 + 3, fill=C["surface"], outline=C["border2"])
            slider_cv.tag_lower(bg_r, t)

    def draw_profile():
        rows = state["rows"]
        if not rows:
            return
        cw, ch = profile_cv.winfo_width(), profile_cv.winfo_height()
        if cw < 120 or ch < 120:
            return
        y = state["prof_y"]
        ml, mr, mt, mb = 46, 18, 40, 30
        pw, ph = cw - ml - mr, ch - mt - mb
        profile_cv.delete("all")
        for v in (0, 64, 128, 192, 255):
            yy = mt + ph * (1 - v / 255.0)
            profile_cv.create_line(ml, yy, ml + pw, yy, fill=C["border"])
            profile_cv.create_text(ml - 8, yy, text=str(v), anchor="e", font=F(9), fill=C["muted"])
        w = rows[0]["img"].shape[1]
        for xv in (0, (w - 1) // 2, w - 1):
            xx = ml + pw * xv / max(w - 1, 1)
            profile_cv.create_text(xx, mt + ph + 14, text=str(xv), font=F(9), fill=C["muted"])
        for i, r in enumerate(rows):
            line = dc.to_gray(r["img"])[y, :].astype(float)        # ảnh màu: vẽ theo độ sáng
            xs = ml + pw * np.arange(len(line)) / max(len(line) - 1, 1)
            ys = mt + ph * (1 - line / 255.0)
            coords = np.column_stack([xs, ys]).ravel().tolist()
            profile_cv.create_line(*coords, fill=CARD_COLORS[i], width=2 if i in (0, 2, 3) else 1)
        x = ml
        for i, r in enumerate(rows):
            profile_cv.create_rectangle(x, 14, x + 10, 24, fill=CARD_COLORS[i], outline="")
            t = profile_cv.create_text(x + 15, 19, text=r["title"], anchor="w", font=F(9), fill=C["text"])
            x = profile_cv.bbox(t)[2] + 20

    def redraw():
        v = state["view"]
        if v == "grid":
            render_grid()
        elif v == "slider":
            draw_slider()
        else:
            draw_profile()

    layout_job = {"id": None}

    def schedule_redraw(_e=None):
        if layout_job["id"]:
            root.after_cancel(layout_job["id"])
        layout_job["id"] = root.after(60, redraw)

    grid_frame.bind("<Configure>", schedule_redraw)
    slider_cv.bind("<Configure>", schedule_redraw)
    profile_cv.bind("<Configure>", schedule_redraw)

    def on_slider_mouse(e):
        ox, nw = state["slider_geo"]
        state["split"] = min(1.0, max(0.0, (e.x - ox) / max(nw, 1)))
        draw_slider()

    slider_cv.bind("<Button-1>", on_slider_mouse)
    slider_cv.bind("<B1-Motion>", on_slider_mouse)

    def on_cmp(_e=None):
        state["cmp"] = (max(cmp_left.current(), 0), max(cmp_right.current(), 0))
        draw_slider()

    cmp_left.bind("<<ComboboxSelected>>", on_cmp)
    cmp_right.bind("<<ComboboxSelected>>", on_cmp)

    def on_prof_row(v):
        if state["prof_silent"] or not state["rows"]:
            return
        state["prof_y"] = int(round(float(v)))
        prof_val.config(text=f"y = {state['prof_y']}")
        draw_profile()

    def open_zoom(i, kind):
        rows = state["rows"]
        if not rows:
            return
        r = rows[i]
        arr = r[kind]
        top = tk.Toplevel(root)
        kind_name = {"sob": "Biên Sobel", "res": "Phần bị loại", "nmap": "Bản đồ nhiễu"}.get(kind, "Ảnh")
        top.title(f"{r['title']} - {kind_name}")
        top.configure(bg=C["surface"])
        top.transient(root)
        maxs = int(min(root.winfo_screenwidth(), root.winfo_screenheight()) * 0.8)
        h, w = arr.shape[:2]
        s = min(maxs / max(h, w), 2.5)
        im = Image.fromarray(arr).resize((int(w * s), int(h * s)), Image.LANCZOS if s < 1 else Image.NEAREST)
        ph = ImageTk.PhotoImage(im)
        lbl = tk.Label(top, image=ph, bg=C["surface"], cursor="hand2")
        lbl.image = ph
        lbl.pack(padx=16, pady=(16, 8))
        tk.Label(top, text=f"{r['title']}   ·   {r['sub']}   ·   nhấp hoặc nhấn Esc để đóng", bg=C["surface"],
                 fg=C["muted"], font=F(9)).pack(pady=(0, 14))
        lbl.bind("<Button-1>", lambda e: top.destroy())
        top.bind("<Escape>", lambda e: top.destroy())
        top.focus_set()

    def open_roi():
        """Cửa sổ 'Xem vùng': bấm hoặc kéo trên ảnh tổng quan để chọn vùng, 4 ảnh được cắt đúng vùng đó và phóng to
        (nội suy gần nhất, thấy rõ từng pixel) để so sánh chi tiết."""
        rows = state["rows"]
        if not rows:
            return
        top = tk.Toplevel(root)
        top.title("Xem vùng phóng to")
        top.configure(bg=C["surface"])
        top.transient(root)
        roi = {"cx": 0.5, "cy": 0.5, "zoom": 4, "refs": []}
        CROP = 250                                    # cạnh mỗi ô hiển thị (px)
        OV = 300                                      # cạnh ảnh tổng quan (px)
        left = tk.Frame(top, bg=C["surface"])
        left.pack(side="left", padx=16, pady=16, anchor="n")
        tk.Label(left, text="Ảnh tổng quan: bấm hoặc kéo để chọn vùng", bg=C["surface"], fg=C["muted"],
                 font=F(9)).pack(anchor="w", pady=(0, 6))
        ov = tk.Canvas(left, width=OV, height=OV, bg=C["track"], highlightthickness=0, cursor="crosshair")
        ov.pack()
        zbar = tk.Frame(left, bg=C["surface"])
        zbar.pack(anchor="w", pady=(10, 0))
        tk.Label(zbar, text="Phóng to:", bg=C["surface"], fg=C["muted"], font=F(9)).pack(side="left", padx=(0, 8))
        right = tk.Frame(top, bg=C["surface"])
        right.pack(side="left", padx=(0, 16), pady=16)
        tiles = []
        for i in range(4):
            fr = tk.Frame(right, bg=C["surface"])
            fr.grid(row=i // 2, column=i % 2, padx=6, pady=6)
            t = tk.Label(fr, text="", bg=C["surface"], fg=CARD_COLORS[i], font=F(10, True))
            t.pack(anchor="w")
            c = tk.Canvas(fr, width=CROP, height=CROP, bg=C["track"], highlightthickness=0)
            c.pack()
            tiles.append((t, c))

        def side_px(arr):
            return max(8, int(round(CROP / roi["zoom"])))

        def refresh():
            roi["refs"] = []
            base = rows[0]["img"]
            h, w = base.shape[:2]
            s = OV / max(h, w)
            ov.delete("all")
            im = Image.fromarray(base).resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.LANCZOS)
            ph = ImageTk.PhotoImage(im)
            roi["refs"].append(ph)
            ov.create_image(1, 1, image=ph, anchor="nw")
            y0, y1, x0, x1 = roi_box(h, w, roi["cx"], roi["cy"], side_px(base))
            ov.create_rectangle(x0 * s, y0 * s, x1 * s, y1 * s, outline=C["accent"], width=2)
            for i, (t, c) in enumerate(tiles):
                arr = rows[i]["img"]
                crop = arr[y0:y1, x0:x1]
                im2 = Image.fromarray(np.ascontiguousarray(crop)).resize((CROP, CROP), Image.NEAREST)
                ph2 = ImageTk.PhotoImage(im2)
                roi["refs"].append(ph2)
                c.delete("all")
                c.create_image(0, 0, image=ph2, anchor="nw")
                t.config(text=rows[i]["title"])

        def pick(e):
            base = rows[0]["img"]
            h, w = base.shape[:2]
            s = OV / max(h, w)
            roi["cx"] = min(max(e.x / (w * s), 0.0), 1.0)
            roi["cy"] = min(max(e.y / (h * s), 0.0), 1.0)
            refresh()

        def set_zoom(z):
            roi["zoom"] = z
            refresh()
        for z in (2, 4, 6, 8):
            make_button(zbar, f"{z}×", lambda z=z: set_zoom(z)).pack(side="left", padx=2)
        ov.bind("<Button-1>", pick)
        ov.bind("<B1-Motion>", pick)
        top.bind("<Escape>", lambda e: top.destroy())
        refresh()
        top.focus_set()

    # ---------------- Xử lý (chạy nền) ----------------
    results_q = queue.Queue()

    def set_busy(b):
        if b:
            status.config(text="Đang xử lý…", fg=C["warn"])
        else:
            status.config(text="Đã cập nhật", fg=C["good"])

    def current_img():
        """Ảnh đang xử lý: ảnh màu RGB hoặc ảnh xám tuỳ nút chọn chế độ."""
        return state["src"] if state["color"] else dc.to_gray(state["src"])

    def start_job():
        state["busy"], state["pending"] = True, False
        set_busy(True)
        args = (current_img(), state["noise"], state["level"][state["noise"]], state["fa"], state["fb"],
                state["k"], state["seed"])

        def work():
            try:
                results_q.put(("ok", compute_rows(*args), args))
            except Exception as e:
                results_q.put(("err", e, args))
        threading.Thread(target=work, daemon=True).start()
        root.after(30, poll)

    def poll():
        try:
            kind, payload, args = results_q.get_nowait()
        except queue.Empty:
            root.after(30, poll)
            return
        state["busy"] = False
        if kind == "ok":
            apply_result(payload, args)
        else:
            messagebox.showerror("Lỗi xử lý", str(payload))
        if state["pending"]:
            start_job()
        else:
            set_busy(False)

    def request():
        if state["busy"]:
            state["pending"] = True
        else:
            start_job()

    def fmt_psnr(p):
        return "∞" if p == float("inf") else f"{p:.2f} dB"

    def apply_result(rows, args):
        _img, noise, _lv, _fa, _fb, _k, seed = args
        state["rows"] = rows
        state["ver"] += 1
        noisy_r = rows[1]
        for i, r in enumerate(rows):
            cards[i]["title"].config(text=r["title"])
            cards[i]["sub"].config(text=r["sub"])

        # So sánh A / B ở slider
        names = [rows[0]["title"], rows[1]["title"], "Bộ lọc A: " + rows[2]["title"], "Bộ lọc B: " + rows[3]["title"]]
        for cb, idx in ((cmp_left, state["cmp"][0]), (cmp_right, state["cmp"][1])):
            cb.config(values=names)
            cb.current(idx)

        # Thanh chọn dòng cho hồ sơ mức xám
        h = rows[0]["img"].shape[0]
        if state["prof_y"] is None or state["prof_y"] >= h:
            state["prof_y"] = h // 2
        state["prof_silent"] = True
        try:
            prof_scale.config(to=h - 1)
            prof_scale.set(state["prof_y"])
        finally:
            state["prof_silent"] = False
        prof_val.config(text=f"y = {state['prof_y']}")

        # Bảng so sánh: đánh dấu bên tốt hơn giữa A và B
        a_r, b_r = rows[2], rows[3]
        best = {"psnr": None, "ssim": None, "f1": None}
        if noise not in ("none", "given") and a_r["title"] != b_r["title"]:
            for key, eps in (("psnr", 0.005), ("ssim", 0.0005), ("f1", 0.0005)):
                if abs(a_r[key] - b_r[key]) > eps and a_r[key] != float("inf") and b_r[key] != float("inf"):
                    best[key] = 2 if a_r[key] > b_r[key] else 3
        given = noise == "given"
        if given and state["auto_ab"]:
            # Lần đầu với ảnh mới: A = gợi ý thứ hai, B = trung bình 3×3 (mốc đối chứng thô) để thấy bộ lọc tự chọn hơn bao nhiêu
            state["auto_ab"] = False
            sug = rows[0]["analysis"]["suggestions"]
            state["fa"] = sug[1] if len(sug) > 1 else "gaussian"
            state["fb"], state["k"] = "mean", 3
            combo_a.set(dc.FILTER_TITLES[state["fa"]])
            combo_b.set(dc.FILTER_TITLES[state["fb"]])
            k_seg.set(3, False)
            update_hints()
            state["pending"] = True          # tính lại với A/B mới
        for c, h in enumerate(("", "σ ước lượng", "Giảm σ", "", "", "", "Thời gian") if given else heads):
            head_lbls[c].config(text=h)
        for ti in (1, 2, 3):
            r = rows[ti]
            if given:
                tcells[(ti, 0)].config(text=r["title"])
                tcells[(ti, 1)].config(text=f"{r['sigma']:.2f}", font=FM(10, False), fg=C["text"])
                tcells[(ti, 2)].config(text=f"{rows[0]['sigma'] - r['sigma']:+.2f}", fg=C["text"])
                for c in (3, 4, 5):
                    tcells[(ti, c)].config(text="", fg=C["subtle"])
                tcells[(ti, 6)].config(text=f"{r['ms']:.1f} ms")
                continue
            tcells[(ti, 0)].config(text="Ảnh nhiễu" if ti == 1 else r["title"])
            p = r["psnr"]
            tcells[(ti, 1)].config(text=fmt_psnr(p), font=FM(10, ti == best["psnr"]),
                                   fg=C["good"] if ti == best["psnr"] else C["text"])
            if ti == 1 or noisy_r["psnr"] == float("inf") or p == float("inf"):
                tcells[(ti, 2)].config(text="—", fg=C["subtle"])
            else:
                tcells[(ti, 2)].config(text=f"{p - noisy_r['psnr']:+.2f} dB", fg=C["text"])
            tcells[(ti, 3)].config(text=f"{r['mse']:.1f}")
            tcells[(ti, 4)].config(text=f"{r['ssim']:.3f}", font=FM(10, ti == best["ssim"]),
                                   fg=C["good"] if ti == best["ssim"] else C["text"])
            tcells[(ti, 5)].config(text=f"{r['f1']:.3f}", font=FM(10, ti == best["f1"]),
                                   fg=C["good"] if ti == best["f1"] else C["text"])
            tcells[(ti, 6)].config(text="—" if r["ms"] is None else f"{r['ms']:.1f} ms")
        verdict.config(text=verdict_text(rows, noise))
        seed_lbl.config(text=f"Hạt giống ngẫu nhiên: {seed}")
        an = rows[1].get("analysis") or rows[0].get("analysis")
        state["suggest"] = an["suggestions"][0] if an else None
        analysis_lbl.config(text=an["text"] if an else "Chưa thêm nhiễu nên không có gì để ước lượng.")
        seed_lbl.config(text="Không thêm nhiễu: lọc trực tiếp ảnh đầu vào" if given else f"Hạt giống ngẫu nhiên: {seed}")
        suggest_btn.config(text=f"Dùng gợi ý: {dc.FILTER_TITLES[state['suggest']]}" if an else "Dùng gợi ý cho bộ lọc A")
        redraw()

    # ---------------- Sự kiện giao diện ----------------
    def sync_info():
        h, w = state["src"].shape[:2]
        info_name.config(text=state["name"])
        if state["color"]:
            kind = "ảnh màu RGB 8-bit" if not is_gray_rgb(state["src"]) else "ảnh xám (3 kênh bằng nhau)"
        else:
            kind = "ảnh xám 8-bit"
        info_meta.config(text=f"{w}×{h} px  ·  {kind}")
        mode_seg.set("rgb" if state["color"] else "gray", False)

    def sync_noise_ui():
        n = state["noise"]
        cfg = NOISE_CFG[n]
        state["silent"] = True
        try:
            scale.config(from_=cfg["rng"][0], to=cfg["rng"][1])
            level_name.config(text=cfg["name"])
            level_hint.config(text=cfg["hint"])
            scale.set(state["level"][n])
            scale.state(["disabled"] if n == "none" else ["!disabled"])
        finally:
            state["silent"] = False
        update_level_label()

    def update_level_label():
        n = state["noise"]
        level_val.config(text=NOISE_CFG[n]["fmt"](state["level"][n]))

    def update_hints():
        notes = []
        for name in dict.fromkeys((state["fa"], state["fb"])):
            if name == "nlm":
                notes.append("Non-local means: tự cài đặt, tìm kiếm 11×11, patch 7×7; không phụ thuộc cỡ cửa sổ k.")
            elif name == "adaptive":
                s = dc.adaptive_smax(state["k"])
                notes.append(f"Trung vị thích nghi: cửa sổ tăng dần từ 3×3 đến tối đa {s}×{s}.")
            elif name == "alpha":
                notes.append("Trung bình cắt α: bỏ d/2 giá trị nhỏ nhất và d/2 lớn nhất, d = (k²−1)/2.")
            elif name == "bilateral":
                notes.append("Song phương: σ không gian = max(1, k/3), σ mức xám = 30.")
        filter_hint.config(text="\n".join(notes))
        hints = {"grid": "Nhấp vào một ảnh để phóng to.",
                 "slider": "Kéo (nhấn giữ và rê chuột) để so sánh hai ảnh cùng vị trí.",
                 "profile": "Đường mức xám dọc một dòng ảnh (ảnh màu: theo độ sáng); kéo thanh để đổi dòng."}
        view_hint.config(text=hints[state["view"]])

    debounce = {"id": None}

    def on_scale(v):
        if state["silent"]:
            return
        val = int(round(float(v)))
        n = state["noise"]
        if val == state["level"][n]:
            return
        state["level"][n] = val
        update_level_label()
        if debounce["id"]:
            root.after_cancel(debounce["id"])
        debounce["id"] = root.after(120, request)

    def on_noise(key):
        state["noise"] = key
        state["auto_ab"] = key == "given"
        sync_noise_ui()
        request()

    def on_k(key):
        state["k"] = int(key)
        update_hints()
        request()

    def on_filter():
        state["fa"] = title_to_key.get(combo_a.get(), state["fa"])
        state["fb"] = title_to_key.get(combo_b.get(), state["fb"])
        update_hints()
        request()

    def on_aux(key):
        state["aux"] = key
        for c in cards:
            if key == "none":
                c["aux_frame"].pack_forget()
            else:
                c["aux_frame"].pack(fill="x", pady=(12, 0))
                c["aux_title"].config(text={"sobel": "Biên Sobel", "hist": "Histogram (thang log)",
                                            "resid": "Phần bị loại (xám = 0)",
                                            "nmap": "Bản đồ nhiễu (vàng = mạnh, đỏ = xung)"}[key])
        root.after(20, redraw)

    def on_view(key):
        state["view"] = key
        for f in (grid_frame, slider_frame, profile_frame):
            f.pack_forget()
        {"grid": grid_frame, "slider": slider_frame, "profile": profile_frame}[key].pack(fill="both", expand=True)
        if key == "grid":
            aux_wrap.pack(fill="x", pady=(10, 0), after=view_seg)
        else:
            aux_wrap.pack_forget()
        update_hints()
        root.after(40, redraw)

    def open_image():
        p = filedialog.askopenfilename(title="Chọn ảnh",
                                       filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("Tất cả", "*.*")])
        if not p:
            return
        try:
            rgb = dc.load_image(p, MAXSIDE, color=True)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không đọc được ảnh:\n{e}")
            return
        state["noise"] = "given"             # ảnh người dùng mở: coi là ảnh đã có nhiễu, chỉ khử nhiễu
        noise_seg.set("given", False)
        sync_noise_ui()
        set_source(rgb, os.path.basename(p), color=not is_gray_rgb(rgb))

    def set_source(rgb, name, color):
        """Đặt ảnh nguồn (RGB). Ảnh thực chất là xám thì mặc định chế độ xám."""
        state["src"], state["name"], state["color"], state["prof_y"] = rgb, name, color, None
        state["auto_ab"] = state["noise"] == "given"
        sync_info()
        request()

    def use_sample():
        """Nút 'Ảnh mẫu': lần lượt chuyển camera (xám) -> astronaut (màu) -> coffee (màu)."""
        state["sample_i"] = (state["sample_i"] + 1) % len(samples)
        if state["noise"] == "given":                      # đang ở chế độ ảnh có sẵn nhiễu: đưa ảnh mẫu ĐÃ NHIỄU
            name, rgb = noisy_sample(state["sample_i"], samples)
        else:
            name, rgb = samples[state["sample_i"]]
        set_source(rgb, name, color=not is_gray_rgb(rgb))

    def on_mode(key):
        state["color"] = key == "rgb"
        sync_info()
        request()

    def use_suggestion():
        sug = state["suggest"]
        if not sug:
            return
        state["fa"] = sug
        combo_a.set(dc.FILTER_TITLES[sug])
        update_hints()
        request()

    def new_noise():
        state["seed"] += 1
        request()

    def save_result():
        rows = state["rows"]
        if not rows:
            return
        os.makedirs("results", exist_ok=True)
        panel = compose_panel(rows, state["aux"] == "sobel")
        fn = filedialog.asksaveasfilename(title="Lưu ảnh so sánh", initialdir="results",
                                          initialfile=f"demo_{int(time.time())}.png",
                                          defaultextension=".png", filetypes=[("PNG", "*.png")])
        if not fn:
            return
        Image.fromarray(panel).save(fn)
        messagebox.showinfo("Đã lưu", f"Đã lưu ảnh so sánh:\n{os.path.abspath(fn)}")

    def show_explain():
        rows = state["rows"]
        if not rows:
            return
        cfg_noise = state["noise"]
        txt = explain_text(rows, cfg_noise, state["level"][cfg_noise], state["k"])
        win = tk.Toplevel(root)
        win.title("Giải thích kết quả")
        win.configure(bg=C["surface"])
        t = tk.Text(win, wrap="word", width=96, height=30, bg=C["surface"], fg=C["text"], font=F(10),
                    relief="flat", padx=16, pady=14)
        t.insert("1.0", txt)
        t.config(state="disabled")
        t.pack(fill="both", expand=True)

    def save_filtered():
        """Ghi ảnh nhiễu và hai ảnh đã lọc (A, B) ra một thư mục."""
        rows = state["rows"]
        if not rows:
            return
        os.makedirs("results", exist_ok=True)
        folder = filedialog.askdirectory(title="Chọn thư mục lưu ảnh đã lọc", initialdir="results")
        if not folder:
            return
        stem = os.path.splitext(state["name"])[0]
        try:
            paths = save_outputs(rows, folder, stem, state["k"])
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không lưu được ảnh:\n{e}")
            return
        messagebox.showinfo("Đã lưu", "Đã lưu 3 ảnh:\n" + "\n".join(os.path.basename(p) for p in paths)
                            + f"\n\nThư mục: {os.path.abspath(folder)}")

    root.bind("<Control-o>", lambda e: open_image())
    root.bind("<Control-s>", lambda e: save_result())
    root.bind("<n>", lambda e: new_noise())
    root.bind("<z>", lambda e: open_roi())

    on_view(state["view"])
    on_aux(state["aux"])
    sync_info()
    sync_noise_ui()
    update_hints()
    root.after(150, request)
    root.mainloop()