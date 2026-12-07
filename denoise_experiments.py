# -*- coding: utf-8 -*-
"""
denoise_experiments.py - THỰC NGHIỆM (chạy bằng: python de7_khu_nhieu.py [--quick] [--out results])

  E0  Kiểm chứng cài đặt tự viết với OpenCV / scikit-image / bản vòng lặp
  E1  Bộ ảnh và ví dụ 5 loại nhiễu
  E2  MSE / PSNR / SSIM: mọi ảnh x loại nhiễu x mức nhiễu x bộ lọc x kích thước cửa sổ
  E3  Hình trực quan kết quả khử nhiễu
  E4  Bảo toàn biên bằng Sobel (Precision / Recall / F1 / tương quan gradient)
  E5  Thời gian xử lý (tự cài đặt so với OpenCV)
  E6  Nhiễu hỗn hợp (Gauss + muối tiêu) và các chuỗi lọc kép
  E7  Histogram minh hoạ
  E8  Ảnh màu RGB
  E9  Thống kê lặp (trung bình ± độ lệch chuẩn, so sánh ghép cặp)
  E10 Bộ lọc bổ sung (Perona-Malik, Guided, Wiener cục bộ)
  E11 Nhiễu hỗn hợp: lọc một bước và hai bước
  E12 Bộ lọc trong giáo trình (hình học, điều hoà, phản điều hoà, min, max, điểm giữa)
  E13 Ảnh màu: Non-local means trong RGB và YCbCr
Kết quả (hình PNG, bảng CSV, results.json) được lưu vào thư mục --out (mặc định: results/).
"""
import csv
import glob
import json
import os
import time

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from skimage import color, data, transform                       # noqa: E402
from skimage.metrics import structural_similarity                # noqa: E402

import denoise_core as dc                                        # noqa: E402

SEED = 2026
MAXSIDE = 512

# Mức nhiễu của từng loại (tăng dần độ mạnh; riêng Poisson: peak GIẢM thì nhiễu TĂNG)
NOISE_LEVELS = {
    "gauss": [10, 20, 30, 40],
    "sp": [0.02, 0.05, 0.10, 0.20, 0.30],
    "uniform": [20, 40, 60],
    "speckle": [0.1, 0.2, 0.3],
    "poisson": [60, 30, 10],
}
NOISE_TITLE = {
    "gauss": "Gauss (σ)", "sp": "Muối tiêu (mật độ)", "uniform": "Đồng nhất (biên độ a)",
    "speckle": "Speckle (σ)", "poisson": "Poisson (peak)",
}
QUICK_LEVELS = {"gauss": [20], "sp": [0.05, 0.10], "uniform": [40], "speckle": [0.2], "poisson": [30]}

COLORS = {"noisy": "black", "mean": "tab:blue", "median": "tab:red", "gaussian": "tab:green",
          "bilateral": "tab:purple", "alpha": "tab:orange", "adaptive": "tab:brown", "nlm": "tab:cyan"}


# ----------------------------------------------------------------------------
# Tiện ích
# ----------------------------------------------------------------------------
def mkey(name, k):
    """Khoá phương pháp, ví dụ 'median3', 'adaptive0', 'nlm0', 'noisy0'."""
    return f"{name}{k if name in dc.K_FILTERS else 0}"


def noise_label(ntype, level):
    return {"gauss": f"Gauss σ = {level}", "sp": f"Muối tiêu {level * 100:g}%", "uniform": f"Đồng nhất ±{level}",
            "speckle": f"Speckle σ = {level}", "poisson": f"Poisson peak = {level}"}[ntype]


def make_noise(ntype, img, level, rng):
    return dc.NOISE_FUNCS[ntype](img, level, rng)


def to_gray_u8(rgb):
    return (color.rgb2gray(rgb) * 255).round().astype(np.uint8)


def make_synthetic(n=256):
    """Ảnh tổng hợp có biên rõ ràng: nền xám, hình chữ nhật sáng, hình tròn tối, thanh dọc."""
    img = np.full((n, n), 90, np.uint8)
    img[40:120, 30:150] = 200
    yy, xx = np.mgrid[:n, :n]
    img[(yy - 170) ** 2 + (xx - 170) ** 2 < 55 ** 2] = 30
    img[150:230, 40:60] = 240
    return img


def load_datasets(quick):
    """Trả về (ảnh xám, ảnh màu). Ảnh riêng đặt trong images/ cũng được thêm vào."""
    coffee = transform.resize(data.coffee(), (400, 600), anti_aliasing=True)
    coffee = (coffee * 255).round().astype(np.uint8)
    astro = data.astronaut()
    gray = {"camera": data.camera(), "astronaut": to_gray_u8(astro), "coffee": to_gray_u8(coffee), "moon": data.moon()}
    rgb = {"astronaut": astro, "coffee": coffee}
    for fp in sorted(glob.glob("images/*.png") + glob.glob("images/*.jpg") + glob.glob("images/*.jpeg")):
        name = os.path.splitext(os.path.basename(fp))[0]
        try:
            gray[name] = dc.load_image(fp, MAXSIDE, color=False)
            rgb[name] = dc.load_image(fp, MAXSIDE, color=True)
        except Exception as e:                                    # ảnh hỏng thì bỏ qua
            print(f"  (bỏ qua {fp}: {e})")
    if quick:
        gray = {"camera": data.camera()[::2, ::2].copy()}
        rgb = {"astronaut": astro[::2, ::2].copy()}
    return gray, rgb


def timeit(fn, *args, reps=3):
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t)
    return best * 1000


def show(a, ax, title, **kw):
    a_cmap = "gray" if a.ndim == 2 else None
    ax.imshow(a, cmap=a_cmap, vmin=0 if a.ndim == 2 else None, vmax=255 if a.ndim == 2 else None, **kw)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def save(fig, out, name, hspace=None, **kw):
    fig.tight_layout()
    if hspace is not None:                 # chừa chỗ cho tiêu đề 2 dòng của hàng dưới
        fig.subplots_adjust(hspace=hspace)
    fig.savefig(f"{out}/{name}", **kw)
    plt.close(fig)


def table(rows, header, widths=None):
    """In bảng văn bản gọn ra console."""
    widths = widths or [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    line = "  ".join(str(h).ljust(w) for h, w in zip(header, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))


# ----------------------------------------------------------------------------
def run(quick=False, out="results"):
    t_start = time.time()
    os.makedirs(out, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["figure.dpi"] = 110
    levels_all = QUICK_LEVELS if quick else NOISE_LEVELS
    kernels = (3, 5) if quick else (3, 5, 7)
    images, color_images = load_datasets(quick)
    synthetic = make_synthetic(128 if quick else 256)
    cam = images["camera"]
    results = {"config": {"quick": quick, "seed": SEED, "kernels": list(kernels), "images": list(images),
                          "color_images": list(color_images), "noise_levels": {k: list(v) for k, v in levels_all.items()}}}
    print(f"Ảnh xám: {list(images)} | ảnh màu: {list(color_images)} | chế độ {'NHANH' if quick else 'ĐẦY ĐỦ'}")

    # ------------------------------------------------------------------------
    # E0. Kiểm chứng cài đặt tự viết
    # ------------------------------------------------------------------------
    print("\n[E0] Kiểm chứng cài đặt với OpenCV / scikit-image ...")
    rng = np.random.default_rng(SEED)
    chk = {}
    sp_t = dc.add_salt_pepper_noise(cam, 0.1, rng)
    g_t = dc.add_gaussian_noise(cam, 20, rng)

    def maxdiff(a, b):
        return int(np.abs(a.astype(int) - b.astype(int)).max())

    for k in kernels:
        chk[f"mean_k{k}_maxdiff"] = maxdiff(dc.mean_filter(sp_t, k), cv2.blur(sp_t, (k, k), borderType=cv2.BORDER_REFLECT_101))
        # medianBlur của OpenCV đệm biên kiểu 'replicate' (tương ứng np.pad mode='edge')
        chk[f"median_k{k}_maxdiff"] = maxdiff(dc.median_filter(sp_t, k), cv2.medianBlur(sp_t, k))
        sg = dc.default_gaussian_sigma(k)
        chk[f"gaussian_k{k}_maxdiff"] = maxdiff(
            dc.gaussian_filter(g_t, k), cv2.GaussianBlur(g_t, (k, k), sg, borderType=cv2.BORDER_REFLECT_101))
        ss = max(1.0, k / 3.0)
        # OpenCV có thể cắt cụt thay vì làm tròn ở bước cuối nên chênh lệch tối đa là 1 mức xám
        chk[f"bilateral_k{k}_maxdiff"] = maxdiff(
            dc.bilateral_filter(g_t, k, ss, 30.0, circular=True),
            cv2.bilateralFilter(g_t, k, 30.0, ss, borderType=cv2.BORDER_REFLECT_101))
        n = k * k
        chk[f"alpha_d{n - 1}_equals_median_k{k}"] = bool(np.array_equal(dc.alpha_trimmed_mean_filter(sp_t, k, n - 1), dc.median_filter(sp_t, k)))
        chk[f"alpha_d0_vs_mean_interior_k{k}_maxdiff"] = maxdiff(
            dc.alpha_trimmed_mean_filter(sp_t, k, 0)[k:-k, k:-k], dc.mean_filter(sp_t, k)[k:-k, k:-k])
    small = cam[:48, :48]
    small_sp = dc.add_salt_pepper_noise(small, 0.4, rng)
    chk["naive_equals_vectorized_mean"] = bool(np.array_equal(dc.mean_filter_naive(small, 5), dc.mean_filter(small, 5)))
    chk["naive_equals_vectorized_median"] = bool(np.array_equal(dc.median_filter_naive(small, 5), dc.median_filter(small, 5)))
    chk["naive_equals_vectorized_alpha"] = bool(np.array_equal(dc.alpha_trimmed_mean_filter_naive(small, 5, 8), dc.alpha_trimmed_mean_filter(small, 5, 8)))
    chk["naive_equals_vectorized_adaptive"] = bool(np.array_equal(dc.adaptive_median_filter_naive(small_sp, 7), dc.adaptive_median_filter(small_sp, 7)))
    gx = cv2.Sobel(cam, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(cam, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    chk["sobel_maxdiff"] = float(np.abs(dc.sobel_magnitude(cam) - np.hypot(gx, gy)).max())
    ref_ssim = structural_similarity(cam, g_t, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    chk["ssim_abs_diff_vs_skimage"] = float(abs(dc.ssim(cam, g_t) - ref_ssim))
    chk["noise_sigma_estimate_for_true_20"] = dc.estimate_noise_sigma(g_t)
    # Non-local means tự cài đặt: không trùng từng pixel với OpenCV (khác công thức trọng số) nên so PSNR
    chk["nlm_own_psnr_gauss20"] = dc.psnr(cam, dc.nlm_filter(g_t))
    chk["nlm_opencv_psnr_gauss20"] = dc.psnr(cam, dc.nlm_filter_cv(g_t))
    # Lọc theo dải (ảnh lớn) phải cho kết quả GIỐNG HỆT lọc cả ảnh
    tile_src = sp_t[:150, :120]
    chk["tiled_equals_full_all_filters"] = bool(all(
        np.array_equal(dc.apply_filter_tiled(nm, tile_src, k, band=48), dc.apply_filter(nm, tile_src, k))
        for nm, k in [(n, 5) for n in dc.K_FILTERS] + [("adaptive", 5), ("nlm", 3)]))
    results["verification"] = chk
    for key, val in chk.items():
        print(f"   {key}: {val}")

    # ------------------------------------------------------------------------
    # E1. Bộ ảnh và ví dụ nhiễu
    # ------------------------------------------------------------------------
    print("\n[E1] Hình bộ ảnh và ví dụ nhiễu ...")
    tiles = list(images.items()) + [("synthetic", synthetic)] + [(f"{n} (màu)", im) for n, im in color_images.items()]
    fig, ax = plt.subplots(1, len(tiles), figsize=(2.9 * len(tiles), 3.2))
    ax = np.atleast_1d(ax)
    for a, (name, im) in zip(ax, tiles):
        show(im, a, f"{name} {im.shape[1]}x{im.shape[0]}")
    save(fig, out, "fig01_dataset.png")

    rng = np.random.default_rng(SEED)
    examples = [("Ảnh gốc", cam)]
    for ntype, lv in (("gauss", 20), ("sp", 0.05), ("uniform", 40), ("speckle", 0.2), ("poisson", 30)):
        examples.append((noise_label(ntype, lv), make_noise(ntype, cam, lv, rng)))
    fig, ax = plt.subplots(2, 3, figsize=(12, 8.2))
    for a, (t, im) in zip(ax.ravel(), examples):
        show(im, a, t if t == "Ảnh gốc" else f"{t}\nPSNR = {dc.psnr(cam, im):.2f} dB, SSIM = {dc.ssim(cam, im):.3f}")
    save(fig, out, "fig02_noise_examples.png")

    # ------------------------------------------------------------------------
    # E2. MSE / PSNR / SSIM
    # ------------------------------------------------------------------------
    print("\n[E2] MSE / PSNR / SSIM trên mọi tổ hợp (có thể mất vài phút) ...")
    specs = [(nm, k) for nm in dc.K_FILTERS for k in kernels] + [("adaptive", 0), ("nlm", 0)]
    rows = []        # (noise, level, image, method_key, mse, psnr, ssim)
    rng = np.random.default_rng(SEED)
    total = len(images) * sum(len(v) for v in levels_all.values())
    done = 0
    for name, im in images.items():
        for ntype, levels in levels_all.items():
            for lv in levels:
                noisy = make_noise(ntype, im, lv, rng)
                rows.append((ntype, lv, name, "noisy0", dc.mse(im, noisy), dc.psnr(im, noisy), dc.ssim(im, noisy)))
                for nm, k in specs:
                    o = dc.apply_filter(nm, noisy, k)
                    rows.append((ntype, lv, name, mkey(nm, k), dc.mse(im, o), dc.psnr(im, o), dc.ssim(im, o)))
                done += 1
                if done % 6 == 0 or done == total:
                    print(f"   {done}/{total} tổ hợp (ảnh x nhiễu x mức) ...")
    with open(f"{out}/table_mse_psnr_ssim_all.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["noise", "level", "image", "method", "MSE", "PSNR", "SSIM"])
        w.writerows(rows)

    method_keys = ["noisy0"] + [mkey(nm, k) for nm, k in specs]

    def avg(ntype, level, mk, idx):
        return float(np.mean([r[idx] for r in rows if r[0] == ntype and r[1] == level and r[3] == mk]))

    summary = {}
    for ntype, levels in levels_all.items():
        for lv in levels:
            summary[f"{ntype}_{lv}"] = {mk: {"mse": avg(ntype, lv, mk, 4), "psnr": avg(ntype, lv, mk, 5), "ssim": avg(ntype, lv, mk, 6)}
                                        for mk in method_keys}
    results["psnr_summary"] = summary

    # phương pháp tốt nhất theo từng điều kiện (trung bình trên các ảnh)
    best_rows = []
    for ntype, levels in levels_all.items():
        for lv in levels:
            s = summary[f"{ntype}_{lv}"]
            cands = [mk for mk in method_keys if mk != "noisy0"]
            bp = max(cands, key=lambda m: s[m]["psnr"])
            bs = max(cands, key=lambda m: s[m]["ssim"])
            best_rows.append((ntype, lv, bp, round(s[bp]["psnr"], 2), bs, round(s[bs]["ssim"], 3)))
    with open(f"{out}/table_best_by_condition.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["noise", "level", "best_by_PSNR", "PSNR", "best_by_SSIM", "SSIM"])
        w.writerows(best_rows)
    results["best_by_condition"] = [dict(zip(["noise", "level", "best_psnr", "psnr", "best_ssim", "ssim"], r)) for r in best_rows]

    def mk_label(mk):
        if mk == "noisy0":
            return "Ảnh nhiễu"
        base = mk.rstrip("0123456789")
        k = int(mk[len(base):])
        return dc.filter_label(base, k if k else 3)

    # Hình PSNR / SSIM theo mức nhiễu (k = 3 cho các bộ lọc có cửa sổ)
    plot_keys = ["noisy0"] + [mkey(nm, 3) for nm in dc.K_FILTERS] + ["adaptive0", "nlm0"]
    ntypes = list(levels_all)
    fig, ax = plt.subplots(2, len(ntypes), figsize=(4.4 * len(ntypes), 8), squeeze=False)
    for j, ntype in enumerate(ntypes):
        lvs = levels_all[ntype]
        for i, (metric, ylab) in enumerate((("psnr", "PSNR trung bình (dB)"), ("ssim", "SSIM trung bình"))):
            a = ax[i, j]
            for mk in plot_keys:
                base = mk.rstrip("0123456789")
                a.plot(lvs, [summary[f"{ntype}_{l}"][mk][metric] for l in lvs], marker="o", ms=4,
                       color=COLORS[base], ls="--" if mk == "noisy0" else "-", label=mk_label(mk))
            a.set_xlabel(NOISE_TITLE[ntype]); a.set_ylabel(ylab); a.grid(alpha=.3)
            if ntype == "poisson":
                a.invert_xaxis()
            if i == 0:
                a.set_title(NOISE_TITLE[ntype])
    ax[0, 0].legend(fontsize=7)
    save(fig, out, "fig05_psnr_vs_noise.png")

    # Hình PSNR / SSIM theo kích thước cửa sổ (Gauss 20, muối tiêu 10% hoặc 5% khi chạy nhanh)
    kcases = (("gauss", 20, "Nhiễu Gauss σ = 20"), ("sp", 0.10 if 0.10 in levels_all["sp"] else levels_all["sp"][0], "Nhiễu muối tiêu"))
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for j, (ntype, lv, ttl) in enumerate(kcases):
        for i, (metric, ylab) in enumerate((("psnr", "PSNR trung bình (dB)"), ("ssim", "SSIM trung bình"))):
            a = ax[i, j]
            for nm in dc.K_FILTERS:
                a.plot(kernels, [summary[f"{ntype}_{lv}"][mkey(nm, k)][metric] for k in kernels], "-o", color=COLORS[nm], label=dc.FILTER_TITLES[nm])
            a.axhline(summary[f"{ntype}_{lv}"]["noisy0"][metric], color="k", ls="--", label="Ảnh nhiễu")
            a.set_xticks(kernels); a.set_xlabel("Kích thước cửa sổ k"); a.set_ylabel(ylab); a.grid(alpha=.3)
            if i == 0:
                a.set_title(f"{ttl} ({noise_label(ntype, lv)})" if ntype == "sp" else ttl)
    ax[0, 0].legend(fontsize=8)
    save(fig, out, "fig06_psnr_vs_kernel.png")

    # ------------------------------------------------------------------------
    # E3. Hình trực quan kết quả khử nhiễu
    # ------------------------------------------------------------------------
    print("\n[E3] Hình trực quan kết quả khử nhiễu ...")
    ch, cw = cam.shape
    y0, x0 = ch // 3, cw // 3
    cs = min(200, ch // 2, cw // 2)

    def grid_fig(noisy, title, fname):
        items = [("Ảnh nhiễu", noisy)] + [(dc.filter_label(nm, 3), dc.apply_filter(nm, noisy, 3)) for nm in dc.FILTER_NAMES]
        fig, ax = plt.subplots(2, 4, figsize=(15, 8))
        for a, (t, im) in zip(ax.ravel(), items):
            show(im[y0:y0 + cs, x0:x0 + cs], a, f"{t}\nPSNR = {dc.psnr(cam, im):.2f} dB | SSIM = {dc.ssim(cam, im):.3f}")
        fig.suptitle(title, y=1.0)
        save(fig, out, fname, hspace=0.3, bbox_inches="tight")

    rng = np.random.default_rng(SEED + 1)
    grid_fig(dc.add_gaussian_noise(cam, 20, rng), f"Khử nhiễu Gauss (σ = 20) - vùng cắt {cs}x{cs} của ảnh camera", "fig03_gauss_results.png")
    grid_fig(dc.add_salt_pepper_noise(cam, 0.10, rng), f"Khử nhiễu muối tiêu (10%) - vùng cắt {cs}x{cs} của ảnh camera", "fig04_sp_results.png")
    grid_fig(dc.add_speckle_noise(cam, 0.2, rng), f"Khử nhiễu speckle (σ = 0.2) - vùng cắt {cs}x{cs} của ảnh camera", "fig04b_speckle_results.png")

    # ------------------------------------------------------------------------
    # E4. Bảo toàn biên bằng Sobel
    # ------------------------------------------------------------------------
    print("\n[E4] Bảo toàn biên (Sobel) ...")
    edge_methods = [("noisy", 0)] + [(nm, 3 if nm in dc.K_FILTERS else 0) for nm in dc.FILTER_NAMES]
    edge_cases = (("gauss", 20), ("sp", 0.05))
    edge_rows = []   # image, noise, level, method_key, precision, recall, f1, gradcorr
    rng = np.random.default_rng(SEED + 2)
    for name, im in list(images.items()) + [("synthetic", synthetic)]:
        thr = dc.edge_threshold(im)
        ref_e = dc.edge_map(im, thr)
        for ntype, lv in edge_cases:
            noisy = make_noise(ntype, im, lv, rng)
            for nm, k in edge_methods:
                t = noisy if nm == "noisy" else dc.apply_filter(nm, noisy, k)
                p, r, f1 = dc.edge_scores(ref_e, dc.edge_map(t, thr))
                edge_rows.append((name, ntype, lv, mkey(nm, k), p, r, f1, dc.gradient_correlation(im, t)))
    with open(f"{out}/table_edge_all.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "noise", "level", "method", "precision", "recall", "F1", "grad_corr"])
        w.writerows(edge_rows)
    edge_summary = {}
    for ntype, lv in edge_cases:
        for nm, k in edge_methods:
            mk = mkey(nm, k)
            sel = [r for r in edge_rows if r[1] == ntype and r[3] == mk and r[0] != "synthetic"]
            edge_summary[f"{ntype}_{mk}"] = {"precision": float(np.mean([r[4] for r in sel])), "recall": float(np.mean([r[5] for r in sel])),
                                             "f1": float(np.mean([r[6] for r in sel])), "gradcorr": float(np.mean([r[7] for r in sel]))}
            s2 = [r for r in edge_rows if r[1] == ntype and r[3] == mk and r[0] == "synthetic"][0]
            edge_summary[f"{ntype}_{mk}_synthetic"] = {"precision": s2[4], "recall": s2[5], "f1": s2[6], "gradcorr": s2[7]}
    results["edge_summary"] = edge_summary

    sob_methods = ["mean", "median", "bilateral", "adaptive"]
    for ntype, lv, seed, fname, ttl in (("sp", 0.05, 7, "fig07_edges_sp.png", "nhiễu muối tiêu 5%"),
                                        ("gauss", 20, 8, "fig07b_edges_gauss.png", "nhiễu Gauss σ = 20")):
        noisy = make_noise(ntype, cam, lv, np.random.default_rng(seed))
        items = [("Ảnh gốc", cam), ("Ảnh nhiễu", noisy)] + [(dc.filter_label(nm, 3), dc.apply_filter(nm, noisy, 3)) for nm in sob_methods]
        scale_v = np.percentile(dc.sobel_magnitude(cam), 99)
        fig, ax = plt.subplots(2, len(items), figsize=(2.9 * len(items), 6.4))
        for j, (t, im) in enumerate(items):
            show(im, ax[0, j], t)
            ax[1, j].imshow(np.clip(dc.sobel_magnitude(im) / scale_v, 0, 1), cmap="gray")
            ax[1, j].set_title("Sobel", fontsize=9); ax[1, j].axis("off")
        fig.suptitle(f"Ảnh hưởng của bộ lọc đến biên Sobel ({ttl})")
        save(fig, out, fname)

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    for a, (ntype, ttl) in zip(ax, (("gauss", "Nhiễu Gauss σ = 20"), ("sp", "Nhiễu muối tiêu 5%"))):
        keys = [mkey(nm, k) for nm, k in edge_methods]
        f1v = [edge_summary[f"{ntype}_{mk}"]["f1"] for mk in keys]
        labs = ["Ảnh nhiễu"] + [dc.filter_label(nm, 3).replace("Trung vị thích nghi", "TV thích nghi").replace("Non-local means", "NLM")
                                for nm in dc.FILTER_NAMES]
        bars = a.bar(labs, f1v, color=[COLORS["noisy"]] + [COLORS[nm] for nm in dc.FILTER_NAMES])
        for b, v in zip(bars, f1v):
            a.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        a.set_ylim(0, 1.0); a.set_ylabel("F1 của bản đồ biên Sobel"); a.set_title(ttl); a.grid(axis="y", alpha=.3)
        a.tick_params(axis="x", labelrotation=35, labelsize=8)
    save(fig, out, "fig08_edge_f1.png")

    # hồ sơ mức xám cắt ngang biên bậc thang
    syn_n = dc.add_salt_pepper_noise(synthetic, 0.05, np.random.default_rng(11))
    srow = int(80 * synthetic.shape[0] / 256)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    ax[0].plot(synthetic[srow, :], "k", lw=2, label="Ảnh gốc")
    for nm, c in (("mean", COLORS["mean"]), ("median", COLORS["median"]), ("bilateral", COLORS["bilateral"])):
        ax[0].plot(dc.apply_filter(nm, syn_n, 5)[srow, :], color=c, label=dc.filter_label(nm, 5))
    ax[0].set_xlim(10, synthetic.shape[1] * 2 // 3); ax[0].set_xlabel("Cột"); ax[0].set_ylabel("Mức xám"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[0].set_title(f"Hồ sơ mức xám dọc dòng {srow} (nhiễu muối tiêu 5%)")
    panel = np.hstack([synthetic, syn_n, dc.apply_filter("mean", syn_n, 5), dc.apply_filter("median", syn_n, 5), dc.apply_filter("bilateral", syn_n, 5)])
    ax[1].imshow(panel, cmap="gray", vmin=0, vmax=255); ax[1].axis("off")
    ax[1].set_title("Gốc | Nhiễu | Trung bình 5x5 | Trung vị 5x5 | Song phương 5x5")
    save(fig, out, "fig09_step_profile.png")

    # ------------------------------------------------------------------------
    # E5. Thời gian xử lý
    # ------------------------------------------------------------------------
    print("\n[E5] Thời gian xử lý ...")
    reps = 2 if quick else 3
    ks = (3, 5, 7, 9)
    big = images["camera"]
    ocv = {"mean": lambda im, k: cv2.blur(im, (k, k)), "median": lambda im, k: cv2.medianBlur(im, k),
           "gaussian": lambda im, k: cv2.GaussianBlur(im, (k, k), dc.default_gaussian_sigma(k)),
           "bilateral": lambda im, k: cv2.bilateralFilter(im, k, 30.0, max(1.0, k / 3.0))}
    timing = {}
    for k in ks:
        entry = {}
        for nm in dc.K_FILTERS:
            entry[f"{nm}_ms"] = timeit(dc.apply_filter, nm, big, k, reps=reps)
            if nm in ocv:
                entry[f"cv_{nm}_ms"] = timeit(ocv[nm], big, k, reps=reps)
        timing[str(k)] = entry
    timing["adaptive_smax7_ms"] = timeit(dc.apply_filter, "adaptive", big, 3, reps=reps)
    timing["nlm_own_ms"] = timeit(dc.apply_filter, "nlm", big, 3, reps=reps)
    timing["nlm_opencv_ms"] = timeit(dc.nlm_filter_cv, big, reps=reps)
    tiny = big[:64, :64]
    timing["naive_64x64_k5"] = {"mean_ms": timeit(dc.mean_filter_naive, tiny, 5, reps=1), "median_ms": timeit(dc.median_filter_naive, tiny, 5, reps=1)}
    results["timing"] = timing
    fig, ax = plt.subplots(figsize=(8, 5))
    for nm in dc.K_FILTERS:
        ax.plot(ks, [timing[str(k)][f"{nm}_ms"] for k in ks], "-o", color=COLORS[nm], label=f"{dc.FILTER_TITLES[nm]} (tự cài đặt)")
        if nm in ocv:
            ax.plot(ks, [timing[str(k)][f"cv_{nm}_ms"] for k in ks], "--s", color=COLORS[nm], alpha=.7, label=f"{dc.FILTER_TITLES[nm]} (OpenCV)")
    ax.set_yscale("log"); ax.set_xticks(ks); ax.set_xlabel("Kích thước cửa sổ k"); ax.set_ylabel(f"Thời gian (ms), ảnh {big.shape[1]}x{big.shape[0]}")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7, ncol=2)
    save(fig, out, "fig10_time.png")

    # ------------------------------------------------------------------------
    # E6. Nhiễu hỗn hợp và chuỗi lọc kép
    # ------------------------------------------------------------------------
    print("\n[E6] Nhiễu hỗn hợp (Gauss σ=15 + muối tiêu 5%) và lọc kép ...")
    pipelines = {
        "Ảnh nhiễu": lambda n: n,
        "Trung bình 3x3": lambda n: dc.mean_filter(n, 3),
        "Trung vị 3x3": lambda n: dc.median_filter(n, 3),
        "Trung vị thích nghi": lambda n: dc.adaptive_median_filter(n, 7),
        "Trung bình cắt α 3x3 (d=4)": lambda n: dc.alpha_trimmed_mean_filter(n, 3, 4),
        "Trung bình cắt α 5x5 (d=12)": lambda n: dc.alpha_trimmed_mean_filter(n, 5, 12),
        "Song phương 3x3": lambda n: dc.bilateral_filter(n, 3),
        "Trung vị 3x3 → Trung bình 3x3": lambda n: dc.mean_filter(dc.median_filter(n, 3), 3),
        "Trung vị 3x3 → Gauss 3x3": lambda n: dc.gaussian_filter(dc.median_filter(n, 3), 3),
        "Trung vị thích nghi → Song phương 3x3": lambda n: dc.bilateral_filter(dc.adaptive_median_filter(n, 7), 3),
        "Trung bình 3x3 → Trung vị 3x3": lambda n: dc.median_filter(dc.mean_filter(n, 3), 3),
        "Non-local means": lambda n: dc.nlm_filter(n),
        "Non-local means (OpenCV, đối chiếu)": lambda n: dc.nlm_filter_cv(n),
    }
    mix = []
    rng = np.random.default_rng(SEED + 3)
    for name, im in images.items():
        noisy = dc.add_salt_pepper_noise(dc.add_gaussian_noise(im, 15, rng), 0.05, rng)
        for t, fn in pipelines.items():
            o = fn(noisy)
            mix.append((name, t, dc.mse(im, o), dc.psnr(im, o), dc.ssim(im, o)))
    mix_summary = {t: {"mse": float(np.mean([r[2] for r in mix if r[1] == t])), "psnr": float(np.mean([r[3] for r in mix if r[1] == t])),
                       "ssim": float(np.mean([r[4] for r in mix if r[1] == t]))} for t in pipelines}
    results["mixed_noise"] = mix_summary

    # ------------------------------------------------------------------------
    # E7. Histogram minh hoạ
    # ------------------------------------------------------------------------
    cam_sp = dc.add_salt_pepper_noise(cam, 0.10, np.random.default_rng(SEED + 1))
    hist_items = [("Ảnh gốc", cam), ("Ảnh nhiễu muối tiêu 10%", cam_sp), ("Trung bình 3x3", dc.mean_filter(cam_sp, 3)),
                  ("Trung vị 3x3", dc.median_filter(cam_sp, 3)), ("Trung vị thích nghi", dc.adaptive_median_filter(cam_sp, 7))]
    fig, ax = plt.subplots(1, len(hist_items), figsize=(3.6 * len(hist_items), 3.2), sharey=True)
    for a, (t, im) in zip(ax, hist_items):
        a.hist(im.ravel(), bins=64, range=(0, 255), color="tab:gray"); a.set_title(t, fontsize=10); a.set_xlabel("Mức xám")
    ax[0].set_ylabel("Số pixel"); ax[0].set_yscale("log")
    save(fig, out, "fig11_hist.png")

    # ------------------------------------------------------------------------
    # E8. Ảnh màu RGB
    # ------------------------------------------------------------------------
    print("\n[E8] Ảnh màu RGB ...")
    col_cases = (("gauss", 20), ("sp", 0.05), ("speckle", 0.2))
    col_rows = []
    rng = np.random.default_rng(SEED + 4)
    for name, im in color_images.items():
        for ntype, lv in col_cases:
            noisy = make_noise(ntype, im, lv, rng)
            col_rows.append((ntype, lv, name, "noisy0", dc.mse(im, noisy), dc.psnr(im, noisy), dc.ssim(im, noisy)))
            for nm in dc.FILTER_NAMES:
                k = 3 if nm in dc.K_FILTERS else 0
                o = dc.apply_filter(nm, noisy, 3)
                col_rows.append((ntype, lv, name, mkey(nm, k), dc.mse(im, o), dc.psnr(im, o), dc.ssim(im, o)))
    with open(f"{out}/table_color.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["noise", "level", "image", "method", "MSE", "PSNR", "SSIM"])
        w.writerows(col_rows)
    col_keys = ["noisy0"] + [mkey(nm, 3 if nm in dc.K_FILTERS else 0) for nm in dc.FILTER_NAMES]
    results["color"] = {f"{n}_{lv}": {mk: {"mse": float(np.mean([r[4] for r in col_rows if r[0] == n and r[1] == lv and r[3] == mk])),
                                           "psnr": float(np.mean([r[5] for r in col_rows if r[0] == n and r[1] == lv and r[3] == mk])),
                                           "ssim": float(np.mean([r[6] for r in col_rows if r[0] == n and r[1] == lv and r[3] == mk]))}
                                      for mk in col_keys} for n, lv in col_cases}
    aname = next(iter(color_images))
    aim = color_images[aname]
    ah, aw = aim.shape[:2]
    ay, ax_ = ah // 4, aw // 4
    acs = min(200, ah // 2, aw // 2)
    show_methods = ["mean", "median", "gaussian", "bilateral", "nlm"]
    fig, ax = plt.subplots(len(col_cases), 2 + len(show_methods), figsize=(2.9 * (2 + len(show_methods)), 3.2 * len(col_cases)))
    rng = np.random.default_rng(SEED + 5)
    for i, (ntype, lv) in enumerate(col_cases):
        noisy = make_noise(ntype, aim, lv, rng)
        show(aim[ay:ay + acs, ax_:ax_ + acs], ax[i, 0], "Ảnh gốc (màu)")
        show(noisy[ay:ay + acs, ax_:ax_ + acs], ax[i, 1], f"{noise_label(ntype, lv)}\nPSNR {dc.psnr(aim, noisy):.2f} | SSIM {dc.ssim(aim, noisy):.3f}")
        for j, nm in enumerate(show_methods):
            o = dc.apply_filter(nm, noisy, 3)
            show(o[ay:ay + acs, ax_:ax_ + acs], ax[i, 2 + j], f"{dc.filter_label(nm, 3)}\nPSNR {dc.psnr(aim, o):.2f} | SSIM {dc.ssim(aim, o):.3f}")
    save(fig, out, "fig12_color_results.png")

    # ------------------------------------------------------------------------
    # E9. Thống kê lặp: nhiều lần sinh nhiễu -> trung bình ± độ lệch chuẩn, so sánh ghép cặp
    # ------------------------------------------------------------------------
    n_rep = 3 if quick else 10
    print(f"\n[E9] Thống kê lặp ({n_rep} lần sinh nhiễu mỗi tổ hợp) ...")
    from scipy import stats as sps
    tcrit = float(sps.t.ppf(0.975, n_rep - 1))
    rep_images = {"camera": images["camera"]} if quick else {k: images[k] for k in ("camera", "astronaut")}
    rep_cases = (("gauss", 20), ("sp", 0.10), ("speckle", 0.2))
    rep_methods = [("noisy", 0)] + [(nm, 3 if nm in dc.K_FILTERS else 0) for nm in dc.FILTER_NAMES]
    rng = np.random.default_rng(SEED + 9)
    rep, rep_rows, paired_lines = {}, [], []
    for name, im in rep_images.items():
        for ntype, lv in rep_cases:
            acc = {mkey(nm, k): {"psnr": [], "ssim": []} for nm, k in rep_methods}
            for _ in range(n_rep):
                noisy = make_noise(ntype, im, lv, rng)
                for nm, k in rep_methods:
                    o = noisy if nm == "noisy" else dc.apply_filter(nm, noisy, k)
                    acc[mkey(nm, k)]["psnr"].append(dc.psnr(im, o))
                    acc[mkey(nm, k)]["ssim"].append(dc.ssim(im, o))
            entry = {}
            for mk, a in acc.items():
                p, q = np.array(a["psnr"]), np.array(a["ssim"])
                entry[mk] = {"psnr_mean": float(p.mean()), "psnr_std": float(p.std(ddof=1)),
                             "psnr_ci95": float(tcrit * p.std(ddof=1) / np.sqrt(n_rep)),
                             "ssim_mean": float(q.mean()), "ssim_std": float(q.std(ddof=1)), "psnr_values": [float(x) for x in p]}
                rep_rows.append((name, ntype, lv, mk, n_rep, entry[mk]["psnr_mean"], entry[mk]["psnr_std"], entry[mk]["psnr_ci95"],
                                 entry[mk]["ssim_mean"], entry[mk]["ssim_std"]))
            ranked = sorted((m for m in entry if m != "noisy0"), key=lambda m: -entry[m]["psnr_mean"])
            best, second = ranked[0], ranked[1]
            d = np.array(acc[best]["psnr"]) - np.array(acc[second]["psnr"])
            half = float(tcrit * d.std(ddof=1) / np.sqrt(n_rep))
            entry["_paired_best_vs_second"] = {"best": best, "second": second, "mean_diff_db": float(d.mean()), "ci95_db": half,
                                               "wins": int((d > 0).sum()), "n": n_rep, "significant": bool(abs(d.mean()) > half)}
            rep[f"{name}_{ntype}_{lv}"] = entry
            paired_lines.append(f"{name:9s} {noise_label(ntype, lv):20s} {mk_label(best)} hơn {mk_label(second)}: "
                                f"{d.mean():+.2f} ± {half:.2f} dB (KTC 95%), thắng {int((d > 0).sum())}/{n_rep} lần, "
                                f"{('có ý nghĩa thống kê' + (', nhưng chênh quá nhỏ (< 0.1 dB) trên thực tế' if abs(d.mean()) < 0.1 else '')) if abs(d.mean()) > half else 'KHÔNG có ý nghĩa thống kê'}")
    results["repeat_stats"] = rep
    results["config"]["repeats"] = n_rep
    with open(f"{out}/table_repeat_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "noise", "level", "method", "n", "PSNR_mean", "PSNR_std", "PSNR_CI95", "SSIM_mean", "SSIM_std"])
        w.writerows(rep_rows)
    fig, ax = plt.subplots(len(rep_images), len(rep_cases), figsize=(5.4 * len(rep_cases), 4.2 * len(rep_images)), squeeze=False)
    for i, name in enumerate(rep_images):
        for j, (ntype, lv) in enumerate(rep_cases):
            e = rep[f"{name}_{ntype}_{lv}"]
            mks = ["noisy0"] + [mkey(nm, 3 if nm in dc.K_FILTERS else 0) for nm in dc.FILTER_NAMES]
            a = ax[i, j]
            a.bar(range(len(mks)), [e[m]["psnr_mean"] for m in mks], yerr=[e[m]["psnr_std"] for m in mks], capsize=3,
                  color=[COLORS[m.rstrip("0123456789")] for m in mks])
            a.set_xticks(range(len(mks)))
            a.set_xticklabels([mk_label(m).replace("Trung vị thích nghi", "TV thích nghi").replace("Non-local means", "NLM") for m in mks],
                              rotation=40, ha="right", fontsize=7)
            a.set_ylabel("PSNR (dB), trung bình ± độ lệch chuẩn"); a.set_title(f"{name}: {noise_label(ntype, lv)} ({n_rep} lần)", fontsize=10)
            a.grid(axis="y", alpha=.3)
    save(fig, out, "fig13_repeat_errorbars.png")
    print("   Khác biệt giữa hai bộ lọc tốt nhất (ghép cặp trên cùng ảnh nhiễu):")
    for line in paired_lines:
        print("   " + line)

    # ------------------------------------------------------------------------
    # E10. Ba bộ lọc bổ sung (Perona-Malik, Guided, Wiener cục bộ) so với 7 bộ lọc chính
    # ------------------------------------------------------------------------
    print("\n[E10] Bộ lọc bổ sung so với 7 bộ lọc chính (mỗi bộ lọc lấy cỡ cửa sổ tốt nhất) ...")
    e10_images = {"camera": images["camera"]} if quick else {k: images[k] for k in list(images)[:4]}
    e10_cases = (("gauss", 20), ("uniform", 40), ("poisson", 30), ("speckle", 0.2), ("sp", 0.10))
    e10_ks = (3, 5) if quick else (3, 5, 7)
    rng = np.random.default_rng(SEED + 10)
    acc10 = {(nt, lv): {nm: {} for nm in dc.ALL_FILTER_NAMES} for nt, lv in e10_cases}
    for iname, im in e10_images.items():
        for nt, lv in e10_cases:
            noisy = dc.NOISE_FUNCS[nt](im, lv, rng)
            for nm in dc.ALL_FILTER_NAMES:
                for k in (e10_ks if dc.uses_k(nm) else (3,)):
                    o = dc.apply_filter(nm, noisy, k)
                    acc10[(nt, lv)][nm].setdefault(k, []).append((dc.psnr(im, o), dc.ssim(im, o)))
    e10_rows, e10 = [], {}
    for (nt, lv), per in acc10.items():
        for nm in dc.ALL_FILTER_NAMES:
            best_k = max(per[nm], key=lambda k: np.mean([x[0] for x in per[nm][k]]))
            ps = float(np.mean([x[0] for x in per[nm][best_k]]))
            ss = float(np.mean([x[1] for x in per[nm][best_k]]))
            e10_rows.append([nt, lv, nm, best_k if dc.uses_k(nm) else 0, f"{ps:.3f}", f"{ss:.4f}"])
            e10.setdefault(f"{nt}_{lv}", {})[nm] = {"k": best_k if dc.uses_k(nm) else 0, "psnr": ps, "ssim": ss}
    with open(f"{out}/table_extra_filters.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["noise", "level", "filter", "best_k", "PSNR", "SSIM"])
        w.writerows(e10_rows)
    results["extra_filters"] = e10
    fig, ax = plt.subplots(1, len(e10_cases), figsize=(3.6 * len(e10_cases), 4.4), squeeze=False)
    tab = plt.get_cmap("tab10")
    for j, (nt, lv) in enumerate(e10_cases):
        e = e10[f"{nt}_{lv}"]
        a = ax[0, j]
        a.bar(range(len(dc.ALL_FILTER_NAMES)), [e[nm]["psnr"] for nm in dc.ALL_FILTER_NAMES],
              color=[tab(i) for i in range(len(dc.ALL_FILTER_NAMES))], hatch=None)
        for i in range(len(dc.FILTER_NAMES), len(dc.ALL_FILTER_NAMES)):
            a.patches[i].set_hatch("//")                              # gạch chéo = bộ lọc bổ sung
        lo = min(e[nm]["psnr"] for nm in dc.ALL_FILTER_NAMES)
        a.set_ylim(max(lo - 2, 0), max(e[nm]["psnr"] for nm in dc.ALL_FILTER_NAMES) + 1)
        a.set_xticks(range(len(dc.ALL_FILTER_NAMES)))
        a.set_xticklabels([dc.FILTER_TITLES[nm].replace("Trung vị thích nghi", "TV thích nghi").replace("Non-local means", "NLM")
                           .replace("Khuếch tán Perona-Malik", "Perona-Malik") for nm in dc.ALL_FILTER_NAMES],
                          rotation=55, ha="right", fontsize=7)
        a.set_title(noise_label(nt, lv), fontsize=9)
        a.grid(axis="y", alpha=.3)
        if j == 0:
            a.set_ylabel("PSNR (dB), cỡ cửa sổ tốt nhất")
    fig.suptitle("E10: bộ lọc bổ sung (gạch chéo) so với 7 bộ lọc chính", fontsize=11)
    save(fig, out, "fig14_extra_filters.png")
    for nt, lv in e10_cases:
        e = e10[f"{nt}_{lv}"]
        order = sorted(dc.ALL_FILTER_NAMES, key=lambda nm: -e[nm]["psnr"])
        print(f"   {noise_label(nt, lv):22s} tốt nhất: " + ", ".join(f"{dc.FILTER_TITLES[nm]} {e[nm]['psnr']:.2f}" for nm in order[:3]))

    # ------------------------------------------------------------------------
    # E11. Nhiễu hỗn hợp: lọc một bước và lọc hai bước (tự động)
    # ------------------------------------------------------------------------
    print("\n[E11] Nhiễu hỗn hợp: một bước và hai bước ...")
    e11_cases = [(15, 0.05)] if quick else [(10, 0.05), (20, 0.05), (15, 0.10), (25, 0.10)]
    e11_images = {"camera": images["camera"]} if quick else {k: images[k] for k in list(images)[:3]}
    rng = np.random.default_rng(SEED + 11)
    e11_acc = {}
    for iname, im in e11_images.items():
        for g, d in e11_cases:
            noisy = dc.add_salt_pepper_noise(dc.add_gaussian_noise(im, g, rng), d, rng)
            an = dc.analyze_noise(noisy)
            s1 = dc.apply_filter("adaptive", noisy, 3)
            outs = {"Một bước: " + dc.FILTER_TITLES[an["suggestions"][0]]: dc.apply_filter(an["suggestions"][0], noisy, 3),
                    "Một bước: Trung vị 3×3": dc.apply_filter("median", noisy, 3),
                    "Hai bước: TV thích nghi + song phương": dc.apply_filter("bilateral", s1, 5),
                    "Hai bước: TV thích nghi + Wiener": dc.apply_filter("wiener", s1, 5),
                    "Hai bước: Trung vị 3×3 + NLM": dc.apply_filter("nlm", dc.apply_filter("median", noisy, 3)),
                    "Hai bước: TV thích nghi + NLM (tự động)": dc.denoise_auto(noisy, analysis=an)[0]}
            for t, o in outs.items():
                e11_acc.setdefault((g, d), {}).setdefault(t, []).append((dc.psnr(im, o), dc.ssim(im, o)))
    e11, e11_rows = {}, []
    for (g, d), per in e11_acc.items():
        for t, v in per.items():
            ps, ss = float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))
            e11.setdefault(f"gauss{g}_sp{d}", {})[t] = {"psnr": ps, "ssim": ss}
            e11_rows.append([g, d, t, f"{ps:.3f}", f"{ss:.4f}"])
    with open(f"{out}/table_mixed_two_stage.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gauss_sigma", "sp_density", "method", "PSNR", "SSIM"])
        w.writerows(e11_rows)
    results["mixed_two_stage"] = e11
    labels11 = list(next(iter(e11.values())).keys())
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    wbar = 0.8 / len(e11)
    for j, (key, vals) in enumerate(e11.items()):
        ax.bar(np.arange(len(labels11)) + j * wbar, [vals[t]["psnr"] for t in labels11], wbar,
               label=key.replace("gauss", "Gauss σ=").replace("_sp", " + muối tiêu "))
    ax.set_xticks(np.arange(len(labels11)) + 0.4 - wbar / 2)
    ax.set_xticklabels([t.replace(": ", "\n") for t in labels11], fontsize=7)
    ax.set_ylabel("PSNR (dB)"); ax.set_title("E11: nhiễu hỗn hợp, một bước và hai bước")
    ax.legend(fontsize=7); ax.grid(axis="y", alpha=.3)
    save(fig, out, "fig15_mixed_two_stage.png")
    for key, vals in e11.items():
        best = max(vals, key=lambda t: vals[t]["psnr"])
        print(f"   {key}: tốt nhất {best} ({vals[best]['psnr']:.2f} dB)")

    # ------------------------------------------------------------------------
    # E12. Bộ lọc trong giáo trình (hình học, điều hoà, phản điều hoà, min, max, điểm giữa)
    # ------------------------------------------------------------------------
    print("\n[E12] Bộ lọc giáo trình trên nhiễu hai phía và một phía ...")
    e12_images = {"camera": images["camera"]} if quick else {k: images[k] for k in list(images)[:4]}
    e12_ks = (3, 5) if quick else (3, 5, 7)
    rng = np.random.default_rng(SEED + 12)

    def one_sided(im, density, value):
        o = im.copy()
        o[rng.random(im.shape) < density] = value
        return o
    e12_cases = [("Gauss σ=20", lambda im: dc.add_gaussian_noise(im, 20, rng)),
                 ("Đồng nhất ±40", lambda im: dc.add_uniform_noise(im, 40, rng)),
                 ("Muối tiêu 10%", lambda im: dc.add_salt_pepper_noise(im, 0.10, rng)),
                 ("Chỉ muối 5%", lambda im: one_sided(im, 0.05, 255)),
                 ("Chỉ tiêu 5%", lambda im: one_sided(im, 0.05, 0))]
    e12_names = ("mean", "median") + dc.TEXTBOOK_FILTER_NAMES
    acc12 = {c: {nm: {} for nm in e12_names} for c, _ in e12_cases}
    base12 = {c: [] for c, _ in e12_cases}
    for iname, im in e12_images.items():
        for c, mk in e12_cases:
            noisy = mk(im)
            base12[c].append(dc.psnr(im, noisy))
            for nm in e12_names:
                for k in e12_ks:
                    acc12[c][nm].setdefault(k, []).append(dc.psnr(im, dc.apply_filter(nm, noisy, k)))
    e12, e12_rows = {}, []
    for c, _ in e12_cases:
        e12[c] = {"noisy": float(np.mean(base12[c]))}
        for nm in e12_names:
            bk = max(acc12[c][nm], key=lambda k: np.mean(acc12[c][nm][k]))
            ps = float(np.mean(acc12[c][nm][bk]))
            e12[c][nm] = {"k": bk, "psnr": ps}
            e12_rows.append([c, nm, bk, f"{ps:.3f}"])
    with open(f"{out}/table_textbook_filters.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["noise", "filter", "best_k", "PSNR"])
        w.writerows(e12_rows)
    results["textbook_filters"] = e12
    fig, ax = plt.subplots(1, len(e12_cases), figsize=(3.4 * len(e12_cases), 4.4), squeeze=False)
    tab = plt.get_cmap("tab10")
    for j, (c, _) in enumerate(e12_cases):
        a = ax[0, j]
        vals = [e12[c][nm]["psnr"] for nm in e12_names]
        a.bar(range(len(e12_names)), vals, color=[tab(i) for i in range(len(e12_names))])
        a.axhline(e12[c]["noisy"], color="k", ls="--", lw=1)
        a.set_ylim(max(min(vals + [e12[c]["noisy"]]) - 2, 0), max(vals) + 1)
        a.set_xticks(range(len(e12_names)))
        a.set_xticklabels([dc.FILTER_TITLES[nm].replace("Phản điều hoà", "PĐH") for nm in e12_names], rotation=55, ha="right", fontsize=7)
        a.set_title(c, fontsize=9)
        a.grid(axis="y", alpha=.3)
        if j == 0:
            a.set_ylabel("PSNR (dB), cỡ cửa sổ tốt nhất (đường đứt = ảnh nhiễu)")
    fig.suptitle("E12: bộ lọc trong giáo trình", fontsize=11)
    save(fig, out, "fig16_textbook_filters.png")
    for c, _ in e12_cases:
        order = sorted(e12_names, key=lambda nm: -e12[c][nm]["psnr"])
        print(f"   {c:15s} tốt nhất: " + ", ".join(f"{dc.FILTER_TITLES[nm]} {e12[c][nm]['psnr']:.2f}" for nm in order[:3]))

    # ------------------------------------------------------------------------
    # E13. Ảnh màu: Non-local means trong RGB và trong YCbCr
    # ------------------------------------------------------------------------
    print("\n[E13] Non-local means ảnh màu: RGB và YCbCr ...")
    rng = np.random.default_rng(SEED + 13)
    e13, e13_rows = {}, []
    levels13 = (15,) if quick else (10, 15, 20, 30)
    for iname, im in color_images.items():
        for sg in levels13:
            noisy = dc.add_gaussian_noise(im, sg, rng)
            o_rgb = dc.apply_filter("nlm", noisy)
            o_ycc = dc.nlm_ycc_tiled(noisy)
            r = {"rgb": (dc.psnr(im, o_rgb), dc.ssim(im, o_rgb)), "ycc": (dc.psnr(im, o_ycc), dc.ssim(im, o_ycc))}
            e13[f"{iname}_gauss{sg}"] = {k: {"psnr": v[0], "ssim": v[1]} for k, v in r.items()}
            e13_rows.append([iname, sg, f"{r['rgb'][0]:.3f}", f"{r['ycc'][0]:.3f}", f"{r['ycc'][0] - r['rgb'][0]:+.3f}",
                             f"{r['rgb'][1]:.4f}", f"{r['ycc'][1]:.4f}"])
    with open(f"{out}/table_color_ycc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "gauss_sigma", "PSNR_RGB", "PSNR_YCbCr", "diff", "SSIM_RGB", "SSIM_YCbCr"])
        w.writerows(e13_rows)
    results["color_ycc"] = e13
    gains = [float(r[4]) for r in e13_rows]
    print(f"   YCbCr hơn RGB trung bình {np.mean(gains):+.2f} dB (nhỏ nhất {min(gains):+.2f}, lớn nhất {max(gains):+.2f}), {sum(g > 0 for g in gains)}/{len(gains)} trường hợp")

    json.dump(results, open(f"{out}/results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    # ------------------------------------------------------------------------
    # Tóm tắt ra console
    # ------------------------------------------------------------------------
    print(f"\nHoàn tất trong {time.time() - t_start:.0f} giây. Số dòng bảng MSE/PSNR/SSIM: {len(rows)}. Thư mục kết quả: {os.path.abspath(out)}")
    for ntype, lv in (("gauss", 20), ("sp", 0.10 if 0.10 in levels_all["sp"] else levels_all["sp"][0])):
        print(f"\nTóm tắt: {noise_label(ntype, lv)} (trung bình trên {len(images)} ảnh xám)")
        s = summary[f"{ntype}_{lv}"]
        order = sorted(method_keys, key=lambda m: -s[m]["psnr"])
        table([[mk_label(m), f"{s[m]['psnr']:.2f}", f"{s[m]['ssim']:.3f}"] for m in order], ["Phương pháp", "PSNR (dB)", "SSIM"])
    print("\nNhiễu hỗn hợp Gauss σ=15 + muối tiêu 5%:")
    order = sorted(mix_summary, key=lambda t: -mix_summary[t]["psnr"])
    table([[t, f"{mix_summary[t]['psnr']:.2f}", f"{mix_summary[t]['ssim']:.3f}"] for t in order], ["Chuỗi lọc", "PSNR (dB)", "SSIM"])
    return results
