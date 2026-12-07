# -*- coding: utf-8 -*-
"""
Kiểm thử tự động cho lõi thuật toán, công cụ dòng lệnh và các hàm thuần của demo.
Chạy:  python de7_khu_nhieu.py test        hoặc        python -m unittest discover -s tests -v
(không cần màn hình/tkinter; mất khoảng 30-60 giây)
"""
import argparse
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cv2                                                       # noqa: E402
from skimage import data                                         # noqa: E402
from skimage.metrics import structural_similarity                # noqa: E402

import denoise_cli as cli                                        # noqa: E402
import denoise_core as dc                                        # noqa: E402
import denoise_demo as dd                                        # noqa: E402

CAM = data.camera()                      # 512x512 xám
SMALL = CAM[:96, :112].copy()            # ảnh nhỏ cho các bài thử nhanh (kích thước lệch nhau để bắt lỗi nhầm trục)
RGB = data.astronaut()[:96, :112].copy()


def rng(seed=0):
    return np.random.default_rng(seed)


def maxdiff(a, b):
    return int(np.abs(a.astype(int) - b.astype(int)).max())


class TestNoise(unittest.TestCase):
    def test_shape_dtype_color(self):
        for name, fn in dc.NOISE_FUNCS.items():
            lv = cli.DEFAULT_LEVEL[name]
            for img in (SMALL, RGB):
                out = fn(img, lv, rng())
                self.assertEqual(out.shape, img.shape, name)
                self.assertEqual(out.dtype, np.uint8, name)

    def test_deterministic_with_seed(self):
        for name, fn in dc.NOISE_FUNCS.items():
            lv = cli.DEFAULT_LEVEL[name]
            self.assertTrue(np.array_equal(fn(SMALL, lv, rng(5)), fn(SMALL, lv, rng(5))), name)
            self.assertFalse(np.array_equal(fn(SMALL, lv, rng(5)), fn(SMALL, lv, rng(6))), name)

    def test_gaussian_std(self):
        mid = np.full((200, 200), 128, np.uint8)               # giữa thang xám: ít bị cắt
        s = dc.add_gaussian_noise(mid, 20, rng()).astype(float).std()
        self.assertAlmostEqual(s, 20, delta=1.0)

    def test_salt_pepper_density_and_values(self):
        mid = np.full((300, 300), 128, np.uint8)
        out = dc.add_salt_pepper_noise(mid, 0.10, rng())
        changed = out != 128
        self.assertAlmostEqual(changed.mean(), 0.10, delta=0.01)
        self.assertTrue(set(np.unique(out[changed])) <= {0, 255})
        self.assertAlmostEqual((out == 0).sum() / changed.sum(), 0.5, delta=0.05)

    def test_uniform_bounds(self):
        mid = np.full((100, 100), 128, np.uint8)
        out = dc.add_uniform_noise(mid, 30, rng()).astype(int)
        self.assertLessEqual(out.max(), 128 + 30)
        self.assertGreaterEqual(out.min(), 128 - 30)

    def test_speckle_and_poisson_keep_mean_and_are_signal_dependent(self):
        dark, bright = np.full((200, 200), 40, np.uint8), np.full((200, 200), 200, np.uint8)
        for fn, lv in ((dc.add_speckle_noise, 0.2), (dc.add_poisson_noise, 30)):
            d, b = fn(dark, lv, rng()).astype(float), fn(bright, lv, rng()).astype(float)
            self.assertAlmostEqual(d.mean(), 40, delta=2)
            self.assertAlmostEqual(b.mean(), 200, delta=3)
            self.assertGreater(b.std(), d.std(), fn.__name__)      # vùng sáng nhiễu mạnh hơn vùng tối


class TestFilters(unittest.TestCase):
    def test_against_opencv(self):
        sp = dc.add_salt_pepper_noise(CAM, 0.1, rng(1))
        gs = dc.add_gaussian_noise(CAM, 20, rng(2))
        for k in (3, 5, 7, 9):
            self.assertEqual(maxdiff(dc.mean_filter(sp, k), cv2.blur(sp, (k, k), borderType=cv2.BORDER_REFLECT_101)), 0, f"mean k={k}")
            self.assertEqual(maxdiff(dc.median_filter(sp, k), cv2.medianBlur(sp, k)), 0, f"median k={k}")
            ref = cv2.GaussianBlur(gs, (k, k), dc.default_gaussian_sigma(k), borderType=cv2.BORDER_REFLECT_101)
            self.assertLessEqual(maxdiff(dc.gaussian_filter(gs, k), ref), 1, f"gauss k={k}")
            ss = max(1.0, k / 3.0)
            ref = cv2.bilateralFilter(gs, k, 30.0, ss, borderType=cv2.BORDER_REFLECT_101)
            self.assertLessEqual(maxdiff(dc.bilateral_filter(gs, k, ss, 30.0, circular=True), ref), 1, f"bilateral k={k}")

    def test_naive_equals_vectorized(self):
        small = SMALL[:40, :44]
        sp = dc.add_salt_pepper_noise(small, 0.4, rng(3))
        self.assertTrue(np.array_equal(dc.mean_filter_naive(small, 5), dc.mean_filter(small, 5)))
        self.assertTrue(np.array_equal(dc.median_filter_naive(small, 5), dc.median_filter(small, 5)))
        self.assertTrue(np.array_equal(dc.alpha_trimmed_mean_filter_naive(small, 5, 8), dc.alpha_trimmed_mean_filter(small, 5, 8)))
        for smax in (3, 7):
            self.assertTrue(np.array_equal(dc.adaptive_median_filter_naive(sp, smax), dc.adaptive_median_filter(sp, smax)), smax)

    def test_alpha_trimmed_endpoints(self):
        sp = dc.add_salt_pepper_noise(SMALL, 0.1, rng(4))
        for k in (3, 5):
            self.assertTrue(np.array_equal(dc.alpha_trimmed_mean_filter(sp, k, k * k - 1), dc.median_filter(sp, k)))
            self.assertLessEqual(maxdiff(dc.alpha_trimmed_mean_filter(sp, k, 0)[k:-k, k:-k], dc.mean_filter(sp, k)[k:-k, k:-k]), 0)

    def test_constant_image_is_fixed_point(self):
        const = np.full((48, 52), 117, np.uint8)
        for name in dc.FILTER_NAMES:
            for k in ((3, 5) if name in dc.K_FILTERS else (3,)):
                self.assertTrue(np.array_equal(dc.apply_filter(name, const, k), const), f"{name} k={k}")

    def test_window_one_is_identity(self):
        for fn in (dc.mean_filter, dc.median_filter, dc.gaussian_filter, dc.bilateral_filter):
            self.assertTrue(np.array_equal(fn(SMALL, 1), SMALL), fn.__name__)

    def test_even_window_rejected(self):
        with self.assertRaises(AssertionError):
            dc.mean_filter(SMALL, 4)

    def test_color_equals_per_channel_for_channelwise_filters(self):
        for name in ("mean", "median", "gaussian", "bilateral", "alpha", "adaptive"):
            out = dc.apply_filter(name, RGB, 3)
            for c in range(3):
                self.assertTrue(np.array_equal(out[..., c], dc.apply_filter(name, np.ascontiguousarray(RGB[..., c]), 3)), f"{name} kênh {c}")

    def test_all_filters_keep_shape_dtype_on_gray_and_color(self):
        for name in dc.FILTER_NAMES:
            for img in (SMALL, RGB):
                out = dc.apply_filter(name, img, 3)
                self.assertEqual((out.shape, out.dtype), (img.shape, np.uint8), name)

    def test_unknown_filter_name(self):
        with self.assertRaises(ValueError):
            dc.apply_filter("khong_co", SMALL, 3)

    def test_denoising_quality_ordering(self):
        sp = dc.add_salt_pepper_noise(CAM, 0.10, rng(7))
        base = dc.psnr(CAM, sp)
        adaptive, median, mean = (dc.psnr(CAM, f(sp)) for f in (lambda x: dc.adaptive_median_filter(x, 7),
                                                                 lambda x: dc.median_filter(x, 3), lambda x: dc.mean_filter(x, 3)))
        self.assertGreater(adaptive, median)                  # muối tiêu: thích nghi > trung vị > trung bình
        self.assertGreater(median, mean)
        self.assertGreater(adaptive - base, 10)
        gs = dc.add_gaussian_noise(CAM, 20, rng(8))
        self.assertGreater(dc.psnr(CAM, dc.mean_filter(gs, 3)), dc.psnr(CAM, dc.median_filter(gs, 3)))   # Gauss: trung bình >= trung vị
        self.assertGreater(dc.psnr(CAM, dc.bilateral_filter(gs, 5)), dc.psnr(CAM, dc.mean_filter(gs, 5)))  # song phương giữ biên tốt hơn


class TestNonLocalMeans(unittest.TestCase):
    def test_improves_and_matches_opencv_quality(self):
        crop = CAM[100:260, 100:260]
        noisy = dc.add_gaussian_noise(crop, 20, rng(9))
        own, ref = dc.nlm_filter(noisy), dc.nlm_filter_cv(noisy)
        self.assertGreater(dc.psnr(crop, own) - dc.psnr(crop, noisy), 4.0)
        self.assertGreater(dc.psnr(crop, own), dc.psnr(crop, ref) - 1.0)

    def test_color_uses_joint_patch_distance(self):
        noisy = dc.add_gaussian_noise(RGB, 20, rng(10))
        out = dc.nlm_filter(noisy)
        self.assertEqual(out.shape, RGB.shape)
        self.assertGreater(dc.psnr(RGB, out), dc.psnr(RGB, noisy) + 3.0)

    def test_sigma_estimate_per_channel_for_color(self):
        s = dc.estimate_noise_sigma(dc.add_gaussian_noise(data.astronaut(), 20, rng(11)))
        self.assertAlmostEqual(s, 20, delta=2.5)


class TestMetrics(unittest.TestCase):
    def test_mse_psnr(self):
        self.assertEqual(dc.mse(SMALL, SMALL), 0.0)
        self.assertEqual(dc.psnr(SMALL, SMALL), float("inf"))
        a = np.full((10, 10), 100, np.uint8)
        b = a + 10
        self.assertAlmostEqual(dc.mse(a, b), 100.0)
        self.assertAlmostEqual(dc.psnr(a, b), 10 * np.log10(255 ** 2 / 100), places=9)

    def test_ssim_matches_skimage(self):
        noisy = dc.add_gaussian_noise(CAM, 20, rng(12))
        ref = structural_similarity(CAM, noisy, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
        self.assertAlmostEqual(dc.ssim(CAM, noisy), ref, places=9)
        col = data.astronaut()
        cn = dc.add_gaussian_noise(col, 20, rng(13))
        ref = structural_similarity(col, cn, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, channel_axis=2)
        self.assertAlmostEqual(dc.ssim(col, cn), ref, places=9)

    def test_ssim_properties(self):
        self.assertAlmostEqual(dc.ssim(CAM, CAM), 1.0, places=12)
        weak, strong = (dc.ssim(CAM, dc.add_gaussian_noise(CAM, s, rng(14))) for s in (10, 40))
        self.assertGreater(weak, strong)

    def test_sobel_matches_opencv(self):
        gx = cv2.Sobel(CAM, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
        gy = cv2.Sobel(CAM, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
        self.assertLess(float(np.abs(dc.sobel_magnitude(CAM) - np.hypot(gx, gy)).max()), 1e-9)

    def test_sobel_of_color_uses_gray(self):
        self.assertTrue(np.array_equal(dc.sobel_magnitude(RGB), dc.sobel_magnitude(dc.to_gray(RGB))))

    def test_edge_scores(self):
        e = dc.edge_map(CAM, dc.edge_threshold(CAM))
        self.assertEqual(dc.edge_scores(e, e), (1.0, 1.0, 1.0))
        self.assertEqual(dc.edge_scores(e, ~e)[2], 0.0)
        self.assertAlmostEqual(dc.gradient_correlation(CAM, CAM), 1.0, places=9)


class TestAnalyzeNoise(unittest.TestCase):
    """Phân loại nhiễu từ một ảnh: kiểm tra trên 2 ảnh x nhiều loại nhiễu (hạt giống cố định)."""
    IMAGES = {"camera": data.camera(), "astronaut": data.astronaut()}

    def test_classification(self):
        r = rng(21)
        cases = [("gauss10", lambda i: dc.add_gaussian_noise(i, 10, r), "additive"),
                 ("gauss30", lambda i: dc.add_gaussian_noise(i, 30, r), "additive"),
                 ("sp2", lambda i: dc.add_salt_pepper_noise(i, 0.02, r), "impulse"),
                 ("sp10", lambda i: dc.add_salt_pepper_noise(i, 0.10, r), "impulse"),
                 ("sp30", lambda i: dc.add_salt_pepper_noise(i, 0.30, r), "impulse"),
                 ("uniform60", lambda i: dc.add_uniform_noise(i, 60, r), "additive"),
                 ("speckle.3", lambda i: dc.add_speckle_noise(i, 0.3, r), "additive"),
                 ("poisson30", lambda i: dc.add_poisson_noise(i, 30, r), "additive"),
                 ("mix", lambda i: dc.add_salt_pepper_noise(dc.add_gaussian_noise(i, 15, r), 0.05, r), "mixed")]
        for iname, img in self.IMAGES.items():
            self.assertEqual(dc.analyze_noise(img)["kind"], "clean", f"{iname} sạch")
            for label, make, want in cases:
                self.assertEqual(dc.analyze_noise(make(img))["kind"], want, f"{iname} {label}")

    def test_suggestions_are_valid_filters_and_lead_with_best_for_kind(self):
        sp = dc.analyze_noise(dc.add_salt_pepper_noise(CAM, 0.1, rng(22)))
        gs = dc.analyze_noise(dc.add_gaussian_noise(CAM, 20, rng(23)))
        self.assertEqual(sp["suggestions"][0], "adaptive")
        self.assertEqual(gs["suggestions"][0], "nlm")
        for a in (sp, gs):
            self.assertTrue(set(a["suggestions"]) <= set(dc.FILTER_NAMES))
            self.assertIsInstance(a["text"], str)

    def test_sigma_and_ratio_estimates(self):
        gs = dc.analyze_noise(dc.add_gaussian_noise(CAM, 20, rng(24)))
        self.assertAlmostEqual(gs["sigma"], 20, delta=3)
        for density in (0.02, 0.10, 0.30):
            for name, img in self.IMAGES.items():
                a = dc.analyze_noise(dc.add_salt_pepper_noise(img, density, rng(25)))
                self.assertAlmostEqual(a["impulse_density"], density, delta=0.02, msg=f"{name} {density}")
                self.assertLessEqual(a["impulse_ratio"], a["impulse_density"] + 1e-9)   # ratio chỉ là cận dưới
        self.assertAlmostEqual(dc.analyze_noise(CAM)["impulse_density"], 0.0, delta=0.002)


class TestTiled(unittest.TestCase):
    def test_tiled_equals_full(self):
        gray = dc.add_salt_pepper_noise(dc.add_gaussian_noise(CAM[:170, :130], 15, rng(31)), 0.05, rng(32))
        col = dc.add_gaussian_noise(data.astronaut()[:170, :130], 20, rng(33))
        for name in dc.FILTER_NAMES:
            ks = (3, 5, 9) if name in dc.K_FILTERS else (3, 9) if name == "adaptive" else (3,)
            for k in ks:
                for img in (gray, col):
                    full = dc.apply_filter(name, img, k)
                    for band in (37, 64, 100):
                        self.assertTrue(np.array_equal(dc.apply_filter_tiled(name, img, k, band=band), full), f"{name} k={k} band={band} {img.ndim}D")

    def test_progress_callback_and_small_image(self):
        calls = []
        dc.apply_filter_tiled("median", SMALL, 5, band=32, progress=lambda i, n: calls.append((i, n)))
        self.assertEqual(calls, [(1, 3), (2, 3), (3, 3)])
        self.assertTrue(np.array_equal(dc.apply_filter_tiled("mean", SMALL, 3, band=1000), dc.mean_filter(SMALL, 3)))


class TestLoadImage(unittest.TestCase):
    def test_resize_color_and_unicode_path(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ảnh thử nghiệm.png")
            Image.fromarray(np.zeros((300, 600, 3), np.uint8)).save(p)
            self.assertEqual(dc.load_image(p, 150, color=False).shape, (75, 150))
            self.assertEqual(dc.load_image(p, 150, color=True).shape, (75, 150, 3))
            self.assertEqual(dc.load_image(p, None, color=True).shape, (300, 600, 3))
            self.assertEqual(dc.load_image(p, 10000, color=False).shape, (300, 600))


class TestCli(unittest.TestCase):
    def test_output_name_and_list_images(self):
        self.assertEqual(cli.output_name("a", "median", 5), "a_median_k5.png")
        self.assertEqual(cli.output_name("a", "nlm", 5), "a_nlm.png")
        self.assertEqual(cli.output_name("a", "none", 3), "a_giu_nguyen.png")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                cli.list_images(d)
            with self.assertRaises(FileNotFoundError):
                cli.list_images(os.path.join(d, "khong_co.png"))
            open(os.path.join(d, "b.png"), "w").close()
            open(os.path.join(d, "a.JPG"), "w").close()
            open(os.path.join(d, "x.txt"), "w").close()
            self.assertEqual([os.path.basename(p) for p in cli.list_images(d)], ["a.JPG", "b.png"])

    def test_denoise_image_auto_picks_and_improves(self):
        res = cli.denoise_image(CAM, "auto", 3, noise="sp", level=0.10, seed=1)
        self.assertEqual(res["filter"], "adaptive")
        self.assertGreater(res["psnr"], dc.psnr(CAM, res["noisy"]) + 8)
        res = cli.denoise_image(CAM, "auto", 3, noise=None)                  # ảnh sạch -> giữ nguyên
        self.assertEqual(res["filter"], "none")
        self.assertTrue(np.array_equal(res["out"], CAM))
        res = cli.denoise_image(SMALL, "median", 5, band=40)
        self.assertTrue(np.array_equal(res["out"], dc.median_filter(SMALL, 5)))

    def test_run_writes_files(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, "vào"), os.path.join(d, "ra")
            os.makedirs(src)
            Image.fromarray(RGB).save(os.path.join(src, "mau.png"))
            Image.fromarray(SMALL).save(os.path.join(src, "xam.png"))
            args = argparse.Namespace(input=src, filter="auto", k=3, noise="gauss", level=20.0, seed=1,
                                      gray=False, max_side=None, band=40, out=out)
            self.assertEqual(cli.run(args), 2)
            names = sorted(os.listdir(out))
            self.assertEqual(len([n for n in names if n.endswith("_nhieu.png")]), 2, names)
            self.assertEqual(len(names), 4, names)
            args.k = 4
            with self.assertRaises(SystemExit):
                cli.run(args)


class TestDemoPureFunctions(unittest.TestCase):
    def test_verdict_names_the_better_filter_first(self):
        rows = dd.compute_rows(SMALL, "gauss", 20, "gaussian", "adaptive", 3, 1)
        text = dd.verdict_text(rows, "gauss")
        better = rows[2] if rows[2]["psnr"] >= rows[3]["psnr"] else rows[3]
        self.assertTrue(text.startswith(better["title"] + " cho PSNR cao hơn"), text)
        self.assertIn("SSIM", text)
        self.assertIn("Chưa có nhiễu", dd.verdict_text(dd.compute_rows(SMALL, "none", 0, "mean", "median", 3, 1), "none"))
        same = dd.compute_rows(SMALL, "gauss", 20, "mean", "mean", 3, 1)
        self.assertIn("cùng một bộ lọc", dd.verdict_text(same, "gauss"))

    def test_compute_rows_color_and_analysis(self):
        rows = dd.compute_rows(RGB, "sp", 10, "median", "nlm", 3, 1)
        self.assertEqual([r["img"].shape for r in rows], [RGB.shape] * 4)
        self.assertTrue(all(r["sob"].ndim == 2 for r in rows))
        self.assertIsNotNone(rows[1]["analysis"])
        self.assertIsNone(dd.compute_rows(RGB, "none", 0, "median", "nlm", 3, 1)[1]["analysis"])

    def test_given_noisy_image_mode(self):
        """Ảnh đã có nhiễu: không thêm nhiễu, lọc trực tiếp; σ giảm sau khi lọc; không có PSNR/SSIM."""
        for img in (SMALL, RGB):
            noisy = dc.add_gaussian_noise(img, 25, np.random.default_rng(3))
            rows = dd.compute_rows(noisy, "given", 100, "gaussian", "nlm", 5, 1)
            self.assertTrue(np.array_equal(rows[0]["img"], noisy))          # đầu vào giữ nguyên
            self.assertTrue(all(r["psnr"] is None and r["ssim"] is None for r in rows))
            self.assertTrue(all(r["sigma"] < rows[0]["sigma"] for r in rows[1:]))
            self.assertIn("σ ước lượng", dd.verdict_text(rows, "given"))
            self.assertEqual(dd.compose_panel(rows, False).shape[1], 4 * noisy.shape[1])
        with tempfile.TemporaryDirectory() as d:
            paths = dd.save_outputs(rows, d, "anh nhieu.jpg", 5)
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(os.path.getsize(p) > 0 for p in paths))

    def test_noisy_sample_is_really_noisy(self):
        src = dd.sample_sources()
        for i in range(3):
            name, noisy = dd.noisy_sample(i, src)
            self.assertIn("nhiễu", name)
            self.assertEqual(noisy.shape, src[i][1].shape)
            self.assertLess(dc.psnr(src[i][1], noisy), 25)
            rows = dd.compute_rows(noisy, "given", 100, "mean", "median", 3, 1)
            self.assertEqual(rows[1]["title"], "Ảnh đã khử nhiễu")

    def test_multiplicative_noise_detected_and_better_than_plain_nlm(self):
        """Speckle (nhiễu nhân) được nhận ra và khử tốt hơn NLM thường; Gauss không bị nhận nhầm."""
        ref = dd.sample_sources()[2][1]
        sp = dd.make_noisy(ref, "speckle", 25, 11)
        an = dc.analyze_noise(sp)
        self.assertTrue(an["stabilize"] and an["slope"] >= dc.SLOPE_MULT)
        out, name, _ = dc.denoise_auto(sp)
        self.assertEqual(name, "nlm")
        self.assertGreater(dc.psnr(ref, out), dc.psnr(ref, dc.nlm_filter(sp)) + 1.5)
        gs = dd.make_noisy(ref, "gauss", 25, 11)
        self.assertFalse(dc.analyze_noise(gs)["stabilize"])
        out_g, name_g, _ = dc.denoise_auto(gs)
        self.assertEqual(name_g, "nlm_ycc")                      # ảnh màu: Non-local means trong YCbCr
        self.assertGreater(dc.psnr(ref, out_g), dc.psnr(ref, dc.nlm_filter(gs)))
        gg = dc.to_gray(gs)
        self.assertTrue(np.array_equal(dc.denoise_auto(gg)[0], dc.nlm_filter(gg)))   # ảnh xám giữ nguyên NLM

    def test_strength_changes_nlm_and_tiled_matches(self):
        noisy = dc.add_gaussian_noise(SMALL, 25, np.random.default_rng(2))
        weak, _, _ = dc.denoise_auto(noisy, strength=0.6)
        strong, _, _ = dc.denoise_auto(noisy, strength=1.6)
        self.assertLess(dc.estimate_noise_sigma(strong), dc.estimate_noise_sigma(weak))
        big = np.vstack([noisy, noisy])
        full = dc.apply_filter_tiled("nlm", big, 3, band=10 ** 6, strength=1.3)
        tiled = dc.apply_filter_tiled("nlm", big, 3, band=40, strength=1.3)
        self.assertLessEqual(int(np.abs(full.astype(int) - tiled.astype(int)).max()), 0)

    def test_residual_and_roi_helpers(self):
        noisy = dc.add_gaussian_noise(SMALL, 20, np.random.default_rng(4))
        res = dd.residual_image(noisy, noisy)
        self.assertTrue(np.all(res == 128))                                   # không lọc thì không có gì bị loại
        out = dc.apply_filter("gaussian", noisy, 5)
        self.assertGreater(float(np.abs(dd.residual_image(noisy, out).astype(int) - 128).mean()), 1.0)
        rows = dd.compute_rows(noisy, "given", 100, "mean", "median", 3, 1)
        self.assertTrue(all(r["res"].shape == noisy.shape and r["res"].dtype == np.uint8 for r in rows))
        for cx, cy in ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.99, 0.01)):    # khung luôn nằm trọn trong ảnh
            y0, y1, x0, x1 = dd.roi_box(100, 80, cx, cy, 30)
            self.assertTrue(0 <= y0 < y1 <= 100 and 0 <= x0 < x1 <= 80 and y1 - y0 == 30 and x1 - x0 == 30)
        self.assertEqual(dd.roi_box(20, 20, 0.5, 0.5, 100), (0, 20, 0, 20))     # khung lớn hơn ảnh thì lấy cả ảnh

    def test_panels_split_and_save(self):
        for img, extra in ((SMALL, ()), (RGB, (3,))):
            rows = dd.compute_rows(img, "gauss", 20, "mean", "median", 3, 1)
            h, w = img.shape[:2]
            self.assertEqual(dd.compose_panel(rows, True).shape, (2 * h, 4 * w) + extra)
            self.assertEqual(dd.compose_panel(rows, False).shape, (h, 4 * w) + extra)
        left, right = np.zeros((2, 6), np.uint8), np.ones((2, 6), np.uint8)
        self.assertEqual(dd.compose_split(left, right, 4)[0].tolist(), [0, 0, 0, 0, 1, 1])
        self.assertEqual(dd.fit_size(512, 512, 800, 400), (400, 400))
        with tempfile.TemporaryDirectory() as d:
            rows = dd.compute_rows(SMALL, "gauss", 20, "mean", "adaptive", 3, 1)
            paths = dd.save_outputs(rows, d, "Ảnh thử đề tài (1).jpg", 3)
            self.assertEqual(len(paths), 3)
            for p in paths:
                self.assertTrue(os.path.getsize(p) > 0)
                self.assertTrue(os.path.basename(p).isascii(), p)

    def test_sample_sources_and_gray_detection(self):
        src = dd.sample_sources()
        self.assertEqual([dd.is_gray_rgb(a) for _, a in src], [True, False, False])
        self.assertTrue(all(a.ndim == 3 and a.dtype == np.uint8 and max(a.shape[:2]) <= dd.MAXSIDE for _, a in src))


class TestExtraFiltersAndMixed(unittest.TestCase):
    def test_extra_filters_shape_dtype_and_denoise(self):
        noisy = dc.add_gaussian_noise(SMALL, 20, np.random.default_rng(6))
        for name in dc.EXTRA_FILTER_NAMES:
            for k in ((3, 5) if dc.uses_k(name) else (3,)):
                out = dc.apply_filter(name, noisy, k)
                self.assertEqual(out.shape, noisy.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertGreater(dc.psnr(SMALL, out), dc.psnr(SMALL, noisy) + 2.0, f"{name} k={k}")
            rgb = dc.apply_filter(name, RGB, 3)
            self.assertEqual(rgb.shape, RGB.shape)
        self.assertTrue(set(dc.EXTRA_FILTER_NAMES) <= set(dc.ALL_FILTER_NAMES))

    def test_extra_filters_leave_flat_and_noise_free_ok(self):
        flat = np.full((40, 40), 117, np.uint8)
        for name in dc.EXTRA_FILTER_NAMES:
            self.assertTrue(np.all(dc.apply_filter(name, flat, 5) == 117), name)

    def test_extra_filters_tiled_equals_full(self):
        big = dc.add_gaussian_noise(np.vstack([SMALL, SMALL, SMALL]), 20, np.random.default_rng(1))
        for name in dc.EXTRA_FILTER_NAMES:
            full = dc.apply_filter(name, big, 5, sigma=dc.estimate_noise_sigma(big))
            tiled = dc.apply_filter_tiled(name, big, 5, band=30)
            self.assertEqual(int(np.abs(full.astype(int) - tiled.astype(int)).max()), 0, name)

    def test_filter_label_for_chain_and_uses_k(self):
        self.assertEqual(dc.filter_label("adaptive+nlm", 3), "Trung vị thích nghi (Smax=7) + Non-local means")
        self.assertTrue(dc.uses_k("guided") and dc.uses_k("wiener") and not dc.uses_k("perona") and not dc.uses_k("nlm"))

    def test_mixed_noise_two_stage_beats_single_filter(self):
        ref = dd.sample_sources()[0][1][..., 0]
        rng = np.random.default_rng(8)
        noisy = dc.add_salt_pepper_noise(dc.add_gaussian_noise(ref, 20, rng), 0.05, rng)
        an = dc.analyze_noise(noisy)
        self.assertEqual(an["kind"], "mixed")
        out, name, _ = dc.denoise_auto(noisy, analysis=an)
        self.assertEqual(name, "adaptive+nlm")
        single = dc.apply_filter(an["suggestions"][0], noisy, 3)
        self.assertGreater(dc.psnr(ref, out), dc.psnr(ref, single) + 1.5)
        import denoise_cli
        self.assertEqual(denoise_cli.output_name("a", name, 3), "a_adaptive_nlm.png")



class TestTextbookFiltersAndNoiseMap(unittest.TestCase):
    def test_flat_image_unchanged_and_shapes(self):
        flat = np.full((20, 20), 100, np.uint8)
        col = np.stack([flat, flat + 20, flat + 40], axis=2)
        for nm in dc.TEXTBOOK_FILTER_NAMES:
            for k in (3, 5):
                self.assertTrue(np.array_equal(dc.apply_filter(nm, flat, k), flat), nm)
                self.assertEqual(dc.apply_filter(nm, col, k).shape, col.shape)
                self.assertEqual(dc.apply_filter(nm, col, k).dtype, np.uint8)

    def test_order_filters_match_definition(self):
        rng = np.random.default_rng(0)
        im = rng.integers(0, 256, (15, 15)).astype(np.uint8)
        pad = np.pad(im, 1, mode="edge")
        lo = np.array([[pad[y:y + 3, x:x + 3].min() for x in range(15)] for y in range(15)])
        hi = np.array([[pad[y:y + 3, x:x + 3].max() for x in range(15)] for y in range(15)])
        self.assertTrue(np.array_equal(dc.apply_filter("minimum", im, 3), lo))
        self.assertTrue(np.array_equal(dc.apply_filter("maximum", im, 3), hi))
        self.assertTrue(np.array_equal(dc.apply_filter("midpoint", im, 3), dc.to_uint8((lo.astype(float) + hi) / 2.0)))

    def test_one_sided_impulse_behaviour(self):
        """Đúng lý thuyết: điều hoà và phản điều hoà Q<0 khử muối; phản điều hoà Q>0 khử tiêu; dùng nhầm dấu thì tệ."""
        ref = SMALL
        rng = np.random.default_rng(5)
        salt, pep = ref.copy(), ref.copy()
        salt[rng.random(ref.shape) < 0.05] = 255
        pep[rng.random(ref.shape) < 0.05] = 0
        gain = lambda f, x: dc.psnr(ref, dc.apply_filter(f, x, 3)) - dc.psnr(ref, x)
        self.assertGreater(gain("harmonic", salt), 3)
        self.assertGreater(gain("contra_neg", salt), 3)
        self.assertGreater(gain("contra_pos", pep), 3)
        self.assertGreater(gain("harmonic", salt), gain("harmonic", pep) + 5)       # sai phía: kém hơn hẳn
        self.assertGreater(gain("contra_pos", pep), gain("contra_pos", salt) + 5)

    def test_tiled_equals_full_for_textbook(self):
        for nm in dc.TEXTBOOK_FILTER_NAMES:
            a = dc.apply_filter(nm, SMALL, 5)
            b = dc.apply_filter_tiled(nm, SMALL, 5, band=20)
            self.assertTrue(np.array_equal(a, b), nm)

    def test_ycc_roundtrip(self):
        rng = np.random.default_rng(1)
        im = rng.integers(0, 256, (12, 12, 3)).astype(np.uint8)
        back = dc.ycc_to_rgb(dc.rgb_to_ycc(im))
        self.assertLessEqual(int(np.abs(back.astype(int) - im.astype(int)).max()), 1)

    def test_noise_map_finds_impulses_and_sigma(self):
        rng = np.random.default_rng(3)
        g = dc.add_gaussian_noise(SMALL, 20, rng)
        nm = dc.noise_map(g)
        self.assertEqual(nm["sigma"].shape, g.shape)
        self.assertAlmostEqual(float(np.median(nm["sigma"])), 20, delta=4)
        sp = dc.add_salt_pepper_noise(SMALL, 0.05, rng)
        n_imp = dc.noise_map(sp)["impulse"].mean()
        self.assertGreater(n_imp, 0.02)
        self.assertLess(dc.noise_map(SMALL)["impulse"].mean(), 0.005)
        img = dc.noise_map_image(sp)
        self.assertEqual(img.shape, sp.shape + (3,))
        self.assertEqual(img.dtype, np.uint8)

    def test_every_filter_name_has_title(self):
        for nm in dc.EVERY_FILTER_NAMES:
            self.assertIn(nm, dc.FILTER_TITLES)
            self.assertIsInstance(dc.filter_label(nm, 3), str)


if __name__ == "__main__":
    unittest.main(verbosity=2)
