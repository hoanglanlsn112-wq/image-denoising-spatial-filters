# -*- coding: utf-8 -*-
"""
denoise_cli.py - KHỬ NHIỄU MỘT ẢNH HOẶC CẢ THƯ MỤC bằng dòng lệnh (chạy qua de7_khu_nhieu.py).

Ví dụ:
  python de7_khu_nhieu.py denoise --input anh.png                         # tự chọn bộ lọc theo ước lượng nhiễu
  python de7_khu_nhieu.py denoise --input anh.jpg --filter median --k 5   # chọn bộ lọc và cỡ cửa sổ
  python de7_khu_nhieu.py denoise --input thu_muc_anh --out ket_qua       # cả thư mục
  python de7_khu_nhieu.py denoise --input anh.png --noise gauss --level 25   # thêm nhiễu giả rồi lọc, báo PSNR/SSIM
Ảnh được xử lý ở ĐỘ PHÂN GIẢI GỐC (mặc định), theo từng dải ngang nên ảnh lớn không tốn bộ nhớ.
Ảnh màu giữ nguyên màu; ảnh thực chất là ảnh xám được xử lý như ảnh xám cho nhanh.
"""
import os
import time

import numpy as np

import denoise_core as dc

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
DEFAULT_LEVEL = {"gauss": 20.0, "sp": 0.10, "uniform": 40.0, "speckle": 0.2, "poisson": 30.0}


def list_images(path):
    """Danh sách tệp ảnh: `path` là một tệp ảnh hoặc một thư mục (không đệ quy), sắp theo tên."""
    if os.path.isdir(path):
        files = sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(EXTS))
        if not files:
            raise FileNotFoundError(f"Thư mục không có ảnh ({', '.join(EXTS)}): {path}")
        return files
    if os.path.isfile(path):
        return [path]
    raise FileNotFoundError(f"Không thấy tệp hoặc thư mục: {path}")


def output_name(stem, filt, k):
    """Tên tệp kết quả, ví dụ 'anh_median_k5.png', 'anh_nlm.png', 'anh_giu_nguyen.png' (ảnh sạch, không lọc)."""
    if filt == "none":
        return f"{stem}_giu_nguyen.png"
    filt = filt.replace("+", "_")
    return f"{stem}_{filt}{'_k%d' % k if dc.uses_k(filt) else ''}.png"


def denoise_image(img, filt="auto", k=3, noise=None, level=None, seed=1, band=256, progress=None, strength=1.0):
    """Khử nhiễu một ảnh (xám hoặc màu). Trả về dict:
         out      ảnh đã lọc;   noisy  ảnh sau khi thêm nhiễu giả (hoặc None nếu không thêm)
         filter   bộ lọc thực tế dùng;   analysis  kết quả analyze_noise (khi filt='auto') hoặc None
         seconds  thời gian lọc;   psnr, ssim   so với ảnh gốc (chỉ khi có thêm nhiễu giả)."""
    noisy = None
    if noise:
        lv = DEFAULT_LEVEL[noise] if level is None else level
        noisy = dc.NOISE_FUNCS[noise](img, lv, np.random.default_rng(seed))
    src = noisy if noisy is not None else img
    analysis = None
    t0 = time.perf_counter()
    if filt == "auto":
        analysis = dc.analyze_noise(src)
        # Ảnh gần như không nhiễu thì giữ nguyên (lọc chỉ làm mờ); muốn ép lọc thì chỉ rõ --filter
        if analysis["kind"] == "clean":
            filt, out = "none", src.copy()
        else:
            out, filt, _ = dc.denoise_auto(src, k, strength, analysis=analysis, band=band, progress=progress)
    else:
        out = dc.apply_filter_tiled(filt, src, k, band=band, progress=progress, strength=strength)
    res = {"out": out, "noisy": noisy, "filter": filt, "analysis": analysis, "seconds": time.perf_counter() - t0,
           "psnr": None, "ssim": None}
    if noisy is not None:
        res["psnr"], res["ssim"] = dc.psnr(img, out), dc.ssim(img, out)
    return res


def run(args):
    """Điểm vào dòng lệnh. args: Namespace với input, filter, k, noise, level, seed, gray, max_side, band, out."""
    from PIL import Image
    files = list_images(args.input)
    out_dir = args.out or "output"
    os.makedirs(out_dir, exist_ok=True)
    if args.k % 2 == 0 or args.k < 3:
        raise SystemExit("--k phải là số lẻ từ 3 trở lên (3, 5, 7, ...).")
    print(f"Khử nhiễu {len(files)} ảnh -> thư mục '{os.path.abspath(out_dir)}' "
          f"(bộ lọc: {args.filter}, k = {args.k}{', thêm nhiễu ' + args.noise if args.noise else ''})")
    done = 0
    for fp in files:
        stem = os.path.splitext(os.path.basename(fp))[0]
        try:
            img = dc.load_image(fp, args.max_side, color=not args.gray)
        except Exception as e:
            print(f"- {os.path.basename(fp)}: không đọc được ({e})")
            continue
        if img.ndim == 3 and np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 0], img[..., 2]):
            img = np.ascontiguousarray(img[..., 0])          # ảnh xám lưu dạng 3 kênh: xử lý 1 kênh cho nhanh
        h, w = img.shape[:2]
        last = [-1]

        def prog(i, n, name=os.path.basename(fp)):
            pct = int(100 * i / n)
            if pct != last[0] and (pct % 20 == 0 or i == n):
                print(f"    {name}: {pct}%")
                last[0] = pct
        res = denoise_image(img, args.filter, args.k, args.noise, args.level, args.seed, args.band, prog,
                            getattr(args, "strength", 1.0))
        if res["noisy"] is not None:
            Image.fromarray(res["noisy"]).save(os.path.join(out_dir, f"{stem}_nhieu.png"))
        out_name = output_name(stem, res["filter"], args.k)
        Image.fromarray(res["out"]).save(os.path.join(out_dir, out_name))
        done += 1
        line = f"- {os.path.basename(fp)} ({w}x{h}{'' if img.ndim == 2 else ', màu'}) -> {out_name}  [{res['filter']}, {res['seconds']:.1f} s]"
        if res["psnr"] is not None:
            base_p = dc.psnr(img, res["noisy"])
            line += f"  PSNR {base_p:.2f} -> {res['psnr']:.2f} dB, SSIM {dc.ssim(img, res['noisy']):.3f} -> {res['ssim']:.3f}"
        print(line)
        if res["analysis"]:
            print(f"    {res['analysis']['text']}")
            if res["filter"] == "none":
                print("    -> Giữ nguyên ảnh. Muốn vẫn lọc, thêm --filter (ví dụ --filter gaussian --k 3).")
    print(f"Xong: {done}/{len(files)} ảnh.")
    return done
