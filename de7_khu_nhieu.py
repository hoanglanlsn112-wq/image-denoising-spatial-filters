import argparse
import os
import sys

# Luôn chạy từ thư mục chứa file này để tìm đúng images/ và results/, và import đúng module
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def build_parser():
    import denoise_core as dc
    ap = argparse.ArgumentParser(description="Đề tài 7 - Khử nhiễu ảnh bằng các bộ lọc không gian")
    ap.add_argument("mode", nargs="?", default="run", choices=["run", "demo", "denoise", "test"],
                    help="run: thực nghiệm (mặc định) | demo: giao diện | denoise: khử nhiễu ảnh của bạn | test: kiểm thử")
    ap.add_argument("--out", default=None, help="thư mục lưu kết quả (run: results; denoise: output)")
    g = ap.add_argument_group("chế độ run")
    g.add_argument("--quick", action="store_true", help="chạy nhanh để thử (kết quả chỉ mang tính minh hoạ)")
    d = ap.add_argument_group("chế độ denoise")
    d.add_argument("--input", help="tệp ảnh hoặc thư mục ảnh cần khử nhiễu")
    d.add_argument("--filter", default="auto", choices=["auto"] + list(dc.EVERY_FILTER_NAMES),
                   help="bộ lọc; auto = chọn theo ước lượng nhiễu của ảnh (mặc định)")
    d.add_argument("--k", type=int, default=3, help="kích thước cửa sổ (số lẻ, mặc định 3)")
    d.add_argument("--noise", choices=list(dc.NOISE_FUNCS), help="thêm nhiễu giả trước khi lọc (để thử, báo PSNR/SSIM)")
    d.add_argument("--level", type=float, help="mức nhiễu giả (mặc định: Gauss 20, muối tiêu 0.10, đồng nhất 40, speckle 0.2, Poisson 30)")
    d.add_argument("--seed", type=int, default=1, help="hạt giống ngẫu nhiên cho nhiễu giả (mặc định 1)")
    d.add_argument("--gray", action="store_true", help="chuyển ảnh sang xám trước khi lọc")
    d.add_argument("--max-side", type=int, default=None, help="thu nhỏ ảnh để cạnh dài nhất <= giá trị này (mặc định: giữ nguyên)")
    d.add_argument("--strength", type=float, default=1.0, help="độ mạnh khử nhiễu của Non-local means (mặc định 1.0; 1.5 = mịn hơn)")
    d.add_argument("--band", type=int, default=256, help="số hàng mỗi dải khi xử lý ảnh lớn (mặc định 256)")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.mode == "demo":
        from denoise_demo import run_demo
        run_demo()
    elif args.mode == "denoise":
        if not args.input:
            ap.error("chế độ denoise cần --input (tệp ảnh hoặc thư mục)")
        from denoise_cli import run
        run(args)
    elif args.mode == "test":
        import unittest
        suite = unittest.defaultTestLoader.discover(os.path.join(HERE, "tests"), top_level_dir=HERE)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)
    else:
        from denoise_experiments import run
        run(quick=args.quick, out=args.out or "results")


if __name__ == "__main__":
    main()
