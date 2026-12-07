# -*- coding: utf-8 -*-
"""
denoise_core.py - LÕI THUẬT TOÁN (tự cài đặt, chỉ dùng NumPy)
Đề tài 7: Khử nhiễu ảnh bằng các bộ lọc trong miền không gian (IT3243)

Nội dung:
  1. Sinh nhiễu : Gauss, muối tiêu, đồng nhất (uniform), speckle, Poisson
  2. Bộ lọc     : trung bình, trung vị, Gauss, song phương (bilateral),
                  trung bình cắt alpha (alpha-trimmed mean), trung vị thích nghi
                  (adaptive median), Non-local means (đều tự cài đặt bằng NumPy)
  3. Độ đo      : MSE, PSNR, SSIM, Sobel, Precision/Recall/F1 của biên, tương quan gradient
  4. Ước lượng nhiễu và gợi ý bộ lọc từ một ảnh (analyze_noise)
  5. Ảnh màu    : mọi bộ lọc/độ đo nhận ảnh xám (H, W) hoặc ảnh màu RGB (H, W, 3);
                  bộ lọc được áp dụng độc lập lên từng kênh màu (riêng Non-local means tính khoảng
                  cách patch chung cho cả 3 kênh).
  6. Ảnh lớn    : apply_filter_tiled xử lý theo dải ngang, kết quả giống hệt apply_filter.

Quy ước: ảnh là mảng NumPy uint8, giá trị 0..255.
Module này KHÔNG phụ thuộc OpenCV (chỉ hàm đối chiếu nlm_filter_cv cần) nên demo giao diện chạy nhẹ.
"""
import functools

import numpy as np


# ============================================================================
# 0. TIỆN ÍCH
# ============================================================================
def to_uint8(x):
    """Làm tròn rồi cắt về [0, 255] và ép về uint8."""
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def to_gray(img):
    """Ảnh màu RGB -> ảnh xám (công thức ITU-R BT.601). Ảnh xám giữ nguyên."""
    if img.ndim == 2:
        return img
    g = img[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    return to_uint8(g)


def channelwise(fn):
    """Decorator: biến hàm lọc nhận ảnh xám 2D thành hàm nhận được cả ảnh màu (H, W, C)
    bằng cách lọc độc lập từng kênh rồi ghép lại."""
    @functools.wraps(fn)
    def wrapper(img, *args, **kwargs):
        if img.ndim == 2:
            return fn(img, *args, **kwargs)
        return np.stack([fn(np.ascontiguousarray(img[..., c]), *args, **kwargs)
                         for c in range(img.shape[2])], axis=2)
    return wrapper


def load_image(path, maxside=512, color=False):
    """Đọc ảnh bằng Pillow (hỗ trợ đường dẫn có dấu tiếng Việt).
    Ảnh lớn được thu nhỏ để cạnh dài nhất <= maxside (lọc trung vị/song phương không quá chậm);
    maxside=None giữ nguyên kích thước gốc.
    color=False -> ảnh xám (H, W); color=True -> ảnh RGB (H, W, 3)."""
    from PIL import Image
    im = Image.open(path).convert("RGB" if color else "L")
    w, h = im.size
    s = 1.0 if maxside is None else min(1.0, maxside / max(w, h))
    if s < 1.0:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    return np.array(im, dtype=np.uint8)


# ============================================================================
# 1. SINH NHIỄU   (img: uint8, xám hoặc màu; rng: numpy Generator)
# ============================================================================
def add_gaussian_noise(img, sigma, rng):
    """Nhiễu Gauss cộng: g = f + n, n ~ N(0, sigma^2), rồi cắt về [0, 255]."""
    noise = rng.normal(0.0, sigma, img.shape)
    return to_uint8(img.astype(np.float64) + noise)


def add_salt_pepper_noise(img, density, rng):
    """Nhiễu muối tiêu: tỉ lệ `density` pixel bị thay bằng 0 (tiêu) hoặc 255 (muối),
    mỗi loại một nửa. Với ảnh màu, mỗi kênh bị nhiễu độc lập."""
    out = img.copy()
    r = rng.random(img.shape)
    out[r < density / 2] = 0
    out[(r >= density / 2) & (r < density)] = 255
    return out


def add_uniform_noise(img, amplitude, rng):
    """Nhiễu đồng nhất cộng: g = f + n, n ~ U(-a, a) (phương sai a^2 / 3)."""
    noise = rng.uniform(-amplitude, amplitude, img.shape)
    return to_uint8(img.astype(np.float64) + noise)


def add_speckle_noise(img, sigma, rng):
    """Nhiễu speckle (nhân): g = f + f * n, n ~ N(0, sigma^2); sigma là tỉ lệ (0.1 .. 0.3).
    Vùng sáng nhiễu mạnh hơn vùng tối (gặp ở ảnh siêu âm, radar)."""
    f = img.astype(np.float64)
    return to_uint8(f + f * rng.normal(0.0, sigma, img.shape))


def add_poisson_noise(img, peak, rng):
    """Nhiễu Poisson (shot noise): g = Poisson(f / 255 * peak) / peak * 255.
    peak càng nhỏ (ít photon) thì nhiễu càng mạnh; phương sai tỉ lệ với cường độ."""
    lam = img.astype(np.float64) / 255.0 * peak
    return to_uint8(rng.poisson(lam) / peak * 255.0)


NOISE_FUNCS = {
    "gauss": add_gaussian_noise,
    "sp": add_salt_pepper_noise,
    "uniform": add_uniform_noise,
    "speckle": add_speckle_noise,
    "poisson": add_poisson_noise,
}


# ============================================================================
# 2. BỘ LỌC KHÔNG GIAN
# ============================================================================
def _window_stack(img, k, mode):
    """Khối (k*k, H, W): mỗi lát là ảnh đã đệm biên, dịch (dy, dx).
    Lát thứ i chứa pixel thứ i của cửa sổ k x k quanh mỗi vị trí."""
    r = k // 2
    pad = np.pad(img, r, mode=mode)
    h, w = img.shape
    stack = np.empty((k * k, h, w), dtype=img.dtype)
    i = 0
    for dy in range(k):
        for dx in range(k):
            stack[i] = pad[dy:dy + h, dx:dx + w]
            i += 1
    return stack


# ---------------------------------------------------------------- 2.1 trung bình
def mean_filter_naive(img, k):
    """Cài đặt trực tiếp theo định nghĩa (vòng lặp từng pixel) - để minh hoạ thuật toán
    và kiểm tra bản vector hoá. RẤT CHẬM, chỉ dùng cho ảnh nhỏ."""
    r = k // 2
    pad = np.pad(img, r, mode="reflect").astype(np.float64)
    h, w = img.shape
    out = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            out[y, x] = pad[y:y + k, x:x + k].sum() / (k * k)
    return np.rint(out).astype(np.uint8)


@channelwise
def mean_filter(img, k):
    """Bộ lọc trung bình k x k (k lẻ) - bản vector hoá: cộng k*k bản dịch rồi chia k^2."""
    assert k % 2 == 1 and k >= 1
    r = k // 2
    pad = np.pad(img, r, mode="reflect").astype(np.float64)
    h, w = img.shape
    acc = np.zeros((h, w))
    for dy in range(k):
        for dx in range(k):
            acc += pad[dy:dy + h, dx:dx + w]
    return np.rint(acc / (k * k)).astype(np.uint8)


# ---------------------------------------------------------------- 2.2 trung vị
def median_filter_naive(img, k):
    """Cài đặt trực tiếp: mỗi pixel lấy cửa sổ k x k, sắp xếp, chọn phần tử giữa."""
    r = k // 2
    pad = np.pad(img, r, mode="edge")
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            window = np.sort(pad[y:y + k, x:x + k].ravel())
            out[y, x] = window[len(window) // 2]
    return out


@channelwise
def median_filter(img, k):
    """Bộ lọc trung vị k x k (k lẻ) - bản vector hoá.
    Xếp chồng k*k bản dịch thành khối (k*k, H, W) rồi dùng partition (chọn phần tử thứ m
    mà không cần sắp xếp toàn bộ, O(n) thay vì O(n log n))."""
    assert k % 2 == 1 and k >= 1
    stack = _window_stack(img, k, "edge")
    m = (k * k) // 2
    stack.partition(m, axis=0)
    return stack[m]


# ---------------------------------------------------------------- 2.3 Gauss
def default_gaussian_sigma(k):
    """sigma mặc định theo k (cùng công thức OpenCV): 0.3 * ((k - 1) / 2 - 1) + 0.8."""
    return 0.3 * ((k - 1) * 0.5 - 1) + 0.8


def gaussian_kernel_1d(k, sigma=None):
    """Nhân Gauss 1D đã chuẩn hoá (tổng = 1)."""
    if sigma is None or sigma <= 0:
        sigma = default_gaussian_sigma(k)
    x = np.arange(k) - k // 2
    w = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return w / w.sum()


@channelwise
def gaussian_filter(img, k, sigma=None):
    """Bộ lọc Gauss k x k. Nhân Gauss 2D tách được thành tích hai nhân 1D, nên lọc theo
    hàng rồi theo cột: k + k phép nhân/pixel thay vì k*k."""
    assert k % 2 == 1 and k >= 1
    wgt = gaussian_kernel_1d(k, sigma)
    r = k // 2
    pad = np.pad(img, r, mode="reflect").astype(np.float64)
    h, w = img.shape
    tmp = np.zeros((h + 2 * r, w))
    for i in range(k):
        tmp += wgt[i] * pad[:, i:i + w]
    out = np.zeros((h, w))
    for j in range(k):
        out += wgt[j] * tmp[j:j + h, :]
    return to_uint8(out)


# ---------------------------------------------------------------- 2.4 song phương
@channelwise
def bilateral_filter(img, k, sigma_s=None, sigma_r=30.0, circular=False):
    """Bộ lọc song phương: trọng số = Gauss theo KHOẢNG CÁCH x Gauss theo CHÊNH LỆCH MỨC XÁM.
        w(p, q) = exp(-|p - q|^2 / 2 sigma_s^2) * exp(-(f(p) - f(q))^2 / 2 sigma_r^2)
    Pixel khác hẳn mức xám (bên kia biên) có trọng số ~0 nên biên được giữ lại.
    Với ảnh màu: lọc từng kênh độc lập (không dùng khoảng cách màu chung).
    circular=True: chỉ dùng các điểm trong hình tròn bán kính k//2 (giống OpenCV)."""
    assert k % 2 == 1 and k >= 1
    r = k // 2
    if sigma_s is None:
        sigma_s = max(1.0, k / 3.0)
    pad = np.pad(img, r, mode="reflect").astype(np.float64)
    h, w = img.shape
    center = pad[r:r + h, r:r + w]
    num = np.zeros((h, w))
    den = np.zeros((h, w))
    cs, cr = -0.5 / (sigma_s * sigma_s), -0.5 / (sigma_r * sigma_r)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d2 = dy * dy + dx * dx
            if circular and d2 > r * r:
                continue
            nb = pad[r + dy:r + dy + h, r + dx:r + dx + w]
            wgt = np.exp(d2 * cs + (nb - center) ** 2 * cr)
            num += wgt * nb
            den += wgt
    return to_uint8(num / den)


# ---------------------------------------------------------------- 2.5 alpha-trimmed mean
def alpha_trimmed_mean_filter_naive(img, k, d):
    """Cài đặt trực tiếp: sắp xếp cửa sổ, bỏ d/2 giá trị nhỏ nhất và d/2 lớn nhất, lấy trung bình."""
    r = k // 2
    pad = np.pad(img, r, mode="edge")
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            win = np.sort(pad[y:y + k, x:x + k].ravel()).astype(np.float64)
            out[y, x] = int(np.rint(win[d // 2:k * k - d // 2].mean()))
    return out


@channelwise
def alpha_trimmed_mean_filter(img, k, d):
    """Bộ lọc trung bình cắt alpha (alpha-trimmed mean): trong cửa sổ k x k bỏ d/2 giá trị nhỏ nhất
    và d/2 giá trị lớn nhất (nhiễu cực trị), rồi lấy trung bình phần còn lại.
        d = 0       -> bộ lọc trung bình
        d = k*k - 1 -> bộ lọc trung vị
    Hợp với nhiễu hỗn hợp (Gauss + muối tiêu). Dùng partition với hai điểm cắt (lo, hi - 1)."""
    n = k * k
    assert k % 2 == 1 and d % 2 == 0 and 0 <= d <= n - 1
    stack = _window_stack(img, k, "edge")
    lo, hi = d // 2, n - d // 2
    if d > 0:
        stack.partition([lo, hi - 1], axis=0)
    return to_uint8(stack[lo:hi].mean(axis=0, dtype=np.float64))


# ---------------------------------------------------------------- 2.6 trung vị thích nghi
def adaptive_median_filter_naive(img, smax=7):
    """Trung vị thích nghi (Gonzalez & Woods) cài đặt theo từng pixel - dùng để kiểm tra bản vector hoá."""
    rmax = smax // 2
    pad = np.pad(img, rmax, mode="edge")
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            z = int(img[y, x])
            s = 3
            while True:
                r = s // 2
                win = pad[y + rmax - r:y + rmax + r + 1, x + rmax - r:x + rmax + r + 1]
                zmin, zmax = int(win.min()), int(win.max())
                zmed = int(np.sort(win.ravel())[win.size // 2])
                if zmin < zmed < zmax:                       # mức A: trung vị không phải xung
                    out[y, x] = z if zmin < z < zmax else zmed   # mức B: chính pixel có phải xung?
                    break
                s += 2
                if s > smax:
                    out[y, x] = zmed
                    break
    return out


@channelwise
def adaptive_median_filter(img, smax=7):
    """Bộ lọc trung vị thích nghi, bản vector hoá. Cửa sổ tăng dần 3x3, 5x5, ..., smax x smax.
      Mức A: nếu zmin < zmed < zmax (trung vị không phải xung) -> sang mức B, ngược lại tăng cửa sổ.
      Mức B: nếu zmin < z < zmax (pixel gốc không phải xung) giữ z, ngược lại thay bằng zmed.
    Pixel không cần thay đổi thì giữ nguyên nên ít làm mờ hơn trung vị thường; cửa sổ lớn
    giúp khử được nhiễu muối tiêu mật độ cao (30% trở lên)."""
    assert smax % 2 == 1 and smax >= 3
    rmax = smax // 2
    pad = np.pad(img, rmax, mode="edge")
    h, w = img.shape
    out = np.empty((h, w), dtype=np.uint8)
    done = np.zeros((h, w), dtype=bool)
    for s in range(3, smax + 1, 2):
        off = rmax - s // 2
        stack = np.empty((s * s, h, w), dtype=np.uint8)
        i = 0
        for dy in range(s):
            for dx in range(s):
                stack[i] = pad[off + dy:off + dy + h, off + dx:off + dx + w]
                i += 1
        zmin, zmax = stack.min(axis=0), stack.max(axis=0)
        m = (s * s) // 2
        stack.partition(m, axis=0)
        zmed = stack[m]
        level_a = (zmed > zmin) & (zmed < zmax) & ~done
        keep = level_a & (img > zmin) & (img < zmax)
        out[keep] = img[keep]
        repl = level_a & ~keep
        out[repl] = zmed[repl]
        done |= level_a
        if done.all():
            break
        if s == smax:                       # hết cỡ cửa sổ: dùng trung vị của cửa sổ lớn nhất
            rest = ~done
            out[rest] = zmed[rest]
    return out


# ---------------------------------------------------------------- 2.7 Non-local means (OpenCV)
def estimate_noise_sigma(img):
    """Ước lượng độ lệch chuẩn nhiễu Gauss bằng phương pháp Immerkaer (1996):
    tích chập với mặt nạ Laplace [[1,-2,1],[-2,4,-2],[1,-2,1]] (triệt tiêu cấu trúc ảnh).
    Ảnh màu: ước lượng từng kênh rồi lấy trung bình (đổi sang xám trước sẽ làm σ bị đánh giá thấp
    vì phép lấy trung bình có trọng số các kênh làm giảm nhiễu)."""
    if img.ndim == 3:
        return float(np.mean([estimate_noise_sigma(img[..., c]) for c in range(img.shape[2])]))
    g = img.astype(np.float64)
    h, w = g.shape
    mask = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    acc = np.zeros((h - 2, w - 2))
    for dy in range(3):
        for dx in range(3):
            acc += mask[dy, dx] * g[dy:dy + h - 2, dx:dx + w - 2]
    return float(np.sqrt(np.pi / 2.0) / 6.0 * np.abs(acc).mean())


def _box_sum(a, t):
    """Tổng trong cửa sổ t x t (chế độ 'valid') bằng ảnh tích phân: O(1) mỗi pixel, không phụ thuộc t."""
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    s[1:, 1:] = a.cumsum(0).cumsum(1)
    return s[t:, t:] - s[:-t, t:] - s[t:, :-t] + s[:-t, :-t]


def nlm_filter(img, h=None, template=7, search=11, sigma=None):
    """Non-local means TỰ CÀI ĐẶT (Buades và cs., 2005) - bộ lọc mạnh nhất trong bộ so sánh.
    Mỗi pixel được thay bằng trung bình có trọng số của các pixel trong vùng tìm kiếm `search` x `search`;
    trọng số lớn khi PATCH `template` x `template` quanh chúng GIỐNG patch quanh pixel đang xét:
        d2(p, q) = trung bình bình phương chênh lệch giữa hai patch (trung bình cả các kênh màu)
        w(p, q)  = exp(-max(d2 - 2 sigma^2, 0) / h^2)     (trừ 2 sigma^2: phần chênh lệch do nhiễu)
    Cài đặt vector hoá: với mỗi độ dịch (dy, dx) tính d2 cho cả ảnh bằng ảnh tích phân, rồi cộng dồn.
    sigma: độ lệch chuẩn nhiễu (None = ước lượng Immerkaer); h: độ mạnh lọc (None = 0.8 sigma).
    Ảnh xám (H, W) hoặc màu (H, W, 3): khoảng cách patch tính chung trên cả 3 kênh nên không lệch màu.
    Hợp với nhiễu cộng kiểu Gauss; với nhiễu xung (muối tiêu) kết quả kém vì patch chứa xung."""
    if sigma is None:
        sigma = estimate_noise_sigma(img)
    sigma = max(float(sigma), 1.0)
    if h is None:
        h = 0.8 * sigma
    h2 = max(float(h) ** 2, 1e-9)
    rs, rt = search // 2, template // 2
    f = img.astype(np.float64)
    if f.ndim == 2:
        f = f[..., None]
    H, W, C = f.shape
    P = rs + rt
    pad = np.pad(f, ((P, P), (P, P), (0, 0)), mode="reflect")
    centre = pad[rs:rs + H + 2 * rt, rs:rs + W + 2 * rt]          # vùng patch quanh mọi pixel ảnh
    thr = 2.0 * sigma * sigma
    num = np.zeros((H, W, C))
    den = np.zeros((H, W))
    for dy in range(-rs, rs + 1):
        for dx in range(-rs, rs + 1):
            shifted = pad[rs + dy:rs + dy + H + 2 * rt, rs + dx:rs + dx + W + 2 * rt]
            d = centre - shifted
            d2 = _box_sum((d * d).mean(axis=2), template) / (template * template)
            w = np.exp(-np.maximum(d2 - thr, 0.0) / h2)
            num += w[..., None] * pad[P + dy:P + dy + H, P + dx:P + dx + W]
            den += w
    out = to_uint8(num / den[..., None])
    return out[..., 0] if img.ndim == 2 else out


def nlm_filter_cv(img, h=None, template=7, search=21):
    """Non-local means của OpenCV (fastNlMeansDenoising) - chỉ dùng để ĐỐI CHIẾU với bản tự cài đặt.
    h: nếu None thì lấy 0.8 * sigma ước lượng (giới hạn 3..40)."""
    import cv2
    if h is None:
        h = float(np.clip(0.8 * estimate_noise_sigma(img), 3.0, 40.0))
    img = np.ascontiguousarray(img)
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, h, template, search)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    den = cv2.fastNlMeansDenoisingColored(bgr, None, h, h, template, search)
    return cv2.cvtColor(den, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- 2.9 bộ lọc bổ sung
EXTRA_FILTER_NAMES = ("perona", "guided", "wiener")
PM_ITERATIONS = 6


def _box_mean(a, r):
    """Trung bình trong cửa sổ (2r+1) x (2r+1), đệm biên kiểu phản xạ (mọi pixel đều có giá trị)."""
    t = 2 * r + 1
    return _box_sum(np.pad(a, r, mode="reflect"), t) / float(t * t)


@channelwise
def perona_malik_filter(img, iterations=PM_ITERATIONS, kappa=None, dt=0.2, sigma=None):
    """Khuếch tán không đẳng hướng Perona-Malik (1990): làm mịn bằng cách cho giá trị 'chảy' giữa các pixel kề nhau,
    dòng chảy bị chặn lại ở nơi chênh lệch lớn (biên): c(d) = exp(-(d/kappa)^2).
    Độ chênh trong hàm dẫn được tính trên ảnh đã làm mịn nhẹ (Catté và cs.) để nhiễu không bị coi là biên.
    kappa mặc định = max(0,8σ, 3) theo σ ước lượng, 6 vòng lặp (chọn theo thử nghiệm: nhiều vòng hơn làm ảnh bị 'sáp'). dt <= 0.25 để ổn định."""
    g = img.astype(np.float64)
    if kappa is None:
        s = estimate_noise_sigma(img) if sigma is None else float(sigma)
        kappa = max(0.8 * s, 3.0)
    for _ in range(iterations):
        sm = _box_mean(g, 1)                                   # làm mịn 3x3 chỉ để đo độ chênh
        ps, pg = np.pad(sm, 1, mode="edge"), np.pad(g, 1, mode="edge")
        flow = np.zeros_like(g)
        for sl in ((slice(0, -2), slice(1, -1)), (slice(2, None), slice(1, -1)),
                   (slice(1, -1), slice(0, -2)), (slice(1, -1), slice(2, None))):
            c = np.exp(-(((ps[sl] - sm) / kappa) ** 2))
            flow += c * (pg[sl] - g)
        g = g + dt * flow
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)


@channelwise
def guided_filter(img, k=3, eps=None, sigma=None):
    """Guided filter (He và cs., 2010) với chính ảnh làm ảnh dẫn: tại mỗi cửa sổ k x k, kết quả là hàm tuyến tính
    q = a*I + b của ảnh; a = var/(var + eps) nên vùng phẳng (var nhỏ) bị làm mịn, vùng có biên (var lớn) được giữ.
    eps mặc định = (2σ)² theo σ ước lượng (chọn theo thử nghiệm; eps = σ² lọc quá yếu)."""
    r = k // 2
    g = img.astype(np.float64)
    if eps is None:
        s = estimate_noise_sigma(img) if sigma is None else float(sigma)
        eps = (2.0 * max(s, 1.0)) ** 2
    mu = _box_mean(g, r)
    var = np.maximum(_box_mean(g * g, r) - mu * mu, 0.0)
    a = var / (var + eps)
    b = mu - a * mu
    return np.clip(np.rint(_box_mean(a, r) * g + _box_mean(b, r)), 0, 255).astype(np.uint8)


@channelwise
def wiener_filter(img, k=3, sigma=None):
    """Bộ lọc Wiener cục bộ (Lee): trong mỗi cửa sổ k x k, trung bình μ và phương sai σ_l²; nhiễu cộng có phương sai ν².
    q = μ + max(σ_l² - ν², 0) / max(σ_l², ν²) * (I - μ): vùng phẳng (σ_l² ~ ν²) thành trung bình, vùng có cấu trúc giữ nguyên."""
    r = k // 2
    g = img.astype(np.float64)
    s = estimate_noise_sigma(img) if sigma is None else float(sigma)
    nu2 = max(s, 1.0) ** 2
    mu = _box_mean(g, r)
    var = np.maximum(_box_mean(g * g, r) - mu * mu, 0.0)
    q = mu + np.maximum(var - nu2, 0.0) / np.maximum(var, nu2) * (g - mu)
    return np.clip(np.rint(q), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 2.9b bộ lọc trong giáo trình (Gonzalez & Woods)
TEXTBOOK_FILTER_NAMES = ("geometric", "harmonic", "contra_pos", "contra_neg", "minimum", "maximum", "midpoint")
CONTRA_Q = 1.5      # bậc Q của bộ lọc trung bình phản điều hoà: +Q khử nhiễu tiêu (tối), -Q khử nhiễu muối (sáng)


def _shifted(img, k, mode, offset=0.0):
    """Sinh lần lượt k*k bản dịch (float64, đã cộng `offset`) của ảnh đã đệm biên: duyệt cửa sổ mà không dựng khối lớn."""
    r = k // 2
    pad = np.pad(img, r, mode=mode).astype(np.float64) + offset
    h, w = img.shape
    for dy in range(k):
        for dx in range(k):
            yield pad[dy:dy + h, dx:dx + w]


@channelwise
def geometric_mean_filter(img, k):
    """Trung bình hình học: (tích các pixel)^(1/k²), tính qua log. Dịch +1 để pixel 0 không làm cả tích bằng 0
    (giá trị cuối trừ lại 1). Mờ gần bằng trung bình nhưng ít mất chi tiết hơn."""
    acc = np.zeros(img.shape)
    for t in _shifted(img, k, "reflect", 1.0):
        acc += np.log(t)
    return to_uint8(np.exp(acc / (k * k)) - 1.0)


@channelwise
def harmonic_mean_filter(img, k):
    """Trung bình điều hoà: k² / Σ(1/pixel). Khử tốt nhiễu muối (255), KHÔNG khử được nhiễu tiêu (0). Dịch +1 như trên."""
    acc = np.zeros(img.shape)
    for t in _shifted(img, k, "reflect", 1.0):
        acc += 1.0 / t
    return to_uint8(k * k / acc - 1.0)


@channelwise
def contraharmonic_mean_filter(img, k, q=CONTRA_Q):
    """Trung bình phản điều hoà bậc Q: Σ p^(Q+1) / Σ p^Q. Q > 0 khử nhiễu tiêu, Q < 0 khử nhiễu muối;
    Q = 0 là trung bình, Q = -1 là điều hoà. Sai cực đại nếu dùng nhầm dấu. Dịch +1 để tránh chia cho 0."""
    num = np.zeros(img.shape)
    den = np.zeros(img.shape)
    for t in _shifted(img, k, "reflect", 1.0):
        pq = t ** q
        num += pq * t
        den += pq
    return to_uint8(num / den - 1.0)


@channelwise
def min_filter(img, k):
    """Bộ lọc nhỏ nhất (xói mòn): lấy pixel tối nhất trong cửa sổ. Khử muối, nhưng làm tối ảnh và nở rộng nhiễu tiêu."""
    out = None
    for t in _shifted(img, k, "edge"):
        out = t if out is None else np.minimum(out, t)
    return to_uint8(out)


@channelwise
def max_filter(img, k):
    """Bộ lọc lớn nhất (giãn nở): lấy pixel sáng nhất trong cửa sổ. Khử tiêu, nhưng làm sáng ảnh và nở rộng nhiễu muối."""
    out = None
    for t in _shifted(img, k, "edge"):
        out = t if out is None else np.maximum(out, t)
    return to_uint8(out)


@channelwise
def midpoint_filter(img, k):
    """Bộ lọc điểm giữa: (min + max) / 2 trong cửa sổ. Hợp với nhiễu ngẫu nhiên phân bố đều hoặc Gauss ít."""
    lo = hi = None
    for t in _shifted(img, k, "edge"):
        lo = t if lo is None else np.minimum(lo, t)
        hi = t if hi is None else np.maximum(hi, t)
    return to_uint8((lo + hi) / 2.0)


# ---------------------------------------------------------------- 2.8 bảng tra bộ lọc
FILTER_NAMES = ("mean", "median", "gaussian", "bilateral", "alpha", "adaptive", "nlm")
FILTER_TITLES = {
    "mean": "Trung bình", "median": "Trung vị", "gaussian": "Gauss", "bilateral": "Song phương",
    "alpha": "Trung bình cắt α", "adaptive": "Trung vị thích nghi", "nlm": "Non-local means",
}
K_FILTERS = ("mean", "median", "gaussian", "bilateral", "alpha")   # bộ lọc có tham số k (7 bộ lọc chính)
FILTER_TITLES.update({"perona": "Khuếch tán Perona-Malik", "guided": "Guided filter", "wiener": "Wiener cục bộ"})
ALL_FILTER_NAMES = FILTER_NAMES + ("perona", "guided", "wiener")      # 7 bộ lọc chính + 3 bộ lọc bổ sung
FILTER_TITLES.update({"nlm_ycc": "Non-local means (YCbCr)"})
FILTER_TITLES.update({"geometric": "Trung bình hình học", "harmonic": "Trung bình điều hoà",
                      "contra_pos": "Phản điều hoà Q>0", "contra_neg": "Phản điều hoà Q<0",
                      "minimum": "Nhỏ nhất (min)", "maximum": "Lớn nhất (max)", "midpoint": "Điểm giữa"})
EVERY_FILTER_NAMES = ALL_FILTER_NAMES + TEXTBOOK_FILTER_NAMES          # 10 bộ lọc + 7 bộ lọc giáo trình
SIGMA_FILTERS = ("nlm", "perona", "guided", "wiener")                  # bộ lọc dùng σ ước lượng của TOÀN ẢNH


def uses_k(name):
    """Bộ lọc có tham số cỡ cửa sổ k (kể cả bộ lọc bổ sung guided và wiener)."""
    return name in K_FILTERS or name in ("guided", "wiener") or name in TEXTBOOK_FILTER_NAMES
ADAPTIVE_MIN_SMAX = 7


def adaptive_smax(k):
    """Cửa sổ tối đa của trung vị thích nghi: max(7, k)."""
    return max(ADAPTIVE_MIN_SMAX, int(k))


def filter_label(name, k=3, times="x"):
    """Nhãn hiển thị, ví dụ 'Trung vị 3x3', 'Trung vị thích nghi (Smax=7)', 'Non-local means'."""
    if "+" in name:                                   # chuỗi lọc, ví dụ "adaptive+nlm"
        return " + ".join(filter_label(part, k, times) for part in name.split("+"))
    t = FILTER_TITLES[name]
    if uses_k(name):
        return f"{t} {k}{times}{k}"
    if name == "adaptive":
        return f"{t} (Smax={adaptive_smax(k)})"
    return t


def apply_filter(name, img, k=3, sigma=None):
    """Áp dụng bộ lọc `name` với tham số mặc định hợp lý cho cửa sổ k.
    sigma: σ nhiễu đã biết (mặc định tự ước lượng từ ảnh); chỉ dùng cho nlm, perona, guided, wiener."""
    if name == "mean":
        return mean_filter(img, k)
    if name == "median":
        return median_filter(img, k)
    if name == "gaussian":
        return gaussian_filter(img, k)
    if name == "bilateral":
        return bilateral_filter(img, k)
    if name == "alpha":
        return alpha_trimmed_mean_filter(img, k, (k * k - 1) // 2)   # cắt gần một nửa mỗi phía
    if name == "adaptive":
        return adaptive_median_filter(img, adaptive_smax(k))
    if name == "nlm":
        return nlm_filter(img, sigma=sigma)
    if name == "perona":
        return perona_malik_filter(img, sigma=sigma)
    if name == "guided":
        return guided_filter(img, k, sigma=sigma)
    if name == "wiener":
        return wiener_filter(img, k, sigma=sigma)
    if name == "geometric":
        return geometric_mean_filter(img, k)
    if name == "harmonic":
        return harmonic_mean_filter(img, k)
    if name == "contra_pos":
        return contraharmonic_mean_filter(img, k, CONTRA_Q)
    if name == "contra_neg":
        return contraharmonic_mean_filter(img, k, -CONTRA_Q)
    if name == "minimum":
        return min_filter(img, k)
    if name == "maximum":
        return max_filter(img, k)
    if name == "midpoint":
        return midpoint_filter(img, k)
    raise ValueError(f"Bộ lọc không tồn tại: {name}")


def filter_halo(name, k=3):
    """Số hàng/cột lân cận mà một pixel kết quả phụ thuộc vào (bán kính ảnh hưởng)."""
    if name in K_FILTERS or name == "wiener" or name in TEXTBOOK_FILTER_NAMES:
        return k // 2
    if name == "guided":
        return 2 * (k // 2)               # hai lần lấy trung bình cửa sổ liên tiếp
    if name == "perona":
        return 2 * PM_ITERATIONS + 1      # mỗi vòng lặp lan 2 pixel (làm mịn 3x3 rồi lấy chênh lệch với pixel kề)
    if name == "adaptive":
        return adaptive_smax(k) // 2
    if name == "nlm":
        return 11 // 2 + 7 // 2          # bán kính vùng tìm kiếm + bán kính patch (mặc định của nlm_filter)
    raise ValueError(f"Bộ lọc không tồn tại: {name}")


def nlm_scaled(img, strength=1.0, sigma=None):
    """Non-local means với độ mạnh h = 0.8 * σ * strength (strength = 1 là mặc định; > 1 khử mạnh/mịn hơn)."""
    if sigma is None:
        sigma = estimate_noise_sigma(img)
    return nlm_filter(img, h=0.8 * max(float(sigma), 1.0) * strength, sigma=sigma)


def apply_filter_tiled(name, img, k=3, band=256, progress=None, strength=1.0):
    """Giống apply_filter nhưng xử lý theo DẢI NGANG `band` hàng (kèm phần đệm `halo` hàng mỗi phía)
    để ảnh lớn (hàng chục megapixel) không tốn bộ nhớ: bộ lọc trung vị cần k*k bản sao của ảnh.
    Kết quả GIỐNG HỆT apply_filter (đã kiểm tra trong tests/test_core.py) vì phần đệm đủ lớn và
    đệm biên ở mép ảnh thật được giữ nguyên. progress(i, n): hàm gọi lại sau mỗi dải."""
    H = img.shape[0]
    if H <= band:
        return nlm_scaled(img, strength) if name == "nlm" else apply_filter(name, img, k)
    halo = filter_halo(name, k)
    extra = {}
    if name in SIGMA_FILTERS:
        extra["sigma"] = estimate_noise_sigma(img)       # σ tính TOÀN ẢNH để mọi dải dùng chung một mức lọc
    out = np.empty_like(img)
    starts = list(range(0, H, band))
    for i, y0 in enumerate(starts):
        y1 = min(y0 + band, H)
        a, b = max(0, y0 - halo), min(H, y1 + halo)
        sub = np.ascontiguousarray(img[a:b])
        res = (nlm_scaled(sub, strength, extra["sigma"]) if name == "nlm"
               else apply_filter(name, sub, k, **extra))
        out[y0:y1] = res[y0 - a:y0 - a + (y1 - y0)]
        if progress:
            progress(i + 1, len(starts))
    return out


# ============================================================================
# 3. SOBEL VÀ CÁC ĐỘ ĐO
# ============================================================================
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T


def correlate3x3(img, kernel):
    """Tương quan chéo 2D với nhân 3x3 (đệm biên kiểu 'reflect')."""
    pad = np.pad(img.astype(np.float64), 1, mode="reflect")
    h, w = img.shape
    out = np.zeros((h, w))
    for dy in range(3):
        for dx in range(3):
            out += kernel[dy, dx] * pad[dy:dy + h, dx:dx + w]
    return out


def sobel_magnitude(img):
    """Độ lớn gradient Sobel sqrt(Gx^2 + Gy^2) (giá trị thực, chưa chuẩn hoá). Ảnh màu -> chuyển xám trước."""
    g = to_gray(img)
    return np.hypot(correlate3x3(g, SOBEL_X), correlate3x3(g, SOBEL_Y))


def edge_map(img, threshold):
    """Ảnh biên nhị phân: pixel có độ lớn Sobel > threshold."""
    return sobel_magnitude(img) > threshold


def edge_threshold(ref):
    """Ngưỡng biên tính TRÊN ẢNH GỐC rồi dùng chung cho mọi ảnh đã xử lý.
    Ảnh tự nhiên: phân vị 90 của độ lớn Sobel. Ảnh tổng hợp (đa số pixel phẳng, phân vị 90 = 0):
    dùng 20% giá trị Sobel lớn nhất."""
    mag = sobel_magnitude(ref)
    p90 = float(np.percentile(mag, 90))
    return p90 if p90 > 1e-6 else 0.2 * float(mag.max())


def mse(a, b):
    """Sai số bình phương trung bình giữa hai ảnh (xám hoặc màu)."""
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(d * d))


def psnr(a, b, peak=255.0):
    """PSNR (dB) = 10 log10(peak^2 / MSE). Hai ảnh giống hệt nhau -> +inf."""
    m = mse(a, b)
    if m == 0:
        return float("inf")
    return float(10.0 * np.log10(peak * peak / m))


def _gauss_window(size=11, sigma=1.5):
    x = np.arange(size) - size // 2
    w = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return w / w.sum()


def _filter_valid(x, wgt):
    """Tương quan tách được với nhân 1D `wgt`, chỉ giữ vùng 'valid' (không cần đệm biên)."""
    n = len(wgt)
    h, w = x.shape
    tmp = np.zeros((h, w - n + 1))
    for i in range(n):
        tmp += wgt[i] * x[:, i:i + w - n + 1]
    out = np.zeros((h - n + 1, w - n + 1))
    for j in range(n):
        out += wgt[j] * tmp[j:j + h - n + 1, :]
    return out


def ssim(a, b, peak=255.0, win=11, sigma=1.5):
    """Chỉ số cấu trúc tương đồng SSIM (Wang và cs., 2004), cửa sổ Gauss 11x11, sigma = 1.5.
        SSIM = (2 mu_a mu_b + C1)(2 cov_ab + C2) / ((mu_a^2 + mu_b^2 + C1)(var_a + var_b + C2))
    C1 = (0.01 L)^2, C2 = (0.03 L)^2. Trả về trung bình trên toàn ảnh (1 = giống hệt).
    Ảnh màu: lấy trung bình SSIM của các kênh."""
    if a.ndim == 3:
        return float(np.mean([ssim(a[..., c], b[..., c], peak, win, sigma) for c in range(a.shape[2])]))
    assert min(a.shape) >= win, "Ảnh quá nhỏ cho cửa sổ SSIM"
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    wgt = _gauss_window(win, sigma)
    mu_a, mu_b = _filter_valid(a, wgt), _filter_valid(b, wgt)
    var_a = _filter_valid(a * a, wgt) - mu_a * mu_a
    var_b = _filter_valid(b * b, wgt) - mu_b * mu_b
    cov = _filter_valid(a * b, wgt) - mu_a * mu_b
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(s.mean())


def edge_scores(edges_ref, edges_test):
    """Precision / Recall / F1 giữa bản đồ biên của ảnh tham chiếu và ảnh cần đánh giá.
    - Recall: tỉ lệ biên thật còn giữ được.
    - Precision: tỉ lệ biên phát hiện được là biên thật (thấp = nhiều biên giả do nhiễu)."""
    tp = np.logical_and(edges_ref, edges_test).sum()
    fp = np.logical_and(~edges_ref, edges_test).sum()
    fn = np.logical_and(edges_ref, ~edges_test).sum()
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return float(prec), float(rec), float(f1)


def gradient_correlation(img_ref, img_test):
    """Hệ số tương quan Pearson giữa hai bản đồ độ lớn Sobel (1 = bảo toàn biên hoàn hảo)."""
    a = sobel_magnitude(img_ref).ravel()
    b = sobel_magnitude(img_test).ravel()
    return float(np.corrcoef(a, b)[0, 1])


# ============================================================================
# 4. ƯỚC LƯỢNG NHIỄU VÀ GỢI Ý BỘ LỌC (không cần ảnh gốc)
# ============================================================================
IMPULSE_MIN_RATIO = 0.005     # từ 0.5% pixel là xung trở lên coi là có nhiễu muối tiêu
IMPULSE_JUMP = 100            # xung phải lệch >= 100 mức so với trung vị 3x3 (nhiễu Gauss mạnh cũng làm
                              # nhiều pixel bị cắt về 0/255 nhưng hiếm khi lệch xa như vậy)
IMPULSE_DENSE = 0.10          # xung dày từ mức này: σ dư (xung chưa bắt hết) không còn đáng tin
SIGMA_CLEAN = 5.0             # σ ước lượng dưới mức này: coi như không có nhiễu cộng đáng kể
SIGMA_STRONG = 8.0            # từ mức này nên dùng bộ lọc bảo toàn biên mạnh (NLM, song phương)
SIGMA_MIXED = 10.0            # có xung và σ (sau khi bỏ xung) từ mức này mới coi là hỗn hợp
                              # (muối tiêu dày để lại σ dư ~ 7-8 do xung chưa bị bắt hết)


SLOPE_MULT = 0.62             # độ dốc log σ theo log độ sáng: Gauss ~ 0, Poisson ~ 0.5, speckle (nhân) ~ 0.6-1.0


def intensity_noise_slope(img):
    """Mức nhiễu có TĂNG THEO ĐỘ SÁNG không? Trả về độ dốc của log(σ cục bộ) theo log(độ sáng cục bộ):
    ~0 với nhiễu cộng (Gauss, đồng nhất), ~0.5 với Poisson, ~1 với speckle (nhiễu nhân). None nếu không đủ dữ liệu.
    σ cục bộ đo bằng trung vị |đáp ứng Laplace| trong từng nhóm độ sáng (bền với biên ảnh)."""
    g = img.astype(np.float64)
    if g.ndim == 3:
        g = g.mean(axis=2)
    h, w = g.shape
    if h < 8 or w < 8:
        return None
    mask = ((1, -2, 1), (-2, 4, -2), (1, -2, 1))
    lap = np.zeros((h - 2, w - 2))
    mean = np.zeros((h - 2, w - 2))
    for dy in range(3):
        for dx in range(3):
            win = g[dy:dy + h - 2, dx:dx + w - 2]
            lap += mask[dy][dx] * win
            mean += win / 9.0
    lap = np.abs(lap)
    qs = np.quantile(mean, np.linspace(0, 1, 9))
    xs, ys = [], []
    for a, b in zip(qs[:-1], qs[1:]):
        sel = (mean >= a) & (mean <= b)
        mu = float(mean[sel].mean()) if sel.any() else 0.0
        if sel.sum() < 200 or mu < 20 or mu > 235:
            continue
        xs.append(np.log(mu))
        ys.append(np.log(float(np.median(lap[sel])) + 1e-6))
    if len(xs) < 3:
        return None
    return float(np.polyfit(xs, ys, 1)[0])


def analyze_noise(img):
    """Ước lượng nhiễu của MỘT ảnh (không cần ảnh gốc) và gợi ý bộ lọc.
      - Nhiễu xung: pixel bằng 0 hoặc 255 VÀ lệch hẳn (>= IMPULSE_JUMP mức) so với trung vị 3x3 lân cận.
        impulse_ratio là tỉ lệ pixel (trung bình các kênh) bị coi là xung - CHỈ LÀ CẬN DƯỚI của mật độ
        muối tiêu thật (muối trên vùng sáng, tiêu trên vùng tối không đủ lệch nên bị bỏ sót).
        impulse_density là mật độ ước lượng sau khi chia cho xác suất bắt được tính từ chính ảnh.
      - Nhiễu cộng: σ ước lượng bằng phương pháp Immerkaer SAU khi đã thay xung bằng trung vị
        (xung làm σ bị đánh giá quá cao). Ảnh tự nhiên nhiều chi tiết có thể cho σ ~ 3-5 dù không nhiễu.
    Quy tắc gợi ý rút ra từ kết quả thực nghiệm (xem README):
      xung             -> trung vị thích nghi (tốt nhất mọi mật độ), dự phòng trung vị 3x3
      xung + cộng      -> trung vị thích nghi, rồi song phương 3x3 để làm mịn phần nhiễu cộng
      cộng mạnh        -> Non-local means; dự phòng song phương, Gauss
      cộng nhẹ         -> song phương, Gauss 3x3
    Nhiễu cộng mạnh mà σ tăng theo độ sáng (độ dốc >= SLOPE_MULT) được coi là nhiễu nhân (stabilize=True).
    Trả về dict: impulse_ratio, impulse_density, sigma, kind ('clean' | 'additive' | 'impulse' | 'mixed'),
    suggestions (danh sách tên bộ lọc theo thứ tự ưu tiên), text (câu giải thích bằng tiếng Việt),
    slope (độ dốc nhiễu theo độ sáng hoặc None), stabilize (True nếu nên biến đổi căn bậc hai trước khi lọc)."""
    chans = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    meds, salt, pepper = [], [], []
    for ch in chans:
        med = median_filter(ch, 3)
        far = np.abs(ch.astype(np.int16) - med.astype(np.int16)) >= IMPULSE_JUMP
        meds.append(med)
        salt.append((ch == 255) & far)
        pepper.append((ch == 0) & far)
    s = float(np.mean([m.mean() for m in salt]))
    p = float(np.mean([m.mean() for m in pepper]))
    # Muối tiêu thật có CẢ muối lẫn tiêu. Nhiễu nhân/Poisson chỉ làm pixel sáng bão hoà ở 255 (một phía),
    # nên nếu hai phía chênh quá nhiều thì phần xung "chắc chắn" chỉ là 2 * min(s, p).
    balanced = min(s, p) >= 0.2 * max(s, p) and max(s, p) > 0
    rho = (s + p) if balanced else 2.0 * min(s, p)
    # rho chỉ đếm xung đủ "lộ": muối trên vùng sáng và tiêu trên vùng tối lệch dưới IMPULSE_JUMP so với trung vị
    # nên bị bỏ sót. Ước lượng xác suất bắt được từ chính ảnh (theo trung vị 3x3, vốn gần như không bị xung ảnh hưởng)
    # rồi chia để ra MẬT ĐỘ xung: muối bắt được ở pixel có trung vị <= 255 - JUMP, tiêu ở pixel có trung vị >= JUMP.
    cap_s = float(np.mean([(m <= 255 - IMPULSE_JUMP).mean() for m in meds]))
    cap_p = float(np.mean([(m >= IMPULSE_JUMP).mean() for m in meds]))
    density = min(1.0, rho / max(0.5 * (cap_s + cap_p), 0.2))
    if balanced and rho >= IMPULSE_MIN_RATIO:
        cleaned = [np.where(sm | pm, md, ch) for ch, md, sm, pm in zip(chans, meds, salt, pepper)]
    else:
        cleaned = chans
    clean_img = cleaned[0] if img.ndim == 2 else np.stack(cleaned, axis=2)
    sigma = estimate_noise_sigma(clean_img)
    has_imp, has_add = rho >= IMPULSE_MIN_RATIO, sigma >= SIGMA_CLEAN
    if has_imp and sigma >= SIGMA_MIXED and 0.01 <= rho < IMPULSE_DENSE:
        kind, sug = "mixed", ["adaptive", "median", "bilateral"]
        text = f"Nhiễu hỗn hợp: khoảng {density * 100:.0f}% xung và σ ≈ {sigma:.0f}. Gợi ý trung vị thích nghi, sau đó song phương."
    elif has_imp and (rho >= 0.01 or sigma < SIGMA_STRONG):
        kind, sug = "impulse", ["adaptive", "median"]
        text = f"Nhiễu xung (muối tiêu) khoảng {density * 100:.0f}%. Gợi ý trung vị thích nghi; trung vị 3×3 cũng tốt."
    elif sigma >= SIGMA_STRONG:
        kind, sug = "additive", ["nlm", "bilateral", "gaussian"]
        text = f"Nhiễu cộng (Gauss, đồng nhất, speckle, Poisson...) σ ≈ {sigma:.0f}. Gợi ý Non-local means; song phương hoặc Gauss nếu cần nhanh."
    elif has_add:
        kind, sug = "additive", ["bilateral", "gaussian"]
        text = f"Nhiễu cộng nhẹ σ ≈ {sigma:.0f}. Gợi ý song phương hoặc Gauss 3×3."
    else:
        kind, sug = "clean", ["gaussian"]
        text = f"Ảnh gần như không nhiễu (σ ≈ {sigma:.0f}, xung {rho * 100:.2f}%). Lọc chủ yếu làm mờ chi tiết."
    slope, stabilize = None, False
    if kind == "additive" and sigma >= SIGMA_STRONG:
        slope = intensity_noise_slope(clean_img)
        if slope is not None and slope >= SLOPE_MULT:
            stabilize = True
            text = (f"Nhiễu nhân (giống speckle): nhiễu mạnh hơn ở vùng sáng, σ trung bình ≈ {sigma:.0f}. "
                    "Gợi ý Non-local means sau khi biến đổi căn bậc hai (làm nhiễu đều lại).")
    return {"impulse_ratio": rho, "impulse_density": float(density), "sigma": float(sigma), "kind": kind,
            "suggestions": sug, "text": text, "slope": slope, "stabilize": stabilize}


# ============================================================================
# 6. KHỬ NHIỄU TỰ ĐỘNG (ảnh nhiễu thật: không có ảnh gốc)
# ============================================================================
_YCC = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])
_YCC_INV = np.linalg.inv(_YCC)


def rgb_to_ycc(img):
    """Ảnh RGB uint8 -> 3 mặt phẳng uint8 (Y, Cb, Cr) theo ITU-R BT.601 (Cb, Cr dời về quanh 128)."""
    y = img[..., :3].astype(np.float64) @ _YCC.T
    y[..., 1:] += 128.0
    return [to_uint8(y[..., i]) for i in range(3)]


def ycc_to_rgb(planes):
    """Phép ngược của rgb_to_ycc."""
    y = np.stack(planes, axis=2).astype(np.float64)
    y[..., 1:] -= 128.0
    return to_uint8(y @ _YCC_INV.T)


def nlm_ycc_tiled(img, band=256, progress=None, strength=1.0):
    """Non-local means cho ảnh màu trong không gian YCbCr: lọc riêng từng mặt phẳng với σ ước lượng riêng.
    Y mang gần hết cấu trúc ảnh nên so khớp patch chính xác hơn so với RGB (đo thử: hơn NLM chung RGB 0.4-0.7 dB
    với nhiễu Gauss độc lập giữa các kênh). Ảnh xám: giống apply_filter_tiled('nlm')."""
    if img.ndim == 2:
        return apply_filter_tiled("nlm", img, 3, band, progress, strength=strength)
    planes = rgb_to_ycc(img)
    out = [apply_filter_tiled("nlm", pl, 3, band, progress, strength=strength) for pl in planes]
    return ycc_to_rgb(out)


def noise_map(img, block=16):
    """Bản đồ nhiễu của MỘT ảnh (không cần ảnh gốc). Trả về dict:
      impulse: mảng bool (H, W), True ở pixel bị coi là xung muối/tiêu (cùng tiêu chí với analyze_noise);
      sigma: mảng float (H, W), σ cục bộ ước lượng theo từng khối block×block bằng trung vị |đáp ứng Laplace|
             (đáp ứng có độ lệch chuẩn 6σ với nhiễu Gauss, nên σ = trung vị / (0.6745·6)); trung vị bền với biên ảnh."""
    chans = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    imp = np.zeros(chans[0].shape, dtype=bool)
    cleaned = []
    for ch in chans:
        med = median_filter(ch, 3)
        far = np.abs(ch.astype(np.int16) - med.astype(np.int16)) >= IMPULSE_JUMP
        m = ((ch == 255) | (ch == 0)) & far
        imp |= m
        cleaned.append(np.where(m, med, ch))
    g = np.mean([c.astype(np.float64) for c in cleaned], axis=0)
    h, w = g.shape
    pad = np.pad(g, 1, mode="reflect")
    mask = ((1, -2, 1), (-2, 4, -2), (1, -2, 1))
    lap = np.zeros((h, w))
    for dy in range(3):
        for dx in range(3):
            lap += mask[dy][dx] * pad[dy:dy + h, dx:dx + w]
    lap = np.abs(lap)
    bh, bw = -(-h // block), -(-w // block)
    padded = np.pad(lap, ((0, bh * block - h), (0, bw * block - w)), mode="edge")
    blocks = padded.reshape(bh, block, bw, block).transpose(0, 2, 1, 3).reshape(bh, bw, -1)
    sig = np.median(blocks, axis=2) / (0.6745 * 6.0)
    sigma = np.kron(sig, np.ones((block, block)))[:h, :w]
    return {"impulse": imp, "sigma": sigma}


def noise_map_image(img, vmax=None):
    """Ảnh RGB uint8 minh hoạ bản đồ nhiễu: nền là ảnh xám tối, màu từ xanh lam (σ thấp) đến vàng (σ cao) cho σ cục bộ,
    pixel xung tô đỏ. vmax: σ ứng với màu vàng (mặc định: phân vị 98 của σ, tối thiểu 4)."""
    nm = noise_map(img)
    base = to_gray(img).astype(np.float64) * 0.45
    sg = nm["sigma"]
    if vmax is None:
        vmax = max(float(np.percentile(sg, 98)), 4.0)
    t = np.clip(sg / vmax, 0, 1)[..., None]
    cold, hot = np.array([30.0, 60.0, 200.0]), np.array([255.0, 220.0, 40.0])
    heat = cold * (1 - t) + hot * t
    out = 0.35 * base[..., None] + 0.65 * heat
    out[nm["impulse"]] = (255, 0, 0)
    return to_uint8(out)


def sqrt_transform(img):
    """Biến đổi căn bậc hai (uint8 -> uint8): làm nhiễu nhân/Poisson có độ lệch chuẩn gần như đều ở mọi độ sáng."""
    return np.clip(np.sqrt(img.astype(np.float64) / 255.0) * 255.0, 0, 255).round().astype(np.uint8)


def inverse_sqrt_transform(img):
    """Phép ngược của sqrt_transform."""
    return np.clip((img.astype(np.float64) / 255.0) ** 2 * 255.0, 0, 255).round().astype(np.uint8)


def denoise_auto(img, k=3, strength=1.0, analysis=None, band=256, progress=None):
    """Khử nhiễu một ảnh nhiễu: ước lượng nhiễu, chọn bộ lọc, lọc. Trả về (ảnh_kết_quả, tên_bộ_lọc, analysis).
    Nhiễu nhân (stabilize): biến đổi căn bậc hai -> Non-local means -> biến đổi ngược. Nhiễu hỗn hợp: trung vị thích nghi rồi
    Non-local means (tên "adaptive+nlm"). Còn lại: bộ lọc gợi ý đầu tiên.
    strength: nhân với độ mạnh của Non-local means (1 = mặc định, 1.5 = mịn hơn). Bộ lọc khác bỏ qua strength.
    Ảnh gần như không nhiễu vẫn được lọc (bộ lọc gợi ý); nơi gọi tự quyết định có giữ nguyên ảnh hay không."""
    an = analysis if analysis is not None else analyze_noise(img)
    if an.get("stabilize"):
        t = sqrt_transform(img)
        out = inverse_sqrt_transform(apply_filter_tiled("nlm", t, k, band, progress, strength=strength / 0.8))
        return out, "nlm", an
    colour = img.ndim == 3
    if an["kind"] == "mixed":
        # Nhiễu hỗn hợp (xung + nhiễu hạt): trước hết trung vị thích nghi loại xung, rồi Non-local means khử nhiễu hạt còn lại
        # (σ được ước lượng lại trên ảnh đã loại xung). Trên ảnh thử nghiệm hơn lọc một bước từ 2 đến 5 dB.
        s1 = apply_filter_tiled("adaptive", img, k, band)
        if colour:
            return nlm_ycc_tiled(s1, band, progress, strength), "adaptive+nlm_ycc", an
        return apply_filter_tiled("nlm", s1, k, band, progress, strength=strength), "adaptive+nlm", an
    name = an["suggestions"][0]
    if colour and name == "nlm":
        return nlm_ycc_tiled(img, band, progress, strength), "nlm_ycc", an
    return apply_filter_tiled(name, img, k, band, progress, strength=strength), name, an
