# Đề tài 7: Khử nhiễu ảnh bằng các bộ lọc trong miền không gian

Học phần **Xử lý ảnh và thị giác máy tính (IT3243)**. Mọi thuật toán lõi được **tự cài đặt bằng NumPy** (kể cả Non-local means); OpenCV và scikit-image chỉ dùng để kiểm chứng và đối chiếu.

## Cấu trúc thư mục

```
de7_khu_nhieu/
├── de7_khu_nhieu.py         # điểm vào (chạy file này)
├── denoise_core.py          # lõi: nhiễu, bộ lọc, độ đo, ước lượng nhiễu, lọc theo dải
├── denoise_experiments.py   # thực nghiệm: hình, bảng CSV, results.json
├── denoise_demo.py          # ứng dụng demo có giao diện (tkinter)
├── denoise_cli.py           # khử nhiễu ảnh của bạn bằng dòng lệnh
├── tests/test_core.py       # 55 kiểm thử tự động
├── requirements.txt
├── images/                  # (tuỳ chọn) ảnh riêng png/jpg, tự thêm vào thực nghiệm
├── results/                 # (tự tạo) kết quả thực nghiệm
└── output/                  # (tự tạo) kết quả của chế độ denoise
```

## Cài đặt

Khuyến nghị Python 3.12 hoặc 3.13.

```powershell
pip install -r requirements.txt
```

`tkinter` đi kèm bản Python cài từ python.org; nếu `demo` báo thiếu `tkinter`, cài lại Python và tick mục *tcl/tk and IDLE*.

## Cách chạy

**Luôn `cd` vào thư mục chứa `de7_khu_nhieu.py` trước.** Khi giải nén bằng Windows, file có thể nằm trong một thư mục `de7_khu_nhieu` lồng bên trong; hãy `dir` để kiểm tra có thấy `de7_khu_nhieu.py` chưa.

```powershell
python de7_khu_nhieu.py --quick       # chạy thử nhanh (~20 giây)
python de7_khu_nhieu.py               # thực nghiệm đầy đủ (vài phút), lưu vào results\
python de7_khu_nhieu.py demo          # mở giao diện demo
python de7_khu_nhieu.py test          # chạy 55 kiểm thử tự động
python de7_khu_nhieu.py denoise --input anh.png     # khử nhiễu ảnh của bạn
```

### Khử nhiễu ảnh của bạn (`denoise`)

```powershell
python de7_khu_nhieu.py denoise --input anh.png                          # tự chọn bộ lọc theo ước lượng nhiễu
python de7_khu_nhieu.py denoise --input anh.jpg --filter median --k 5   # tự chọn bộ lọc và cỡ cửa sổ
python de7_khu_nhieu.py denoise --input thu_muc_anh --out ket_qua        # cả thư mục
python de7_khu_nhieu.py denoise --input anh.png --noise gauss --level 25 # thêm nhiễu giả rồi lọc, báo PSNR/SSIM
```

- `--strength 1.5` khử mạnh và mịn hơn (áp dụng cho Non-local means; mặc định 1.0).
- Mặc định `--filter auto`: ước lượng loại nhiễu rồi chọn bộ lọc. Ảnh gần như không nhiễu được **giữ nguyên** (lọc chỉ làm mờ); muốn ép lọc thì chỉ rõ `--filter`.
- Ảnh được xử lý ở **độ phân giải gốc** theo từng dải ngang (`--band`, mặc định 256 hàng) nên ảnh lớn không tốn bộ nhớ; kết quả giống hệt xử lý cả ảnh. Dùng `--max-side 1024` nếu muốn thu nhỏ cho nhanh.
- Ảnh màu giữ nguyên màu; thêm `--gray` để chuyển sang xám.
- Mặc định mức nhiễu giả: Gauss 20, muối tiêu 0.10, đồng nhất 40, speckle 0.2, Poisson 30.
- Kết quả ghi vào `output\` (hoặc thư mục sau `--out`), tên dạng `anh_median_k5.png`.

## Nội dung

| Nhóm | Có |
|---|---|
| Nhiễu | Gauss, muối tiêu, đồng nhất (uniform), speckle, Poisson |
| Bộ lọc | Trung bình, trung vị, Gauss (tách hai nhân 1D), song phương, trung bình cắt α, trung vị thích nghi, Non-local means (ảnh tích phân) |
| Độ đo | MSE, PSNR, **SSIM**, biên Sobel (Precision / Recall / F1), tương quan gradient |
| Ảnh | Ảnh xám và **ảnh màu RGB** |
| Ước lượng nhiễu | Mật độ xung, σ (Immerkaer) và gợi ý bộ lọc từ một ảnh (`analyze_noise`) |
| Ảnh lớn | `apply_filter_tiled`: lọc theo dải, kết quả giống hệt lọc cả ảnh |

Hàm lõi nhận ảnh `uint8` dạng `(H, W)` hoặc `(H, W, 3)`:

```python
import numpy as np, denoise_core as dc
rng = np.random.default_rng(0)
noisy = dc.add_gaussian_noise(img, 20, rng)
print(dc.analyze_noise(noisy)["text"])           # ước lượng nhiễu và gợi ý bộ lọc
out = dc.bilateral_filter(noisy, 5)              # hoặc dc.apply_filter("nlm", noisy)
print(dc.psnr(img, out), dc.ssim(img, out))
```

## Ảnh màu nằm ở đâu

- **Lõi** (`denoise_core.py`): mọi bộ lọc, nhiễu, MSE, PSNR, SSIM nhận ảnh RGB. Bộ lọc áp dụng độc lập từng kênh R, G, B; riêng Non-local means tính khoảng cách patch chung cho cả 3 kênh nên không lệch màu.
- **Thực nghiệm** (mục E8): `results\fig12_color_results.png`, `results\table_color.csv` và khoá `color` trong `results\results.json`.
- **Demo**: nút **Ảnh xám | Ảnh màu RGB** ở mục *Ảnh đầu vào*; nút **Ảnh mẫu** lần lượt chuyển camera (xám), astronaut và coffee (màu).
- **Dòng lệnh**: `denoise` giữ nguyên màu của ảnh.

## Thực nghiệm (`results\`)

| Mục | Nội dung | Tệp |
|---|---|---|
| E0 | Kiểm chứng với OpenCV / scikit-image / bản vòng lặp / lọc theo dải | `results.json` (khoá `verification`) |
| E1 | Bộ ảnh, ví dụ 5 loại nhiễu | `fig01`, `fig02` |
| E2 | MSE / PSNR / SSIM: mọi ảnh × nhiễu × mức × bộ lọc × cửa sổ | `table_mse_psnr_ssim_all.csv`, `table_best_by_condition.csv`, `fig05`, `fig06` |
| E3 | Hình trực quan khử nhiễu (Gauss, muối tiêu, speckle) | `fig03`, `fig04`, `fig04b` |
| E4 | Bảo toàn biên bằng Sobel | `table_edge_all.csv`, `fig07`, `fig07b`, `fig08`, `fig09` |
| E5 | Thời gian: tự cài đặt so với OpenCV | `fig10`, `results.json` (khoá `timing`) |
| E6 | Nhiễu hỗn hợp và chuỗi lọc kép | `results.json` (khoá `mixed_noise`) |
| E7 | Histogram | `fig11` |
| E8 | Ảnh màu RGB | `table_color.csv`, `fig12` |
| E9 | **Thống kê lặp**: 10 lần sinh nhiễu, trung bình ± độ lệch chuẩn, so sánh ghép cặp hai bộ lọc tốt nhất | `table_repeat_stats.csv`, `fig13`, `results.json` (khoá `repeat_stats`) |
| E10 | **Bộ lọc bổ sung** (Perona-Malik, Guided, Wiener cục bộ) so với 7 bộ lọc chính trên 5 loại nhiễu | `table_extra_filters.csv`, `fig14`, `results.json` (khoá `extra_filters`) |
| E11 | **Nhiễu hỗn hợp**: lọc một bước và hai bước (trung vị thích nghi rồi NLM/song phương/Wiener) | `table_mixed_two_stage.csv`, `fig15`, `results.json` (khoá `mixed_two_stage`) |
| E12 | **Bộ lọc giáo trình** trên nhiễu hai phía (Gauss, đồng nhất, muối tiêu) và một phía (chỉ muối, chỉ tiêu) | `table_textbook_filters.csv`, `fig16`, `results.json` (khoá `textbook_filters`) |
| E13 | **Ảnh màu**: Non-local means trong RGB so với trong YCbCr | `table_color_ycc.csv`, `results.json` (khoá `color_ycc`) |

E9 trả lời câu hỏi "chênh lệch giữa hai bộ lọc có thật hay chỉ do may rủi của một lần sinh nhiễu": với mỗi tổ hợp, hai bộ lọc tốt nhất được so sánh **ghép cặp** trên cùng ảnh nhiễu, kèm khoảng tin cậy 95% của hiệu PSNR và số lần thắng. Khác biệt chỉ nên kết luận khi khoảng tin cậy không chứa 0; chênh lệch có ý nghĩa thống kê nhưng dưới 0.1 dB được ghi chú là quá nhỏ về thực tế (độ lệch chuẩn giữa các lần sinh nhiễu chỉ cỡ 0.01-0.07 dB trên ảnh 512×512, nên hầu hết khác biệt lớn đều chắc chắn).

## Demo giao diện

- **Mở lên là thấy ngay ảnh nhiễu → ảnh đã khử nhiễu**: demo khởi động ở chế độ **Có sẵn** với ảnh mẫu đã bị nhiễu (nút **Ảnh mẫu** đổi sang camera/astronaut/coffee nhiễu). Thẻ thứ hai là **Ảnh đã khử nhiễu** do bộ lọc tự chọn tạo ra. Mặc định mở ở chế độ **Kéo thanh**: kéo thanh giữa ảnh để so sánh ảnh nhiễu (trái) với ảnh đã khử nhiễu (phải). Bộ lọc A là gợi ý thứ hai, bộ lọc B là trung bình 3×3 làm mốc đối chứng thô.
- **Khử nhiễu ảnh của bạn**: bấm **Mở ảnh…** (Ctrl+O) chọn ảnh đã bị nhiễu; demo tự vào chế độ **Có sẵn**, không thêm nhiễu mà lọc trực tiếp ảnh đó. 4 thẻ: ảnh đầu vào, kết quả bộ lọc **tự chọn** theo ước lượng nhiễu, bộ lọc A, bộ lọc B. Không có ảnh gốc nên bảng dùng **σ ước lượng** trước/sau lọc thay cho PSNR/SSIM; **Lưu ảnh lọc** ghi các ảnh đã khử nhiễu.
- Muốn đo chất lượng bằng PSNR/SSIM thì chọn một loại nhiễu (Muối tiêu, Gauss…): demo thêm nhiễu vào ảnh sạch rồi so với ảnh gốc.
- 5 loại nhiễu + thanh trượt mức nhiễu; nút **Tạo nhiễu mới** đổi hạt giống ngẫu nhiên.
- **Ước lượng nhiễu** từ ảnh nhiễu (không dùng ảnh gốc): mật độ xung, σ, loại nhiễu; nút **Dùng gợi ý** chọn sẵn bộ lọc A.
- Chọn **bộ lọc A** và **B** bất kỳ trong 17 bộ lọc (7 bộ lọc chính, Perona-Malik, Guided, Wiener cục bộ và 7 bộ lọc giáo trình: trung bình hình học, điều hoà, phản điều hoà Q>0 và Q<0, min, max, điểm giữa), cửa sổ 3×3 đến 9×9.
- 3 chế độ xem: **lưới 4 ảnh** (kèm biên Sobel hoặc histogram), **kéo thanh** so sánh trước/sau, **hồ sơ** mức xám theo từng dòng ảnh.
- Bảng PSNR / MSE / SSIM / F1 biên / thời gian và câu tóm tắt so sánh.
- **Lưu ảnh lọc**: ghi ảnh nhiễu và hai ảnh đã lọc ra thư mục tuỳ chọn; **Lưu so sánh**: ghi ảnh ghép 4 ảnh.
- **Bị loại** (hàng phụ): hiển thị phần ảnh bị bộ lọc lấy đi (ảnh vào trừ ảnh ra, xám = 0). Nếu thấy rõ đường nét, biên của vật thể trong đó thì bộ lọc đang làm mất chi tiết; nếu chỉ thấy hạt ngẫu nhiên thì đã lọc đúng. Đây là cách đánh giá định tính khi không có ảnh gốc; chưa có chỉ số một con số đáng tin cho trường hợp này.
- **Xem vùng** (phím `Z`): cửa sổ phóng 2/4/6/8× một vùng, kéo hoặc bấm trên ảnh tổng quan để đổi vùng, so 4 ảnh cạnh nhau.
- **Bản đồ nhiễu** (hàng phụ): tô σ cục bộ từ xanh lam (thấp) đến vàng (cao), pixel xung tô đỏ; mọi thẻ dùng chung một thang màu lấy từ ảnh nhiễu nên sau khi lọc màu phải nhạt đi.
- Phím tắt: `Ctrl+O` mở ảnh, `N` nhiễu mới, `Z` xem vùng, `Ctrl+S` lưu so sánh.
- Ảnh lớn được thu nhỏ còn cạnh dài 512 px trong demo; dùng `denoise` để xử lý ở độ phân giải gốc.

## Lưu ý kỹ thuật

- **Nhiễu nhân (speckle)**: `analyze_noise` đo xem σ cục bộ có tăng theo độ sáng không (độ dốc log-log: Gauss ≈ 0, Poisson ≈ 0.5, speckle ≈ 0.6-1.0). Nếu độ dốc ≥ 0.62, `denoise_auto` biến đổi căn bậc hai, lọc Non-local means rồi biến đổi ngược; trên ảnh coffee speckle 0.25 PSNR đạt 27.4 dB so với 24.1 dB của Non-local means thường. Giới hạn: speckle yếu trên ảnh ít vùng sáng có thể không nhận ra.
- **Nhiễu hỗn hợp** (Gauss + muối tiêu): `denoise_auto` lọc hai bước, trung vị thích nghi loại xung rồi NLM với σ ước lượng lại; hơn lọc một bước khoảng 2-5 dB (E11).
- **Bộ lọc bổ sung**: Perona-Malik (6 vòng, κ = 0.8σ), Guided (tự dẫn, eps = (2σ)²), Wiener cục bộ (Lee). Trên nhiễu Gauss, đồng nhất, Poisson, NLM vẫn cao nhất; Perona-Malik đứng thứ hai và thắng NLM thường trên speckle thô (29.5 so với 27.9 dB, E10); muối tiêu vẫn do trung vị thích nghi thắng.
- **Ảnh màu**: khi tự chọn Non-local means, ảnh được chuyển sang YCbCr và lọc riêng từng mặt phẳng (tên hiển thị *Non-local means (YCbCr)*); xem E13 để biết mức cải thiện đo được. Ảnh xám không đổi.
- **Bộ lọc giáo trình** (E12): chuyên cho từng kiểu nhiễu. Điều hoà và phản điều hoà Q<0 chỉ khử muối, phản điều hoà Q>0 chỉ khử tiêu (dùng nhầm phía làm ảnh tệ đi); min khử muối, max khử tiêu nhưng làm tối hoặc sáng ảnh. Trên nhiễu muối tiêu hai phía, trung vị vẫn tốt hơn hẳn.
- **Cường độ khử nhiễu** (demo, chế độ Có sẵn): thanh trượt 50-250% nhân độ mạnh h của Non-local means.

- **Đệm biên**: trung bình, Gauss, song phương dùng `reflect` (như `BORDER_REFLECT_101` của OpenCV); trung vị và trung bình cắt α dùng `edge` (như `medianBlur`).
- **Song phương** và **Gauss** lệch tối đa 1 mức xám so với OpenCV (OpenCV cắt cụt hoặc dùng số học cố định, bản tự cài đặt làm tròn).
- **Trung bình cắt α**: `d = 0` trùng bộ lọc trung bình, `d = k²−1` trùng bộ lọc trung vị (đã kiểm thử). Bản chạy dùng `d = (k²−1)/2`.
- **Trung vị thích nghi**: cửa sổ tối đa `max(7, k)`.
- **Non-local means** (tự cài đặt): vùng tìm kiếm 11×11, patch 7×7, `h = 0.8σ` với σ ước lượng theo Immerkaer (từng kênh với ảnh màu); trọng số `exp(−max(d² − 2σ², 0)/h²)`. Nhắm vào nhiễu cộng kiểu Gauss; với muối tiêu kết quả kém là bình thường. Trong thử nghiệm bản này ngang hoặc nhỉnh hơn `cv2.fastNlMeansDenoising` (xem E0 và E6).
- **Ước lượng nhiễu** (`analyze_noise`): xung là pixel 0/255 lệch ≥ 100 mức so với trung vị 3×3, chia cho xác suất bắt được ước lượng từ ảnh để ra mật độ; σ tính sau khi bỏ xung. Muối tiêu thật phải có cả muối lẫn tiêu (nhiễu nhân/Poisson chỉ làm sáng bão hoà một phía nên không bị nhầm). Giới hạn đã biết: Gauss cực mạnh (σ ≥ 50) có thể bị nhầm là hỗn hợp, ảnh tự nhiều chi tiết có thể cho σ ≈ 3-5 dù không nhiễu.
- **Poisson**: `peak` càng nhỏ thì nhiễu càng mạnh (trục hoành `fig05` đảo chiều).
- So với bản đầu, nhiễu được **làm tròn** khi đưa về `uint8` (trước đây cắt cụt, làm lệch trung bình 0.5 mức xám), nên PSNR có thể chênh nhẹ so với số liệu cũ.
