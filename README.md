# conwise-lab

Mô phỏng **cơ chế blend projector + ensemble lưới siêu tham số** cho thích
ứng few-shot của mô hình thị giác-ngôn ngữ y sinh, lấy cảm hứng từ abstract
arXiv:2612.39196 (ConWise-FT, Bahcekapili & Akbas, nộp 23/12/2026).

> Chỉ đọc abstract. Lab tự dựng mô hình đồ chơi từ đầu, không tái lập mô
> hình, quá trình huấn luyện hay số đo gốc của bài báo. Mọi census dùng
> số hữu tỉ exact (`Fraction`), thư viện chuẩn thuần.

## Bối cảnh từ abstract

ConWise-FT chỉ fine-tune lớp chiếu ảnh (image projector) của BiomedCLIP,
đóng băng encoder ảnh và toàn bộ pipeline văn bản, không thêm tham số mới;
huấn luyện bằng cross-entropy cộng một hạng supervised contrastive. Vì nhẹ
(chỉ một lớp, trên đặc trưng đã cache), phương pháp huấn luyện projector
cho **mọi cấu hình của một lưới siêu tham số cố định** trong một lượt batched,
blend mỗi projector về phía trọng số tiền huấn luyện với hệ số trộn chọn
trên validation, rồi trung bình các bản blend thành một projector duy nhất.
Đường suy luận giữ nguyên như zero-shot BiomedCLIP. Abstract báo trung bình
67,70% trên 11 dataset BiomedCoOp (1–16 shots) so với 64,17% của BiomedCoOp,
toàn bộ quy trình dưới hai phút trên một GPU sau khi cache đặc trưng.

## Mô hình đồ chơi của lab

- **Blend**: lỗi `E(alpha) = (1-alpha)^2 B + alpha^2 V`, với `B` là bình
  phương bias của projector đóng băng, `V` là phương sai fine-tune few-shot,
  `alpha` là hệ số trộn về phía bản fine-tune.
- **Ensemble**: trung bình `k` projector có tương quan lỗi từng cặp `rho`:
  `Var = sigma^2 (rho + (1-rho)/k)`.
- **Few-shot**: `V(s) = V1/s` theo số shot mỗi lớp.
- **Chọn cấu hình/alpha trên validation**: census nhị thức exact (winner's
  curse) và census nhiễu `{-e,0,+e}` cho việc chọn `alpha`.
- **Ensemble tập con**: census bitmask 255 tập con của 8 cấu hình, so tối ưu
  với greedy và với trung bình toàn bộ.
- **Phân bổ shot**: đếm composition exact bằng stars-and-bars.

## Phát hiện chính (exact)

- **Alpha tối ưu `alpha* = B/(B+V)`**, lỗi tại đó `BV/(B+V)` — luôn thấp hơn
  cả hai đầu mút; lưới alpha bước 1/8 chỉ mất tối đa regret 1/320 trong các
  ca quét (B=1/4,V=1 và đối xứng), 1/9216 ở ca lệch mạnh B=1/16,V=1/2.
- **Sàn tương quan của ensemble**: rho=1/2 thì k=32 cũng chỉ giảm phương sai
  còn 33/64 (hiệu dụng 64/33 ≈ 1,94 cấu hình độc lập); rho=9/10, k=32 hiệu
  dụng chỉ 320/289 ≈ 1,11. Trung bình nhiều cấu hình gần giống nhau gần như
  không mua thêm gì — đa dạng lưới quan trọng hơn kích thước lưới.
- **Alpha* tăng theo shot và theo ensemble**: B=1/4, V1=1: alpha* đi
  1/5 → 1/3 → 1/2 → 2/3 → 4/5 khi shots 1→16; ensemble k=16, rho=1/2 nâng
  alpha* ở 1 shot từ 1/5 lên 8/25 — ensemble cho phép tin bản fine-tune sớm
  hơn.
- **Cache đặc trưng là đòn bẩy chi phí**: lưới 216 cấu hình (4×3×3×3×2),
  chi phí trích đặc trưng 10, fit 1/cấu hình: cache tốn 226 so với 2376
  không cache (nhanh hơn 1188/113 ≈ 10,5 lần); trích càng đắt, cache càng
  thắng (extract=100: 5454/79 ≈ 69 lần).
- **Winner's curse ở validation nhỏ**: 4 cấu hình độ chính xác thật
  0,60/0,65/0,70/0,75, chọn argmax trên validation 4 trial cho kỳ vọng độ
  chính xác thật ≈0,668 — **thấp hơn cả trung bình đơn giản 0,675** — trong
  khi điểm validation của cấu hình được chọn thổi phồng tới ≈0,902. Ở 8
  trial: thật ≈0,683, validation ≈0,848; 16 trial: thật ≈0,698. Đây là lý
  do cơ học ủng hộ "trung bình cả lưới" thay vì "chọn cấu hình thắng
  validation" khi validation few-shot rất nhỏ.
- **Chọn alpha trên validation nhiễu**: B=V=1/4, lưới alpha bước 1/4, nhiễu
  ±1/64 chọn đúng alpha tối ưu 15/16 lần; nhiễu ±1/8 chỉ còn 475/1024,
  lỗi kỳ vọng 1267/8192 ≈ 0,155 so với oracle 1/8.
- **Trung bình toàn bộ lưới không luôn tối ưu**: 8 cấu hình lỗi
  0,10..0,17, bonus khử tương quan 1/20: tập con tối ưu là 3 cấu hình tốt
  nhất (lỗi 23/300 ≈ 0,0767), trung bình cả 8 cho 73/800 = 0,09125; greedy
  trùng tối ưu trong mọi ca quét. Bonus 0 thì cấu hình đơn tốt nhất thắng.
- **Alpha riêng từng cấu hình**: trung bình các bản blend tương đương một
  blend hiệu dụng với alpha trung bình; 4 cấu hình alpha ∈ {1/4,1/2,3/4}
  cho phân bố alpha hiệu dụng tập trung (19/81 tại đúng 1/2).
- **CE + SupCon**: với gradient đồ chơi g_ce=(1,0), g_sup=(−1/2,1), hệ số
  lambda=2 triệt tiêu đúng thành phần giảm CE (dot = 0); |g|^2 nhỏ nhất
  quanh lambda=1/2 (13/16).
- **Phân bổ shot ngẫu nhiên dễ bỏ đói lớp**: ngân sách 16 ví dụ trên 8 lớp,
  7234/7429 ≈ 97,4% composition có ít nhất một lớp 0 shot — cân bằng shot
  theo lớp (như giao thức few-shot chuẩn) không phải chi tiết thừa.
- **Số học abstract**: chênh 353/100 = 3,53 điểm phần trăm; tỉ lệ lỗi còn
  3230/3583 ≈ 0,90 so với BiomedCoOp.

## Chạy

```bash
python3 -m unittest discover -s tests   # 15 test
python3 benchmarks/bench.py             # 11 bảng census, ~2,5 giây
```

## English summary

Exact-arithmetic toy census of the mechanics behind ConWise-FT
(arXiv:2612.39196, abstract only): optimal projector blend weight
`alpha* = B/(B+V)`, the correlation floor that caps grid-ensemble variance
reduction, cached-feature cost leverage, a winner's-curse census showing
argmax-on-validation can underperform plain averaging at few-shot
validation sizes, subset-ensemble bitmask census, noisy alpha selection,
CE+SupCon gradient alignment, and shot-allocation starvation counts. Pure
standard library, all results exact `Fraction`s.
