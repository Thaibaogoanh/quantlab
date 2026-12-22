# Đăng ký trước — Nghiên cứu phụ A0: 23 anomaly OSAP (dữ liệu thật, không cần key)

Ngày đăng ký: 2026-12-22, **trước khi** tính bất kỳ trung bình/Sharpe nào trên chuỗi LS của OSAP
(đã nhìn: tên cột, khoảng ngày, số dòng null = 0 — không nhìn giá trị return).

## Vì sao làm
Mẫu chính (giá Tiingo + EDGAR) đang chờ key. Chuỗi long-short đã công bố của OSAP là dữ liệu thật,
miễn phí, cho phép trả lời 3 câu hỏi mà một PM sẽ hỏi trước khi tin vào bất kỳ chiến lược anomaly nào.
Kết quả ở đây **không** dùng để chọn tín hiệu cho mẫu chính (24 tín hiệu đã chốt trong `preregistration.md`).

## Dữ liệu
- OSAP release `Data-Release-2026.10`, 23 predictor có trong registry (`sgr` là Placebo → không có chuỗi).
- 2 universe: `op` (toàn CRSP, portfolio gốc của paper) và `large` (ME > percentile 20 NYSE — gần S&P 500 hơn).
- **Niêm phong:** mọi dòng ≥ 2024-01-01 bị bỏ bằng `holdout.seal` (giống mẫu chính).
- Return là **gross** (OSAP không trừ chi phí) → mọi Sharpe ở đây là trước chi phí, ghi rõ trong báo cáo.

## Q1 — Anomaly suy giảm sau công bố? (McLean–Pontiff 2016)
- Giai đoạn theo năm dương lịch, từ `SignalDoc.csv`: `in_sample` ≤ SampleEndYear < `oos_pre_pub` ≤ Year < `post_pub`.
- Bảng từng tín hiệu × giai đoạn: số tháng, trung bình tháng, t Newey–West (6 lag), Sharpe năm.
- **Metric chính Q1:** hồi quy gộp `r_it / mean_in_i = a + b_pre·1[pre] + b_post·1[post]`, SE cluster theo tháng;
  `b_post` = tỷ lệ suy giảm sau công bố. Tín hiệu có trung bình in-sample ≤ 0 bị loại khỏi hồi quy (ghi số lượng).
- Mốc tham chiếu (paper): McLean–Pontiff báo −26% ngoài mẫu và −58% sau công bố.

## Q2 — Large-cap còn bao nhiêu?
- Tỷ số trung bình LS `large / op` theo từng tín hiệu, giai đoạn 2011-01 → 2023-12 (khớp mẫu chính) và toàn bộ.

## Q3 — Tổ hợp thời gian thực (real-time combination)
- Tại tháng t chỉ dùng tín hiệu **đã công bố trước năm của t** (`Year < year(t)`) và chỉ dùng return ≤ t−1.
- 4 biến thể = 4 trial: {equal-weight, inverse-variance (phương sai expanding, ≥ 60 tháng lịch sử)} × {op, large}.
- Đánh giá từ 1964-01 (đủ 1 năm FF5) và cửa sổ con 2011-01 → 2023-12.
- **Metric chính Q3:** Sharpe năm của `large × equal-weight`, 2011-01 → 2023-12; kèm CI bootstrap block,
  PSR, DSR (N = số trial hiệu dụng từ tương quan 4 biến thể; V[SR] = phương sai SR giữa 4 biến thể),
  alpha FF5 + UMD (HAC 6 lag).
- Lưu ý đã biết trước: tín hiệu chứa Mom/BM/OperProf/AssetGrowth → alpha trên FF5+UMD bị "ăn" một phần là cơ học.

## Q4 — Bao nhiêu anomaly độc lập?
- Ma trận tương quan LS (cùng tháng, chỉ phần chung) + số tín hiệu hiệu dụng (participation ratio của trị riêng).

## Dự đoán (trước khi chạy)
- **Claude (prior, ghi trước):** b_post ∈ [−0.70, −0.30]; large/op 2011–2023 trung vị ≈ 0.3–0.6; Sharpe năm
  `large × EW` 2011–2023 ∈ [0.0, 0.8]; alpha FF5+UMD 2011–2023 có |t| < 2; số anomaly hiệu dụng 5–10.
- **Người học:** chưa ghi (hoãn theo yêu cầu 2026-12-22 "số liệu đầy đủ hết luôn") → câu hỏi Q-A0 trong `questions.md`;
  dự đoán ghi sau khi đã thấy số sẽ được đánh dấu là **hậu nghiệm**, không tính.

## Thay đổi sau đăng ký
| Ngày | Thay đổi | Lý do | Đã thấy kết quả chưa? |
|---|---|---|---|
| 2026-12-22 | Thêm sensitivity Q1 "in-sample chặt" = đúng [SampleStartYear, SampleEndYear] của paper (định nghĩa McLean–Pontiff); năm trước SampleStartYear = `pre_sample`, bỏ khỏi hồi quy. Metric chính Q1 **giữ nguyên** như đăng ký. Thêm bảng paper (SignalDoc Return/T-Stat) vs OSAP tái tạo | Định nghĩa đăng ký gộp cả 1926–1962 (ngoài mẫu paper) vào in-sample → High52 có trung bình in-sample ≈ 0 và bị loại | **Có** — đã thấy b_post (op −0.18, large −0.09) và bảng decay |
