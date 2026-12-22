# Đăng ký trước — Dự án phụ 2: Avellaneda–Lee (2010), bản PCA

Ngày đăng ký: 2026-12-22. Chưa chạy trên dữ liệu thật (chờ giá Tiingo).

## Thiết kế (giữ đúng tham số paper, không tinh chỉnh)
- Universe: thành viên S&P 500 point-in-time có giá Tiingo (`covered`), theo ngày.
- PCA: ma trận tương quan 252 phiên, 15 eigenportfolio, tính lại mỗi ngày.
- Phần dư: hồi quy 60 phiên lên 15 factor; OU qua AR(1) trên phần dư cộng dồn; chỉ giữ κ > 252/30.
- s-score có trung tâm hóa m; ngưỡng: mở long < −1,25, mở short > 1,25, đóng long > −0,50, đóng short < 0,75.
- Mỗi vị thế 1% vốn, hedge bằng beta × eigenportfolio; chi phí 5 bp/chiều trên thay đổi trọng số cổ phiếu ròng.
- Vị thế đặt tại close t, ăn return ngày t+1 (test: thay đổi tương lai không đổi PnL quá khứ).

## Cửa sổ
- **Chính:** 2011-01 → 2023-12 (toàn bộ sau năm công bố 2010 → đo alpha decay sau công bố).
- Phụ: 1997–2007 (trùng mẫu paper) — **survivorship-biased** do Tiingo free thiếu mã chết trước 2006; chỉ để so định tính.
- Holdout ≥ 2024-01 niêm phong.

## Metric chính
Sharpe năm (√252) của PnL **net** cửa sổ chính, kèm CI bootstrap block 20 ngày, DSR (N hiệu dụng từ 4 chuỗi: 2 cửa sổ × gross/net).

## So với paper
Bảng *paper / ours / chênh lệch* chỉ điền số paper sau khi đối chiếu bản PDF (không trích từ trí nhớ — honest-numbers 3).

## Dự đoán
- **Claude (prior):** Sharpe net 2011–2023 ∈ [−0,5; 0,5] (stat-arb kiểu này suy giảm mạnh sau 2007; chi phí ăn phần lớn).
- **Người học:** hoãn.

## Thay đổi sau đăng ký
| Ngày | Thay đổi | Lý do | Đã thấy kết quả chưa? |
|---|---|---|---|
