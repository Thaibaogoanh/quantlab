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

Đã đối chiếu (2026-12-23) với bản tác giả ngày 15/06/2009 (math.nyu.edu/faculty/avellane/AvellanedaLeeStatArb20090616.pdf),
văn bản trích bằng pypdf. **Bản đăng trên Quantitative Finance 10(7) 2010 có thể khác chút; chưa đối chiếu.**
Các bảng Sharpe theo năm (Table 6–8) là ảnh trong PDF → không trích, không gõ tay.

| Mục | Paper (trích nguyên văn) | Ours | Chênh lệch + giải thích |
|---|---|---|---|
| Sharpe PCA sau chi phí, 1997–2007 | "average annual Sharpe ratio of 1.44" | TBD (cửa sổ phụ, survivorship-biased) | TBD |
| Sharpe PCA 2003–2007 | "only 0.9" | TBD | TBD |
| Sharpe ETF 1997–2007 | "1.1" (không làm bản ETF) | — | ngoài phạm vi |
| Universe | vốn hóa > 1 tỷ USD **tại ngày giao dịch** | S&P 500 PIT | universe hẹp hơn, vốn hóa lớn hơn → kỳ vọng ít cơ hội hơn |
| Cửa sổ OU / tương quan | 60 phiên / 252 phiên | 60 / 252 | khớp |
| Ngưỡng | sbo = sso = 1.25; sbc = 0.75; ssc = 0.50 | 1.25 / 1.25 / 0.75 / 0.50 | khớp (đóng long khi s > −0.50, đóng short khi s < 0.75) |
| Lọc κ | κ > 252/30 = 8.4 | 252/30 | khớp |
| Chi phí | 5 bp mỗi lượt (10 bp khứ hồi) | 5 bp/chiều | khớp |
| Hedge (bản 15 PCA) | "hedge daily with the SP 500 tracker" | beta × eigenportfolio | **khác**: thiết kế của mình đã đăng ký trước khi đọc PDF; giữ nguyên, ghi là khác biệt, không đổi sau khi thấy kết quả |

## Dự đoán
- **Claude (prior):** Sharpe net 2011–2023 ∈ [−0,5; 0,5] (stat-arb kiểu này suy giảm mạnh sau 2007; chi phí ăn phần lớn).
- **Người học:** hoãn.

## Thay đổi sau đăng ký
| Ngày | Thay đổi | Lý do | Đã thấy kết quả chưa? |
|---|---|---|---|
| 2026-12-23 | Điền cột paper sau khi đối chiếu PDF; ghi khác biệt hedge (SPY vs eigenportfolio) | honest-numbers 6; không đổi thiết kế | Chưa (chưa có giá Tiingo, chưa chạy) |
