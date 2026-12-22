# Đăng ký trước — Dự án phụ 1: Momentum & reversal trên HOSE

Ngày đăng ký: 2026-12-22, **trước khi** tính bất kỳ return/IC nào trên dữ liệu VN
(đã nhìn: schema API, 1 chuỗi VNM để kiểm tra kỹ thuật, số mã theo sàn/trạng thái).

## Dữ liệu (D23)
- VNDIRECT finfo API (công khai, không key), giá ngày 2013-01-02 → 2026-12-22, mọi mã HOSE/HNX/UPCoM kể cả đã hủy.
- Universe point-in-time: mã có `floor == "HOSE"` **tại ngày hình thành** (bắt được chuyển sàn, hủy niêm yết).
- **Niêm phong:** holdout ≥ 2024-01-01 (cùng ngày với mẫu chính), không tính gì trên đó trước cổng Phase 7.
- Mẫu phát triển: tháng hình thành 2014-01 → 2023-11 (cần 12 tháng lịch sử từ 2013; nhãn cuối kết thúc trước 2024-01).

## Universe tại cuối tháng t
- Sàn HOSE vào phiên cuối tháng t; có giao dịch khớp lệnh ≥ 15 trong 21 phiên gần nhất.
- Thanh khoản: trung vị giá trị khớp lệnh 63 phiên ≥ 1 tỷ VND. Giá đóng cửa ≥ 1 (nghìn VND).
- Sensitivity: top 100 theo trung vị giá trị khớp 63 phiên (gần VN100).

## Tín hiệu (hình thành tại close phiên cuối tháng t, giá điều chỉnh `adClose`)
| Tên | Định nghĩa | Kỳ vọng (lý thuyết) |
|---|---|---|
| `mom_12_1` | return t−12 → t−1 (bỏ tháng gần nhất) | + (Jegadeesh–Titman); bằng chứng VN lẫn lộn |
| `mom_6_1` | return t−6 → t−1 | + |
| `strev_1` | − return tháng t | + (reversal ngắn hạn) |
| `wrev_5` | − return 5 phiên cuối | + |
Không thêm tín hiệu sau khi thấy kết quả; thêm = trial mới, ghi lý do.

## Thực thi (điểm đặc thù VN)
- **Trễ 1 phiên:** giao dịch tại close phiên đầu tiên của tháng t+1; giữ đến close phiên đầu tiên của tháng t+2.
- **Lệnh không khớp do giá trần/sàn:** mua mà close phiên thực thi = giá trần → không khớp; bán mà close = giá sàn → không khớp
  (giữ vị thế cũ). Báo cả bản "khớp hết" để đo chênh lệch.
- **Reversal giả do biên độ:** báo `strev_1`/`wrev_5` cả khi loại mã chạm trần/sàn ở phiên hình thành.
- Danh mục: quintile, trọng số đều. **Long-only Q5** (thực hiện được) và **Q5−Q1 lý thuyết** (không bán khống được cổ phiếu cơ sở → chỉ để đo tín hiệu).
- Benchmark chính: universe trọng số đều, cùng nguồn dữ liệu (total return). VN-Index là chỉ số giá (không cổ tức) → chỉ tham khảo.

## Chi phí (giả định đăng ký, kèm sensitivity)
- Hoa hồng 0,15%/chiều (sensitivity ×0,5 / ×2), thuế bán 0,1% giá trị bán.
- Half-spread = max(Corwin–Schultz 21 phiên, 0,10%).
- Mã bị rời HOSE trong lúc nắm giữ: vẫn tính return theo giá của nó (UPCoM/HNX). Chuỗi giá kết thúc → return đến giá cuối,
  quy ước hủy niêm yết 0% (sensitivity −30% / −100%), giống D5c.

## Thống kê
- IC Spearman theo tháng, t Newey–West 6 lag; return quintile; Sharpe gross/net, CI bootstrap block, DSR (N = số trial hiệu dụng trong nghiên cứu VN).
- **Metric chính (duy nhất):** Sharpe năm của **active return net** (Q5 long-only − universe EW) của `strev_1`, có xử lý trần/sàn, 2014–2023.
- Metric phụ: như trên cho `mom_12_1`; IC t-stat từng tín hiệu.

## Dự đoán (trước khi chạy)
- **Claude (prior):** IC `strev_1` > 0 với t > 2; IC `mom_12_1` ∈ [−0,02; 0,02] (momentum yếu ở VN);
  active Sharpe net `strev_1` ∈ [−0,3; 0,6]; xử lý trần/sàn làm giảm return gross của `wrev_5` rõ rệt (> 20% tương đối).
- **Người học:** hoãn → câu hỏi trong `questions.md` (hậu nghiệm, không tính).

## Thay đổi sau đăng ký
| Ngày | Thay đổi | Lý do | Đã thấy kết quả chưa? |
|---|---|---|---|
| 2026-12-22 | Tháng hình thành cuối = 2023-10 (không phải 2023-11) | Quy tắc đã đăng ký "nhãn cuối kết thúc trước 2024-01": nhãn của 2023-11 thoát ở phiên đầu 2024-01 (niêm phong) → null; lần chạy 1 tính 2 tháng cuối với return 0 trong chuỗi tuyệt đối (active không bị ảnh hưởng vì benchmark NaN) | **Có** — lần chạy 1: primary −2,63 |
| 2026-12-22 | Chỉ số chất lượng "bước điều chỉnh khớp mức cắt tham chiếu": chỉ tính giá trị hữu hạn, dung sai tương đối 1% (thay vì tuyệt đối 2e-3); thêm số phiên HOSE có return điều chỉnh vượt ±7,5% | Phép kiểm cũ đếm cả NaN và quá chặt với sự kiện lớn do làm tròn bước giá; chỉ là đo chất lượng dữ liệu, không đổi tín hiệu/nhãn | Có |
