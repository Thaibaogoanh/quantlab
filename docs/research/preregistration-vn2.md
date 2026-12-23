# Đăng ký trước — HOSE giai đoạn 2 (KHÁM PHÁ, sau khi đã thấy kết quả giai đoạn 1)

Ngày: 2026-12-23. **Đây không phải nghiên cứu xác nhận.** Giả thuyết dưới đây được gợi ý từ kết quả dev của
giai đoạn 1 (`preregistration-vn.md`: đảo chiều thua, momentum có IC nhưng chết vì chi phí). Mọi thứ chạy trên
cùng mẫu dev 2014-01 → 2023-10 nên Sharpe ở đây **thiên lệch lạc quan**; DSR tính với toàn bộ trial VN
(giai đoạn 1 + 2). Kiểm định thật duy nhất là holdout VN 2024-01 → hết dữ liệu, chạy một lần (mục cuối).

## Câu hỏi
1. Giữ vị thế K tháng (danh mục chồng lấp kiểu Jegadeesh–Titman: trọng số = trung bình các danh mục top quintile
   hình thành trong K tháng gần nhất) có làm momentum sống sót qua chi phí + biên độ không?
2. Tiếp diễn 1 tháng (`cont_1` = return tháng t, tức −`strev_1`) — giả thuyết **hậu nghiệm** — sống sót được không?
3. Năng lực vốn: impact căn bậc hai `η·σ_ngày·sqrt(|Δ$|/ADV)` với ADV = trung vị giá trị khớp 63 phiên, η = 1,
   AUM ∈ {10, 100, 1.000} tỷ VND. Mức tham chiếu: 100 tỷ VND.

## Biến thể (= trial, tất cả long-only top quintile, có xử lý trần/sàn, chi phí như giai đoạn 1 + impact)
| Tín hiệu | K (tháng giữ) |
|---|---|
| `mom_12_1` | 1, 3, 6 |
| `mom_6_1` | 1, 3, 6 |
| `cont_1` | 1, 3 |
8 biến thể × 3 mức AUM. Kèm: IC theo năm, kết quả theo năm và giai đoạn (bán tháo 2018-04→07, covid 2020-02→04,
sụp 2022-04→11), drawdown và thời gian hồi phục.

## Quy tắc chọn ứng viên holdout (chốt trước khi thấy kết quả giai đoạn 2)
Ứng viên duy nhất = biến thể có **DSR cao nhất** của active return net ở AUM 100 tỷ VND trên dev.
Nếu không biến thể nào có DSR ≥ 0,5 → ghi "không có ứng viên", holdout VN vẫn chạy cho biến thể DSR cao nhất
để báo cáo trung thực, kèm nhãn "dev đã không ủng hộ".
Holdout VN **chỉ mở** sau khi người học ghi dự đoán vào `holdout-log.md` (mục VN) — Claude không tự mở.

## Dự đoán (Claude, prior — đã thấy giai đoạn 1 nên không độc lập)
- `mom_12_1` K=6: active Sharpe net ∈ [−0,2; 0,5]; K tăng → turnover giảm gần tỷ lệ 1/K.
- `cont_1` K=1: active Sharpe net ∈ [−1,0; 0,2] (gross dương nhưng turnover ~80% ăn hết); K=3 ∈ [−0,5; 0,5].
- Ở 1.000 tỷ VND, impact làm mọi biến thể âm.
- **Người học:** hoãn (hậu nghiệm).

## Thay đổi sau đăng ký
| Ngày | Thay đổi | Lý do | Đã thấy kết quả chưa? |
|---|---|---|---|
