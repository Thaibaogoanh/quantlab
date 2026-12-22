# Pre-registration

Ghi TRƯỚC khi tính IC/backtest. Sửa sau đó = trial mới, ghi ngày + lý do bên dưới.

## Giả thuyết
- H1: Kết hợp 20–30 anomaly đã công bố, trung lập market/ngành/FF5+UMD, tạo alpha dương **sau chi phí** ở AUM $100M trong giai đoạn holdout.
- H0 cần bác bỏ: alpha net = 0.

## Metric chính (chỉ 1)
- Sharpe net annualized trên holdout, kèm DSR.

## Universe
- TBD (sàn, lọc giá, lọc microcap, ngành loại trừ như tài chính?).

## Tín hiệu (20–30)
| # | Tên OSAP | Họ | Paper (năm) | Lý do kinh tế | Dấu kỳ vọng |
|---|---|---|---|---|---|

## Chuẩn hóa, nhãn, CV, chi phí
- Winsorize: 1/99 · Rank → [-0.5, 0.5] · Thiếu → 0
- Nhãn: TBD · CV: walk-forward expanding, purge + embargo 1 tháng
- Chi phí: spread + impact η = TBD, AUM {10M, 100M, 1B}

## Thay đổi sau đăng ký
| Ngày | Thay đổi | Lý do | Đã thấy kết quả chưa? |
|---|---|---|---|
