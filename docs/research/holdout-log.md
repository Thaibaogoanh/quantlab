# Holdout log (append-only)

Khoảng holdout: **2024-01-01 → hết dữ liệu**. Chốt 2026-12-22 trong `configs/research.toml`, trước khi tải bất kỳ giá nào.

Quy trình (validation-protocol mục G):
1. Mọi mục A–F đạt trên dev; `senior-quant-reviewer` không còn BLOCKER.
2. Commit cấu hình cuối cùng. Ghi **commit đó** + **dự đoán** (Sharpe net/năm và khoảng) vào bảng dưới, commit file này.
3. `QUANTLAB_UNSEAL_HOLDOUT=I_HAVE_FROZEN_THE_CONFIG uv run python -m quantlab.pipeline holdout --model ridge --tier price --mode opt`
4. Dán kết quả nguyên văn. Không chạy lại. Nếu buộc phải chạy lại → ghi lý do, README ghi "holdout dùng 2 lần".

| Lần | Ngày | Commit đã freeze | Dự đoán trước (SR net/năm, khoảng) | Kết quả (`results/holdout/result.json`) | Ghi chú |
|---|---|---|---|---|---|

## HOSE holdout

Dự án phụ HOSE. Khoảng holdout: tháng hình thành **2023-12 → 2026-10** (thực thi và thoát lệnh đều ≥ 2024-01-01; tháng cuối cần phiên thoát trước 2026-12-22).
Ứng viên duy nhất (quy tắc chốt trước trong `preregistration-vn2.md`): **`mom_6_1|K6`** — long-only top quintile momentum 6–1, giữ 6 tháng chồng lấp, có xử lý trần/sàn, AUM 100 tỷ VND.
Dev **không** ủng hộ: active Sharpe net −0,78, CI95 [−1,51; −0,05], DSR ≈ 0 (`results/vn/phase2.json` @ `8ddacc8`). Holdout vẫn chạy để báo cáo trung thực, kèm nhãn "dev đã không ủng hộ".

Quy trình:
1. Người học ghi **dự đoán** (active Sharpe net/năm và khoảng) vào bảng dưới, cùng commit đã freeze (commit chứa dòng này), rồi commit.
2. `QUANTLAB_UNSEAL_HOLDOUT=I_HAVE_FROZEN_THE_CONFIG uv run python -m quantlab.pipeline vn-holdout`
3. Dán kết quả nguyên văn. Không chạy lại.

| Lần | Ngày | Commit đã freeze | Dự đoán trước của người học (active SR net/năm, khoảng) | Kết quả (`results/vn/holdout/result.json`) | Ghi chú |
|---|---|---|---|---|---|
