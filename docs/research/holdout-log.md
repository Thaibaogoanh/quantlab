# Holdout log (append-only)

Khoảng holdout: **2024-01-01 → hết dữ liệu**. Chốt 2026-12-22 trong `configs/research.toml`, trước khi tải bất kỳ giá nào.

Quy trình (validation-protocol mục G):
1. Mọi mục A–F đạt trên dev; `senior-quant-reviewer` không còn BLOCKER.
2. Commit cấu hình cuối cùng. Ghi **commit đó** + **dự đoán** (Sharpe net/năm và khoảng) vào bảng dưới, commit file này.
3. `QUANTLAB_UNSEAL_HOLDOUT=I_HAVE_FROZEN_THE_CONFIG uv run python -m quantlab.pipeline holdout --model ridge --tier price --mode opt`
4. Dán kết quả nguyên văn. Không chạy lại. Nếu buộc phải chạy lại → ghi lý do, README ghi "holdout dùng 2 lần".

| Lần | Ngày | Commit đã freeze | Dự đoán trước (SR net/năm, khoảng) | Kết quả (`results/holdout/result.json`) | Ghi chú |
|---|---|---|---|---|---|
