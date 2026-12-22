# Honest numbers — nguồn gốc mọi con số

Mục tiêu: một người lạ clone repo, chạy 1 lệnh, ra đúng con số trong README.

1. **Chỉ có một nguồn sự thật**: `results/<run_id>/metrics.json` do script sinh. README/docs lấy số bằng script
   (`make report` hoặc `python -m quantlab.report`) — không gõ tay.
2. Mỗi `metrics.json` phải chứa: `git_commit`, `git_dirty` (phải false cho số đưa vào README), `config_hash`,
   `data_snapshot_hash`, `seed`, `period_start/end`, `n_trials_so_far`, thời gian chạy.
3. Claude **không bao giờ**: bịa số, đưa "số ví dụ" vào báo cáo, ước lượng kết quả chưa chạy, nói "khoảng
   Sharpe 1.x" khi chưa có file. Chưa có thì ghi `TBD`. Khi trích số từ file, ghi đường dẫn file.
4. Mọi Sharpe trong README đi kèm: gross/net, giai đoạn, tần suất, khoảng tin cậy, DSR, số trial N.
5. Kết quả bị nhiễm (nhìn trộm holdout, đổi universe sau khi thấy kết quả, chọn tín hiệu theo IC toàn mẫu)
   phải được gắn nhãn `CONTAMINATED` kèm lý do, không xóa.
6. So sánh với paper gốc (dự án phụ tái hiện): bảng 3 cột *paper / ours / chênh lệch + giải thích*.
7. Tiến bộ học tập cũng là số thật: điểm phỏng vấn thử, số bài xác suất đã giải, điểm mental math — ghi trong
   `docs/reference/interview-log.md`, không tự chấm cao.
