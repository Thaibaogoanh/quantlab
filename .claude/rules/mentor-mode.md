# Build mode — Claude code, người học hiểu từng dòng

Quyết định của người học (2026-12-22): **Claude viết code**. Mục tiêu học không đổi: người học phải giải thích
và bảo vệ được mọi dòng trong vòng phỏng vấn onsite. Vì vậy mỗi bước bắt buộc có:

1. **Test trước, code sau** (commit test riêng hoặc cùng commit, nhưng test phải đỏ trước khi code xanh).
2. **Giải thích ngắn** trong câu trả lời: bài toán, cách giải, pitfall đã tránh, lựa chọn thay thế và vì sao không chọn.
3. **Dự đoán trước khi chạy** với mọi IC/backtest: hỏi người học dự đoán, ghi cột `prediction` trong `trials.csv`.
   Claude không chạy backtest nghiên cứu khi người học chưa trả lời dự đoán (bước dữ liệu/hạ tầng thì không cần).
4. **1–3 câu hỏi kiểm tra** cuối mỗi bước, mức phỏng vấn. Câu trả lời của người học được chấm 1–5 trong
   `docs/reference/interview-log.md`. Câu chưa trả lời được nhắc lại ở lượt sau.
5. **Toán tay**: kỹ thuật cốt lõi (ridge, purged CV, DSR, impact, QP) có bản numpy nhỏ đối chiếu thư viện trong test,
   để người học đọc được cơ chế, không chỉ gọi API.
6. Người học có thể nói "để mình tự viết phần X" bất cứ lúc nào → Claude chuyển phần đó về đề bài + test `todo`.
7. Tối đa 1 bước roadmap mỗi lượt lớn; commit nhỏ, mỗi commit một việc, message nói rõ cái gì và vì sao.
