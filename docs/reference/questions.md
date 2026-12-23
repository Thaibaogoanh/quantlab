# Câu hỏi kiểm tra — trả lời dần, Claude chấm 1–5 và ghi vào `interview-log.md`

Cách dùng: viết câu trả lời ngay dưới mỗi câu (dòng `> Trả lời:`), rồi nói "chấm câu hỏi". Trả lời ngắn,
như đang nói với interviewer (≤ 5 câu). Mỗi câu ghi file cần đọc để tự tìm đáp án.

## A. Dữ liệu & universe — `src/quantlab/data/`

1. **Nửa mở.** Vì sao khoảng thành viên là `[start, end)`? Mutation `end > day` → `end >= day` sai ở ngày nào, và vì sao 2 test bắt được nó? (`universe.py`)
   > Trả lời:
2. **Gaps and islands.** Ticker có mặt ở snapshot 0, 1, 2, 5, 6. `idx − rank` cho giá trị nào ở từng snapshot, tách thành mấy khoảng? (`universe.py`)
   > Trả lời:
3. **Look-ahead universe.** Công ty vào S&P 500 tháng 6/2015 sau khi giá tăng mạnh. Đưa nó vào universe từ 2014 làm momentum bị thổi phồng hay kéo xuống? Vì sao dùng danh sách S&P *hiện tại* cho cả 1996–2026 là lỗi kép?
   > Trả lời:
4. **Ticker ≠ công ty.** AAL 1996 là Alexander & Alexander, AAL 2015 là American Airlines. `security_master` phát hiện điều này bằng quy tắc nào? Vì sao quy tắc nối đổi tên (`chain_renames`) cố tình bảo thủ? Nối nhầm thì hậu quả gì với backtest?
   > Trả lời:
5. **Số thật về survivorship.** Độ phủ giá 43,7% năm 1996 nhưng 98,8% năm 2024. Những mã bị thiếu chủ yếu là loại công ty nào? Nếu vẫn backtest từ 1997, Sharpe của chiến lược long-short momentum bị lệch theo hướng nào? Vì sao quy tắc "≥ 85%" phải được chốt **trước** khi thấy return?
   > Trả lời:
6. **Point-in-time EDGAR.** Ở ngày t, giá trị "assets" là bản nào: kỳ mới nhất hay bản nộp mới nhất? Một 10-K/A sửa số năm 2020 nộp tháng 6/2021 có thấy được ở tháng 3/2021 không? Vì sao không được dùng API `frames`? (`edgar.py`, `test_edgar.py`)
   > Trả lời:
7. **Delisting.** Mã ngừng giao dịch ngày 14/6. Vì sao nhãn phải tính **trước** bộ lọc "có giao dịch tuần cuối tháng"? Bug cũ đã làm mất gì? (`panel.py`, `test_panel_delisting_label_and_membership`)
   > Trả lời:
8. **Split.** Shares outstanding lấy từ bìa 10-Q tháng 2, cổ phiếu chia tách 2:1 tháng 4. Market cap tháng 5 sai bao nhiêu nếu không điều chỉnh? Code sửa bằng gì? (`fundamental.py`)
   > Trả lời:

## B. Tín hiệu — `src/quantlab/signals/`

9. **mom_12_1.** Vì sao bỏ tháng gần nhất? `lag_months` dùng join theo `midx` thay vì `shift` — trường hợp nào `shift(12)` cho kết quả sai?
   > Trả lời:
10. **Seasonality.** Dự báo tháng t+1 bằng tháng cùng kỳ các năm trước: vì sao lag là 11, 23, 35… chứ không phải 12, 24, 36?
    > Trả lời:
11. **Chuẩn hóa.** Vì sao rank theo từng ngày thay vì z-score toàn mẫu? Điền thiếu = 0 nghĩa là gì về mặt kinh tế, và rủi ro gì nếu một tín hiệu thiếu 60% dữ liệu?
    > Trả lời:
12. **Ngưỡng |t| > 3.** Vì sao Harvey–Liu–Zhu đề xuất 3 thay vì 2? Liên hệ với số trial trong `trials.csv`.
    > Trả lời:

## C. CV & model — `src/quantlab/models/`

13. **Purge + embargo.** Fold test bắt đầu tháng T0, nhãn 1 tháng, embargo 1. Tháng train cuối cùng là tháng nào? Test `test_purge_matters_mutation` chứng minh điều gì?
    > Trả lời:
14. **Ridge.** Viết công thức closed-form. Vì sao nhân λ với n? Vì sao chọn λ trên validation **lồng** chứ không phải trên fold test?
    > Trả lời:
15. **Target = rank return.** Ưu và nhược so với dùng return thô? IC của model khác IC của từng tín hiệu thế nào?
    > Trả lời:
16. **LightGBM.** Nếu LightGBM thắng ridge về IC nhưng thua sau chi phí, bạn giữ model nào và vì sao?
    > Trả lời:

## D. Rủi ro, danh mục, chi phí — `risk/`, `portfolio/`, `costs/`, `backtest.py`

17. **Neutral thật hay neutral trên giấy?** Ràng buộc `E'w = 0` dùng beta ước lượng. Vì sao vẫn phải báo exposure *thực hiện* sau đó (hồi quy return danh mục lên FF5+UMD)?
    > Trả lời:
18. **Grinold.** alpha = IC × σ × z. Vì sao IC dùng trong backtest là IC trung bình của các tháng **trước** đó? Dùng IC của cả mẫu thì lỗi gì?
    > Trả lời:
19. **Impact |Δw|^1.5.** Từ luật căn bậc hai, chứng minh chi phí tính theo trọng số là `η σ sqrt(AUM/ADV) |Δw|^1.5`. Vì sao số hạng này lồi, và vì sao điều đó quan trọng cho CVXPY?
    > Trả lời:
20. **Capacity.** AUM tăng 4 lần thì chi phí impact (tính theo % AUM) tăng bao nhiêu lần? (`test_impact_scales_with_sqrt_aum`)
    > Trả lời:
21. **Drift.** Vì sao trọng số phải trôi theo return giữa hai lần tái cân bằng trước khi tính turnover? Bỏ qua thì turnover bị đánh giá thấp hay cao?
    > Trả lời:

## E. Thống kê — `evaluation/stats.py`

22. **DSR.** Giải thích từng thành phần của SR0. Vì sao thêm trial làm DSR giảm (`test_dsr_penalises_more_trials`)? N nên là số trial thô hay số trial hiệu dụng?
    > Trả lời:
23. **Khoảng tin cậy.** Vì sao bootstrap theo block? Test bootstrap đầu tiên của mình fail — vì sao test đó sai về mặt thống kê, và test mới kiểm tra đúng điều gì?
    > Trả lời:
24. **Sharpe annualize.** SR tháng 0,15 → năm bao nhiêu? Giả định gì đằng sau √12 và khi nào nó sai?
    > Trả lời:

## F. Quy trình nghiên cứu

25. **Holdout.** Liệt kê 4 lớp khóa của stage `holdout`. Nếu kết quả holdout tệ, bạn được làm gì và không được làm gì?
    > Trả lời:
26. **Dự đoán trước.** Vì sao các stage nghiên cứu bắt buộc `--prediction`? Một sai lệch lớn giữa dự đoán và kết quả nên được xử lý thế nào?
    > Trả lời:
27. **Pitch 2 phút.** Trình bày project như ở vòng onsite: giả thuyết, dữ liệu và hạn chế lớn nhất, cách validate, kết quả (khi có), điều bạn sẽ làm tiếp.
    > Trả lời:

## G. Nghiên cứu A0 — 23 anomaly OSAP (`evaluation/anomalies.py`, `study_a0.py`)

28. **Q-A0 (dự đoán hậu nghiệm).** Không xem `results/osap/a0_study.json`, hãy ghi dự đoán của bạn: b_post (mức suy giảm sau công bố), tỷ lệ large/op, Sharpe tổ hợp large-cap 2011–2023. Vì đã có số rồi nên câu này chỉ chấm mức hiểu, không tính là dự đoán trước.
    > Trả lời:
29. **Định nghĩa in-sample.** Vì sao gộp 1926–1962 vào "in-sample" làm mức suy giảm trông nhỏ đi (−18% so với −38% theo mẫu paper)? Vì sao vẫn giữ phiên bản đã đăng ký làm kết quả chính?
    > Trả lời:
30. **DSR ≈ 1 có đáng tin không?** DSR ở đây chỉ trừ cho 4 biến thể tổ hợp (N hiệu dụng 1,13). Còn bước lựa chọn nào khác chưa bị trừ (gợi ý: ai đã chọn 23 anomaly này, và chọn bằng cách nào)?
    > Trả lời:
31. **Alpha lật dấu theo giai đoạn.** Tổ hợp large-cap có alpha FF5+UMD ≈ 0 (t = 0,03) trên 1964–2023 nhưng t = 3,6 trên 2011–2023. Hãy đưa ra ít nhất 2 cách giải thích và một cách kiểm tra cho mỗi cách.
    > Trả lời:
32. **Tổ hợp thời gian thực.** Chỉ ra đúng dòng code bảo đảm trọng số tại tháng t chỉ dùng return ≤ t−1, và test nào sẽ fail nếu dòng đó sai.
    > Trả lời:

## H. Dự án phụ HOSE (`vn/`)

33. **Universe point-in-time.** Vì sao lọc theo cột `floor` *tại ngày hình thành* chứ không theo danh sách niêm yết hiện tại? Cho ví dụ FLC: nếu dùng danh sách hiện tại thì kết quả lệch theo hướng nào?
    > Trả lời:
34. **Lệnh không khớp ở trần/sàn.** Vì sao bỏ qua điều này làm reversal ngắn hạn trông tốt hơn thực tế? Trong `long_only`, khi một mã cần bán bị khóa sàn thì trọng số các mã khác thay đổi ra sao (`rebalance_weights`)?
    > Trả lời:
35. **Benchmark.** Vì sao không dùng VN-Index làm benchmark chính? Thiên lệch ước chừng theo hướng nào và lớn cỡ nào?
    > Trả lời:
36. **Kiểm tra cổ tức.** Giải thích phép kiểm "bước điều chỉnh adClose/close khớp với mức cắt giá tham chiếu". Nếu tỷ lệ khớp chỉ 50% thì bạn nghi gì?
    > Trả lời:

40. **Holdout HOSE (ghi vào `holdout-log.md`, không phải ở đây).** Dev cho ứng viên `mom_6_1|K6` Sharpe −0,78, DSR ≈ 0. Dự đoán active Sharpe net trên 2024–2026 kèm khoảng, và giải thích vì sao vẫn nên chạy holdout dù dev không ủng hộ.
    > Trả lời:
41. **Impact.** Ở 10 tỷ VND, impact đã ăn ~0,4%/tháng với `mom_12_1`. Tính tay: mã có ADV 2 tỷ VND, σ ngày 3%, mua 3% danh mục 10 tỷ → chi phí impact bao nhiêu % giá trị lệnh (η = 1)?
    > Trả lời:

## I. Avellaneda–Lee (`statarb/al.py`)

37. **s-score.** Vì sao X cuối cửa sổ luôn bằng 0 (gợi ý: OLS có hệ số chặn), và vì sao vậy s = −m/σ_eq? Vì sao trung tâm hóa m theo chiều cắt ngang?
    > Trả lời:
38. **κ > 252/30.** Ngưỡng này loại những mã nào, và tại sao cửa sổ 60 phiên làm ước lượng b gần 1 bị chệch (gợi ý: chệch Kendall của AR(1) trên mẫu nhỏ)?
    > Trả lời:
39. **Hedge.** Viết công thức trọng số cổ phiếu ròng của một vị thế long phần dư mã i. Vì sao danh mục gần trung tính với cả 15 factor?
    > Trả lời:

## Quyết định cần bạn xác nhận (không phải câu hỏi kiểm tra)

- **Q-D1. Mẫu chính bắt đầu 2011** theo quy tắc độ phủ ≥ 85% (đã chốt trước khi thấy return). Đồng ý giữ, hay muốn ngưỡng khác? Đổi bây giờ vẫn hợp lệ vì chưa có return nào được tính.
  > Trả lời:
- **Q-D2. Công bố có dùng AI hỗ trợ** trong README (mình khuyên có, 1 dòng trung thực). Đồng ý?
  > Trả lời:
- **Q-D3. Nguồn dữ liệu VN** là API công khai không tài liệu của VNDIRECT (D23), tải lịch sự 1 request/giây, không phát hành lại dữ liệu thô. Bạn đồng ý dùng cho nghiên cứu cá nhân, hay muốn đổi sang nguồn có giấy phép rõ ràng?
  > Trả lời: Đồng ý dùng VNDIRECT (2026-12-22).
