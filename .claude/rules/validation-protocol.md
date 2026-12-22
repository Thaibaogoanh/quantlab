# Validation protocol — checklist bắt buộc

Áp dụng cho mọi bước tạo tín hiệu, model, backtest. Reviewer chấm từng dòng ĐẠT / CHƯA / CHƯA CÓ BẰNG CHỨNG.

## A. Dữ liệu & point-in-time
- [ ] Universe có cả cổ phiếu **đã hủy niêm yết** (không survivorship bias). Nếu nguồn không có → ghi là hạn chế số 1 trong README.
- [ ] Delisting return được xử lý theo D5c (không có CRSP `dlret`): quy ước Shumway 1997 + sensitivity 0 / −30% / −100%, báo kết quả cả 3.
- [ ] Ghép dữ liệu bằng mã định danh cố định, không bằng ticker (ticker bị tái sử dụng). Test: không ticker nào map sang 2 công ty trong cùng ngày.
- [ ] Fundamentals dùng ngày nộp báo cáo + trễ ≥ 1 ngày giao dịch, bản as-reported. Với tín hiệu tái tạo từ OSAP: dùng đúng độ trễ OSAP quy ước nếu chặt hơn.
- [ ] Tín hiệu tự xây được đối chiếu với chuỗi long-short return của OSAP; bảng tái tạo nằm trong README.
- [ ] Lọc microcap đã đăng ký trước (vd. giá < $5, dưới percentile 20 vốn hóa NYSE). Báo kết quả có và không có microcap (Hou–Xue–Zhang 2020: nhiều anomaly chết khi bỏ microcap).
- [ ] Snapshot dữ liệu có hash; pipeline chạy lại cho ra cùng hash.

## B. Tín hiệu
- [ ] Chuẩn hóa cắt ngang theo từng ngày/tháng: winsorize (đăng ký mức, vd. 1%/99%) → rank → map về [-0.5, 0.5] hoặc z-score. Không dùng thống kê toàn mẫu.
- [ ] Test leakage: thay đổi dữ liệu sau ngày t → giá trị tín hiệu tại ≤ t không đổi (pytest + hypothesis).
- [ ] IC từng tín hiệu: Spearman IC trung bình, t-stat Newey–West, IC IR, hit rate, IC theo năm, IC trước/sau ngày công bố paper (McLean–Pontiff 2016).
- [ ] Ngưỡng ý nghĩa: |t| > 3 cho tín hiệu mới (Harvey–Liu–Zhu 2016), không phải 2.
- [ ] Ma trận tương quan giữa tín hiệu; nhận diện cụm trùng nhau.

## C. Kết hợp & CV
- [ ] Walk-forward (expanding hoặc rolling, đăng ký trước), **purge** các quan sát có cửa sổ nhãn chồng với tập test, **embargo** ≥ độ dài nhãn (López de Prado, AFML ch.7).
- [ ] Hyperparameter chỉ được chọn bên trong tập train của mỗi fold (nested), không chọn theo kết quả test.
- [ ] So sánh 3 cách: equal-weight (baseline bắt buộc), ridge, LightGBM. Model phức tạp phải thắng baseline **sau chi phí** mới được giữ.
- [ ] Mỗi lần chạy CV = 1 dòng trong `docs/research/trials.csv`.

## D. Rủi ro & danh mục
- [ ] Ràng buộc: dollar-neutral, beta-neutral, industry-neutral, exposure ≈ 0 với FF5 + UMD (ghi exposure thực tế sau tối ưu, không chỉ ràng buộc).
- [ ] Ma trận hiệp phương sai ước lượng chỉ bằng dữ liệu quá khứ (shrinkage Ledoit–Wolf hoặc factor model).
- [ ] Turnover penalty và giới hạn vị thế; báo turnover thực tế/tháng.
- [ ] Hồi quy lợi nhuận danh mục lên FF5 + UMD: alpha, t-stat, R². Nếu alpha biến mất → nói thẳng.

## E. Chi phí
- [ ] Spread: ước lượng từ dữ liệu (OSAP có tín hiệu bid-ask spread; hoặc Corwin–Schultz / Abdi–Ranaldo từ high-low).
- [ ] Impact: square-root law `η · σ_daily · sqrt(|Δ$| / ADV$)`, η đăng ký trước, có sensitivity η × {0.5, 1, 2}.
- [ ] Báo Sharpe gross / net ở nhiều mức AUM ($10M, $100M, $1B) → đường capacity.

## F. Đánh giá thống kê
- [ ] Sharpe kèm khoảng tin cậy (bootstrap theo block hoặc Lo 2002).
- [ ] **Probabilistic & Deflated Sharpe** (Bailey & López de Prado 2014): SR không annualize, skew γ3, kurtosis γ4, T, N = số trial độc lập ước lượng từ `trials.csv` (cluster các trial tương quan), V[SR] = phương sai SR giữa các trial.
  `SR0 = sqrt(V) · ((1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e)))`, γ ≈ 0.5772;
  `DSR = Φ( (SR̂ − SR0)·sqrt(T−1) / sqrt(1 − γ3·SR̂ + (γ4−1)/4·SR̂²) )`.
- [ ] Unit test DSR tái tạo ví dụ số trong paper gốc trước khi dùng.
- [ ] Drawdown tối đa, thời gian hồi phục, hiệu quả theo năm, theo chế độ thị trường (2008, 2020, 2022).

## G. Cổng holdout (Phase 7) — chỉ mở khi TẤT CẢ đúng
- [ ] Mọi mục A–F đạt trên tập phát triển.
- [ ] Cấu hình cuối cùng được freeze: commit hash ghi vào `holdout-log.md` **trước** khi chạy.
- [ ] Người học viết dự đoán trước (Sharpe net kỳ vọng và khoảng) vào `holdout-log.md`.
- [ ] Chạy 1 lần. Kết quả ghi nguyên văn, kể cả tệ. Không tinh chỉnh rồi chạy lại; nếu chạy lại → README ghi "holdout đã bị dùng 2 lần" và DSR tính với N tăng.
