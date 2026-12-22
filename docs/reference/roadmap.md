# Roadmap QuantLab — 26 tuần (bắt đầu 2026-12-22)

Nhịp gợi ý: ~15–20 giờ/tuần cho project + ~5 giờ/tuần track phỏng vấn (song song, mục T).
Mỗi bước có **Acceptance** (điều kiện qua bước) và **Bằng chứng** (file/test chứng minh). Không qua acceptance → không sang bước sau.

---

## Phase 0 — Nền móng (tuần 1–2)

**0.1 Quyết định dữ liệu — CHỐT: hoàn toàn miễn phí** (D1, D1b, D2, D5b, D5c, D13, D14)
- Universe S&P 500 point-in-time (GitHub) · giá Tiingo free · fundamentals SEC EDGAR companyfacts · SIC EDGAR · FF5+UMD Ken French · OSAP long-short returns.
- Đăng ký tài khoản Tiingo free, đọc điều khoản (được dùng cho nghiên cứu cá nhân, không phân phối lại dữ liệu thô). SEC yêu cầu header `User-Agent` có tên + email liên hệ và giới hạn tốc độ request — dùng email của chính bạn, đặt qua biến môi trường, không commit.
- Repo public **không chứa dữ liệu thô** — chỉ code + kết quả tổng hợp.
- Acceptance: D1 chốt (đã xong 2026-12-22); tài khoản Tiingo + `.env` mẫu (`.env.example`) có trong repo.

**0.2 Môi trường**: Python 3.12, `uv`, polars, duckdb, pyarrow, numpy/scipy/statsmodels, scikit-learn, lightgbm, cvxpy, pytest + hypothesis, ruff. `git init`, repo public trên GitHub, CI chạy `pytest` + `ruff`.
- Acceptance: `uv run pytest` xanh trên CI với 1 test rỗng; `.gitignore` loại `data/`.

**0.3 Toán ôn lại (song song)**: hồi quy OLS & ridge dạng ma trận, Spearman rank, Newey–West, Sharpe ratio và sai số chuẩn của nó (Lo 2002), QP lồi.
- Bằng chứng: notebook `notebooks/00_math_refresh.ipynb` tự viết ridge closed-form = sklearn đến 1e-8.

## Phase 1 — Data pipeline miễn phí (tuần 2–5, thêm 1 tuần vì tự ghép)

Lưu ý lịch: Phase 1 và 2 mỗi phase dài thêm 1 tuần → các phase sau dịch +2 tuần; bù bằng cách rút dự án phụ 2 còn 2 tuần.

1. **Universe**: tải danh sách thành phần S&P 500 lịch sử (fja05680/sp500), đối chiếu chéo với hanshof/sp500_constituents; mọi chỗ lệch ghi vào `data_issues.csv`. Xuất bảng `membership(ticker, start, end)`.
2. **Security master (D14)**: ghép ticker-theo-thời-gian ↔ Tiingo permaTicker ↔ CIK. Tự động trước (SEC company_tickers.json, tên công ty, Tiingo meta), ghép tay phần còn lại, mỗi dòng có cột `source`.
3. **Giá**: Tiingo EOD (adjusted close, OHLCV) cho mọi mã trong membership, tải dần theo giới hạn free, cache Parquet, có resume khi bị ngắt. Lọc dòng "đóng băng" (giá không đổi + volume 0 sau ngày hủy niêm yết). Đối chiếu ngẫu nhiên 50 mã còn sống với yfinance/Stooq: chênh lệch return ngày > 1e-4 → ghi lại.
4. **Fundamentals**: SEC companyfacts bulk zip → bảng dài `(cik, concept, value, period_end, form, filed, accession)`. Point-in-time = dùng `filed` + trễ 1 ngày giao dịch; nếu có nhiều bản cho cùng kỳ, tại ngày t lấy bản `filed` gần nhất ≤ t (giữ cả bản restate sau này, nhưng chỉ "nhìn thấy" từ ngày nó được nộp). **Không dùng API `frames`** (nó lấy bản nộp mới nhất → look-ahead). Chuẩn hóa vài chục concept us-gaap cần cho tín hiệu (có bảng alias vì công ty dùng tên concept khác nhau).
5. **Factor & đối chứng**: FF5 + UMD daily/monthly; OSAP long-short monthly returns + file mô tả predictor.
6. Lưu Parquet + MANIFEST hash.

**Metric chất lượng dữ liệu (số thật, đưa vào README):** % member-tháng có giá · % member-tháng có fundamentals (sau 2010) · % mã ghép được CIK · số mã đã hủy niêm yết có giá / tổng số mã đã hủy niêm yết · tỷ lệ chênh giá khi đối chiếu. Đăng ký trước ngưỡng tối thiểu (vd. ≥ 95% member-tháng có giá); dưới ngưỡng → phân tích nhóm bị thiếu có lệch không (thiếu toàn mã chết = survivorship).
- Lưu Parquet phân vùng theo năm; schema cố định; `data/snapshots/<date>/MANIFEST.json` chứa hash từng file.
- **Chốt holdout ngay khi biết ngày cuối dữ liệu** (D5), trước khi tính bất kỳ return nào: 3 năm cuối. Pipeline đặt holdout ở thư mục riêng; loader mặc định từ chối đọc nó (cần cờ `--unseal-holdout`).
- Acceptance: chạy lại pipeline → cùng hash; test: không trùng (permno, date); số cổ phiếu/tháng hợp lý so với tài liệu CRSP; loader ném lỗi khi chạm holdout.
- Đọc: tài liệu OSAP (Chen–Zimmermann 2022), CRSP data guide phần delisting.

## Phase 2 — Tự xây tín hiệu & IC (tuần 6–9)

- **Tự xây** từng tín hiệu theo định nghĩa trong file mô tả OSAP (và code trên GitHub OpenSourceAP/CrossSection). Hai tầng (D2): tín hiệu giá cho 1997+, tín hiệu fundamentals cho ~2010+. Bỏ tín hiệu cần IBES/13F/dữ liệu riêng của CRSP. Universe large cap → kỳ vọng IC thấp hơn paper; dự đoán trước mức thấp hơn bao nhiêu và vì sao.
- **Kiểm định tái tạo**: với mỗi tín hiệu, tạo long-short decile/quintile theo đúng quy ước OSAP và so với chuỗi long-short return của OSAP trên giai đoạn chồng nhau: tương quan theo tháng, chênh lệch mean, t-stat. Đăng ký trước ngưỡng "tái tạo đạt" (vd. tương quan ≥ 0.7). Không đạt → ghi lý do (khác universe, khác định nghĩa, lỗi), không âm thầm bỏ.
- **Pre-register** 20–30 tín hiệu trong `docs/research/preregistration.md` **trước khi** tính IC: phủ các họ value, momentum, reversal, profitability, investment, accruals, issuance, liquidity, risk (low vol/beta), analyst. Lý do chọn mỗi cái + năm công bố paper. Không chọn theo IC của OSAP báo cáo (đó là chọn theo kết quả trong mẫu) — hoặc chọn rồi ghi rõ bias này.
- Chuẩn hóa cắt ngang theo kỳ: winsorize 1/99 → rank → [-0.5, 0.5]; xử lý thiếu dữ liệu (đăng ký trước: điền 0 sau rank = trung vị).
- IC report từng tín hiệu: mean IC, Newey–West t, IC IR, IC theo năm, **trước vs sau năm công bố**, có/không microcap, decay theo horizon 1/3/6/12 tháng, tương quan giữa tín hiệu.
- Acceptance: test leakage (hypothesis) pass; mutation test (chèn `shift(-1)`) làm test fail; bảng IC sinh tự động vào `results/`.
- Đọc: McLean–Pontiff 2016; Harvey–Liu–Zhu 2016; Hou–Xue–Zhang 2020; Grinold–Kahn ch.6, 10, 14 (Fundamental Law: IR ≈ IC·√breadth).

## Phase 3 — Kết hợp với purged walk-forward CV (tuần 8–10)

- Nhãn: return tháng t+1 (cắt ngang, đã trừ trung bình hoặc rank). Đăng ký trước.
- CV: walk-forward expanding, test mỗi năm; purge + embargo; hyperparameter nested trong train.
- 3 model: equal-weight (baseline), ridge (tự viết closed-form + so sklearn), LightGBM (giới hạn độ sâu, early stopping trên validation trong train).
- So sánh OOS: IC, long-short decile spread, Sharpe gross, ổn định theo năm, feature importance (permutation/SHAP) và ý nghĩa kinh tế.
- Acceptance: test purge (không chỉ số train nào có label window chồng test); mỗi lần chạy có dòng `trials.csv`; model chỉ được giữ nếu thắng baseline OOS.
- Đọc: López de Prado AFML ch.7 (CV), ch.8 (feature importance); Gu–Kelly–Xiu 2020 (phần setup).

## Phase 4 — Rủi ro (tuần 11–12)

- Beta từng cổ phiếu (rolling 252 ngày, shrink về 1 kiểu Vasicek), exposure FF5 + UMD (rolling time-series), ngành (SIC → Fama–French 49 hoặc 12 ngành).
- Hai cách trung lập: (a) hồi quy cắt ngang alpha lên exposure rồi lấy phần dư; (b) ràng buộc trong optimizer (Phase 5). So sánh.
- Covariance: Ledoit–Wolf shrinkage hoặc factor model (exposure × cov factor + specific var).
- Acceptance: exposure thực tế của danh mục ≈ 0 (bảng + đồ thị theo thời gian); hồi quy return lên FF5+UMD báo alpha, t, R².
- Đọc: Paleologo *Advanced Portfolio Management* (risk model, neutralization); Isichenko *Quantitative Portfolio Management* ch. risk.

## Phase 5 — Tối ưu danh mục bằng CVXPY (tuần 13–14)

- `max α'w − λ·w'Σw − κ·‖w − w_prev‖₁ − cost(w − w_prev)` với ràng buộc: Σw = 0, β'w = 0, ngành = 0, |w_i| ≤ cap, gross ≤ 2 (leverage).
- Sweep λ, κ **chỉ trên tập phát triển**, ghi mỗi điểm vào `trials.csv`.
- Acceptance: test optimizer trên bài toán nhỏ có nghiệm giải tích; kiểm tra ràng buộc thỏa đến 1e-6; solver status luôn được log.
- Đọc: Boyd & Vandenberghe ch.4 (đủ để hiểu QP), tài liệu CVXPY về DPP/Parameter để chạy nhanh.

## Phase 6 — Chi phí (tuần 15)

- Spread: tín hiệu bid-ask spread trong OSAP hoặc ước lượng high-low (Corwin–Schultz 2012 / Abdi–Ranaldo 2017).
- Impact square-root: `η·σ·sqrt(Δ$/ADV$)`; sensitivity η × {0.5, 1, 2}; AUM {$10M, $100M, $1B} → capacity curve.
- Đưa chi phí vào optimizer (không chỉ trừ sau).
- Acceptance: bảng Sharpe gross/net × AUM; turnover; phân rã chi phí spread vs impact.
- Đọc: Frazzini–Israel–Moskowitz 2018 "Trading Costs"; Novy-Marx–Velikov 2016.

## Phase 7 — Đánh giá & holdout (tuần 16–17)

- Trên tập phát triển: Sharpe + CI bootstrap, PSR, **DSR** với N từ `trials.csv` (cluster trial tương quan), drawdown, theo regime.
- Mở cổng holdout theo `validation-protocol.md` mục G: freeze commit → viết dự đoán → chạy 1 lần → ghi nguyên văn.
- Acceptance: unit test DSR tái tạo ví dụ số trong Bailey & López de Prado 2014; `holdout-log.md` có commit, dự đoán, kết quả, nhận xét.
- Đọc: Bailey & López de Prado 2014 (DSR); Bailey et al. 2017 "Probability of Backtest Overfitting".

## Phase 8 — Báo cáo nghiên cứu (tuần 18)

- `README.md` dạng paper ngắn (tiếng Anh): Abstract · Hypothesis · Data (+ hạn chế) · Methodology · Results (dev vs holdout, gross vs net, DSR, capacity) · What didn't work · Limitations · Reproduce (1 lệnh).
- Mọi số sinh tự động. Có mục "What I'd do with more data/time".
- Acceptance: một người lạ clone + chạy `make all` (với dữ liệu của họ) ra cùng bảng; `senior-quant-reviewer` không còn BLOCKER; 1 phiên `quant-interviewer repo` ≥ 4/5.

---

## Dự án phụ (tuần 19–26) — khuyến nghị

**Chọn 1 (bắt buộc): Việt Nam — momentum & reversal trên HOSE** (tuần 19–22)
- Vì sao: ít người làm, bạn có lợi thế hiểu thị trường; tái sử dụng toàn bộ pipeline Phase 1–7 → chứng minh pipeline tổng quát.
- Đặc thù phải xử lý (đây chính là điểm ăn tiền): biên độ ±7% HOSE (giá chạm trần/sàn là giá bị kiểm duyệt → reversal giả), thanh khoản thấp (lọc theo giá trị giao dịch), lô 100, T+2, gần như không bán khống cổ phiếu cơ sở → báo cả long-only vs VN-Index và long-short lý thuyết; room ngoại; cổ phiếu hủy niêm yết/chuyển sàn (survivorship). Kiểm tra lại quy định hiện hành trước khi viết.
- Dữ liệu: `vnstock` (giấy phép phi thương mại — ghi trong README; API đổi giữa các bản, ghim version).

**Chọn 2 (đã chốt vì không có WRDS): Avellaneda–Lee 2010** (tuần 25–26, rút gọn; dùng lại giá Tiingo đã tải + ETF ngành từ Tiingo)
- Tùy chọn kiểm chứng độc lập: chạy lại chiến lược chính (bản đơn giản) trên QuantConnect (dữ liệu survivorship-free, miễn phí trong LEAN) và so kết quả với pipeline tự xây.
- Stat-arb trên phần dư PCA/ETF, tín hiệu s-score từ quá trình Ornstein–Uhlenbeck, chỉ cần giá ngày Sharadar. Bảng *paper / ours / chênh lệch* cho giai đoạn chồng nhau, rồi kéo dài ra sau năm công bố để đo alpha decay.
- GKX để dành nếu sau này có WRDS.
- Quantum ML: ưu tiên thấp nhất. Với nhà tuyển dụng quant nó là tín hiệu yếu trừ khi báo cáo cực trung thực (thường là cổ điển thắng). Chỉ làm nếu dư thời gian, quy mô 1 tuần.

---

## Track T — Thành quant mạnh (song song suốt 26 tuần)

| Mảng | Tài liệu | Mục tiêu đo được (ghi `interview-log.md`) |
|---|---|---|
| Xác suất / brainteaser | Zhou *A Practical Guide to Quantitative Finance Interviews* (Green Book); Mosteller *Fifty Challenging Problems in Probability*; Crack *Heard on the Street* | ≥ 5 bài/tuần, ghi số đúng lần đầu |
| Thống kê / ML | Hastie–Tibshirani–Friedman *ESL* ch.3, 7, 10; Wasserman *All of Statistics* | Giải thích được bias-variance, CV chuỗi thời gian, multiple testing không vấp |
| Định lượng đầu tư | Grinold–Kahn *Active Portfolio Management*; López de Prado *Advanced Financial Machine Learning*; Isichenko *Quantitative Portfolio Management*; Paleologo *Advanced Portfolio Management* | 1 chương/2 tuần, tóm tắt 1 trang trong `docs/notes/` |
| Tính nhẩm | Zetamac (cài đặt mặc định) | Ghi điểm mỗi tuần, tăng đều |
| Code | Python (numpy/polars nhanh, vector hóa), LeetCode medium; C++ cơ bản nếu nhắm QD/trader | 3 bài/tuần |
| Thực chiến | WorldQuant BRAIN (đang làm), Jane Street puzzle hàng tháng, Kaggle (cuộc thi tài chính khi có) | Giữ log kết quả thật |
| Phỏng vấn thử | agent `quant-interviewer` | 1 phiên/tuần; điểm TB tăng theo thời gian |

Lợi thế sẵn có của bạn: đã xây sàn khớp lệnh (Ledgerline/stock_trading) → hiểu microstructure, order book, chi phí thực thi. Nhắc điều này trong README phần chi phí và khi phỏng vấn.
