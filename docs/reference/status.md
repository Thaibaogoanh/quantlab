# Status

**Chế độ:** Claude code toàn bộ; người học trả lời [`questions.md`](questions.md) (27 câu + 2 quyết định).
**Phase:** code Phase 1–7 **xong và có test**; dữ liệu thật: universe, FF, độ phủ giá, OSAP + **nghiên cứu A0 có số thật**.
**Đang chặn:** `.env` (TIINGO_API_KEY, SEC_USER_AGENT) để chạy `prices` / `edgar`. (OSAP đã tải được, không cần VPN nữa.)

## Số thật đã có (results/data_quality/*.json, `git_dirty=false`)
| Metric | Giá trị | Nguồn |
|---|---|---|
| Universe S&P 500 PIT | 1996-01-02 → 2026-12-04; 764 snapshot; 1.338 ticker; 1.419 spell; 498–507 mã/snapshot | `universe.json` @ `2a332d8` |
| Đối chiếu với file khoảng của repo nguồn | 1.419/1.419 khớp | `universe.json` |
| FF5 + UMD | daily 1963-07-01 → 2026-10-30, monthly → 2026-10, 0 thiếu | `factors.json` |
| Spell có giá Tiingo free | 891 covered (35 nhờ nối đổi ticker), 262 missing, 265 starts_late, 1 ends_early | `coverage.json` @ `7e57ef2` |
| Độ phủ member-month | 78,8% (77,1% trước khi nối đổi ticker); 43,6% (1996) → 64,9% (2005) → 90,7% (2015) → 98,8% (2024) | `coverage.json` |
| Năm bắt đầu mẫu chính (quy tắc ≥ 85%) | **2011** | `coverage.json` |
| **A0** suy giảm sau công bố b_post (đăng ký trước) | op −18% (t −1,00) · large −9% (t −0,31) | `osap/a0_study.json` @ `1d6325d` |
| A0 b_post, in-sample = mẫu gốc của paper (sensitivity) | op −38% (t −2,42) · large −27% (t −1,00); McLean–Pontiff báo −58% | như trên |
| A0 large/op trung bình LS 2011–2023 | trung vị 68%, gộp 71% | như trên |
| A0 tổ hợp thời gian thực **large × EW 2011–2023 (metric chính)** | SR năm 0,69, CI95 [0,13; 1,26], DSR 0,997 (N hiệu dụng 1,13), alpha FF5+UMD 0,23%/tháng (t 3,60), MDD −9,8% — **gross, chưa trừ chi phí** | như trên |
| A0 cùng tổ hợp 1964–2023 | SR 0,65, alpha FF5+UMD 0,00% (t 0,03) | như trên |
| A0 số anomaly độc lập hiệu dụng (2011–2023) | 5,1 (large) / 5,3 (op) trên 23; cặp sát nhất Illiquidity–Size 0,94 | như trên |
| Tên tín hiệu khớp OSAP SignalDoc (release 2026.10) | 24/24; dấu khớp 22/24 — `beta_252` (ta −1 BAB, OSAP +1) và `sgr` (OSAP: Placebo, không dấu) là khác biệt có chủ đích | `osap_names.json` @ `3a63776` |

## Dự án phụ HOSE (`results/vn/study.json` @ `a2419a3`, dev 2014-01 → 2023-10, 118 tháng)
| Metric | Giá trị |
|---|---|
| Dữ liệu | 1.975 mã (HOSE/HNX/UPCoM, gồm mã hủy), 1.873 có giá trước 2024; 488 mã từng ở HOSE, 94 mã rời HOSE; universe 158 (2014) → 306 (2021) mã |
| Kiểm dữ liệu | 82% bước điều chỉnh khớp mức cắt giá tham chiếu (cổ tức tiền mặt có trong `adClose`); 761/964.618 phiên HOSE có return vượt ±7,5% |
| Phiên thực thi chạm trần / sàn | 3,6% / 2,5% số mã-tháng trong universe |
| IC (t NW) | `mom_12_1` 0,047 (2,07) · `mom_6_1` 0,052 (2,40) · `strev_1` −0,026 (−1,89) · `wrev_5` −0,024 (−2,16) |
| Quintile `strev_1` (return tháng sau) | Q1 (vừa tăng mạnh) 1,37% · Q5 (vừa giảm mạnh) −0,11% → **tiếp diễn, không đảo chiều** |
| **Metric chính** `strev_1` long-only, active net | Sharpe **−2,63**, CI95 [−3,74; −1,84] — gross −1,51; chi phí 0,88%/tháng, turnover 72% |
| `mom_12_1` long-only, active | gross Sharpe 0,37 (khớp hết) → 0,20 (có trần/sàn) → net **−0,19** |
| Chi phí của biên độ ±7% với momentum | ≈ 0,16%/tháng gross (mã thắng nhất chạm trần, lệnh mua không khớp) |

Dự đoán (prior Claude, ghi trước) vs kết quả: **0/4 trúng** — IC reversal dương (trượt: âm), IC momentum ≈ 0 (trượt: 0,047), Sharpe active reversal ∈ [−0,3; 0,6] (trượt: −2,63), trần/sàn giảm return `wrev_5` > 20% (trượt: ~10%).
Đọc kết quả: thị trường nhỏ lẻ, biên độ giá → giá điều chỉnh chậm (price-limit delay) → tiếp diễn ở 1 tháng; reversal kiểu Mỹ thua nặng. Momentum có IC thật nhưng **không sống sót qua chi phí + biên độ** ở dạng long-only. Lần chạy 1 và 2 cho số active giống hệt (sửa cửa sổ chỉ ảnh hưởng chuỗi tuyệt đối); trial 13–24 = lần chạy 2.

### HOSE giai đoạn 2 — khám phá (`results/vn/phase2.json` @ `8ddacc8`)
| Biến thể (active Sharpe net) | 10 tỷ | 100 tỷ | 1.000 tỷ VND | gross | turnover |
|---|---|---|---|---|---|
| `mom_6_1` K6 (ứng viên holdout) | −0,47 | −0,78 | −1,66 | −0,05 | 16% |
| `mom_12_1` K6 | −0,67 | −0,93 | −1,66 | −0,33 | 13% |
| `mom_6_1` K1 | −0,61 | −1,59 | −4,26 | 0,27 | 37% |
| `cont_1` K1 | −1,99 | −3,96 | −7,82 | −0,01 | 73% |
- **Không biến thể nào dương sau chi phí, kể cả ở 10 tỷ VND (~400 nghìn USD).** DSR ứng viên ≈ 0 → dev không ủng hộ.
- Tiếp diễn 1 tháng: quintile lý thuyết +0,39%/tháng so với universe, nhưng long-only có xử lý trần/sàn ≈ 0 gross → **phần "tiếp diễn" nằm ở mã chạm trần, không mua được**.
- Giữ lâu (K=6) giảm turnover 28% → 13% nhưng làm mất phần gross: momentum VN là hiện tượng ngắn.
- IC momentum dương 2014–2019, âm 2020 và 2022–2023 (thời kỳ nhà đầu tư cá nhân bùng nổ).
- Dự đoán Claude giai đoạn 2: 1/5 trúng (chỉ "mọi biến thể âm ở 1.000 tỷ").
- Holdout HOSE: stage `vn-holdout` có khóa; **chờ người học ghi dự đoán** vào `holdout-log.md` (mục HOSE).

## A0: dự đoán (prior của Claude, ghi trước) vs kết quả
| Dự đoán | Kết quả | |
|---|---|---|
| b_post ∈ [−70%, −30%] | −18% / −9% (đăng ký); −38% / −27% (mẫu paper) | **Trượt** với định nghĩa đã đăng ký |
| large/op ∈ [30%, 60%] | 68% | **Trượt** (large-cap giữ lại nhiều hơn dự đoán) |
| SR large × EW ∈ [0, 0,8] | 0,69 | Trúng |
| alpha FF5+UMD có \|t\| < 2 | t = 3,60 | **Trượt** |
| N hiệu dụng ∈ [5, 10] | 5,1 | Trúng |

Đọc kết quả (hoài nghi): (1) trên 60 năm, tổ hợp large-cap được FF5+UMD giải thích hết (alpha t = 0,03); alpha 2011–2023 có thể do chính HML/UMD hoạt động kém trong giai đoạn đó, chứ không phải bằng chứng có edge; (2) DSR ≈ 1 chỉ trừ cho 4 trial của mình, chưa trừ việc giới học thuật đã chọn ra 23 anomaly; (3) mọi Sharpe ở đây là gross. → Mốc thực tế cho mẫu chính S&P 500: Sharpe gross khoảng 0,5–0,7 là đã thuộc nhóm tốt; net sẽ thấp hơn.
Trial 5–8 trong `trials.csv` là lần chạy lại y hệt trial 1–4, với code tổ hợp không đổi (chạy lại để thêm sensitivity); N hiệu dụng không tăng vì chuỗi giống hệt nhau.

## Đã code (test trong ngoặc)
- Phase 1 dữ liệu: universe PIT (6), fetch + manifest idempotent (1), Ken French (2), Tiingo client có budget + resume + lọc dòng đóng băng, security master + nối đổi ticker + quy tắc năm bắt đầu (9), SEC EDGAR point-in-time + restatement + ghép CIK (8), OSAP: tải + đối chiếu dấu + năm công bố từ SignalDoc (2), panel tháng + delisting (trong test_signals).
- Phase 2 tín hiệu: 24 tín hiệu (11 giá, 13 fundamentals), chuẩn hóa theo ngày, IC + Newey–West + decile + trước/sau công bố (7 + 3).
- Phase 3 CV: walk-forward purge + embargo (property 200 ca), ridge = sklearn, LightGBM, validation lồng, mutation test purge (8).
- Phase 4–6: beta FF5+UMD, FF12 từ file SIC chính thức, neutralize, Ledoit–Wolf, CVXPY (nghiệm giải tích + ràng buộc 1e-6), Corwin–Schultz, impact căn bậc hai (16).
- Phase 7: Sharpe CI block bootstrap (kiểm tỷ lệ bao phủ), PSR, DSR (E[max SR] kiểm bằng Monte Carlo), N hiệu dụng, FF alpha; backtest engine có trọng số trôi + chi phí mã bị loại (3); e2e trên thị trường giả lập (1); niêm phong holdout (4).
- Nghiên cứu A0 (OSAP thật): giai đoạn paper, hồi quy gộp McLean–Pontiff, tổ hợp thời gian thực không leakage, tương quan + N hiệu dụng, bảng paper vs tái tạo, README tự sinh (8 + 1).
- Robustness (checklist E/F): drawdown + thời gian hồi phục, kết quả theo năm, khủng hoảng 2008 / 2011 / 2020 / 2022, sensitivity η × {0,5; 2} và delisting −30% / −100% ở AUM $100M, giữ nguyên dự báo (5 + 1).
- HOSE: client VNDIRECT (5), panel PIT + nhãn + hủy niêm yết + leakage (6), long-only có trần/sàn + chi phí VN (6).
- Avellaneda–Lee: OU, eigenportfolio, s-score, máy trạng thái, PnL ngày t+1, ma trận thành viên (7).
- HOSE giai đoạn 2: danh mục chồng lấp K tháng, impact căn bậc hai theo AUM, bảng theo năm/khủng hoảng, khóa holdout HOSE (5).
- Pipeline CLI 17 stage; stage nghiên cứu bắt buộc `--prediction` và ghi `trials.csv`; stage holdout có 4 lớp khóa; `report` sinh README.
- **Tổng: 116 test pass, ruff sạch.**

## Bug test đã bắt được (ghi lại vì là bằng chứng quy trình)
1. Panel: lọc "có giao dịch tuần cuối" trước khi tính nhãn làm mất return tháng hủy niêm yết (+4,5% bị thay bằng −30%). Sửa: nhãn trước, lọc sau.
2. Test bootstrap kiểm 1 mẫu — sai về thống kê (CI 95% trượt 5% số lần). Sửa thành test tỷ lệ bao phủ.
3. `.gitignore` `data/` nuốt `src/quantlab/data/`; JSON ghi CRLF trên Windows; manifest đổi timestamp mỗi lần chạy làm provenance "dirty" (sửa thêm: `git_dirty` bỏ qua đường dẫn output).
4. Năm công bố gõ tay sai (OperProf ghi 2015, đúng là 2006) → lấy từ SignalDoc.
5. Định nghĩa in-sample trong đăng ký A0 gộp cả năm ngoài mẫu paper (High52 có in-sample ≈ 0) → thêm sensitivity theo mẫu paper, ghi là "đã thấy kết quả".
6. HOSE: 2 tháng hình thành cuối có nhãn null do niêm phong → sửa cửa sổ dev về 2023-10; phép kiểm cổ tức đếm cả NaN.
7. Review: DSR mẫu chính lấy N từ toàn bộ sổ trial (gộp A0) → chỉ lấy phase của mẫu chính.

## Tiếp theo (theo thứ tự)
1. Người học: tạo `.env`; trả lời Q-D1 (mẫu từ 2011) và Q-D2 (ghi chú AI trong README).
2. `master` (lại, để ghép CIK) → `prices` (tải dần 1 tới vài ngày theo giới hạn free) → `edgar` → `panel`.
3. ~~`osap`~~ xong (24/24). Sau `ic`: bảng tái tạo ours vs OSAP LS (corr, mean) vào README.
4. Người học ghi dự đoán → `ic` → `cv` → `backtest` → review bằng `senior-quant-reviewer`.
5. Freeze + dự đoán → `holdout` (1 lần) → `report`.
6. ~~HOSE~~ giai đoạn 1 + 2 xong (số thật); holdout HOSE chờ dự đoán của bạn. Avellaneda–Lee: code xong, đã đối chiếu tham số với PDF paper (khớp, trừ hedge), chờ giá Tiingo → `statarb`. Value/size HOSE: dừng (D26, dữ liệu BCTC không point-in-time).
7. Người học: trả lời câu 28–32 (A0).

## Changelog
- 2026-12-22 — Khởi tạo; dữ liệu 100% miễn phí; repo public + CI.
- 2026-12-22 — Universe PIT + FF; chuyển chế độ Claude code.
- 2026-12-22 — Chốt holdout 2024-01-01 trước khi tải giá; code toàn bộ Phase 1–7 + pipeline; đo độ phủ giá thật; quy tắc mẫu chính ≥ 85% → 2011; preregistration 24 tín hiệu; README dạng báo cáo; 27 câu hỏi kiểm tra.
- 2026-12-22 — OSAP: 24/24 tên khớp; so sánh tái tạo nhân `Sign` OSAP; năm công bố từ SignalDoc; `sgr` = đối chứng âm; provenance bỏ qua output khi xét dirty.
- 2026-12-22 — Nghiên cứu A0 trên OSAP thật (đăng ký trước → chạy → sensitivity mẫu paper); README tự sinh bảng A0; 5 câu hỏi mới.
- 2026-12-22 — Robustness E/F cho stage backtest/holdout (η, delisting, theo năm, khủng hoảng, hồi phục drawdown).
- 2026-12-22 — HOSE: dữ liệu VNDIRECT (vnstock bị PyPI cách ly), đăng ký trước, kết quả thật (tiếp diễn thay vì đảo chiều); Avellaneda–Lee code + test, chờ giá.
- 2026-12-23 — HOSE giai đoạn 2 (khám phá, đăng ký trước): không biến thể nào sống qua chi phí; ứng viên holdout `mom_6_1|K6`; stage `vn-holdout` có khóa.
- 2026-12-23 — Review toàn repo (`docs/research/review-2026-12-23.md`): sửa 1 MAJOR (DSR mẫu chính gộp trial A0) + 1 MINOR (t IC ngoài mẫu → Newey–West); ghi 4 hạn chế MINOR.
- 2026-12-23 — A–L: điền cột paper (Sharpe 1.44 / 0.9 trích từ PDF bản 2009), tham số khớp, ghi khác biệt hedge SPY. Thăm dò BCTC VNDIRECT → không đủ point-in-time, không làm value/size HOSE (D26).
- 2026-12-23 — DSR: test tái tạo ví dụ số trong paper gốc (khớp 4 chữ số; checklist F); thêm `psr_from_moments`. 119 test.
- 2026-12-23 — `python -m quantlab.doctor`: checklist chỉ đọc (key, dữ liệu, kết quả, dự đoán holdout, câu hỏi chưa trả lời) + lệnh tiếp theo; không in giá trị bí mật. 124 test.
