# Status

**Chế độ:** Claude code toàn bộ; người học trả lời [`questions.md`](questions.md) (27 câu + 2 quyết định).
**Phase:** code Phase 1–7 **xong và có test**; chạy trên dữ liệu thật mới tới bước 1.2 (độ phủ giá).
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
| Tên tín hiệu khớp OSAP SignalDoc (release 2026.10) | 24/24; dấu khớp 22/24 — `beta_252` (ta −1 BAB, OSAP +1) và `sgr` (OSAP: Placebo, không dấu) là khác biệt có chủ đích | `osap_names.json` @ `3a63776` |

## Đã code (test trong ngoặc)
- Phase 1 dữ liệu: universe PIT (6), fetch + manifest idempotent (1), Ken French (2), Tiingo client có budget + resume + lọc dòng đóng băng, security master + nối đổi ticker + quy tắc năm bắt đầu (9), SEC EDGAR point-in-time + restatement + ghép CIK (8), OSAP: tải + đối chiếu dấu + năm công bố từ SignalDoc (2), panel tháng + delisting (trong test_signals).
- Phase 2 tín hiệu: 24 tín hiệu (11 giá, 13 fundamentals), chuẩn hóa theo ngày, IC + Newey–West + decile + trước/sau công bố (7 + 3).
- Phase 3 CV: walk-forward purge + embargo (property 200 ca), ridge = sklearn, LightGBM, validation lồng, mutation test purge (8).
- Phase 4–6: beta FF5+UMD, FF12 từ file SIC chính thức, neutralize, Ledoit–Wolf, CVXPY (nghiệm giải tích + ràng buộc 1e-6), Corwin–Schultz, impact căn bậc hai (16).
- Phase 7: Sharpe CI block bootstrap (kiểm tỷ lệ bao phủ), PSR, DSR (E[max SR] kiểm bằng Monte Carlo), N hiệu dụng, FF alpha; backtest engine có trọng số trôi + chi phí mã bị loại (3); e2e trên thị trường giả lập (1); niêm phong holdout (4).
- Pipeline CLI 11 stage; stage nghiên cứu bắt buộc `--prediction` và ghi `trials.csv`; stage holdout có 4 lớp khóa; `report` sinh README.
- **Tổng: 69 test pass, ruff sạch.**

## Bug test đã bắt được (ghi lại vì là bằng chứng quy trình)
1. Panel: lọc "có giao dịch tuần cuối" trước khi tính nhãn làm mất return tháng hủy niêm yết (+4,5% bị thay bằng −30%). Sửa: nhãn trước, lọc sau.
2. Test bootstrap kiểm 1 mẫu — sai về thống kê (CI 95% trượt 5% số lần). Sửa thành test tỷ lệ bao phủ.
3. `.gitignore` `data/` nuốt `src/quantlab/data/`; JSON ghi CRLF trên Windows; manifest đổi timestamp mỗi lần chạy làm provenance "dirty" (sửa thêm: `git_dirty` bỏ qua đường dẫn output).
4. Năm công bố gõ tay sai (OperProf ghi 2015, đúng là 2006) → lấy từ SignalDoc.

## Tiếp theo (theo thứ tự)
1. Người học: tạo `.env`; trả lời Q-D1 (mẫu từ 2011) và Q-D2 (ghi chú AI trong README).
2. `master` (lại, để ghép CIK) → `prices` (tải dần 1 tới vài ngày theo giới hạn free) → `edgar` → `panel`.
3. ~~`osap`~~ xong (24/24). Sau `ic`: bảng tái tạo ours vs OSAP LS (corr, mean) vào README.
4. Người học ghi dự đoán → `ic` → `cv` → `backtest` → review bằng `senior-quant-reviewer`.
5. Freeze + dự đoán → `holdout` (1 lần) → `report`.
6. Dự án phụ: HOSE (vnstock), Avellaneda–Lee.

## Changelog
- 2026-12-22 — Khởi tạo; dữ liệu 100% miễn phí; repo public + CI.
- 2026-12-22 — Universe PIT + FF; chuyển chế độ Claude code.
- 2026-12-22 — Chốt holdout 2024-01-01 trước khi tải giá; code toàn bộ Phase 1–7 + pipeline; đo độ phủ giá thật; quy tắc mẫu chính ≥ 85% → 2011; preregistration 24 tín hiệu; README dạng báo cáo; 27 câu hỏi kiểm tra.
- 2026-12-22 — OSAP: 24/24 tên khớp; so sánh tái tạo nhân `Sign` OSAP; năm công bố từ SignalDoc; `sgr` = đối chứng âm; provenance bỏ qua output khi xét dirty.
