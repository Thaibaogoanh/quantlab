# Status

**Phase hiện tại:** 1 — Data pipeline · **Bước:** 1.2 Security master + 1.3 giá Tiingo — **chờ người học tạo `.env`** (TIINGO_API_KEY, SEC_USER_AGENT)
**Chế độ làm việc:** Claude code, người học trả lời câu hỏi kiểm tra mỗi bước (`.claude/rules/mentor-mode.md`, 2026-12-22).

## Kết quả mới nhất (số thật, từ `results/data_quality/*.json`, commit `2a332d8`, `git_dirty=false`)
- Universe S&P 500 (fja05680 @ `f4ded53`): 764 snapshot, 1996-01-02 → 2026-12-04; 1.338 ticker khác nhau, 1.419 khoảng thành viên; mỗi snapshot 498–507 mã (trung vị 500), 0 snapshot ngoài [495, 510]; 371 tháng, 499–506 mã/tháng.
- 80 ticker có > 1 khoảng (rời rồi quay lại); 49 ticker có > 1 tên công ty (gồm cả ticker bị tái sử dụng như AAL và đổi tên cùng công ty → cận trên).
- Đối chiếu với file `Ticker Intervals` do repo nguồn công bố: **1.419/1.419 khoảng khớp chính xác** (cùng quy ước nửa mở) — `universe_interval_diffs.csv` rỗng.
- FF5 + UMD: daily 1963-07-01 → 2026-10-30 (15.940 dòng), monthly 1963-07 → 2026-10 (760 dòng), 0 giá trị thiếu.

## Câu hỏi kiểm tra đang chờ người học trả lời
1. Vì sao khoảng thành viên là nửa mở `[start, end)`? Mutation `end > day` → `end >= day` làm fail đúng 2 test nào, vì sao?
2. Trick "gaps and islands" `idx − rank` hoạt động thế nào với ticker có mặt ở snapshot 0, 1, 2, 5, 6?
3. Một công ty vào S&P 500 tháng 6/2015 sau khi giá tăng mạnh. Đưa nó vào universe từ 2014 làm momentum bị thổi phồng hay kéo xuống?

## Xong
- 2026-12-22 — Khung repo, luật agent, roadmap, stack decisions, sổ trial, holdout log, preregistration, README khung.
- 2026-12-22 — Dữ liệu 100% miễn phí (D1, D1b, D13, D14).
- 2026-12-22 — 0.2 Môi trường: uv 0.14 + CPython 3.12.16; lock đầy đủ; CI GitHub Actions xanh. Repo: https://github.com/Thaibaogoanh/quantlab
- 2026-12-22 — 1.1 Universe point-in-time (`data/universe.py`), tải dữ liệu có manifest sha256 (`data/fetch.py`), FF5+UMD (`data/french.py`), provenance cho mọi results (`report/provenance.py`), build `python -m quantlab.data.build_universe`.

## Đang làm / tiếp theo
- **Cần người học:** đăng ký Tiingo free → điền `TIINGO_API_KEY`; điền `SEC_USER_AGENT="Tên email"` (SEC bắt buộc) vào `.env` (không commit).
- 1.2 Security master: ticker-theo-thời-gian ↔ Tiingo permaTicker ↔ SEC CIK.
- 1.3 Giá Tiingo cho 1.338 ticker (tải dần theo giới hạn free, resume được).
- 1.4 SEC companyfacts bulk → fundamentals point-in-time.
- Lưu ý: file Ken French không có URL theo phiên bản (cập nhật hàng tháng) → bản đã tải là bất biến trong `data/raw/`, hash nằm trong MANIFEST; tải lại sẽ ra hash khác = snapshot mới.
- Hạn chế cần ghi README: danh sách S&P 500 của fja05680 được dựng từ nguồn công khai (Wikipedia + sửa tay), không phải dữ liệu chính thức của S&P.

## Test list
| Test | Chứng minh | Trạng thái |
|---|---|---|
| `test_smoke` | package import được | ✅ |
| `test_universe` × 6 (nửa mở, tái gia nhập, trước snapshot đầu → lỗi, monthly = members_at, 2 property không look-ahead) | universe point-in-time đúng | ✅ (mutation `end>=day` bị bắt) |
| `test_french` × 2 (chỉ block đầu, % → thập phân, -99.99 → null, ngày cuối tháng) | parse factor đúng | ✅ |
| đối chiếu khoảng với file nguồn công bố | universe đúng trên dữ liệu thật | ✅ 1.419/1.419 |
| manifest sha256 + verify | tái lập dữ liệu | ✅ có hàm, chưa có test tự động |
| loader từ chối holdout | niêm phong holdout | chưa có |
| ticker không map 2 công ty cùng ngày | ghép đúng khi ticker tái sử dụng | chưa có |
| fundamentals tại t chỉ có bản `filed` < t | point-in-time thật | chưa có |
| tải giá resume được, không tải trùng | tôn trọng giới hạn free | chưa có |
| metric phủ dữ liệu ≥ ngưỡng đăng ký trước | dữ liệu đủ tin | chưa có |
| tín hiệu tự xây ~ OSAP long-short | tái tạo đúng định nghĩa | chưa có |
| future-perturbation không đổi tín hiệu quá khứ | không look-ahead | chưa có |
| purge: không label window train nào chồng test | CV sạch | chưa có |
| ridge tay = sklearn (1e-8) | hiểu toán | chưa có |
| optimizer thỏa ràng buộc 1e-6 | danh mục trung lập | chưa có |
| DSR tái tạo ví dụ paper | thống kê đúng | chưa có |

## Changelog
- 2026-12-22 — Khởi tạo QuantLab; dữ liệu 100% miễn phí; repo public + CI.
- 2026-12-22 — Đổi chế độ: Claude code, người học trả lời câu hỏi kiểm tra.
- 2026-12-22 — 1.1 Universe + FF5/UMD + manifest + provenance; số thật trong `results/data_quality/`.
