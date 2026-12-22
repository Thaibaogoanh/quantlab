# Status

**Phase hiện tại:** 1 — Data pipeline · **Bước:** 1.1 Universe S&P 500 point-in-time (người học code)

## Bài đang làm: 1.1 Universe
- File: `src/quantlab/data/universe.py` (khung + đặc tả trong docstring) · Test: `tests/test_universe.py` (6 test, đang gắn `todo`).
- Cách làm: xóa dòng `pytestmark = pytest.mark.todo` → `uv run pytest tests/test_universe.py` → làm cho xanh.
- Trước khi code, ghi dự đoán: test property nào dễ fail nhất và vì sao?
- Hint 1 (chỉ đọc khi kẹt): biến snapshot thành bảng dài (date, ticker) bằng `str.split` + `explode`; một khoảng thành viên bắt đầu khi ticker xuất hiện mà ở snapshot trước không có.
- Hint 2: đánh số snapshot 0..n-1; với mỗi ticker, các số liên tiếp nhau = một khoảng (trick "số thứ tự − rank trong nhóm" để tìm đoạn liên tiếp); `end` = ngày của snapshot ngay sau đoạn.
- Hint 3: `members_at`/`monthly_universe` → `join_asof` (strategy="backward") của các ngày truy vấn vào danh sách ngày snapshot.
- Sau khi xanh: tải CSV thật từ GitHub fja05680/sp500 vào `data/raw/`, đếm số mã khác nhau + số mã/ngày (phải ≈ 500 — lệch thì ghi `data_issues.csv`), rồi nhờ `senior-quant-reviewer` review.

## Xong
- 2026-12-22 — Dựng khung repo: luật agent (CLAUDE.md, rules, 2 agent), roadmap 26 tuần, stack decisions, sổ trial, holdout log, preregistration template, README khung.
- 2026-12-22 — Không có WRDS → chọn phương án B: Sharadar + tự xây tín hiệu theo định nghĩa OSAP + đối chiếu với long-short return OSAP; dự án phụ 2 chốt Avellaneda–Lee (D1, D2, D5b, D5c, D12).

- 2026-12-22 — Người học chọn làm hoàn toàn miễn phí → D1 chốt: S&P 500 point-in-time + Tiingo free + SEC EDGAR companyfacts + Ken French + OSAP returns (D1b, D13, D14 mới; Sharadar loại).

- 2026-12-22 — 0.2 Môi trường: uv 0.14 (winget) + CPython 3.12.16 do uv quản lý; `pyproject.toml` + `uv.lock` (polars 2.2, duckdb 2.0, numpy 2.5, scikit-learn 1.10, lightgbm 4.7, cvxpy 1.10 + clarabel/osqp, statsmodels 0.15); package `src/quantlab/{data,signals,models,risk,portfolio,costs,evaluation,report}`; CI GitHub Actions (ruff + pytest); `git init -b main` (chưa commit); `.gitignore` sửa để `/data/**` không nuốt `src/quantlab/data/`. Đã kiểm: `ruff` sạch, smoke test pass, 6 test đề bài fail đúng vì `NotImplementedError`.

## Đang làm
- 1.1 Universe (người học). Song song: đăng ký Tiingo free, tạo `.env` từ `.env.example`.
- Repo public: https://github.com/Thaibaogoanh/quantlab — commit đầu `8f47895`, CI xanh (ruff + pytest) trên ubuntu.

## Test list (cập nhật khi viết code)
| Test | Chứng minh | Trạng thái |
|---|---|---|
| `test_smoke` | package import được | ✅ pass |
| `test_universe` × 6 (khoảng nửa mở, tái gia nhập, trước snapshot đầu, monthly = members_at, 2 property không look-ahead) | universe point-in-time đúng | 📝 đề đã viết, chờ code |
| pipeline hash ổn định | tái lập dữ liệu | chưa có |
| loader từ chối holdout | niêm phong holdout | chưa có |
| không trùng (permno, date) | dữ liệu sạch | chưa có |
| ticker không map 2 công ty cùng ngày | ghép đúng khi ticker tái sử dụng | chưa có |
| membership tại t chỉ chứa mã thuộc S&P 500 tại t | không look-ahead universe | chưa có |
| fundamentals tại t chỉ có bản `filed` < t | point-in-time thật | chưa có |
| tải giá resume được sau khi ngắt, không tải trùng | tôn trọng giới hạn free | chưa có |
| metric phủ dữ liệu ≥ ngưỡng đăng ký trước | dữ liệu đủ tin | chưa có |
| tín hiệu tự xây ~ OSAP long-short (ngưỡng đăng ký trước) | tái tạo đúng định nghĩa | chưa có |
| future-perturbation không đổi tín hiệu quá khứ | không look-ahead | chưa có |
| mutation `shift(-1)` làm test fail | test leakage có răng | chưa có |
| purge: không label window train nào chồng test | CV sạch | chưa có |
| ridge tay = sklearn (1e-8) | hiểu toán | chưa có |
| optimizer thỏa ràng buộc 1e-6 | danh mục trung lập | chưa có |
| DSR tái tạo ví dụ paper | thống kê đúng | chưa có |

## Changelog
- 2026-12-22 — Khởi tạo QuantLab.
- 2026-12-22 — Phương án B dữ liệu (không WRDS); Phase 2 thêm bước tự xây + đối chiếu OSAP; dự án phụ 2 = Avellaneda–Lee.
- 2026-12-22 — Chuyển sang dữ liệu 100% miễn phí; Phase 1 thành 4 tuần với security master + metric chất lượng dữ liệu; lịch dịch +2 tuần, dự án phụ 2 rút còn 2 tuần.
- 2026-12-22 — Commit đầu + repo GitHub public + `.gitattributes` (LF); CI run đầu tiên thành công.
