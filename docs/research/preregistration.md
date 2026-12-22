# Pre-registration

Viết **trước** khi tính IC/backtest (2026-12-22; chưa tải giá nào, chưa thấy return nào).
Sửa sau thời điểm này = trial mới, ghi vào bảng "Thay đổi sau đăng ký" kèm "đã thấy kết quả chưa".

## Giả thuyết
- **H1:** Kết hợp các anomaly đã công bố, trung lập market + ngành FF12 + FF5/UMD, cho alpha dương **sau chi phí** ở AUM $100M trên holdout 2024-01 → hết dữ liệu.
- **H0:** alpha net = 0. Kỳ vọng trước (prior): universe large-cap S&P 500 làm nhiều anomaly yếu đi rõ rệt (Hou–Xue–Zhang 2020; McLean–Pontiff 2016), nên Sharpe net thấp hơn paper là kết quả bình thường.

## Metric chính (duy nhất)
Sharpe **net** annualized trên holdout ở AUM $100M, model `ridge`, tier `price`, mode `opt`, kèm DSR (N = số trial trong `trials.csv` tới lúc chạy holdout).
Mọi metric khác là phụ.

## Universe & mẫu
- S&P 500 point-in-time (fja05680/sp500 @ `f4ded53`), lọc giá ≥ $5 tại ngày lập danh mục, phải có giao dịch trong tuần cuối tháng.
- **Mẫu chính:** từ năm đầu tiên mà độ phủ giá member-month ≥ 85% kéo dài đến cuối → **2011** (đo được, `results/data_quality/coverage.json`). Mẫu đầy đủ 1997+ chỉ chạy làm đối chứng, gắn nhãn *survivorship-biased*.
- Dev = 2011-01 → 2023-12; walk-forward OOS từ 2015; holdout = 2024-01-01 → hết dữ liệu (chốt trong `configs/research.toml` trước khi tải giá).

## Tín hiệu (24, sinh tự động từ `src/quantlab/signals/registry.py`)
| # | Signal | Tier | Family | Expected sign | OSAP name (verify) | Paper |
|---|---|---|---|---|---|---|
| 1 | `mom_12_1` | price | momentum | + | Mom12m | Jegadeesh & Titman 1993 |
| 2 | `mom_6_1` | price | momentum | + | Mom6m | Jegadeesh & Titman 1993 |
| 3 | `strev_1` | price | reversal | − | STreversal | Jegadeesh 1990 |
| 4 | `season` | price | seasonality | + | MomSeason | Heston & Sadka 2008 |
| 5 | `high52` | price | momentum | + | High52 | George & Hwang 2004 |
| 6 | `maxret_21` | price | lottery | − | MaxRet | Bali, Cakici & Whitelaw 2011 |
| 7 | `vol_63` | price | risk | − | RealizedVol | Ang et al. 2006 |
| 8 | `idiovol_252` | price | risk | − | IdioVol3F | Ang et al. 2006 |
| 9 | `beta_252` | price | risk | − | Beta | Frazzini & Pedersen 2014 (BAB) |
| 10 | `amihud` | price | liquidity | + | Illiquidity | Amihud 2002 |
| 11 | `log_dvol_21` | price | liquidity | − | DolVol | Brennan, Chordia & Subrahmanyam 1998 |
| 12 | `size` | fund | size | − | Size | Banz 1981 |
| 13 | `bm` | fund | value | + | BM | Rosenberg, Reid & Lanstein 1985 |
| 14 | `ep` | fund | value | + | EP | Basu 1977 |
| 15 | `sp` | fund | value | + | SP | Barbee, Mukherji & Raines 1996 |
| 16 | `cfp` | fund | value | + | CF | Lakonishok, Shleifer & Vishny 1994 |
| 17 | `gp` | fund | profitability | + | GP | Novy-Marx 2013 |
| 18 | `roe` | fund | profitability | + | RoE | Haugen & Baker 1996 |
| 19 | `opprof` | fund | profitability | + | OperProf | Fama & French 2015 |
| 20 | `agr` | fund | investment | − | AssetGrowth | Cooper, Gulen & Schill 2008 |
| 21 | `accruals` | fund | accruals | − | Accruals | Sloan 1996 |
| 22 | `lev` | fund | leverage | + | Leverage | Bhandari 1988 |
| 23 | `sgr` | fund | investment | − | sgr | Lakonishok, Shleifer & Vishny 1994 |
| 24 | `nsi` | fund | issuance | − | ShareIss1Y | Pontiff & Woodgate 2008 |

Tên OSAP phải được đối chiếu với `SignalDoc.csv` (stage `osap`) trước khi báo bảng tái tạo.

## Chuẩn hóa, nhãn, CV, danh mục, chi phí
- Winsorize 1%/99% theo từng tháng → rank → [-0.5, 0.5] → thiếu = 0 → nhân dấu kỳ vọng.
- Nhãn: return tháng t+1 (adjusted close), rank-centred theo tháng làm target model.
- CV: walk-forward mở rộng, test theo năm, purge h = 1 tháng + embargo 1 tháng, validation lồng 36 tháng cuối của train.
- Model: equal-weight (baseline bắt buộc), ridge (λ chọn trên validation lồng), LightGBM (early stopping trên validation lồng).
- Danh mục: CVXPY, dollar-neutral, beta + FF5/UMD + FF12 neutral, |w| ≤ 2%, gross ≤ 2, λ rủi ro 10, turnover penalty 5 bp.
- Chi phí: half-spread Corwin–Schultz (mặc định 5 bp), impact căn bậc hai η = 1 (sensitivity ×0.5/×2), AUM {$10M, $100M, $1B}.
- Delisting: return tháng cuối + 0% (sensitivity −30%, −100%).

## Thay đổi sau đăng ký
| Ngày | Thay đổi | Lý do | Đã thấy kết quả chưa? |
|---|---|---|---|
| 2026-12-22 | Năm công bố dùng cho tách IC trước/sau công bố lấy từ OSAP `SignalDoc.csv` (cột Year), không gõ tay từ chuỗi paper | Nguồn có kiểm chứng; vài năm gõ tay sai (OperProf 2006 chứ không phải 2015) | Chưa — chưa có giá, chưa tính IC nào |
| 2026-12-22 | `sgr` đổi vai trò thành **đối chứng âm** (negative control): kỳ vọng IC ≈ 0; IC mạnh = dấu hiệu bug. Vẫn nằm trong 24 tín hiệu, không bị loại khỏi kết hợp | OSAP xếp `sgr` vào nhóm Placebo, không có dấu kỳ vọng | Chưa |
| 2026-12-22 | So sánh tái tạo OSAP nhân LS của mình với `Sign` của OSAP; `beta_252` giữ dấu −1 (BAB) cho nghiên cứu, chỉ đảo dấu khi đối chiếu với OSAP Beta (+1) | Hai bên định nghĩa chân long khác nhau; không đổi tín hiệu của mình | Chưa |
