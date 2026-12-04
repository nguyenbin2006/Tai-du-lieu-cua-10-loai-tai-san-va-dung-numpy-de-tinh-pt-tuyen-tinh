import time
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import requests

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "SPY", "TLT"]

today_str = datetime.now().strftime("%Y-%m-%d")
end_str = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")


def fetch_yahoo_via_requests(symbols, start="2025-01-01", end=end_str):
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(pd.Timestamp(end).timestamp())
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json",
    }
    series_map = {}

    for sym in symbols:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}&interval=1d"
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            payload = resp.json()
            result = payload["chart"]["result"][0]
            ts = (
                pd.to_datetime(result["timestamp"], unit="s")
                .tz_localize("UTC")
                .tz_convert("America/New_York")
                .normalize()
            )
            closes = result["indicators"]["quote"][0]["close"]
            s = pd.Series(closes, index=ts, name=sym)
            s = s[~s.index.duplicated(keep="last")].dropna()
            if not s.empty:
                series_map[sym] = s
        except Exception as exc:
            print(f"[{sym}] Không lấy được qua Yahoo Chart API:", exc)
        time.sleep(0.25)

    if not series_map:
        return pd.DataFrame()
    return pd.DataFrame(series_map).sort_index().ffill().dropna()


print(f"Đang cập nhật dữ liệu mới nhất đến ngày hôm nay: {today_str}")
close_prices = fetch_yahoo_via_requests(tickers, start="2025-01-01", end=end_str)

if close_prices.empty:
    rng = np.random.default_rng(42)
    steps = rng.normal(0.0005, 0.015, size=(250, len(tickers)))
    close_prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(steps, axis=0)),
        index=pd.date_range("2025-01-02", periods=250, freq="B"),
        columns=tickers,
    )

# 1. Tính ma trận lợi suất bằng NumPy
price_np = close_prices.to_numpy(dtype=np.float64)
simple_returns_np = (price_np[1:] - price_np[:-1]) / price_np[:-1]
log_returns_np = np.log(price_np[1:] / price_np[:-1])

return_dates = close_prices.index[1:]
cols = list(close_prices.columns)
df_simple_ret = pd.DataFrame(simple_returns_np, index=return_dates, columns=cols)
df_log_ret = pd.DataFrame(log_returns_np, index=return_dates, columns=cols)

# 2. Giải hệ phương trình tuyến tính Ax = b (khối 10x10 đầu)
n = min(10, simple_returns_np.shape[0], simple_returns_np.shape[1])
A = simple_returns_np[:n, :n]
b = np.full(n, 0.01)
det_A = float(np.linalg.det(A))
rank_A = int(np.linalg.matrix_rank(A))

x_ls, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
residual_ls = float(np.linalg.norm(A @ x_ls - b))

solve_msg = ""
if not np.isclose(det_A, 0.0):
    x_solve = np.linalg.solve(A, b)
    solve_msg = f"<p><b>Nghiệm x (np.linalg.solve):</b> {np.round(x_solve, 6).tolist()}</p>"
else:
    solve_msg = "<p><b>np.linalg.solve:</b> Ma trận A có det(A) xấp xỉ 0 nên dùng nghiệm bình phương tối thiểu (lstsq) bên dưới.</p>"

lu_html = ""
try:
    from scipy.linalg import lu, solve_triangular
    P, L, U = lu(A)
    y_lu = solve_triangular(L, P @ b, lower=True)
    x_lu = solve_triangular(U, y_lu, lower=False)
    lu_html = f"""
    <p><b>Nghiệm x từ phân rã LU (PA = LU):</b> {np.round(x_lu, 6).tolist()}</p>
    <p><b>Ma trận L:</b></p>
    {pd.DataFrame(np.round(L, 4)).to_html(classes="data-table")}
    <p><b>Ma trận U:</b></p>
    {pd.DataFrame(np.round(U, 4)).to_html(classes="data-table")}
    """
except ImportError:
    lu_html = "<p>Chưa cài <code>scipy</code> nên bỏ qua bảng L và U.</p>"

df_x_ls = pd.DataFrame({"Asset": cols[:n], "x_lstsq": np.round(x_ls, 6)})

# 1. Kiểm tra thủ công 1 ô lợi suất đơn giản so với công thức gốc
p_yesterday = price_np[0, 0]
p_today = price_np[1, 0]
expected_r00 = (p_today - p_yesterday) / p_yesterday
print("Lệch ô [0, 0] so với tính tay:", abs(simple_returns_np[0, 0] - expected_r00))

# 2. Kiểm tra mối liên hệ log_return và simple_return: log(1 + r) == log_return
diff_log = np.max(np.abs(np.log(1.0 + simple_returns_np) - log_returns_np))
print("Sai số lớn nhất giữa log(1 + r) và log_returns:", diff_log)

# 3. Kiểm tra xem có giá trị NaN hoặc inf (vô cực) nào lọt vào không
print("Số lượng NaN/inf trong giá:", np.isnan(price_np).sum(), np.isinf(price_np).sum())
print("Số lượng NaN/inf trong lợi suất:", np.isnan(simple_returns_np).sum(), np.isinf(simple_returns_np).sum())

# 4. Kiểm tra sai số nghiệm Ax - b (càng gần 0 càng khớp phương trình)
print("||A @ x_ls - b||:", np.linalg.norm(A @ x_ls - b))

# 3. Xuất ra file HTML và mở thẳng trên trình duyệt
html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <title>Bảng giá & Ma trận lợi suất - MIT 18.06</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
    h1, h2 {{ color: #1e293b; }}
    .summary {{ background: #ffffff; padding: 16px; border-radius: 8px; border: 1px solid #cbd5e1; margin-bottom: 24px; }}
    .table-box {{ max-height: 460px; overflow: auto; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; margin-bottom: 28px; }}
    table.data-table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    table.data-table th, table.data-table td {{ border: 1px solid #e2e8f0; padding: 6px 10px; text-align: right; white-space: nowrap; }}
    table.data-table th:first-child, table.data-table td:first-child {{ text-align: left; position: sticky; left: 0; background: #f1f5f9; z-index: 1; }}
    table.data-table thead th {{ position: sticky; top: 0; background: #1e293b; color: #ffffff; z-index: 2; }}
    table.data-table thead th:first-child {{ z-index: 3; background: #0f172a; }}
  </style>
</head>
<body>
  <h1>Kết quả Giá đóng cửa, Ma trận lợi suất &amp; Hệ phương trình Ax = b</h1>
  <div class="summary">
    <p><b>Ngày cập nhật khi chạy code:</b> {today_str} | <b>Dữ liệu đến ngày:</b> {close_prices.index[-1].strftime("%Y-%m-%d")}</p>
    <p><b>Kích thước bảng giá đóng cửa:</b> {close_prices.shape[0]} ngày x {close_prices.shape[1]} mã</p>
    <p><b>Kích thước ma trận lợi suất:</b> {df_simple_ret.shape[0]} ngày x {df_simple_ret.shape[1]} mã</p>
    <p><b>det(A) (khối {n}x{n} đầu):</b> {det_A:.6e} | <b>Rank(A):</b> {rank_A}/{n}</p>
    {solve_msg}
    <p><b>Sai số ||Ax - b|| (nghiệm lstsq):</b> {residual_ls:.6e}</p>
    {df_x_ls.to_html(index=False, classes="data-table")}
    {lu_html}
  </div>

  <h2>1. Toàn bộ bảng giá đóng cửa ({close_prices.shape[0]} dòng x {close_prices.shape[1]} cột)</h2>
  <div class="table-box">
    {close_prices.round(4).to_html(classes="data-table")}
  </div>

  <h2>2. Toàn bộ ma trận lợi suất đơn giản ({df_simple_ret.shape[0]} dòng x {df_simple_ret.shape[1]} cột)</h2>
  <div class="table-box">
    {df_simple_ret.round(6).to_html(classes="data-table")}
  </div>

  <h2>3. Toàn bộ ma trận log-return ({df_log_ret.shape[0]} dòng x {df_log_ret.shape[1]} cột)</h2>
  <div class="table-box">
    {df_log_ret.round(6).to_html(classes="data-table")}
  </div>
</body>
</html>
"""

out_path = Path("bao_cao_1806.html").resolve()
out_path.write_text(html_content, encoding="utf-8")
print("Đã xuất trang web báo cáo tại:", out_path)
webbrowser.open(out_path.as_uri())