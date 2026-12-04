# MIT 18.06 — Asset Returns & Linear Systems ($Ax = b$, $LU$)

Script Python sử dụng `NumPy` và `pandas` để tải dữ liệu giá đóng cửa của 10 mã tài sản, tính ma trận lợi suất, giải hệ phương trình tuyến tính / phân rã $LU$, kiểm tra sai số số học và xuất bảng dữ liệu đầy đủ ra trang HTML.

## Nội dung thực hiện

1. **Tải dữ liệu giá đóng cửa tự động đến ngày chạy:** Lấy dữ liệu lịch sử qua Yahoo Chart API (`requests`) với mốc kết thúc tự động theo ngày chạy hiện tại (`today` + 1 ngày).
2. **Tính ma trận lợi suất bằng NumPy:**
   - Lợi suất đơn giản: $r_t = \frac{P_t - P_{t-1}}{P_{t-1}}$
   - Log-return: $\ln\left(\frac{P_t}{P_{t-1}}\right)$
3. **Giải hệ phương trình tuyến tính & phân rã $LU$ (MIT 18.06):**
   - Trích khối vuông $10 \times 10$ đầu tiên làm ma trận $A$ và vector mục tiêu $b$.
   - Kiểm tra định thức $\det(A)$, hạng ma trận $\text{rank}(A)$, nghiệm bình phương tối thiểu (`np.linalg.lstsq`) và phân rã $PA = LU$ (`scipy.linalg.lu`, nếu đã cài `scipy`).
4. **Kiểm tra chéo (Sanity Check):** Đối chiếu phép tính tay một ô lợi suất, kiểm tra $\ln(1 + r)$ so với log-return, kiểm tra `NaN`/`inf` và sai số dư $\|Ax - b\|_2$.
5. **Xuất báo cáo HTML:** Tạo file `bao_cao_1806.html` có thanh cuộn và cố định tiêu đề để xem toàn bộ hàng, cột mà không bị rút gọn trên terminal.

## Cài đặt thư viện

```bash
pip install numpy pandas requests
# Tùy chọn nếu muốn tính phân rã LU trực tiếp:
pip install scipy
# cách chạy
python tai_du_lieu_cua_10_loai_taisan.py