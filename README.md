# Đồ án cơ sở - CAR-T

Nguyễn Thị Thu Thảo - 2413204

Kho này chứa toàn bộ code và dữ liệu của đồ án. Mình để notebook đánh số theo
thứ tự làm, cứ chạy từ trên xuống là ra lại đúng các kết quả trong báo cáo.

## Năm nhiệm vụ chính

| File | Làm gì |
|---|---|
| `01_Data_Dictionary.xlsx` | Nhiệm vụ 1, từ điển dữ liệu |
| `01_data_cleaning.ipynb` | Nhiệm vụ 2, làm sạch dữ liệu rồi so lại với bài báo |
| `02_exploratory_data_analysis.ipynb` | Nhiệm vụ 3, vẽ biểu đồ |
| `03_crs_prediction.ipynb` | Nhiệm vụ 4, dự đoán ca nào cần tocilizumab |
| `04_model_explanation_shap.ipynb` | Nhiệm vụ 5, SHAP |

## Phần tìm hiểu thêm về Latent ODE-LSTM

- `05_latent_ode_lstm_tac_gia_colab.ipynb` chạy code gốc của nhóm tác giả trên
  bài toán spiral. File này phải mở bằng Google Colab và nhớ bật GPU.
- `06_latent_ode_lstm_ket_qua.ipynb` gom kết quả spiral và phần dự báo CAR-T
  ngày 60, 90.

Mình có viết lại mấy mô hình này bằng NumPy, nằm ở `src/npgrad.py` và
`src/latent_models.py`.

## Phần bổ sung sau buổi báo cáo

Thầy góp ý là nên tìm thêm dữ liệu để kiểm chứng, nên mình làm thêm mấy phần này.

- `07_sinh_du_lieu_mo_phong.ipynb` sinh 500 bệnh nhân mô phỏng từ phân phối của
  16 ca thật.
- `08_so_sanh_mo_hinh_mo_phong.ipynb` so 6 mô hình trên bộ mô phỏng đó.
- `09_hinh_mo_phong.ipynb` vẽ hình 23 đến 26.
- `10_du_lieu_that_ben_ngoai.ipynb` chạy 6 mô hình trên hai bộ dữ liệu y khoa
  thật là Diabetes và Breast Cancer Wisconsin, rồi thử cắt xuống còn 16 bệnh
  nhân xem có còn kết luận được gì không.
- `11_hinh_du_lieu_that.ipynb` vẽ hình 27 và 28.
- `12_train_mo_phong_test_that.ipynb` huấn luyện trên dữ liệu mô phỏng rồi kiểm
  tra lại trên 16 bệnh nhân thật. Chỗ này phải cẩn thận không để rò rỉ thông
  tin, nên với mỗi bệnh nhân mình chỉ sinh dữ liệu từ 15 người còn lại.
- `13_hinh_mp_that.ipynb` vẽ hình 29.

## Dữ liệu

| File | Là gì |
|---|---|
| `data/cart_cleaned.csv` | Dữ liệu đã làm sạch, dạng dài, 1416 dòng |
| `data/cleaning_log.csv` | Danh sách các lỗi mình đã sửa |
| `data/model_features.csv` | Bảng 10 biến đầu vào cho mô hình |
| `data/mo_phong_500.csv` | 500 ca mô phỏng, nhãn sinh theo cơ chế có ngưỡng |
| `data/mo_phong_500_tuyen_tinh.csv` | Bộ thứ hai, cơ chế tuyến tính, để kiểm tra kết luận có bền không |
| `data/mo_phong_tham_so.json` | Tham số dùng để sinh dữ liệu |

Thư mục `figures/` chứa hình và bảng kết quả, `results/` chứa kết quả từng lần
chạy của phần Latent ODE-LSTM, `src/` chứa bản `.py` của các notebook.
