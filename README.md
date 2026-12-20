# Đồ án cơ sở - CAR-T

Nguyễn Thị Thu Thảo - 2413204

## Các file
- `01_Data_Dictionary.xlsx`: Nhiệm vụ 1, từ điển dữ liệu
- `01_data_cleaning.ipynb`: Nhiệm vụ 2, làm sạch dữ liệu và so lại với bài báo
- `02_exploratory_data_analysis.ipynb`: Nhiệm vụ 3, vẽ biểu đồ
- `03_crs_prediction.ipynb`: Nhiệm vụ 4, dự đoán CRS cần tocilizumab
- `04_model_explanation_shap.ipynb`: Nhiệm vụ 5, SHAP
- `05_latent_ode_lstm_tac_gia_colab.ipynb`: phần tìm hiểu thêm, chạy code gốc của tác giả trên spiral (mở bằng Google Colab, chọn GPU)
- `06_latent_ode_lstm_ket_qua.ipynb`: phần tìm hiểu thêm, bảng và hình kết quả spiral + dự báo CAR-T ngày 60, 90
- `07_sinh_du_lieu_mo_phong.ipynb`: phần bổ sung, sinh 500 bệnh nhân mô phỏng từ phân phối dữ liệu thật
- `08_so_sanh_mo_hinh_mo_phong.ipynb`: phần bổ sung, so sánh 6 mô hình trên dữ liệu mô phỏng
- `09_hinh_mo_phong.ipynb`: hình 25 đến 28
- `10_du_lieu_that_ben_ngoai.ipynb`: phần bổ sung, chạy 6 mô hình trên 2 bộ dữ liệu y khoa thật (Diabetes, Breast Cancer Wisconsin) và thí nghiệm cắt xuống 16 bệnh nhân
- `11_hinh_du_lieu_that.ipynb`: hình 27 và 28
- `12_train_mo_phong_test_that.ipynb`: phần bổ sung, huấn luyện trên dữ liệu mô phỏng rồi kiểm tra trên 16 bệnh nhân thật, theo thiết kế bỏ một ra để không rò rỉ thông tin
- `13_hinh_mp_that.ipynb`: hình 29
- `results/`: kết quả từng lần chạy (JSON) của phần tìm hiểu thêm
- `data/cart_cleaned.csv`: dữ liệu đã làm sạch (dạng dài, 1416 dòng)
- `data/cleaning_log.csv`: các lỗi đã sửa
- `data/model_features.csv`: bảng biến đầu vào cho mô hình
- `data/mo_phong_500.csv`: 500 bệnh nhân mô phỏng (nhãn sinh theo cơ chế có ngưỡng và tương tác)
- `data/mo_phong_500_tuyen_tinh.csv`: bộ thứ hai, cơ chế chỉ tuyến tính, dùng để kiểm tra độ bền của kết luận
- `data/mo_phong_tham_so.json`: tham số sinh dữ liệu
- `figures/`: hình và bảng kết quả
- `src/`: code dạng .py, `make_dictionary.py` để tạo lại từ điển dữ liệu

## Chạy lại
1. Bỏ file Excel gốc vào thư mục `data/` và đổi tên thành `raw.xlsx`
   (file gốc không để trong này vì có mã bệnh nhân).
2. `pip install pandas numpy openpyxl scipy matplotlib scikit-learn`
3. Chạy lần lượt notebook 01 -> 04. Notebook 03 chạy khoảng 10 phút vì có phần kiểm định hoán vị.

Phần tìm hiểu thêm: các mô hình viết bằng NumPy trong `src/npgrad.py` và `src/latent_models.py`.
Chạy lại: trong `src/`, `python spiral_experiment.py <rnn|lstm|lstm_gc> <N> <seed>` và
`python cart_forecast.py <model> <seed> <full|missing>` (khoảng 1 giờ cho tất cả cấu hình), rồi chạy notebook 06.

Phần bổ sung so sánh mô hình: chạy notebook 07 rồi 08 rồi 09 (khoảng 15 phút), và notebook 10 rồi 11
(khoảng 15 phút). Hai bộ dữ liệu thật ở notebook 10 lấy từ `sklearn.datasets` nên không cần
tải gì thêm. Notebook 12 chạy khoảng 7 phút, notebook 13 chỉ vẽ hình nên chạy ngay.

Ghi chú: phần XGBoost đang dùng `GradientBoostingClassifier` của scikit-learn.
