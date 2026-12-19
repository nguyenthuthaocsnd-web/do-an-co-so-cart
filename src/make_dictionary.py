"""Nhiệm vụ 1 – Tạo 01_Data_Dictionary.xlsx từ dữ liệu đã làm sạch."""
import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

df = pd.read_csv("data/cart_cleaned.csv")
log = pd.read_csv("data/cleaning_log.csv")

# (tên biến, nhóm, ý nghĩa, đơn vị, thời điểm đo, kiểu dữ liệu, nguồn trong Excel, ghi chú)
V = [
 ("patient_id", "Định danh", "Mã bệnh nhân trong nghiên cứu (đã sửa BN02 → BN03)", "—", "—", "Phân loại", "Patient info!D", "Khóa nối giữa các sheet là PID bệnh viện; PID bị loại khỏi file sạch"),
 ("diagnosis", "Thông tin cơ bản", "Chẩn đoán: ALL (bạch cầu cấp dòng lympho B) hoặc NHL (u lympho không Hodgkin dòng B)", "—", "Trước điều trị", "Phân loại (ALL/NHL)", "Patient info!F", ""),
 ("age", "Thông tin cơ bản", "Tuổi tại thời điểm điều trị", "năm", "Trước điều trị", "Số nguyên", "Patient info!H; Clinical!AA; Survival!Q23:Q39", "BN12 (40/50) và BN17 (26/27) mâu thuẫn → chọn theo đa số nguồn"),
 ("sex", "Thông tin cơ bản", "Giới tính", "—", "Trước điều trị", "Nhị phân (Male/Female)", "Patient info!I", ""),
 ("disease_status", "Thông tin cơ bản", "Tình trạng bệnh trước CAR-T: tái phát / kháng trị / tái phát-kháng trị", "—", "Trước điều trị", "Phân loại", "Survival!F", "Mã gốc relap/refact/relap/ refac"),
 ("n_prior_lines", "Thông tin cơ bản", "Số phác đồ điều trị trước CAR-T", "phác đồ", "Trước điều trị", "Số nguyên", "Survival!G", "Ô '5 (after HSTC)' → 5"),
 ("tumor_size_pre", "Thông tin cơ bản", "Kích thước khối u lớn nhất trên PET/CT trước điều trị (NHL)", "mm", "Trước điều trị", "Chữ", "Survival!R32:R39", "Dạng chữ (vd '117 x 81 mm', 'Nil'); ALL ghi NA"),
 ("cart_dose", "Sản phẩm CAR-T", "Liều tế bào CAR-T đã truyền", "triệu tế bào/kg", "D0", "Số thực", "Survival!I", "File không có các chỉ tiêu sản xuất khác (tỷ lệ T, CAR+, tế bào sống, VCN)"),
 ("hospital_stay_total", "Điều trị", "Tổng số ngày nằm viện (nhập viện → ra viện)", "ngày", "—", "Số nguyên", "Clinical!H, K", "Cột E–G cùng nội dung nhưng ngày bị lẫn dạng chữ/đảo; dùng H, J, K"),
 ("hospital_stay_post_infusion", "Điều trị", "Số ngày nằm viện sau truyền CAR-T", "ngày", "—", "Số nguyên", "Clinical!J, K", ""),
 ("crs_grade", "Biến chứng", "Mức độ hội chứng giải phóng cytokine theo ASTCT (0 = không CRS)", "độ 0–4", "Sau truyền (đợt CRS)", "Thứ bậc", "Clinical!AB", ""),
 ("crs_any", "Biến chứng", "Có CRS (độ ≥ 1) hay không – BIẾN MỤC TIÊU của Nhiệm vụ 4", "0/1", "Sau truyền", "Nhị phân", "Clinical!AB", "Biến tạo thêm"),
 ("crs_onset_day", "Biến chứng", "Ngày khởi phát CRS tính từ D0", "ngày", "Sau truyền", "Số nguyên", "Clinical!AD (AC dạng 'D6')", "Chỉ có ở 13 BN có CRS"),
 ("crs_duration", "Biến chứng", "Thời gian kéo dài của CRS", "ngày", "Sau truyền", "Số nguyên", "Clinical!AE", "Ghi dạng '2 ngày' → 2"),
 ("temp_max", "Biến chứng", "Nhiệt độ cao nhất trong đợt CRS", "°C", "Đợt CRS", "Số thực", "Clinical!AK", "Chỉ có giá trị lớn nhất, không có nhiệt độ theo ngày. Rò rỉ dữ liệu nếu dùng dự đoán CRS"),
 ("icans_grade", "Biến chứng", "Mức độ độc tính thần kinh ICANS theo ASTCT", "độ 0–4", "Sau truyền", "Thứ bậc", "Clinical!AL", ""),
 ("tocilizumab", "Biến chứng", "Có dùng tocilizumab (thuốc chặn IL-6) hay không", "0/1", "Đợt CRS", "Nhị phân", "Clinical!AM", "Hệ quả của CRS → không dùng làm đặc trưng dự đoán"),
 ("tocilizumab_dose", "Biến chứng", "Liều/số lần dùng tocilizumab", "chưa rõ", "Đợt CRS", "Số", "Clinical!AN", "File không ghi đơn vị"),
 ("toci_hours_after_crs", "Biến chứng", "Thời điểm dùng tocilizumab sau khởi phát CRS", "giờ", "Đợt CRS", "Số", "Clinical!AO", ""),
 ("steroid", "Biến chứng", "Có dùng corticoid hay không", "0/1", "Đợt CRS", "Nhị phân", "Clinical!AR", ""),
 ("il6", "Cytokine", "Nồng độ IL-6 huyết thanh tại 5 mốc: il6_pre, il6_crs_onset, il6_pre_toci, il6_peak, il6_crs_end (cột timepoint)", "pg/mL", "Gắn với sự kiện CRS (≤ 5 lần)", "Số thực, có dưới ngưỡng", "Clinical!AF–AJ", "'< 1.50' → lưu 1.5 + below_lod=True. Không đo hằng ngày; ngày được ước lượng (xem day_source)"),
 ("response", "Hiệu quả", "Đáp ứng điều trị tại D30, D90, D180: CR / Relapse / No response / Death", "—", "D30, D90, D180", "Phân loại", "Survival!J, K, L", "NHL không đánh giá D30 (NA = không áp dụng); bỏ ký tự lạ '_x0008_'"),
 ("outcome_group", "Hiệu quả", "Nhóm kết quả: Durable CR / Relapse / Refractory", "—", "Đến lần theo dõi cuối", "Phân loại", "Survival!K:N", "Biến tạo thêm, dùng cho Nhiệm vụ 3"),
 ("relapse_day", "Hiệu quả", "Số ngày từ D0 đến khi tái phát", "ngày", "—", "Số nguyên", "Survival!N; Clinical!AU", "BN03: Clinical bị đảo ngày; BN12: lệch 2 ngày giữa 2 sheet"),
 ("death", "Sống còn", "Tử vong đến ngày khóa số liệu", "0/1", "—", "Nhị phân", "Survival!P, R", ""),
 ("death_day", "Sống còn", "Số ngày từ D0 đến khi tử vong", "ngày", "—", "Số nguyên", "Survival!R; Clinical!AV", "BN12: ô ghi chú M ghi 10/08/2024 mâu thuẫn"),
 ("death_cause", "Sống còn", "Nguyên nhân tử vong", "—", "—", "Phân loại", "Survival!M", ""),
 ("followup_days", "Sống còn", "Thời gian theo dõi (đến tử vong hoặc 14/05/2025)", "ngày", "—", "Số nguyên", "Survival!S (công thức)", "Tính lại, không dùng giá trị Excel tự tính"),
 ("os_days, os_event", "Sống còn", "Sống còn toàn bộ: thời gian và sự kiện tử vong", "ngày; 0/1", "—", "Số; Nhị phân", "Survival!R, S", "Biến tạo thêm"),
 ("pfs_days, pfs_event", "Sống còn", "Sống không tiến triển: thời gian đến tái phát/không đáp ứng/tử vong", "ngày; 0/1", "—", "Số; Nhị phân", "Survival!K, N, R", "BN05 không đáp ứng: sự kiện tại D90 (ngày theo lịch)"),
 ("mrd", "Hiệu quả (ALL)", "Bệnh tồn lưu tối thiểu tại trước điều trị, 1, 3, 6 tháng", "chưa rõ", "pre, M1, M3, M6", "Số thực", "Survival!U–X; Clinical!S–V", "Không rõ đơn vị → giữ nguyên. Ô chữ 'Bệnh tái phát', 'Gen bcr âm tính'. NHL: không áp dụng"),
 ("blast_bm", "Hiệu quả (ALL)", "Tỷ lệ tế bào blast trong tủy", "%", "pre, M1, M3, M6", "Số thực", "Clinical!W–Z", "Gốc là tỷ lệ (0,05) → đổi sang %"),
 ("igg", "Miễn dịch", "Nồng độ IgG huyết thanh (baseline và các lần theo dõi)", "mg/dL", "Baseline + ngày đo thực tế", "Số thực, có dưới ngưỡng", "Survival!AA, AB", "Nhiều lần đo trong 1 ô → tách; năm '204' → 2024; '<108' dưới ngưỡng"),
 ("igg_recovered", "Miễn dịch", "IgG hồi phục (> 700 mg/dL)", "0/1", "—", "Nhị phân", "Survival!AD", ""),
 ("cart_pb", "Động học tế bào", "Số lượng tế bào CAR-T trong máu ngoại vi", "cells/µL", "D3/4, 7, 10, 14, 21, 30, 60, 90, 180", "Số thực", "CART!AC–AL", ""),
 ("cart_pb_pct", "Động học tế bào", "Tỷ lệ tế bào CAR-T trong máu ngoại vi", "%", "D3/4 → D180", "Số thực", "CART!AM–AV", ""),
 ("bcell_pb", "Động học tế bào", "Số lượng tế bào B trong máu ngoại vi", "cells/µL", "Apheresis, trước truyền, D3/4 → D180", "Số thực", "CART!E–P", "Gốc cells/mL → chia 1000. Bất sản B: < 50 cells/µL"),
 ("bcell_pb_pct", "Động học tế bào", "Tỷ lệ tế bào B trong máu ngoại vi", "%", "Apheresis → D180", "Số thực", "CART!Q–AB", ""),
 ("cart_bm", "Động học tế bào", "Số lượng tế bào CAR-T trong tủy xương", "cells/µL", "D30, D90, D180", "Số thực", "CART!BE–BG", ""),
 ("cart_bm_pct", "Động học tế bào", "Tỷ lệ tế bào CAR-T trong tủy xương", "%", "D30, D90, D180", "Số thực", "CART!BH–BJ", ""),
 ("bcell_bm", "Động học tế bào", "Số lượng tế bào B trong tủy xương", "cells/µL", "Apheresis, D30, D90, D180", "Số thực", "CART!AW–AZ", "Gốc cells/mL → chia 1000"),
 ("bcell_bm_pct", "Động học tế bào", "Tỷ lệ tế bào B trong tủy xương", "%", "Apheresis, D30, D90, D180", "Số thực", "CART!BA–BD", ""),
]

# số liệu thống kê từ file sạch
rows = []
for name, grp, mean, unit, tp, typ, src, note in V:
    keys = [k.strip() for k in name.split(",")]
    sub = df[df.variable.isin(keys)]
    n_pt = sub.patient_id.nunique() if name != "patient_id" else df.patient_id.nunique()
    n_obs = len(sub) if name != "patient_id" else len(df)
    num = sub.value.dropna()
    if name == "patient_id":
        rows.append([name, grp, mean, unit, tp, typ, n_pt, n_obs, ", ".join(sorted(df.patient_id.unique())), src, note]); continue
    rng = f"{num.min():.4g} – {num.max():.4g}" if len(num) and "Phân loại" not in typ and typ != "Chữ" else \
        ", ".join(sorted(sub.value_text.dropna().unique())[:6])
    rows.append([name, grp, mean, unit, tp, typ, n_pt, n_obs, rng, src, note])

cols = ["Tên biến", "Nhóm", "Ý nghĩa", "Đơn vị", "Thời điểm đo", "Kiểu dữ liệu", "Số BN có dữ liệu",
        "Số dòng trong file sạch", "Khoảng giá trị / các giá trị", "Nguồn (sheet!cột)", "Ghi chú / bất thường"]

paper_only = [
    ["Kiểu hình tế bào CAR-T (CD4/CD8, nhớ/hiệu ứng)", "Sản phẩm CAR-T", "Chỉ có trong bài báo [1]"],
    ["Tỷ lệ tế bào T, tỷ lệ tế bào mang CAR, tỷ lệ tế bào sống, VCN", "Sản phẩm CAR-T", "Bảng 2 bài báo [1]; cần nhập tay nếu dùng"],
    ["Các cytokine khác ngoài IL-6 (IFN-γ, IL-10, …)", "Cytokine", "Chỉ có trong bài báo [1]"],
    ["Chi phí điều trị", "Kinh tế", "Khoảng 120 nghìn USD/BN theo bài báo [1]"],
    ["Nhiệt độ theo từng ngày, IL-6 hằng ngày, CRP", "Lâm sàng", "Đề bài nhắc tới nhưng KHÔNG có trong dữ liệu gốc"],
]

wb = Workbook()
HEAD = PatternFill("solid", fgColor="1F4E79")
thin = Side(style="thin", color="999999")
B = Border(left=thin, right=thin, top=thin, bottom=thin)


def write(ws, header, data, widths):
    ws.append(header)
    for r in data:
        ws.append(r)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEAD
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for row in ws.iter_rows():
        for c in row:
            c.border = B
            if c.row > 1:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions


ws = wb.active
ws.title = "Tu_dien_du_lieu"
write(ws, cols, rows, [22, 16, 48, 14, 22, 18, 10, 10, 26, 26, 48])

ws2 = wb.create_sheet("Cau_truc_file_sach")
struct = [
    ["patient_id", "Mã bệnh nhân BN01–BN18 (16 BN)"], ["diagnosis", "ALL / NHL"],
    ["timepoint", "Mốc đo: baseline, D3/4, D7, …, D180, il6_pre, …"],
    ["day", "Số ngày kể từ ngày truyền CAR-T (D0); trống nếu không rõ"],
    ["day_window", "Khoảng ngày cho phép theo lịch (vd ±2)"],
    ["day_source", "Nguồn gốc của ngày: mốc theo lịch / ngày đo thực tế / ước lượng"],
    ["variable", "Tên biến (xem sheet Tu_dien_du_lieu)"], ["value", "Giá trị số"],
    ["value_text", "Giá trị chữ (biến phân loại)"], ["unit", "Đơn vị sau chuẩn hóa"],
    ["below_lod, lod", "Cờ dưới ngưỡng phát hiện và giá trị ngưỡng"],
    ["raw_value", "Giá trị gốc trong Excel"], ["source_sheet, source_cell", "Ô Excel gốc (truy vết)"],
    ["quality_flag", "conflict / unit_unclear / zero_reported / text_value"], ["note", "Ghi chú xử lý"],
]
write(ws2, ["Cột", "Ý nghĩa"], struct, [26, 70])

ws3 = wb.create_sheet("Bat_thuong_du_lieu_tho")
write(ws3, ["Bệnh nhân", "Vấn đề", "Cách xử lý"], log.values.tolist(), [12, 70, 80])

ws4 = wb.create_sheet("Bien_ngoai_Excel")
write(ws4, ["Biến / nhóm biến", "Nhóm", "Nguồn"], paper_only, [55, 18, 55])

wb.save("01_Data_Dictionary.xlsx")
print("Đã lưu 01_Data_Dictionary.xlsx:", len(rows), "dòng mô tả,",
      df.variable.nunique(), "biến trong file sạch")
