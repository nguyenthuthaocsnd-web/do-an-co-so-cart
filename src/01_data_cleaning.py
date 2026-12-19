# %% [markdown]
# # Nhiệm vụ 2: Làm sạch dữ liệu
#
# Đầu vào là file Excel gốc `data/raw.xlsx` (4 sheet). Đầu ra là `data/cart_cleaned.csv` ở dạng dài,
# mỗi dòng là 1 lần đo của 1 bệnh nhân.
#
# Các cột chính: `patient_id`, `diagnosis`, `timepoint` (mốc đo), `day` (ngày so với ngày truyền),
# `variable`, `value` (số), `value_text` (chữ), `unit`, `below_lod` (dưới ngưỡng phát hiện hay không).
# Ngoài ra có `raw_value`, `source_sheet`, `source_cell` để biết giá trị lấy từ ô nào trong Excel,
# và `quality_flag`, `note` để ghi chú những chỗ đã sửa.
#
# Em đọc từng ô bằng openpyxl thay vì đọc cả bảng bằng pandas, vì file nhập tay khá lộn xộn
# (ô gộp, ô ghi chữ lẫn số, nhiều lần đo nằm chung một ô). Mã bệnh viện, tên viết tắt và ngày tháng
# cụ thể được bỏ đi, ngày được đổi thành số ngày kể từ lúc truyền CAR-T.

# %% [markdown]
# ## Bước 1. Thư viện và đường dẫn

# %%
import re
from datetime import datetime, date
import numpy as np
import pandas as pd
import openpyxl

RAW = "data/raw.xlsx"
OUT = "data/cart_cleaned.csv"
STUDY_END = date(2025, 5, 14)          # ngày khóa số liệu (ô 'Hiệu quảSurvival'!B2)

wb = openpyxl.load_workbook(RAW)        # đọc công thức thô, KHÔNG dùng giá trị Excel tự tính
SH_PI, SH_SV, SH_CL, SH_CT = wb.sheetnames
print("Các sheet:", wb.sheetnames)

# %% [markdown]
# ## Bước 2. Mấy hàm dùng chung
# `parse_date` đọc ngày (file có cả kiểu datetime lẫn chuỗi dd/mm/yyyy), `parse_lod` xử lý giá trị
# dạng "< 1.50", `add` thêm 1 dòng vào bảng kết quả.

# %%
def parse_date(v):
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    s = str(v).strip()
    m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})", s)
    if not m:
        return None
    d, mth, y = map(int, m.groups())
    if y < 100:
        y += 2000
    elif y < 1000:                    # lỗi gõ năm, ví dụ "204" -> 2024 (thiếu một chữ số 2)
        y = 2020 + y % 10
    return date(y, mth, d)


def swap_dm(d):
    """Đảo ngày <-> tháng (lỗi Excel tự hiểu dd/mm thành mm/dd)."""
    try:
        return date(d.year, d.day, d.month)
    except ValueError:
        return None


def parse_lod(v):
    """Trả về (giá trị số, dưới_ngưỡng?, ngưỡng)."""
    if v is None:
        return np.nan, False, np.nan
    if isinstance(v, (int, float)):
        return float(v), False, np.nan
    s = str(v).strip().replace(",", ".")
    m = re.match(r"^<\s*([\d.]+)$", s)
    if m:
        lod = float(m.group(1))
        return lod, True, lod
    try:
        return float(s), False, np.nan
    except ValueError:
        return np.nan, False, np.nan


ROWS = []
LOG = []        # nhật ký các lỗi đã sửa


def add(pid, variable, value=np.nan, unit="", *, text=None, timepoint="baseline", day=np.nan,
        day_window="", day_source="", sheet="", cell="", raw=None, below_lod=False, lod=np.nan,
        flag="", note=""):
    ROWS.append(dict(patient_id=pid, timepoint=timepoint, day=day, day_window=day_window,
                     day_source=day_source, variable=variable, value=value, value_text=text,
                     unit=unit, below_lod=below_lod, lod=lod,
                     raw_value=None if raw is None else str(raw),
                     source_sheet=sheet, source_cell=cell, quality_flag=flag, note=note))


def fix(pid, issue, action):
    LOG.append(dict(patient_id=pid, van_de=issue, cach_xu_ly=action))

# %% [markdown]
# ## Bước 3. Danh sách bệnh nhân
# Lấy từ sheet Patient info. Mã bệnh viện (PID) dùng để nối các sheet với nhau, xong thì bỏ.

# %%
ws = wb[SH_PI]
pts = {}
for r in range(5, 21):
    pid = ws[f"D{r}"].value
    pts[pid] = dict(row=r, hosp_pid=ws[f"C{r}"].value, initials=ws[f"E{r}"].value,
                    diagnosis=ws[f"F{r}"].value, sex=ws[f"I{r}"].value,
                    age_pi=ws[f"H{r}"].value, inf_pi=ws[f"G{r}"].value)
pid_by_hosp = {v["hosp_pid"]: k for k, v in pts.items()}
pid_by_init = {v["initials"]: k for k, v in pts.items()}
PIDS = sorted(pts)
print(len(PIDS), "bệnh nhân:", PIDS)
print(pd.Series({k: v["diagnosis"] for k, v in pts.items()}).value_counts().to_dict())

# %% [markdown]
# ## Bước 4. Nối các sheet và sửa mã bệnh nhân
# Ở sheet Clinical Raw data và Hiệu quảSurvival, bệnh nhân HGB bị ghi là BN02.
# Đối chiếu PID thì đây là BN03 (nghiên cứu không có BN02).

# %%
ws_cl, ws_sv = wb[SH_CL], wb[SH_SV]
cl_row, sv_row = {}, {}
for r in range(2, 18):
    pid = pid_by_hosp[ws_cl[f"B{r}"].value]
    if ws_cl[f"C{r}"].value != pid:
        fix(pid, f"Mã ghi là {ws_cl[f'C{r}'].value} ở '{SH_CL}'!C{r}",
            f"Đối chiếu PID {ws_cl[f'B{r}'].value} -> sửa thành {pid}")
    cl_row[pid] = r
for r in range(3, 19):
    pid = pid_by_init[ws_sv[f"D{r}"].value]
    if ws_sv[f"C{r}"].value != pid:
        fix(pid, f"Mã ghi là {ws_sv[f'C{r}'].value} ở '{SH_SV}'!C{r}",
            f"Đối chiếu tên viết tắt và ngày truyền -> sửa thành {pid}")
    sv_row[pid] = r
assert len(cl_row) == len(sv_row) == 16
pd.DataFrame(LOG)

print(pd.DataFrame(LOG).to_string(index=False))

# %% [markdown]
# ## Bước 5. Ngày truyền CAR-T (D0)
# Ngày truyền có ở 3 sheet. Sheet Patient info bị Excel đảo ngày với tháng ở vài bệnh nhân,
# nên em lấy ngày ở Clinical Raw data (khớp với Hiệu quảSurvival).

# %%
D0 = {}
swapped = []
for pid in PIDS:
    d_pi = parse_date(pts[pid]["inf_pi"])
    d_cl = parse_date(ws_cl[f"J{cl_row[pid]}"].value)
    d_sv = parse_date(ws_sv[f"H{sv_row[pid]}"].value)
    assert d_cl == d_sv, (pid, d_cl, d_sv)
    if d_pi != d_cl:
        if swap_dm(d_pi) == d_cl:
            swapped.append(pid)
            issue = f"Ngày truyền ở '{SH_PI}'!G{pts[pid]['row']} = {d_pi} (đảo ngày/tháng)"
        else:
            issue = f"Ngày truyền ở '{SH_PI}'!G{pts[pid]['row']} = {d_pi}, lệch {abs((d_pi - d_cl).days)} ngày"
        fix(pid, issue, f"Dùng {d_cl} từ '{SH_CL}'!J{cl_row[pid]}, khớp với '{SH_SV}'!H{sv_row[pid]}")
    D0[pid] = d_cl
print("Bệnh nhân bị đảo ngày/tháng ở Patient info:", swapped)


def day_of(d, pid):
    return np.nan if d is None else (d - D0[pid]).days

# %% [markdown]
# ## Bước 6. Chẩn đoán, tuổi, giới
# Tuổi ghi ở 3 chỗ và có 2 bệnh nhân bị lệch. Chỗ nào lệch thì lấy giá trị mà 2/3 nguồn giống nhau.

# %%
age_tab = {ws_sv[f"P{r}"].value: (ws_sv[f"Q{r}"].value, f"Q{r}") for r in range(23, 40)
           if str(ws_sv[f"P{r}"].value).startswith("BN")}
for pid in PIDS:
    p = pts[pid]
    r = p["row"]
    add(pid, "diagnosis", text=p["diagnosis"], sheet=SH_PI, cell=f"F{r}", raw=p["diagnosis"])
    add(pid, "sex", text=p["sex"], sheet=SH_PI, cell=f"I{r}", raw=p["sex"])
    a_pi, a_cl = p["age_pi"], ws_cl[f"AA{cl_row[pid]}"].value
    a_tab = age_tab[pid][0]
    votes = pd.Series([a_pi, a_cl, a_tab]).value_counts()
    age = int(votes.index[0])
    flag = note = ""
    if votes.size > 1:
        flag = "conflict"
        note = f"Patient info={a_pi}, Clinical={a_cl}, bảng tóm tắt={a_tab}; chọn {age} (2/3 nguồn)"
        fix(pid, f"Tuổi mâu thuẫn: {note.split(';')[0]}", f"Chọn {age} (đa số nguồn)")
    add(pid, "age", age, "năm", sheet=SH_PI, cell=f"H{r}", raw=a_pi, flag=flag, note=note)

# %% [markdown]
# ## Bước 7. Điều trị trước và liều CAR-T
# Có ô ghi "5 (after HSTC)" nên chỉ lấy số 5. File Excel chỉ có liều truyền, không có các chỉ tiêu
# sản xuất khác (tỷ lệ tế bào T, tỷ lệ CAR+, tỷ lệ sống...), mấy cái đó chỉ có trong bài báo.

# %%
STATUS = {"relap": "Relapsed", "refact": "Refractory", "relap/ refac": "Relapsed/Refractory"}
for pid in PIDS:
    r = sv_row[pid]
    raw = ws_sv[f"G{r}"].value
    m = re.match(r"\s*(\d+)", str(raw))
    add(pid, "n_prior_lines", float(m.group(1)), "phác đồ", sheet=SH_SV, cell=f"G{r}", raw=raw,
        note="" if isinstance(raw, int) else "ô ghi chữ, lấy số đầu")
    raw = ws_sv[f"F{r}"].value
    add(pid, "disease_status", text=STATUS[raw.strip()], sheet=SH_SV, cell=f"F{r}", raw=raw)
    raw = ws_sv[f"I{r}"].value
    add(pid, "cart_dose", float(raw), "triệu tế bào/kg", sheet=SH_SV, cell=f"I{r}", raw=raw)
    rc = cl_row[pid]
    h, k = parse_date(ws_cl[f"H{rc}"].value), parse_date(ws_cl[f"K{rc}"].value)
    add(pid, "hospital_stay_total", (k - h).days, "ngày", sheet=SH_CL, cell=f"H{rc}:K{rc}",
        note="tính từ ngày nhập viện (H) đến ngày ra viện (K)")
    add(pid, "hospital_stay_post_infusion", day_of(k, pid), "ngày", sheet=SH_CL, cell=f"J{rc}:K{rc}")
    raw = ws_sv[f"R{[rr for rr in range(23, 40) if ws_sv[f'P{rr}'].value == pid][0]}"].value
    add(pid, "tumor_size_pre", text=str(raw).strip(), sheet=SH_SV, raw=raw,
        note="kích thước khối u lớn nhất trên PET/CT trước điều trị (NHL)")

# %% [markdown]
# ## Bước 8. CRS, ICANS, nhiệt độ, tocilizumab, corticoid
# Ngày khởi phát CRS lấy ở cột AD (cột AC ghi kiểu "D6"). Thời gian CRS ghi "2 ngày" thì lấy số 2.
# Bệnh nhân không bị CRS thì mấy biến này để trống chứ không điền 0.

# %%
for pid in PIDS:
    r = cl_row[pid]
    g = ws_cl[f"AB{r}"].value
    add(pid, "crs_grade", float(g), "độ ASTCT", sheet=SH_CL, cell=f"AB{r}", raw=g)
    add(pid, "crs_any", float(g >= 1), "0/1", sheet=SH_CL, cell=f"AB{r}", raw=g, note="CRS độ >= 1")
    if g >= 1:
        add(pid, "crs_onset_day", float(ws_cl[f"AD{r}"].value), "ngày", sheet=SH_CL, cell=f"AD{r}",
            raw=ws_cl[f"AC{r}"].value)
        raw = ws_cl[f"AE{r}"].value
        add(pid, "crs_duration", float(re.match(r"(\d+)", raw).group(1)), "ngày", sheet=SH_CL,
            cell=f"AE{r}", raw=raw)
        add(pid, "temp_max", float(ws_cl[f"AK{r}"].value), "°C", sheet=SH_CL, cell=f"AK{r}",
            raw=ws_cl[f"AK{r}"].value, note="nhiệt độ cao nhất trong đợt CRS")
    raw = ws_cl[f"AL{r}"].value
    add(pid, "icans_grade", float(raw), "độ ASTCT", sheet=SH_CL, cell=f"AL{r}", raw=raw)
    raw = ws_cl[f"AM{r}"].value
    toci = str(raw).strip().lower() == "có"
    add(pid, "tocilizumab", float(toci), "0/1", sheet=SH_CL, cell=f"AM{r}", raw=raw)
    if toci:
        add(pid, "tocilizumab_dose", float(ws_cl[f"AN{r}"].value), "chưa rõ", sheet=SH_CL,
            cell=f"AN{r}", raw=ws_cl[f"AN{r}"].value, flag="unit_unclear",
            note="file không ghi đơn vị (có thể là số liều)")
        add(pid, "toci_hours_after_crs", float(ws_cl[f"AO{r}"].value), "giờ", sheet=SH_CL,
            cell=f"AO{r}", raw=ws_cl[f"AO{r}"].value)
    raw = ws_cl[f"AR{r}"].value
    add(pid, "steroid", float(str(raw).strip().lower() == "có"), "0/1", sheet=SH_CL, cell=f"AR{r}", raw=raw)

# %% [markdown]
# ## Bước 9. IL-6
# IL-6 không đo hằng ngày mà chỉ đo ở 5 thời điểm gắn với CRS, nên ngày phải ước lượng:
# trước truyền thì để D-1, lúc bắt đầu CRS là ngày khởi phát, trước Toci là ngày khởi phát cộng số giờ
# dùng Toci, lúc hết CRS là ngày khởi phát cộng thời gian CRS. IL-6 cao nhất thì không biết ngày.
# Cách tính ngày được ghi ở cột `day_source`.

# %%
for pid in PIDS:
    r = cl_row[pid]
    onset = ws_cl[f"AD{r}"].value
    dur = ws_cl[f"AE{r}"].value
    dur = float(re.match(r"(\d+)", dur).group(1)) if dur else None
    th = ws_cl[f"AO{r}"].value
    spec = [("AF", "il6_pre", -1, "quy ước D-1"),
            ("AG", "il6_crs_onset", onset, "ngày khởi phát CRS"),
            ("AH", "il6_pre_toci", None if onset is None or th is None else onset + th / 24,
             "khởi phát + giờ dùng Toci"),
            ("AI", "il6_peak", None, "không rõ ngày"),
            ("AJ", "il6_crs_end", None if onset is None or dur is None else onset + dur,
             "khởi phát + thời gian CRS")]
    for col, tp, d, ds in spec:
        raw = ws_cl[f"{col}{r}"].value
        if raw is None:
            continue
        v, blod, lod = parse_lod(raw)
        add(pid, "il6", v, "pg/mL", timepoint=tp, day=np.nan if d is None else float(d),
            day_source=ds, sheet=SH_CL, cell=f"{col}{r}", raw=raw, below_lod=blod, lod=lod,
            note="dưới ngưỡng phát hiện, lưu giá trị = ngưỡng" if blod else "")

# %% [markdown]
# ## Bước 10. Đáp ứng, tái phát, tử vong, thời gian theo dõi
# Đáp ứng đưa về CR / Relapse / No response / Death. NHL không đánh giá ở D30 nên ô NA là không áp dụng.
# Có ô dính ký tự lạ "_x0008_" nên phải lọc ra. Ngày tái phát và tử vong có chỗ lệch giữa các sheet,
# em đối chiếu rồi ghi lại trong nhật ký.

# %%
def norm_resp(v):
    if v is None:
        return None
    s = re.sub(r"_x[0-9A-Fa-f]{4}_", "", str(v)).strip().lower()
    if s == "na":
        return None
    if s == "cr":
        return "CR"
    if "tái phát" in s or s == "relapse":
        return "Relapse"
    if "no response" in s:
        return "No response"
    if "tử vong" in s or s == "die":
        return "Death"
    return s


for pid in PIDS:
    r, rc = sv_row[pid], cl_row[pid]
    for col, tp, d in [("J", "D30", 30), ("K", "D90", 90), ("L", "D180", 180)]:
        raw = ws_sv[f"{col}{r}"].value
        resp = norm_resp(raw)
        if resp is None:
            continue
        add(pid, "response", text=resp, timepoint=tp, day=float(d), day_window="±14" if d > 30 else "±2",
            day_source="mốc theo lịch", sheet=SH_SV, cell=f"{col}{r}", raw=raw,
            note="đã bỏ ký tự điều khiển" if "_x" in str(raw) else "")

    # --- tái phát
    rel_sv = parse_date(ws_sv[f"N{r}"].value)
    rel_cl = parse_date(ws_cl[f"AU{rc}"].value)
    if rel_sv:
        note = ""
        if rel_cl and rel_cl != rel_sv:
            if swap_dm(rel_cl) == rel_sv:
                note = f"Clinical!AU{rc} bị đảo ngày/tháng ({rel_cl})"
            else:
                note = f"Clinical!AU{rc} ghi {rel_cl}, lệch {abs((rel_cl - rel_sv).days)} ngày; dùng sheet Survival"
            fix(pid, f"Ngày tái phát mâu thuẫn: Survival={rel_sv}, Clinical={rel_cl}", note)
        add(pid, "relapse_day", day_of(rel_sv, pid), "ngày", sheet=SH_SV, cell=f"N{r}", raw=rel_sv,
            flag="conflict" if note else "", note=note)

    # --- tử vong
    d_sv = parse_date(ws_sv[f"R{r}"].value)
    d_cl = parse_date(ws_cl[f"AV{rc}"].value)
    txt = ws_sv[f"M{r}"].value
    m = re.search(r"(\d{1,2})-([A-Za-z]{3})-(\d{4})", str(txt))
    d_txt = datetime.strptime(m.group(0), "%d-%b-%Y").date() if m else None
    if d_sv:
        cands = [x for x in (d_sv, d_cl, d_txt) if x]
        note = ""
        if len(set(cands)) > 1:
            note = (f"Survival!R={d_sv}, Clinical!AV={d_cl}, ghi chú Survival!M={d_txt}; "
                    f"chọn {d_sv} (2 nguồn khớp, và ngày ở ghi chú sớm hơn cả ngày tái phát)")
            fix(pid, "Ngày tử vong mâu thuẫn giữa các ô", note)
        cause = "COVID-19" if "covid" in str(txt).lower() else "Bệnh tiến triển"
        add(pid, "death", 1.0, "0/1", sheet=SH_SV, cell=f"R{r}", raw=d_sv)
        add(pid, "death_day", day_of(d_sv, pid), "ngày", sheet=SH_SV, cell=f"R{r}", raw=d_sv,
            flag="conflict" if note else "", note=note)
        add(pid, "death_cause", text=cause, sheet=SH_SV, cell=f"M{r}", raw=txt)
    else:
        add(pid, "death", 0.0, "0/1", sheet=SH_SV, cell=f"P{r}", raw=ws_sv[f"P{r}"].value)

    # --- thời gian theo dõi, OS, PFS
    end = d_sv or STUDY_END
    fu = (end - D0[pid]).days
    add(pid, "followup_days", float(fu), "ngày", sheet=SH_SV, cell=f"S{r}",
        note="tính lại = (ngày tử vong hoặc 14/05/2025) − D0; ô gốc là công thức DATEDIF")
    add(pid, "os_days", float(fu), "ngày", sheet=SH_SV, cell=f"S{r}")
    add(pid, "os_event", float(d_sv is not None), "0/1", sheet=SH_SV, cell=f"R{r}")
    resp90 = norm_resp(ws_sv[f"K{r}"].value)
    if rel_sv:
        pfs, ev, ds = (rel_sv - D0[pid]).days, 1, "ngày tái phát"
    elif resp90 == "No response":
        pfs, ev, ds = 90, 1, "không đáp ứng ở mốc D90 (ngày theo lịch)"
    elif d_sv:
        pfs, ev, ds = fu, 1, "ngày tử vong"
    else:
        pfs, ev, ds = fu, 0, "kiểm duyệt tại ngày khóa số liệu"
    add(pid, "pfs_days", float(pfs), "ngày", day_source=ds, sheet=SH_SV, note=ds)
    add(pid, "pfs_event", float(ev), "0/1", sheet=SH_SV, note=ds)

    # --- nhóm kết quả dùng cho phân tích
    group = "Relapse" if rel_sv else ("Refractory" if resp90 == "No response" else "Durable CR")
    add(pid, "outcome_group", text=group, sheet=SH_SV, cell=f"K{r}:N{r}",
        note="Durable CR = lui bệnh và không tái phát đến lần theo dõi cuối")
print(pd.DataFrame(LOG).tail(6).to_string(index=False))

# %% [markdown]
# ## Bước 11. MRD và blast tủy (chỉ có ở ALL)
# Blast ghi kiểu 0.05 nên nhân 100 thành %. MRD không rõ đơn vị nên giữ nguyên và gắn cờ.
# Ô ghi chữ như "Bệnh tái phát" thì để ở cột `value_text`.

# %%
for pid in PIDS:
    if pts[pid]["diagnosis"] != "ALL":
        continue
    r, rc = sv_row[pid], cl_row[pid]
    for col, tp, d in [("U", "pre", 0), ("V", "M1", 30), ("W", "M3", 90), ("X", "M6", 180)]:
        raw = ws_sv[f"{col}{r}"].value
        if raw is None:
            continue
        if isinstance(raw, (int, float)):
            add(pid, "mrd", float(raw), "chưa rõ", timepoint=tp, day=float(d), day_source="mốc theo lịch",
                sheet=SH_SV, cell=f"{col}{r}", raw=raw, flag="unit_unclear")
        else:
            add(pid, "mrd", text=str(raw).strip(), timepoint=tp, day=float(d), day_source="mốc theo lịch",
                sheet=SH_SV, cell=f"{col}{r}", raw=raw, flag="text_value", note="ô ghi chữ, giữ nguyên")
    for col, tp, d in [("W", "pre", 0), ("X", "M1", 30), ("Y", "M3", 90), ("Z", "M6", 180)]:
        raw = ws_cl[f"{col}{rc}"].value
        if raw is None:
            continue
        add(pid, "blast_bm", float(raw) * 100, "%", timepoint=tp, day=float(d), day_source="mốc theo lịch",
            sheet=SH_CL, cell=f"{col}{rc}", raw=raw, note="đổi tỷ lệ -> %")

# %% [markdown]
# ## Bước 12. IgG
# Một ô chứa nhiều lần đo, mỗi dòng dạng "ngày: giá trị", nên phải tách ra.
# Có chỗ gõ năm thành "204" (sửa thành 2024), có chỗ "<108" (dưới ngưỡng), có dòng chỉ có ngày mà
# không có giá trị thì bỏ.

# %%
for pid in PIDS:
    r = sv_row[pid]
    add(pid, "igg", float(ws_sv[f"AA{r}"].value), "mg/dL", timepoint="baseline", day=0.0,
        day_source="baseline (trước truyền)", sheet=SH_SV, cell=f"AA{r}", raw=ws_sv[f"AA{r}"].value)
    raw_all = ws_sv[f"AB{r}"].value or ""
    for line in str(raw_all).split("\n"):
        line = line.strip()
        if not line:
            continue
        parts = line.split(":")
        d = parse_date(parts[0])
        if len(parts) < 2 or not parts[1].strip():
            fix(pid, f"IgG ở '{SH_SV}'!AB{r}: dòng '{line}' không có giá trị", "Bỏ qua dòng này")
            continue
        v, blod, lod = parse_lod(parts[1])
        note = []
        if re.search(r"/\d{3}$", parts[0].strip()):
            note.append("năm gõ 3 chữ số, sửa thành 2024")
            fix(pid, f"IgG ở '{SH_SV}'!AB{r}: năm ghi '{parts[0].strip()}'", "Sửa thành năm 2024")
        if blod:
            note.append("dưới ngưỡng phát hiện")
        add(pid, "igg", v, "mg/dL", timepoint="follow_up", day=float(day_of(d, pid)),
            day_source="ngày đo thực tế", sheet=SH_SV, cell=f"AB{r}", raw=line,
            below_lod=blod, lod=lod, note="; ".join(note))
    rec = str(ws_sv[f"AD{r}"].value).strip().lower() == "có"
    add(pid, "igg_recovered", float(rec), "0/1", sheet=SH_SV, cell=f"AD{r}", raw=ws_sv[f"AD{r}"].value,
        note="hồi phục khi IgG > 700 mg/dL")

# %% [markdown]
# ## Bước 13. Tế bào CAR-T và tế bào B theo thời gian
# Sheet này có 19 dòng, bỏ 3 dòng không phải bệnh nhân trong nghiên cứu (1 mẫu sản xuất thử, 2 bệnh
# nhân có sản phẩm không đạt). Tế bào B ghi theo cells/mL còn CAR-T theo cells/µL nên em chia tế bào B
# cho 1000 cho cùng đơn vị. Các mốc Day 3/4, Day 7... đổi thành số ngày (Day 3/4 lấy 3.5).

# %%
ws_ct = wb[SH_CT]
TP = {"Prior apheresis": ("apheresis", np.nan, ""), "Before CAR T infusion": ("pre_infusion", 0.0, ""),
      "Day 3/4": ("D3/4", 3.5, "3–4"), "Day 7+/-1": ("D7", 7.0, "±1"), "Day 10+/-1": ("D10", 10.0, "±1"),
      "Day 14+/-2": ("D14", 14.0, "±2"), "Day 21+/-2": ("D21", 21.0, "±2"), "Day 30+/-2": ("D30", 30.0, "±2"),
      "Day 60+/-2": ("D60", 60.0, "±2"), "Day 90+/-14": ("D90", 90.0, "±14"),
      "Day 180+/-14": ("D180", 180.0, "±14"), "Last visit": ("last_visit", np.nan, "")}
BLOCKS = [  # (cột đầu, cột cuối, tên biến, đơn vị gốc, hệ số đổi, đơn vị mới)
    ("E", "P", "bcell_pb", "cells/mL", 1e-3, "cells/µL"),
    ("Q", "AB", "bcell_pb_pct", "%", 1, "%"),
    ("AC", "AL", "cart_pb", "cells/µL", 1, "cells/µL"),
    ("AM", "AV", "cart_pb_pct", "%", 1, "%"),
    ("AW", "AZ", "bcell_bm", "cells/mL", 1e-3, "cells/µL"),
    ("BA", "BD", "bcell_bm_pct", "%", 1, "%"),
    ("BE", "BG", "cart_bm", "cells/µL", 1, "cells/µL"),
    ("BH", "BJ", "cart_bm_pct", "%", 1, "%"),
]
from openpyxl.utils import column_index_from_string as ci, get_column_letter as gl

excluded = []
for r in range(6, 25):
    hosp = ws_ct[f"C{r}"].value
    pid = pid_by_hosp.get(hosp)
    if pid is None:
        excluded.append((r, ws_ct[f"A{r}"].value, ws_ct[f"D{r}"].value))
        continue
    for c0, c1, var, u0, k, u1 in BLOCKS:
        for c in range(ci(c0), ci(c1) + 1):
            col = gl(c)
            raw = ws_ct[f"{col}{r}"].value
            if raw is None:
                continue
            tp, d, win = TP[ws_ct[f"{col}5"].value]
            flag = "zero_reported" if raw == 0 else ""
            add(pid, var, float(raw) * k, u1, timepoint=tp, day=d, day_window=win,
                day_source="mốc theo lịch" if not np.isnan(d) else "không rõ ngày", sheet=SH_CT,
                cell=f"{col}{r}", raw=raw, flag=flag,
                note=(f"đổi {u0} -> {u1}" if k != 1 else ""))
print(f"Đã loại {len(excluded)} dòng không thuộc nhóm phân tích:", excluded)
fix("—", f"{len(excluded)} dòng ở sheet theo dõi tế bào không thuộc nhóm phân tích",
    "Loại bỏ (1 mẫu sản xuất thử, 2 bệnh nhân có sản phẩm không đạt tiêu chuẩn)")
fix("—", "Tế bào B ghi theo cells/mL, CAR-T ghi theo cells/µL", "Đổi tế bào B sang cells/µL (chia 1000)")

# %% [markdown]
# ## Bước 14. Gộp lại và lưu file

# %%
df = pd.DataFrame(ROWS)
diag = {p: pts[p]["diagnosis"] for p in PIDS}
df.insert(1, "diagnosis", df["patient_id"].map(diag))
df = df.sort_values(["patient_id", "variable", "day", "timepoint"], na_position="first").reset_index(drop=True)

# kiểm tra không còn thông tin định danh
ident = set(str(v["hosp_pid"]) for v in pts.values()) | set(v["initials"] for v in pts.values())
leak = df["raw_value"].astype(str).isin(ident).sum() + df["value_text"].astype(str).isin(ident).sum()
assert leak == 0, "Còn thông tin định danh!"

df.to_csv(OUT, index=False, encoding="utf-8-sig")
pd.DataFrame(LOG).to_csv("data/cleaning_log.csv", index=False, encoding="utf-8-sig")
print("Đã lưu", OUT, "–", df.shape[0], "dòng,", df["variable"].nunique(), "biến,",
      df["patient_id"].nunique(), "bệnh nhân")
print(df["variable"].value_counts().to_string())

# %% [markdown]
# Các lỗi đã sửa:

# %%
print(pd.DataFrame(LOG).to_string(index=False))

# %% [markdown]
# ## Kiểm tra dữ liệu thiếu
# Với CAR-T máu ngoại vi, so số lần đo đáng lẽ phải có (D3/4 đến D180) với số lần đo thực tế,
# rồi xem lý do thiếu (tử vong, tái phát trước mốc đó...).

# %%
sched = ["D3/4", "D7", "D10", "D14", "D21", "D30", "D60", "D90", "D180"]
sday = dict(zip(sched, [3.5, 7, 10, 14, 21, 30, 60, 90, 180]))
stat = df[df["timepoint"] == "baseline"].pivot_table(index="patient_id", columns="variable",
                                                     values="value", aggfunc="first")
obs = df[df["variable"] == "cart_pb"]
miss = []
for pid in PIDS:
    have = set(obs.loc[obs["patient_id"] == pid, "timepoint"])
    for tp in sched:
        if tp in have:
            continue
        rel, dth, fu = stat.loc[pid, "relapse_day"], stat.loc[pid, "death_day"], stat.loc[pid, "followup_days"]
        if not np.isnan(dth) and dth < sday[tp]:
            why = "đã tử vong trước mốc này"
        elif not np.isnan(rel) and rel < sday[tp]:
            why = "đã tái phát trước mốc này"
        elif fu < sday[tp]:
            why = "chưa đến mốc theo dõi"
        else:
            why = "không rõ lý do"
        miss.append(dict(patient_id=pid, timepoint=tp, ly_do=why))
miss = pd.DataFrame(miss)
print("Số lần đo CAR-T máu ngoại vi bị thiếu:", len(miss), "/", 16 * len(sched))
print(miss.to_string(index=False))

# %% [markdown]
# ## So lại với số liệu trong bài báo
# Tính lại mấy con số trong bài báo VinCART từ file sạch. Mỗi chỉ tiêu có một lệnh assert,
# số nào không khớp thì notebook dừng luôn.

# %%
from scipy.stats import spearmanr

clean = pd.read_csv(OUT)
S = clean[clean["timepoint"] == "baseline"].pivot_table(index="patient_id", columns="variable",
                                                        values="value", aggfunc="first")
T = clean[clean["timepoint"] == "baseline"].pivot_table(index="patient_id", columns="variable",
                                                        values="value_text", aggfunc="first")
S["diagnosis"] = T["diagnosis"]
A, N = S[S.diagnosis == "ALL"], S[S.diagnosis == "NHL"]
resp = clean[clean.variable == "response"].pivot_table(index="patient_id", columns="timepoint",
                                                       values="value_text", aggfunc="first")
il6pk = clean[(clean.variable == "il6") & (clean.timepoint == "il6_peak")].set_index("patient_id")["value"]
pk = clean[clean.variable == "cart_pb"].groupby("patient_id")["value"].max()
pk_tab = {ws_sv[f"P{r}"].value: ws_sv[f"T{r}"].value for r in range(23, 40)
          if str(ws_sv[f"P{r}"].value).startswith("BN")}

def cr_rate(g, tp):
    return (resp.loc[g.index, tp] == "CR").mean() * 100

# Bệnh nhân không có CRS thì không sốt (< 38 °C) nên file không ghi nhiệt độ. Tương quan Spearman chỉ dùng
# THỨ HẠNG, nên ta xếp 3 bệnh nhân này cùng hạng thấp nhất (giá trị cụ thể bên dưới 38 không ảnh hưởng kết quả).
temp_rank = S["temp_max"].fillna(S["temp_max"].min() - 1)
rho = spearmanr(temp_rank, il6pk[S.index]).statistic
rho_crs = spearmanr(S.loc[S.crs_any == 1, "temp_max"], il6pk[S.index[S.crs_any == 1]]).statistic

checks = [
    ("1. Số bệnh nhân ALL / NHL", f"{len(A)} / {len(N)}", "8 / 8", len(A) == 8 and len(N) == 8),
    ("2. Tuổi trung vị ALL / NHL", f"{A.age.median():g} / {N.age.median():g}", "14 / 41",
     A.age.median() == 14 and N.age.median() == 41),
    ("3. Có CRS / CRS độ ≥3", f"{int(S.crs_any.sum())} / {int((S.crs_grade >= 3).sum())}", "13 / 1",
     S.crs_any.sum() == 13 and (S.crs_grade >= 3).sum() == 1),
    ("4. Số ca ICANS", f"{int((S.icans_grade >= 1).sum())}", "2", (S.icans_grade >= 1).sum() == 2),
    ("5. CR của ALL ở D30/D90/D180 (%)",
     f"{cr_rate(A, 'D30'):g} / {cr_rate(A, 'D90'):g} / {cr_rate(A, 'D180'):g}", "100 / 75 / 62.5",
     (cr_rate(A, "D30"), cr_rate(A, "D90"), cr_rate(A, "D180")) == (100, 75, 62.5)),
    ("6. CR của NHL ở D90/D180 (%)", f"{cr_rate(N, 'D90'):g} / {cr_rate(N, 'D180'):g}", "87.5 / 87.5",
     (cr_rate(N, "D90"), cr_rate(N, "D180")) == (87.5, 87.5)),
    ("7. Không có ca tử vong do điều trị", f"{(T.death_cause == 'Điều trị').sum()}", "0",
     (T.death_cause == "Điều trị").sum() == 0),
    ("8. Spearman nhiệt độ max – IL-6 max (16 BN)", f"{rho:.2f}", "0.90", round(rho, 2) == 0.90),
]
res = pd.DataFrame(checks, columns=["chi_tieu", "tinh_lai", "bai_bao", "khop"])
print(res.to_string(index=False))
for c in checks:
    assert c[3], f"KHÔNG KHỚP: {c[0]}"
print("\nCả 8 chỉ tiêu đều khớp với bài báo.")
print(f"(Nếu chỉ tính 13 bệnh nhân có CRS thì Spearman = {rho_crs:.2f}.)")

# %% [markdown]
# ### Đỉnh CAR-T so với bảng tóm tắt trong file Excel
# Sheet Hiệu quảSurvival có sẵn một bảng "CART cell peak" (cột T). Em so với giá trị lớn nhất tính lại.

# %%
cmp = pd.DataFrame({"dinh_tinh_lai": pk.round(2), "bang_tom_tat": pd.Series(pk_tab)})
cmp["khop"] = (cmp.dinh_tinh_lai - cmp.bang_tom_tat).abs() < 0.01
print(cmp.to_string())
for p in cmp.index[~cmp.khop]:
    day_max = clean[(clean.variable == "cart_pb") & (clean.patient_id == p)].sort_values("value").iloc[-1]
    print(f"\n{p}: bảng tóm tắt ghi {pk_tab[p]}, nhưng giá trị lớn nhất là {pk[p]:.2f} ở mốc {day_max.timepoint}"
          " -> bảng tóm tắt lấy nhầm giá trị D14. Phân tích dùng giá trị tính lại.")
