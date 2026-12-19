# %% [markdown]
# # Nhiệm vụ 4 mở rộng (phần 2): kiểm chứng trên dữ liệu thật bên ngoài
#
# Phần mô phỏng ở file 07 và 08 đã trả lời được câu hỏi "mô hình nào tốt hơn",
# nhưng dữ liệu đó do em tự sinh. Người đọc có quyền nghi ngờ: biết đâu kết
# luận chỉ đúng với đúng cái cơ chế em đặt ra.
#
# Nên em tìm thêm dữ liệu **thật**. Dữ liệu CAR-T công khai ở mức từng bệnh
# nhân thì không có: những nguồn em tìm được (Mendeley Data, các bài báo về
# CRS) chỉ công bố số liệu tổng hợp theo nghiên cứu, không có bảng từng bệnh
# nhân để tải về. Vì vậy em dùng hai bộ dữ liệu y khoa thật đi kèm sẵn trong
# scikit-learn, cả hai đều là dữ liệu bảng và phân loại hai lớp giống Nhiệm vụ 4:
#
#  - Diabetes (Efron và cộng sự, 2004): 442 bệnh nhân, 10 biến nền, nhãn là
#    bệnh tiến triển nhanh hay chậm sau một năm.
#  - Breast Cancer Wisconsin (UCI): 569 bệnh nhân, 30 biến, nhãn ác tính hay lành tính.
#
# Bộ Diabetes gần với bài toán của em nhất: cũng 10 biến đo tại thời điểm ban
# đầu, và bài toán khó vừa phải. Bộ Breast Cancer dễ hơn nhiều, em đưa vào để
# xem kết luận có đổi khi bài toán dễ đi hay không.
#
# Hai bộ này không phải CAR-T nên em không dùng chúng để nói bất cứ điều gì về
# CRS. Em dùng chúng cho hai việc:
#
#  1. Chạy lại đúng 6 mô hình và đúng cách đánh giá của Nhiệm vụ 4 trên dữ liệu
#     thật đủ lớn, xem thứ hạng ra sao.
#  2. Quan trọng hơn: cắt dữ liệu xuống còn đúng 16 bệnh nhân rồi lặp lại nhiều
#     lần, để đo xem với cỡ mẫu bằng VinCART thì kết luận "mô hình nào tốt hơn"
#     có đáng tin không. Ở đây em biết trước đáp án (tính từ cả bộ dữ liệu), nên
#     đo được tỷ lệ chọn đúng.

# %%
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

SEED = 2026
SO_LAN_CAT = 120          # số lần cắt ngẫu nhiên xuống 16 bệnh nhân
CAC_CO = [16, 24, 40, 80, 160, 320]
LAN_LAP = 30

try:
    GOC = Path(__file__).resolve().parent
except NameError:
    GOC = Path.cwd() / "src"
HINH = GOC.parent / "figures"
HINH.mkdir(exist_ok=True)

# %% [markdown]
# ## 1. Hai bộ dữ liệu

# %%
def doc_tieu_duong():
    d = load_diabetes()
    # Nhãn gốc là số đo mức tiến triển bệnh sau 1 năm. Em cắt ở trung vị thành
    # hai nhóm tiến triển nhanh / chậm để thành bài toán phân loại hai lớp.
    return d.data, (d.target > np.median(d.target)).astype(int)


def doc_ung_thu_vu():
    d = load_breast_cancer()
    return d.data, (d.target == 0).astype(int)      # 1 = ác tính


CAC_BO = {
    "tieu_duong": ("Diabetes (442 bệnh nhân, 10 biến)", doc_tieu_duong),
    "ung_thu_vu": ("Breast Cancer Wisconsin (569 bệnh nhân, 30 biến)", doc_ung_thu_vu),
}

# %% [markdown]
# ## 2. Sáu mô hình, giữ nguyên cấu hình của Nhiệm vụ 4

# %%
def sau_mo_hinh(seed=SEED):
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=2, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=seed)),
    }


TEN_MH = list(sau_mo_hinh())
KHONG_DUMMY = [t for t in TEN_MH if t != "Dummy"]


def diem_du_doan(mo_hinh, X_te):
    if hasattr(mo_hinh, "predict_proba"):
        return mo_hinh.predict_proba(X_te)[:, 1]
    return mo_hinh.decision_function(X_te)


# %% [markdown]
# ## 3. Ba thí nghiệm, chạy giống nhau cho cả hai bộ

# %%
def chay_toan_bo(X, y):
    """Kiểm định chéo 5 phần lặp 10 lần trên toàn bộ dữ liệu: đây là đáp án đúng."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    return {ten: cross_val_score(m, X, y, scoring="roc_auc", cv=cv, n_jobs=2)
            for ten, m in sau_mo_hinh().items()}


def mot_lan_cat(X, y, lay, lan):
    """Một lần cắt 16 bệnh nhân rồi chạy leave-one-out đúng như báo cáo."""
    Xs, ys = X[lay], y[lay]
    ra = {}
    for ten in TEN_MH:
        diem = np.zeros(16)
        for i in range(16):
            tr = np.arange(16) != i
            m = sau_mo_hinh(seed=SEED + lan)[ten]
            m.fit(Xs[tr], ys[tr])
            diem[i] = diem_du_doan(m, Xs[~tr])[0]
        ra[ten] = roc_auc_score(ys, diem) if len(np.unique(diem)) > 1 else 0.5
    return ra


def chay_n16(X, y):
    """Lặp nhiều lần việc cắt xuống 16 bệnh nhân (9 dương / 7 âm như VinCART)."""
    rng = np.random.default_rng(SEED)
    duong, am = np.where(y == 1)[0], np.where(y == 0)[0]
    cac_lan = [np.concatenate([rng.choice(duong, 9, replace=False),
                               rng.choice(am, 7, replace=False)])
               for _ in range(SO_LAN_CAT)]
    ket_qua = Parallel(n_jobs=2)(delayed(mot_lan_cat)(X, y, lay, lan)
                                 for lan, lay in enumerate(cac_lan))
    return pd.DataFrame(ket_qua)


def chay_duong_hoc(X, y):
    """Huấn luyện trên n bệnh nhân, đo AUC trên một tập kiểm tra lớn cố định."""
    X_con, X_te, y_con, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SEED)
    rng = np.random.default_rng(SEED + 1)
    duong, am = np.where(y_con == 1)[0], np.where(y_con == 0)[0]
    viec = []
    for n in CAC_CO:
        n_d = min(len(duong), max(2, round(n * 9 / 16)))
        n_a = min(len(am), n - n_d)
        for lap in range(LAN_LAP):
            lay = np.concatenate([rng.choice(duong, n_d, replace=False),
                                  rng.choice(am, n_a, replace=False)])
            for ten in KHONG_DUMMY:
                viec.append((n, lap, ten, lay))

    def mot_viec(n, lap, ten, lay):
        m = sau_mo_hinh(seed=SEED + lap)[ten]
        m.fit(X_con[lay], y_con[lay])
        return {"n": n, "lap": lap, "Mô hình": ten,
                "AUC": roc_auc_score(y_te, diem_du_doan(m, X_te))}

    return pd.DataFrame(Parallel(n_jobs=2)(delayed(mot_viec)(*v) for v in viec))


# %% [markdown]
# ## 4. Chạy và lưu kết quả

# %%
tom_tat = {}
for ma, (nhan, doc) in CAC_BO.items():
    print(f"\n{'=' * 64}\n{nhan}\n{'=' * 64}", flush=True)
    X, y = doc()
    print(f"  {len(y)} bệnh nhân, {X.shape[1]} biến, lớp dương {y.mean():.1%}", flush=True)

    diem_cv = chay_toan_bo(X, y)
    bang_cv = (pd.DataFrame({"Mô hình": TEN_MH,
                             "AUC_tb": [diem_cv[t].mean() for t in TEN_MH],
                             "AUC_sd": [diem_cv[t].std() for t in TEN_MH]})
               .sort_values("AUC_tb", ascending=False).reset_index(drop=True))
    bang_cv.to_csv(HINH / f"that_{ma}_cv.csv", index=False)
    tot_nhat = bang_cv.iloc[0]["Mô hình"]
    print("\n  AUC trên toàn bộ dữ liệu:", flush=True)
    print(bang_cv.round(3).to_string(index=False), flush=True)

    hang = []
    for ten in TEN_MH:
        if ten == tot_nhat:
            continue
        chenh = diem_cv[tot_nhat] - diem_cv[ten]
        p = wilcoxon(diem_cv[tot_nhat], diem_cv[ten]).pvalue if np.any(chenh != 0) else 1.0
        hang.append({"So với": ten, "Chênh AUC": chenh.mean(),
                     "p": p, "p sau Bonferroni": min(1.0, p * 5)})
    pd.DataFrame(hang).sort_values("Chênh AUC").to_csv(
        HINH / f"that_{ma}_so_sanh_cap.csv", index=False)

    print(f"\n  Cắt xuống 16 bệnh nhân, lặp {SO_LAN_CAT} lần...", flush=True)
    n16 = chay_n16(X, y)
    n16.to_csv(HINH / f"that_{ma}_n16_auc.csv", index=False)
    thang = n16[KHONG_DUMMY].idxmax(axis=1).value_counts(normalize=True)
    bang_n16 = pd.DataFrame({
        "Mô hình": KHONG_DUMMY,
        "AUC_toan_bo": [diem_cv[t].mean() for t in KHONG_DUMMY],
        "AUC_tb_n16": [n16[t].mean() for t in KHONG_DUMMY],
        "AUC_sd_n16": [n16[t].std() for t in KHONG_DUMMY],
        "AUC_5%": [np.percentile(n16[t], 5) for t in KHONG_DUMMY],
        "AUC_95%": [np.percentile(n16[t], 95) for t in KHONG_DUMMY],
        "Ty_le_thang_n16": [thang.get(t, 0.0) for t in KHONG_DUMMY],
    }).sort_values("AUC_toan_bo", ascending=False)
    bang_n16.to_csv(HINH / f"that_{ma}_n16_tom_tat.csv", index=False)
    print(bang_n16.round(3).to_string(index=False), flush=True)

    print("\n  Đường học theo cỡ mẫu...", flush=True)
    dh = chay_duong_hoc(X, y)
    dh.to_csv(HINH / f"that_{ma}_duong_hoc.csv", index=False)
    ty_le = []
    for n in CAC_CO:
        con = dh[dh.n == n].pivot_table(index="lap", columns="Mô hình", values="AUC")
        ty_le.append({"n": n, "Ty_le_chon_dung": float((con.idxmax(axis=1) == tot_nhat).mean())})
    ty_le = pd.DataFrame(ty_le)
    ty_le.to_csv(HINH / f"that_{ma}_ty_le_chon_dung.csv", index=False)
    print(ty_le.to_string(index=False), flush=True)

    tom_tat[ma] = {
        "ten": nhan,
        "so_benh_nhan": int(len(y)),
        "so_bien": int(X.shape[1]),
        "mo_hinh_tot_nhat": tot_nhat,
        "auc_toan_bo": {t: [float(diem_cv[t].mean()), float(diem_cv[t].std())] for t in TEN_MH},
        "ty_le_thang_n16": {t: float(thang.get(t, 0.0)) for t in KHONG_DUMMY},
        "ty_le_chon_dung_theo_n": {int(r[1]): float(r[2]) for r in ty_le.itertuples()},
        "auc_sd_n16": {t: float(n16[t].std()) for t in KHONG_DUMMY},
    }

with open(HINH / "that_tom_tat.json", "w", encoding="utf-8") as f:
    json.dump(tom_tat, f, ensure_ascii=False, indent=2)
print("\nĐã lưu toàn bộ kết quả vào thư mục figures/", flush=True)
