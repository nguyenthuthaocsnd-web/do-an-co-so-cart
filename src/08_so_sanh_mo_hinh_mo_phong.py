# %% [markdown]
# # So sánh các mô hình trên dữ liệu mô phỏng
#
# Trên 16 bệnh nhân thật, các mô hình không tách bạch được với nhau: AUC dao
# động từ 0,33 tới 1,0 tùy cách chia dữ liệu. File này chạy lại đúng 6 mô hình
# đó trên bộ mô phỏng 500 bệnh nhân, để trả lời câu hỏi "mô hình nào tốt hơn".
#
# Các bước:
#  1. Chia 350 huấn luyện / 150 kiểm tra.
#  2. Chạy hai cấu hình: để tham số cố định như báo cáo, và tinh chỉnh tham số
#     bằng tìm kiếm lưới trên tập huấn luyện.
#  3. Đánh giá trên tập kiểm tra, kèm khoảng tin cậy 95% của AUC.
#  4. Kiểm định chéo lặp lại để so sánh các mô hình theo cặp.
#  5. Vẽ đường học theo cỡ mẫu, để thấy cần bao nhiêu bệnh nhân mới kết luận được.
#  6. Chạy lại trên bộ dữ liệu sinh bằng cơ chế khác, để xem kết luận có đổi không.

# %%
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
SEED = 42
try:                                   # chạy bằng python src/...py
    GOC = Path(__file__).resolve().parent
except NameError:                      # chạy trong notebook
    GOC = Path.cwd() / "src"
THU_MUC = GOC.parent
DATA, HINH = THU_MUC / "data", THU_MUC / "figures"
HINH.mkdir(exist_ok=True)

BIEN = ["nhom_ALL", "tuoi", "nam", "so_phac_do", "khang_tri", "lieu_cart",
        "igg_nen", "il6_truoc", "bcell_gan_tach", "bcell_truoc_truyen"]

# %% [markdown]
# ## 1. Dữ liệu

# %%
mp = pd.read_csv(DATA / "mo_phong_500.csv")
X, y = mp[BIEN].values, mp.tocilizumab.values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=150, stratify=y, random_state=SEED)
print(f"Huấn luyện {len(y_tr)} bệnh nhân ({y_tr.mean():.1%} cần thuốc), "
      f"kiểm tra {len(y_te)} ({y_te.mean():.1%} cần thuốc)")

# %% [markdown]
# ## 2. Sáu mô hình, hai cấu hình

# %%
def co_dinh():
    """Cấu hình giống hệt báo cáo chạy trên 16 bệnh nhân thật."""
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=2, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=SEED)),
    }


LUOI = {
    "Logistic Regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                            {"logisticregression__C": [0.03, 0.1, 0.3, 1, 3, 10]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                      {"max_depth": [2, 3, 4, 5, 6, None], "min_samples_leaf": [1, 5, 10]}),
    "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
                      {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 5]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED),
                          {"learning_rate": [0.03, 0.1], "max_depth": [2, 3], "n_estimators": [100, 300]}),
    "SVM (RBF)": (make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=SEED)),
                  {"svc__C": [0.3, 1, 3, 10], "svc__gamma": ["scale", 0.05, 0.2]}),
}


def auc_khoang_tin_cay(y_that, diem, lan=2000, seed=SEED):
    """Khoảng tin cậy 95% của AUC bằng bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(y_that)
    ra = []
    for _ in range(lan):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_that[idx])) < 2:
            continue
        ra.append(roc_auc_score(y_that[idx], diem[idx]))
    return float(np.percentile(ra, 2.5)), float(np.percentile(ra, 97.5))


def danh_gia(ten, mo_hinh, X_tr, y_tr, X_te, y_te):
    mo_hinh.fit(X_tr, y_tr)
    du_doan = mo_hinh.predict(X_te)
    diem = (mo_hinh.predict_proba(X_te)[:, 1] if hasattr(mo_hinh, "predict_proba")
            else mo_hinh.decision_function(X_te))
    auc = roc_auc_score(y_te, diem) if len(np.unique(diem)) > 1 else 0.5
    thap, cao = auc_khoang_tin_cay(y_te, diem)
    tn, fp, fn, tp = confusion_matrix(y_te, du_doan, labels=[0, 1]).ravel()
    return {
        "Mô hình": ten,
        "Accuracy": accuracy_score(y_te, du_doan),
        "Precision": precision_score(y_te, du_doan, zero_division=0),
        "Recall": recall_score(y_te, du_doan, zero_division=0),
        "F1": f1_score(y_te, du_doan, zero_division=0),
        "AUC": auc, "AUC_thap": thap, "AUC_cao": cao,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }, diem


# %%
print("\n--- Cấu hình cố định (giống báo cáo) ---")
bang_cd, diem_cd = [], {}
for ten, m in co_dinh().items():
    kq, diem = danh_gia(ten, m, X_tr, y_tr, X_te, y_te)
    bang_cd.append(kq)
    diem_cd[ten] = diem
bang_cd = pd.DataFrame(bang_cd)
print(bang_cd.round(3).to_string(index=False))

# %%
print("\n--- Sau khi tinh chỉnh tham số trên tập huấn luyện ---")
bang_tc, diem_tc, tham_so_tot = [], {}, {}
bang_tc.append(danh_gia("Dummy", DummyClassifier(strategy="most_frequent"),
                        X_tr, y_tr, X_te, y_te)[0])
for ten, (m, luoi) in LUOI.items():
    gs = GridSearchCV(m, luoi, scoring="roc_auc", cv=5, n_jobs=-1)
    gs.fit(X_tr, y_tr)
    tham_so_tot[ten] = gs.best_params_
    kq, diem = danh_gia(ten, gs.best_estimator_, X_tr, y_tr, X_te, y_te)
    bang_tc.append(kq)
    diem_tc[ten] = diem
    print(f"  {ten}: {gs.best_params_}")
bang_tc = pd.DataFrame(bang_tc)
print(bang_tc.round(3).to_string(index=False))

bang_cd.to_csv(HINH / "mp_ket_qua_co_dinh.csv", index=False)
bang_tc.to_csv(HINH / "mp_ket_qua_tinh_chinh.csv", index=False)

# %% [markdown]
# ## 3. Kiểm định chéo lặp lại và so sánh theo cặp

# %%
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
diem_cv = {}
for ten, m in co_dinh().items():
    if ten == "Dummy":
        diem_cv[ten] = np.full(25, 0.5)
        continue
    diem_cv[ten] = cross_val_score(m, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)

bang_cv = pd.DataFrame({
    "Mô hình": list(diem_cv),
    "AUC_tb": [v.mean() for v in diem_cv.values()],
    "AUC_sd": [v.std(ddof=1) for v in diem_cv.values()],
    "AUC_min": [v.min() for v in diem_cv.values()],
    "AUC_max": [v.max() for v in diem_cv.values()],
}).sort_values("AUC_tb", ascending=False)
print("\n--- Kiểm định chéo 5-fold lặp 5 lần (25 lượt) ---")
print(bang_cv.round(3).to_string(index=False))

tot_nhat = bang_cv.iloc[0]["Mô hình"]
so_sanh = []
for ten in diem_cv:
    if ten == tot_nhat:
        continue
    hieu = diem_cv[tot_nhat] - diem_cv[ten]
    p = wilcoxon(hieu).pvalue if np.any(hieu != 0) else 1.0
    so_sanh.append({"So với": ten, "Chênh AUC": hieu.mean(),
                    "p": p, "p sau Bonferroni": min(1.0, p * (len(diem_cv) - 1))})
so_sanh = pd.DataFrame(so_sanh)
print(f"\nSo {tot_nhat} với từng mô hình còn lại (kiểm định Wilcoxon trên 25 lượt):")
print(so_sanh.round(4).to_string(index=False))

bang_cv.to_csv(HINH / "mp_ket_qua_cv.csv", index=False)
so_sanh.to_csv(HINH / "mp_so_sanh_cap.csv", index=False)

# %% [markdown]
# ## 4. Cần bao nhiêu bệnh nhân thì mới kết luận được?
#
# Em huấn luyện trên các cỡ mẫu khác nhau rồi đo AUC trên cùng một tập kiểm
# tra lớn (2.000 bệnh nhân sinh riêng). Lặp 10 lần cho mỗi cỡ mẫu.

# %%
spec = importlib.util.spec_from_file_location("gen", GOC / "07_sinh_du_lieu_mo_phong.py")
# chạy lại bộ sinh dữ liệu để lấy tập kiểm tra lớn, không in lại thông tin
import contextlib, io
gen = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(gen)

lon = gen.sinh_du_lieu(2000, seed=777)
X_lon, y_lon = lon[BIEN].values, lon.tocilizumab.values
print(f"Tập kiểm tra lớn: {len(y_lon)} bệnh nhân, {y_lon.mean():.1%} cần thuốc")

CO_MAU = [16, 32, 64, 125, 250, 500]
LAP = 10
duong_hoc = []
for n in CO_MAU:
    for lan in range(LAP):
        rng = np.random.default_rng(1000 + lan)
        pool = gen.sinh_du_lieu(n, seed=5000 + lan * 17 + n)
        Xn, yn = pool[BIEN].values, pool.tocilizumab.values
        if len(np.unique(yn)) < 2:
            continue
        for ten, m in co_dinh().items():
            if ten == "Dummy":
                duong_hoc.append({"n": n, "lan": lan, "Mô hình": ten, "AUC": 0.5})
                continue
            m.fit(Xn, yn)
            auc = roc_auc_score(y_lon, m.predict_proba(X_lon)[:, 1])
            duong_hoc.append({"n": n, "lan": lan, "Mô hình": ten, "AUC": auc})
    print(f"  xong cỡ mẫu n = {n}")

duong_hoc = pd.DataFrame(duong_hoc)
tom_tat_dh = duong_hoc.groupby(["n", "Mô hình"]).AUC.agg(["mean", "std"]).reset_index()
print("\n--- AUC theo cỡ mẫu huấn luyện ---")
print(tom_tat_dh.pivot(index="n", columns="Mô hình", values="mean").round(3).to_string())
duong_hoc.to_csv(HINH / "mp_duong_hoc.csv", index=False)

# %% [markdown]
# ## 5. Kết luận có đổi không nếu cơ chế sinh dữ liệu khác đi?
#
# Bộ thứ hai sinh bằng cơ chế chỉ có phần tuyến tính, không có ngưỡng và
# tương tác. Nếu thứ hạng các mô hình đảo lại thì nghĩa là kết luận ở trên
# phụ thuộc vào cách em sinh dữ liệu, chứ không phải tính chất chung.

# %%
mp2 = pd.read_csv(DATA / "mo_phong_500_tuyen_tinh.csv")
X2, y2 = mp2[BIEN].values, mp2.tocilizumab.values
bang_tt = []
for ten, m in co_dinh().items():
    if ten == "Dummy":
        bang_tt.append({"Mô hình": ten, "AUC_tb": 0.5, "AUC_sd": 0.0})
        continue
    d = cross_val_score(m, X2, y2, cv=cv, scoring="roc_auc", n_jobs=-1)
    bang_tt.append({"Mô hình": ten, "AUC_tb": d.mean(), "AUC_sd": d.std(ddof=1)})
bang_tt = pd.DataFrame(bang_tt).sort_values("AUC_tb", ascending=False)
print("\n--- Cơ chế tuyến tính (kiểm tra độ bền) ---")
print(bang_tt.round(3).to_string(index=False))
bang_tt.to_csv(HINH / "mp_ket_qua_tuyen_tinh.csv", index=False)

# %% [markdown]
# ## 6. Mô hình có tìm lại được đúng các biến quan trọng không?

# %%
gb = GradientBoostingClassifier(random_state=SEED).fit(X, y)
quan_trong = (pd.DataFrame({"Biến": BIEN, "Mức quan trọng": gb.feature_importances_})
              .sort_values("Mức quan trọng", ascending=False))
print("\n--- Mức quan trọng của biến (Gradient Boosting trên 500 bệnh nhân) ---")
print(quan_trong.round(3).to_string(index=False))
print("\nCơ chế thật dùng: bcell_gan_tach, igg_nen (qua tương tác), lieu_cart, il6_truoc, tuoi, nhom_ALL")
quan_trong.to_csv(HINH / "mp_quan_trong_bien.csv", index=False)

# %%
with open(HINH / "mp_tom_tat.json", "w", encoding="utf-8") as f:
    json.dump({
        "tham_so_tot_nhat": tham_so_tot,
        "mo_hinh_tot_nhat_cv": tot_nhat,
        "auc_cv": {k: [float(v.mean()), float(v.std(ddof=1))] for k, v in diem_cv.items()},
    }, f, indent=2, ensure_ascii=False)
print("\nĐã lưu toàn bộ kết quả vào thư mục figures/")
