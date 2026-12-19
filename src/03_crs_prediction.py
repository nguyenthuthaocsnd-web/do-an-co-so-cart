# %% [markdown]
# # Nhiệm vụ 4: Dự đoán CRS bằng học máy
#
# Mục tiêu chính: dự đoán bệnh nhân có bị **CRS cần dùng tocilizumab** hay không (9/16 BN).
# Không làm CRS độ ≥ 3 vì chỉ có đúng 1 ca (BN05).
# Bài toán "có CRS hay không" (13/16) để ở cuối notebook như một bài toán phụ.
#
# Chỉ dùng các biến có **trước khi truyền** CAR-T. CRS thường khởi phát rất sớm (trung vị ngày 1),
# nên nếu dùng số liệu sau truyền thì coi như mô hình đã biết trước đáp án.

# %%
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200,
                     "axes.spines.top": False, "axes.spines.right": False})
SEED = 42

# %% [markdown]
# ## 1. Lấy các biến đầu vào
# Tất cả lấy từ file đã làm sạch `cart_cleaned.csv`. Gồm 10 biến:
# nhóm bệnh, tuổi, giới, số phác đồ trước, có kháng trị không, liều CAR-T,
# IgG nền, IL-6 trước truyền, tế bào B máu ngoại vi lúc gạn tách và trước truyền.

# %%
df = pd.read_csv("data/cart_cleaned.csv")
base = df[df.timepoint == "baseline"]
num = base.pivot_table(index="patient_id", columns="variable", values="value", aggfunc="first")
txt = base.pivot_table(index="patient_id", columns="variable", values="value_text", aggfunc="first")

il6 = df[(df.variable == "il6") & (df.timepoint == "il6_pre")].set_index("patient_id")
bcell = df[df.variable == "bcell_pb"]
igg = df[(df.variable == "igg") & (df.timepoint == "baseline")].set_index("patient_id")

X = pd.DataFrame(index=num.index)
X["nhom_ALL"] = (txt.diagnosis == "ALL").astype(int)
X["tuoi"] = num.age
X["nam"] = (txt.sex == "Male").astype(int)
X["so_phac_do"] = num.n_prior_lines
X["khang_tri"] = txt.disease_status.str.contains("Refractory").astype(int)
X["lieu_cart"] = num.cart_dose
X["igg_nen"] = igg.value
# IL-6 dưới ngưỡng phát hiện thì lấy một nửa ngưỡng
X["il6_truoc"] = np.where(il6.below_lod, il6.value / 2, il6.value)
X["bcell_gan_tach"] = bcell[bcell.timepoint == "apheresis"].set_index("patient_id").value
X["bcell_truoc_truyen"] = bcell[bcell.timepoint == "pre_infusion"].set_index("patient_id").value

y = num.tocilizumab.astype(int)       # 1 = cần tocilizumab
y_crs = num.crs_any.astype(int)       # bài toán phụ

TEN = {"nhom_ALL": "Nhóm ALL", "tuoi": "Tuổi", "nam": "Giới nam", "so_phac_do": "Số phác đồ trước",
       "khang_tri": "Kháng trị", "lieu_cart": "Liều CAR-T", "igg_nen": "IgG nền",
       "il6_truoc": "IL-6 trước truyền", "bcell_gan_tach": "B-cell lúc gạn tách",
       "bcell_truoc_truyen": "B-cell trước truyền"}

print(X.round(2).assign(can_toci=y).sort_values("can_toci").to_string())
print("\nCần tocilizumab:", y.sum(), "/", len(y))
X.assign(tocilizumab=y, crs_any=y_crs).to_csv("data/model_features.csv", encoding="utf-8-sig")

# %% [markdown]
# Thử so sánh nhanh từng biến giữa 2 nhóm bằng Mann–Whitney trước khi chạy mô hình.

# %%
so_sanh = []
for c in X.columns:
    a, b = X.loc[y == 1, c], X.loc[y == 0, c]
    so_sanh.append([TEN[c], a.median(), b.median(), mannwhitneyu(a, b).pvalue])
so_sanh = pd.DataFrame(so_sanh, columns=["bien", "trung_vi_can_thuoc", "trung_vi_khong", "p"])
print(so_sanh.sort_values("p").round(3).to_string(index=False))

# %% [markdown]
# ## 2. Các mô hình
# Siêu tham số để cố định luôn, không tinh chỉnh. Có 16 bệnh nhân thì không đủ để tách thêm
# một tập validation, mà chỉnh tham số trên chính tập đánh giá thì kết quả sẽ đẹp giả.
#
# Dummy luôn đoán "cần thuốc", dùng làm mốc so sánh.

# %%
def tao_mo_hinh():
    return {
        "Dummy": DummyClassifier(strategy="constant", constant=1),
        "Logistic Regression": make_pipeline(SimpleImputer(), StandardScaler(),
                                             LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=2, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
    }

TEN_MH = list(tao_mo_hinh())

# %% [markdown]
# ## 3. Leave-one-out
# Mỗi lần bỏ ra 1 bệnh nhân, train trên 15 người còn lại rồi dự đoán người bị bỏ ra. Làm 16 lần.

# %%
def loo(X, y):
    xs = {}
    for ten in TEN_MH:
        p = np.zeros(len(y))
        for tr, te in LeaveOneOut().split(X):
            m = tao_mo_hinh()[ten].fit(X.iloc[tr], y.iloc[tr])
            p[te] = m.predict_proba(X.iloc[te])[:, 1]
        xs[ten] = p
    return pd.DataFrame(xs, index=X.index)

# %% [markdown]
# AUC tính từ leave-one-out bị lệch khi mẫu quá nhỏ, nên AUC ở đây tính theo **leave-pair-out**:
# mỗi lần giữ ra 1 người cần thuốc và 1 người không cần, train trên 14 người còn lại,
# xem mô hình có cho người cần thuốc điểm cao hơn không. Có 9 × 7 = 63 cặp.

# %%
def auc_lpo(X, y, ten):
    if ten == "Dummy":
        return 0.5
    duong, am = np.where(y == 1)[0], np.where(y == 0)[0]
    diem = []
    for i in duong:
        for j in am:
            tr = np.setdiff1d(np.arange(len(y)), [i, j])
            m = tao_mo_hinh()[ten].fit(X.iloc[tr], y.iloc[tr])
            pi, pj = m.predict_proba(X.iloc[[i, j]])[:, 1]
            diem.append(1 if pi > pj else 0.5 if pi == pj else 0)
    return np.mean(diem)


def bang_ket_qua(X, y, P):
    rows = []
    for ten in TEN_MH:
        du_doan = (P[ten] >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, du_doan, labels=[0, 1]).ravel()
        rows.append({"Mô hình": ten,
                     "Accuracy": accuracy_score(y, du_doan),
                     "Precision": precision_score(y, du_doan, zero_division=0),
                     "Recall": recall_score(y, du_doan),
                     "F1": f1_score(y, du_doan),
                     "ROC-AUC (LPO)": auc_lpo(X, y, ten),
                     "TP/FP/FN/TN": f"{tp}/{fp}/{fn}/{tn}"})
    return pd.DataFrame(rows).set_index("Mô hình")


P = loo(X, y)
KQ = bang_ket_qua(X, y, P)
print(KQ.round(2).to_string())

# %% [markdown]
# ## 4. Đường ROC

# %%
MAU = {"Logistic Regression": "#257de0", "Decision Tree": "#f47230", "Random Forest": "#00b894",
       "Gradient Boosting": "#6a4ce2", "SVM (RBF)": "#c13aa3"}

fig, ax = plt.subplots(figsize=(6, 5))
for ten, mau in MAU.items():
    fpr, tpr, _ = roc_curve(y, P[ten])
    ax.plot(fpr, tpr, color=mau, lw=2, label=f"{ten} ({KQ.loc[ten, 'ROC-AUC (LPO)']:.2f})")
ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
ax.set_xlabel("Tỷ lệ báo động nhầm (1 − độ đặc hiệu)")
ax.set_ylabel("Tỷ lệ bắt đúng ca cần thuốc (độ nhạy)")
ax.legend(title="AUC (leave-pair-out)", fontsize=8, title_fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig("figures/fig12_roc.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. So sánh các chỉ số và ma trận nhầm lẫn

# %%
chi_so = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC (LPO)"]
fig, ax = plt.subplots(figsize=(9, 4))
w = 0.15
for k, (ten, mau) in enumerate(MAU.items()):
    ax.bar(np.arange(len(chi_so)) + (k - 2) * w, KQ.loc[ten, chi_so], width=w - 0.02, color=mau, label=ten)
ax.axhline(0.5, color="gray", ls="--", lw=1)
ax.set_xticks(range(len(chi_so)), chi_so)
ax.set_ylim(0, 1.05)
ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
fig.tight_layout()
fig.savefig("figures/fig13_metrics.png", bbox_inches="tight")
plt.show()

fig, axes = plt.subplots(1, 5, figsize=(14, 3))
for ax, ten in zip(axes, MAU):
    cm = confusion_matrix(y, (P[ten] >= 0.5).astype(int))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=9)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > 4 else "black")
    ax.set_xticks([0, 1], ["Đoán: không", "Đoán: cần"], fontsize=8)
    ax.set_yticks([0, 1], ["Thật: không", "Thật: cần"], fontsize=8)
    ax.set_title(ten, fontsize=9)
fig.tight_layout()
fig.savefig("figures/fig14_confusion.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Kết quả có ổn định không?
# Chia lại dữ liệu theo kiểu 3-fold, lặp 50 lần (mỗi lần xáo trộn khác nhau), tính AUC mỗi lần.

# %%
rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=50, random_state=SEED)
auc_lap = {ten: [] for ten in MAU}
for tr, te in rskf.split(X, y):
    for ten in MAU:
        m = tao_mo_hinh()[ten].fit(X.iloc[tr], y.iloc[tr])
        auc_lap[ten].append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
auc_lap = pd.DataFrame(auc_lap)
print(auc_lap.describe(percentiles=[0.05, 0.95]).loc[["mean", "5%", "95%"]].round(2).to_string())

fig, ax = plt.subplots(figsize=(8, 4))
ax.boxplot([auc_lap[t] for t in MAU], tick_labels=[t.replace(" ", "\n") for t in MAU], widths=0.5,
           patch_artist=True, boxprops=dict(facecolor="#dbe9fa"), medianprops=dict(color="black"))
ax.axhline(0.5, color="gray", ls="--", lw=1)
ax.set_ylabel("AUC (3-fold, lặp 50 lần)")
fig.tight_layout()
fig.savefig("figures/fig15_repeated_cv.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Kiểm định hoán vị
# Xáo trộn nhãn 100 lần rồi chạy lại leave-one-out. Nếu AUC thật không cao hơn hẳn AUC lúc nhãn
# bị xáo trộn thì mô hình chưa học được gì. Làm cho 3 mô hình cây (phần này chạy hơi lâu).

# %%
def hoan_vi(ten, n=100):
    that = roc_auc_score(y, P[ten])
    rng = np.random.default_rng(SEED)
    gia = []
    for _ in range(n):
        yp = pd.Series(rng.permutation(y.values), index=y.index)
        p = np.zeros(len(y))
        for tr, te in LeaveOneOut().split(X):
            p[te] = tao_mo_hinh()[ten].fit(X.iloc[tr], yp.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
        gia.append(roc_auc_score(yp, p))
    return (np.sum(np.array(gia) >= that) + 1) / (n + 1)


p_hv = {ten: hoan_vi(ten) for ten in ["Decision Tree", "Random Forest", "Gradient Boosting"]}
for ten, p in p_hv.items():
    print(f"{ten}: p = {p:.2f}")
print("So sánh 5 mô hình nên ngưỡng Bonferroni là 0.05 / 5 = 0.01")

# %% [markdown]
# ## 8. Cây quyết định học được gì?
# Train lại cây trên đủ 16 bệnh nhân để xem luật.

# %%
cay = tao_mo_hinh()["Decision Tree"].fit(X, y)
print(export_text(cay, feature_names=list(X.columns)))

fig, ax = plt.subplots(figsize=(9, 4.5))
plot_tree(cay, feature_names=[TEN[c] for c in X.columns], class_names=["Không cần", "Cần thuốc"],
          filled=True, rounded=True, fontsize=9, ax=ax)
fig.tight_layout()
fig.savefig("figures/fig16_decision_tree.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Bài toán phụ: có CRS hay không (13/16)
# Chỉ có 3 người không bị CRS nên gần như chắc là không học được, chạy thử để biết.

# %%
P_crs = loo(X, y_crs)
KQ_crs = bang_ket_qua(X, y_crs, P_crs)
print(KQ_crs.round(2).to_string())

# %% [markdown]
# ## Lưu kết quả

# %%
KQ.round(3).to_csv("figures/model_results.csv", encoding="utf-8-sig")
KQ_crs.round(3).to_csv("figures/model_results_crs_any.csv", encoding="utf-8-sig")
P.round(3).to_csv("figures/loocv_predictions.csv", encoding="utf-8-sig")
auc_lap.round(3).to_csv("figures/repeated_cv_auc.csv", index=False)
