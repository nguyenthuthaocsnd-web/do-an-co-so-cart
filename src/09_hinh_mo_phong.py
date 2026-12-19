# %% [markdown]
# # Hình cho phần dữ liệu mô phỏng (Hình 25 đến Hình 28)

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split

try:                                   # chạy bằng python src/...py
    GOC = Path(__file__).resolve().parent
except NameError:                      # chạy trong notebook
    GOC = Path.cwd() / "src"
THU_MUC = GOC.parent
DATA, HINH = THU_MUC / "data", THU_MUC / "figures"

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#888888", "legend.frameon": False})

MAU = {"Dummy": "#9aa5b1", "Logistic Regression": "#8e44ad", "Decision Tree": "#f47230",
       "Random Forest": "#257de0", "Gradient Boosting": "#00b894", "SVM (RBF)": "#c0392b"}
THU_TU = ["Dummy", "Logistic Regression", "Decision Tree", "Random Forest",
          "Gradient Boosting", "SVM (RBF)"]


def save(fig, ten):
    fig.savefig(HINH / f"{ten}.png", bbox_inches="tight")
    plt.close(fig)
    print("đã lưu", ten)


# %% [markdown]
# ## Hình 25. Phân phối mô phỏng có giống dữ liệu thật không

# %%
that = pd.read_csv(DATA / "model_features.csv")
mp = pd.read_csv(DATA / "mo_phong_500.csv")
BIEN_VE = [("bcell_gan_tach", "Tế bào B lúc gạn tách (cells/µL)", True),
           ("igg_nen", "IgG nền (mg/dL)", False),
           ("il6_truoc", "IL-6 trước truyền (pg/mL)", True),
           ("tuoi", "Tuổi", False)]

fig, axes = plt.subplots(1, 4, figsize=(13, 3.1))
for ax, (c, nhan, log) in zip(axes, BIEN_VE):
    t, m = that[c].values, mp[c].values
    if log:
        t, m = np.log10(np.clip(t, 1e-2, None)), np.log10(np.clip(m, 1e-2, None))
        nhan = "log₁₀ " + nhan
    ax.hist(m, bins=25, density=True, color="#257de0", alpha=0.45, label="Mô phỏng (n = 500)")
    ax.plot(t, np.full_like(t, -0.02), "|", color="#f47230", ms=14, mew=1.8,
            label="Thật (n = 16)", clip_on=False)
    ax.set_xlabel(nhan, fontsize=9)
    ax.set_yticks([])
axes[0].set_ylabel("Mật độ")
axes[0].legend(fontsize=8.5, loc="upper right")
fig.suptitle("Biểu đồ 25. Phân phối dữ liệu mô phỏng so với 16 bệnh nhân thật", y=1.04, fontsize=11)
save(fig, "fig25_mp_phan_phoi")

# %% [markdown]
# ## Hình 26. ROC và so sánh chỉ số trên tập kiểm tra

# %%
import importlib.util, contextlib, io
spec = importlib.util.spec_from_file_location("ss", GOC / "08_so_sanh_mo_hinh_mo_phong.py")

# thay vì chạy lại cả file (mất vài phút), em dựng lại mô hình và tập chia y hệt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
BIEN = ["nhom_ALL", "tuoi", "nam", "so_phac_do", "khang_tri", "lieu_cart",
        "igg_nen", "il6_truoc", "bcell_gan_tach", "bcell_truoc_truyen"]
X, y = mp[BIEN].values, mp.tocilizumab.values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=150, stratify=y, random_state=SEED)

MO_HINH = {
    "Dummy": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=2, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=SEED)),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
for ten, m in MO_HINH.items():
    m.fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]
    if ten == "Dummy":
        ax1.plot([0, 1], [0, 1], "--", color=MAU[ten], lw=1.4, label="Dummy (AUC 0,50)")
        continue
    fpr, tpr, _ = roc_curve(y_te, p)
    ax1.plot(fpr, tpr, color=MAU[ten], lw=1.9,
             label=f"{ten} (AUC {roc_auc_score(y_te, p):.2f})".replace(".", ","))
ax1.set_xlabel("Tỷ lệ báo động nhầm (1 − Specificity)")
ax1.set_ylabel("Tỷ lệ bắt đúng (Sensitivity)")
ax1.set_title("a) Đường ROC trên 150 bệnh nhân kiểm tra", fontsize=10.5)
ax1.legend(fontsize=8.5, loc="lower right")

bang = pd.read_csv(HINH / "mp_ket_qua_co_dinh.csv").set_index("Mô hình").loc[THU_TU]
chi_so = ["Accuracy", "F1", "AUC"]
x = np.arange(len(THU_TU))
w = 0.26
for i, cs in enumerate(chi_so):
    ax2.bar(x + (i - 1) * w, bang[cs], w, label=cs,
            color=["#b8c6d4", "#5b9bd5", "#1f4e9a"][i])
ax2.set_xticks(x)
ax2.set_xticklabels([t.replace(" ", "\n") for t in THU_TU], fontsize=8.5)
ax2.axhline(0.5, color="#c0392b", ls="--", lw=1, zorder=0)
ax2.set_ylim(0, 1)
ax2.set_ylabel("Giá trị")
ax2.set_title("b) So sánh các chỉ số (tập kiểm tra)", fontsize=10.5)
ax2.legend(fontsize=9, ncol=3, loc="upper left")
fig.suptitle("Biểu đồ 26. Kết quả trên dữ liệu mô phỏng 500 bệnh nhân", y=1.02, fontsize=11)
save(fig, "fig26_mp_roc_chiso")

# %% [markdown]
# ## Hình 27. AUC theo cỡ mẫu huấn luyện

# %%
dh = pd.read_csv(HINH / "mp_duong_hoc.csv")
tt = dh.groupby(["n", "Mô hình"]).AUC.agg(["mean", "std"]).reset_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4),
                               gridspec_kw={"width_ratios": [1.45, 1]})
for ten in THU_TU:
    if ten == "Dummy":
        continue
    g = tt[tt["Mô hình"] == ten]
    ax1.plot(g.n, g["mean"], "-o", color=MAU[ten], lw=1.9, ms=5, label=ten)
    ax1.fill_between(g.n, g["mean"] - g["std"], g["mean"] + g["std"],
                     color=MAU[ten], alpha=0.12)
ax1.axhline(0.5, color="#9aa5b1", ls="--", lw=1.2)
ax1.axvline(16, color="#c0392b", ls=":", lw=1.4)
ax1.annotate("cỡ mẫu thật\n(16 bệnh nhân)", xy=(16, 0.40), fontsize=8.5,
             color="#c0392b", ha="left")
ax1.set_xscale("log")
ax1.set_xticks([16, 32, 64, 125, 250, 500])
ax1.set_xticklabels([16, 32, 64, 125, 250, 500])
ax1.minorticks_off()
ax1.set_xlabel("Số bệnh nhân dùng để huấn luyện")
ax1.set_ylabel("AUC trên 2.000 bệnh nhân kiểm tra")
ax1.set_title("a) AUC tăng dần theo cỡ mẫu", fontsize=10.5)
ax1.legend(fontsize=8.5, loc="lower right")

cv = pd.read_csv(HINH / "mp_ket_qua_cv.csv").set_index("Mô hình")
tt16 = dh[dh.n == 16].groupby("Mô hình").AUC
ten_ve = [t for t in THU_TU if t != "Dummy"]
dl16 = [dh[(dh.n == 16) & (dh["Mô hình"] == t)].AUC.values for t in ten_ve]
dl500 = [dh[(dh.n == 500) & (dh["Mô hình"] == t)].AUC.values for t in ten_ve]
pos = np.arange(len(ten_ve))
b1 = ax2.boxplot(dl16, positions=pos - 0.19, widths=0.33, patch_artist=True,
                 medianprops=dict(color="black"))
b2 = ax2.boxplot(dl500, positions=pos + 0.19, widths=0.33, patch_artist=True,
                 medianprops=dict(color="black"))
for b, c in [(b1, "#f0b27a"), (b2, "#5b9bd5")]:
    for p in b["boxes"]:
        p.set_facecolor(c)
ax2.set_xticks(pos)
ax2.set_xticklabels([t.replace(" ", "\n") for t in ten_ve], fontsize=8.5)
ax2.axhline(0.5, color="#9aa5b1", ls="--", lw=1.2)
ax2.set_ylabel("AUC")
ax2.set_ylim(0.3, 0.86)
ax2.legend([b1["boxes"][0], b2["boxes"][0]], ["n = 16", "n = 500"], fontsize=9,
           loc="upper center", ncol=2)
ax2.set_title("b) Với 16 bệnh nhân, các mô hình chồng lấn nhau", fontsize=10.5)
fig.suptitle("Biểu đồ 27. Cần bao nhiêu bệnh nhân mới kết luận được mô hình nào tốt hơn", y=1.02, fontsize=11)
save(fig, "fig27_mp_duong_hoc")

# %% [markdown]
# ## Hình 28. Kiểm định chéo, kiểm tra độ bền và mức quan trọng của biến

# %%
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

cvp = cv.loc[[t for t in THU_TU if t in cv.index]]
ax = axes[0]
ax.barh(range(len(cvp)), cvp.AUC_tb, xerr=cvp.AUC_sd, color=[MAU[t] for t in cvp.index],
        height=0.62, error_kw=dict(ecolor="#555", lw=1.1, capsize=3))
ax.set_yticks(range(len(cvp)))
ax.set_yticklabels(cvp.index, fontsize=9)
ax.invert_yaxis()
ax.axvline(0.5, color="#c0392b", ls="--", lw=1.1)
ax.set_xlim(0.45, 0.85)
ax.set_xlabel("AUC (trung bình ± độ lệch chuẩn)")
ax.set_title("a) Kiểm định chéo 5-fold, lặp 5 lần", fontsize=10.5)

tt2 = pd.read_csv(HINH / "mp_ket_qua_tuyen_tinh.csv").set_index("Mô hình")
ax = axes[1]
ten_ss = [t for t in THU_TU if t != "Dummy"]
x = np.arange(len(ten_ss))
ax.bar(x - 0.2, [cv.loc[t, "AUC_tb"] for t in ten_ss], 0.38,
       label="Cơ chế có ngưỡng", color="#1f4e9a")
ax.bar(x + 0.2, [tt2.loc[t, "AUC_tb"] for t in ten_ss], 0.38,
       label="Cơ chế tuyến tính", color="#f0b27a")
ax.set_xticks(x)
ax.set_xticklabels([t.replace(" ", "\n") for t in ten_ss], fontsize=8)
ax.set_ylim(0.5, 0.82)
ax.set_ylabel("AUC")
ax.legend(fontsize=8.5)
ax.set_title("b) Đổi cơ chế sinh dữ liệu thì sao", fontsize=10.5)

qt = pd.read_csv(HINH / "mp_quan_trong_bien.csv").sort_values("Mức quan trọng")
that_dung = {"bcell_gan_tach", "igg_nen", "lieu_cart", "il6_truoc", "tuoi", "nhom_ALL"}
ax = axes[2]
mau = ["#00b894" if b in that_dung else "#b8c6d4" for b in qt["Biến"]]
ax.barh(qt["Biến"], qt["Mức quan trọng"], color=mau, height=0.66)
ax.set_xlabel("Mức quan trọng (Gradient Boosting)")
ax.tick_params(axis="y", labelsize=8.5)
ax.set_title("c) Xanh là biến thật sự có trong cơ chế", fontsize=10.5)
fig.suptitle("Biểu đồ 28. Mô hình nào tốt hơn, và mô hình có học đúng không", y=1.03, fontsize=11)
save(fig, "fig28_mp_tong_hop")
print("Xong.")
