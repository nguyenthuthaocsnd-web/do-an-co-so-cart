# %% [markdown]
# # Nhiệm vụ 5: Giải thích mô hình bằng SHAP
#
# Ở Nhiệm vụ 4, Gradient Boosting cho kết quả tốt nhất khi dự đoán CRS cần tocilizumab.
# Ở đây em dùng SHAP để xem mô hình dựa vào biến nào, và với từng bệnh nhân thì biến nào
# đẩy nguy cơ lên hay kéo xuống.
#
# Công thức: f(x) = φ0 + φ1 + ... + φM
# (φ0 là dự đoán trung bình, φj là phần đóng góp của biến j).
#
# Có 10 biến nên em tính SHAP chính xác luôn bằng cách thử hết 2^10 = 1024 tổ hợp biến,
# dữ liệu nền là 16 bệnh nhân. Nếu máy có thư viện `shap` thì cuối notebook có so lại với thư viện.

# %%
import itertools
from math import factorial
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200,
                     "axes.spines.top": False, "axes.spines.right": False})
SEED = 42

D = pd.read_csv("data/model_features.csv", index_col=0)
y = D.tocilizumab
X = D.drop(columns=["tocilizumab", "crs_any"])
TEN = {"nhom_ALL": "Nhóm ALL", "tuoi": "Tuổi", "nam": "Giới nam", "so_phac_do": "Số phác đồ trước",
       "khang_tri": "Kháng trị", "lieu_cart": "Liều CAR-T", "igg_nen": "IgG nền",
       "il6_truoc": "IL-6 trước truyền", "bcell_gan_tach": "B-cell lúc gạn tách",
       "bcell_truoc_truyen": "B-cell trước truyền"}
print(X.shape)

# %% [markdown]
# ## 1. Train Gradient Boosting trên đủ 16 bệnh nhân
# Cùng thiết lập như Nhiệm vụ 4.

# %%
gb = GradientBoostingClassifier(random_state=SEED).fit(X, y)
print("Xác suất dự đoán:", dict(zip(X.index, gb.predict_proba(X)[:, 1].round(2))))

# %% [markdown]
# ## 2. Hàm tính SHAP
# v(S) = xác suất trung bình khi giữ nguyên các biến trong S của bệnh nhân đang xét,
# còn các biến khác lấy theo từng bệnh nhân trong dữ liệu nền.

# %%
def tinh_shap(model, X_can_giai_thich, X_nen):
    M = X_can_giai_thich.shape[1]
    tap_con = [s for r in range(M + 1) for s in itertools.combinations(range(M), r)]
    vi_tri = {s: i for i, s in enumerate(tap_con)}
    nen = X_nen.values
    phi0 = model.predict_proba(X_nen)[:, 1].mean()
    kq = np.zeros((len(X_can_giai_thich), M))

    for n, x in enumerate(X_can_giai_thich.values):
        khoi = np.repeat(nen[None], len(tap_con), axis=0).copy()
        for s, i in vi_tri.items():
            if s:
                khoi[i][:, list(s)] = x[list(s)]
        v = model.predict_proba(pd.DataFrame(khoi.reshape(-1, M), columns=X_can_giai_thich.columns))[:, 1]
        v = v.reshape(len(tap_con), len(nen)).mean(axis=1)
        for j in range(M):
            for s in tap_con:
                if j in s:
                    continue
                w = factorial(len(s)) * factorial(M - len(s) - 1) / factorial(M)
                kq[n, j] += w * (v[vi_tri[tuple(sorted(s + (j,)))]] - v[vi_tri[s]])
    return pd.DataFrame(kq, index=X_can_giai_thich.index, columns=X_can_giai_thich.columns), phi0


phi, phi0 = tinh_shap(gb, X, X)
# kiểm tra: phi0 + tổng phi phải đúng bằng xác suất dự đoán
sai_so = np.abs(phi0 + phi.sum(axis=1) - gb.predict_proba(X)[:, 1]).max()
print(f"phi0 = {phi0:.3f}, sai số lớn nhất = {sai_so:.1e}")

# %% [markdown]
# ## 3. Biến nào quan trọng nhất?
# Lấy trung bình trị tuyệt đối SHAP của từng biến trên 16 bệnh nhân.

# %%
qt = phi.abs().mean().sort_values()
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh([TEN[c] for c in qt.index], qt.values, color="#257de0")
ax.set_xlabel("Trung bình |SHAP|")
fig.tight_layout()
fig.savefig("figures/fig17_shap_importance.png", bbox_inches="tight")
plt.show()
print(qt[::-1].rename(index=TEN).round(3).to_string())

# %% [markdown]
# ## 4. Beeswarm
# Mỗi chấm là 1 bệnh nhân. Lệch sang phải là làm tăng khả năng cần thuốc.
# Màu đỏ là giá trị biến cao, xanh là thấp (so trong 16 người).

# %%
thu_tu = phi.abs().mean().sort_values().index
fig, ax = plt.subplots(figsize=(8, 4.8))
rng = np.random.default_rng(0)
for i, c in enumerate(thu_tu):
    ax.scatter(phi[c], i + rng.uniform(-0.15, 0.15, len(phi)), c=X[c].rank(pct=True),
               cmap="coolwarm", vmin=0, vmax=1, s=35, edgecolor="white", lw=0.6, zorder=3)
ax.axvline(0, color="gray", lw=1)
ax.set_yticks(range(len(thu_tu)), [TEN[c] for c in thu_tu])
ax.set_xlabel("Giá trị SHAP")
cb = fig.colorbar(plt.cm.ScalarMappable(cmap="coolwarm"), ax=ax, shrink=0.7, ticks=[0, 1])
cb.ax.set_yticklabels(["thấp", "cao"])
fig.tight_layout()
fig.savefig("figures/fig18_shap_beeswarm.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# B-cell lúc gạn tách: những người có giá trị cao (chấm đỏ) đều nằm bên phải.
# Xem lại số liệu gốc cho chắc:

# %%
print(pd.DataFrame({"B-cell gạn tách": X.bcell_gan_tach, "IgG nền": X.igg_nen,
                    "SHAP B-cell": phi.bcell_gan_tach.round(3), "cần thuốc": y})
      .sort_values("B-cell gạn tách").to_string())

# %% [markdown]
# ## 5. Giải thích cho từng người
# Chọn 2 người:
# - BN05: cần tocilizumab, cũng là ca CRS độ 3 duy nhất.
# - BN10: không cần thuốc nhưng ở leave-one-out mô hình lại báo là cần (báo động nhầm).

# %%
def thac_nuoc(ax, pid, tieu_de):
    s = phi.loc[pid].sort_values(key=np.abs, ascending=False)
    duong = phi0 + np.r_[0, s.cumsum().values]
    x = phi0
    for i, (c, v) in enumerate(s.items()):
        ax.barh(i, v, left=x, color="#ec4647" if v > 0 else "#257de0", height=0.6)
        x += v
    ax.set_yticks(range(len(s)), [f"{TEN[c]} = {X.loc[pid, c]:g}" for c in s.index], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(phi0, color="gray", ls="--", lw=1)
    ax.set_xlim(min(duong.min(), 0) - 0.05, max(duong.max(), 1) + 0.05)
    ax.set_xlabel("Xác suất cần tocilizumab")
    ax.set_title(f"{tieu_de}\nφ0 = {phi0:.2f}, dự đoán = {x:.2f}", fontsize=9, loc="left")


fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
thac_nuoc(axes[0], "BN05", "BN05 (cần thuốc)")
thac_nuoc(axes[1], "BN10", "BN10 (không cần thuốc)")
fig.tight_layout()
fig.savefig("figures/fig19_shap_waterfall.png", bbox_inches="tight")
plt.show()
for pid in ["BN05", "BN10"]:
    top = phi.loc[pid].sort_values(key=np.abs, ascending=False).head(3)
    print(pid, {TEN[k]: round(v, 3) for k, v in top.items()})

# %% [markdown]
# ## 6. So với cây quyết định
# Cây ở Nhiệm vụ 4 chỉ dùng 2 biến: B-cell lúc gạn tách và IgG nền.
# Nếu SHAP của Gradient Boosting cũng xếp 2 biến này lên đầu thì hai mô hình đang nhìn cùng một chỗ.

# %%
cay = DecisionTreeClassifier(max_depth=2, random_state=SEED).fit(X, y)
dung_trong_cay = [X.columns[i] for i in set(cay.tree_.feature) if i >= 0]
print("Biến cây dùng:", [TEN[c] for c in dung_trong_cay])
print("Top 3 theo SHAP:", [TEN[c] for c in phi.abs().mean().sort_values(ascending=False).index[:3]])

# %% [markdown]
# ## 7. Bỏ bớt 1 người thì thứ hạng có đổi không?
# Train lại 16 lần, mỗi lần bỏ 1 người, xem biến nào hay đứng đầu.

# %%
hang = []
for pid in X.index:
    giu = X.index != pid
    m = GradientBoostingClassifier(random_state=SEED).fit(X[giu], y[giu])
    p, _ = tinh_shap(m, X[giu], X[giu])
    hang.append(p.abs().mean().rank(ascending=False))
hang = pd.DataFrame(hang, index=X.index).rename(columns=TEN)
on_dinh = pd.DataFrame({"hạng trung vị": hang.median(), "tốt nhất": hang.min(), "kém nhất": hang.max(),
                        "số lần đứng đầu": (hang == 1).sum()}).sort_values("hạng trung vị")
print(on_dinh.to_string())

# %%
phi.rename(columns=TEN).round(4).to_csv("figures/shap_values_gb.csv", encoding="utf-8-sig")
qt[::-1].rename(index=TEN).round(4).to_csv("figures/shap_importance.csv", encoding="utf-8-sig")

try:
    import shap
    sv = shap.TreeExplainer(gb, X, model_output="probability").shap_values(X)
    print("Chênh lệch lớn nhất so với thư viện shap:", np.abs(sv - phi.values).max())
except ImportError:
    print("Chưa cài shap nên bỏ qua bước so sánh (pip install shap).")
