# %% [markdown]
# # Hình cho phần dữ liệu thật bên ngoài (Hình 29 và Hình 30)

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    GOC = Path(__file__).resolve().parent
except NameError:
    GOC = Path.cwd() / "src"
HINH = GOC.parent / "figures"

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#888888", "legend.frameon": False})

MAU = {"Logistic Regression": "#8e44ad", "Decision Tree": "#f47230",
       "Random Forest": "#257de0", "Gradient Boosting": "#00b894", "SVM (RBF)": "#c0392b"}
THU_TU = ["Logistic Regression", "Decision Tree", "Random Forest",
          "Gradient Boosting", "SVM (RBF)"]
BO = [("tieu_duong", "Diabetes (442 bệnh nhân, 10 biến)"),
      ("ung_thu_vu", "Breast Cancer Wisconsin (569 bệnh nhân, 30 biến)")]


def save(fig, ten):
    fig.savefig(HINH / f"{ten}.png", bbox_inches="tight")
    plt.close(fig)
    print("đã lưu", ten)


# %% [markdown]
# ## Hình 29. Cắt xuống 16 bệnh nhân thì AUC dao động thế nào
#
# Mỗi hộp là 120 lần cắt ngẫu nhiên 16 bệnh nhân. Chấm đỏ là AUC thật, tính
# trên toàn bộ dữ liệu. Nếu hộp trải rộng và các hộp chồng lên nhau thì nghĩa
# là với 16 bệnh nhân không thể nói mô hình nào tốt hơn.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
for ax, (ma, nhan) in zip(axes, BO):
    n16 = pd.read_csv(HINH / f"that_{ma}_n16_auc.csv")
    tt = pd.read_csv(HINH / f"that_{ma}_n16_tom_tat.csv").set_index("Mô hình")
    du_lieu = [n16[t].values for t in THU_TU]
    bp = ax.boxplot(du_lieu, orientation="horizontal", widths=0.6, patch_artist=True,
                    medianprops=dict(color="#333333"), flierprops=dict(markersize=2, alpha=0.4))
    for hop, t in zip(bp["boxes"], THU_TU):
        hop.set_facecolor(MAU[t])
        hop.set_alpha(0.35)
        hop.set_edgecolor(MAU[t])
    for i, t in enumerate(THU_TU, start=1):
        ax.plot(tt.loc[t, "AUC_toan_bo"], i, "o", color="#c0392b", ms=7, zorder=5,
                label="AUC thật (toàn bộ dữ liệu)" if i == 1 else None)
    ax.axvline(0.5, color="#999999", ls="--", lw=1)
    ax.set_yticks(range(1, len(THU_TU) + 1))
    ax.set_yticklabels([t.replace(" (RBF)", "") for t in THU_TU])
    ax.tick_params(labelleft=(ax is axes[0]))
    ax.set_xlabel("AUC (leave-one-out trên 16 bệnh nhân)")
    ax.set_xlim(0, 1.02)
    ax.set_title(nhan, fontsize=10.5)
axes[1].legend(loc="lower left", fontsize=9)
fig.subplots_adjust(wspace=0.06)
fig.suptitle("Hình 29. Với 16 bệnh nhân, AUC dao động gần như khắp thang đo", y=1.01, fontsize=11.5)
save(fig, "fig29_that_n16")

# %% [markdown]
# ## Hình 30. Cần bao nhiêu bệnh nhân thì chọn đúng mô hình

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
fig.subplots_adjust(wspace=0.3)

# (a) và (b): đường học của từng bộ
for ax, (ma, nhan) in zip(axes[:2], BO):
    dh = pd.read_csv(HINH / f"that_{ma}_duong_hoc.csv")
    for t in THU_TU:
        con = dh[dh["Mô hình"] == t].groupby("n").AUC
        tb, sd = con.mean(), con.std()
        ax.plot(tb.index, tb.values, "-o", color=MAU[t], ms=4, lw=1.6,
                label=t.replace(" (RBF)", ""))
        ax.fill_between(tb.index, tb - sd, tb + sd, color=MAU[t], alpha=0.12)
    ax.set_xscale("log")
    ax.set_xticks([16, 24, 40, 80, 160, 320])
    ax.set_xticklabels([16, 24, 40, 80, 160, 320])
    ax.minorticks_off()
    ax.set_xlabel("Số bệnh nhân dùng để huấn luyện")
    ax.set_ylabel("AUC trên tập kiểm tra lớn")
    ax.set_title(nhan.split(" (")[0], fontsize=10.5)
axes[0].legend(fontsize=8, loc="lower right", labelspacing=0.3)

# (c): tỷ lệ chọn đúng mô hình tốt nhất
ax = axes[2]
for (ma, nhan), mau in zip(BO, ["#257de0", "#00b894"]):
    tl = pd.read_csv(HINH / f"that_{ma}_ty_le_chon_dung.csv")
    ax.plot(tl.n, tl.Ty_le_chon_dung * 100, "-o", color=mau, ms=5, lw=1.8,
            label=nhan.split(" (")[0])
ax.axhline(20, color="#999999", ls="--", lw=1)
ax.text(17, 22, "mức đoán ngẫu nhiên (1/5)", fontsize=8.5, color="#777777")
ax.set_xscale("log")
ax.set_xticks([16, 24, 40, 80, 160, 320])
ax.set_xticklabels([16, 24, 40, 80, 160, 320])
ax.minorticks_off()
ax.set_ylim(0, 100)
ax.set_xlabel("Số bệnh nhân dùng để huấn luyện")
ax.set_ylabel("Tỷ lệ chọn đúng mô hình tốt nhất (%)")
ax.set_title("Chọn đúng mô hình tốt nhất", fontsize=10.5)
ax.legend(fontsize=8.5, loc="lower right")

fig.suptitle("Hình 30. Đường học và tỷ lệ chọn đúng mô hình theo cỡ mẫu", y=1.02, fontsize=11.5)
save(fig, "fig30_that_duong_hoc")
