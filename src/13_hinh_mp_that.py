# %% [markdown]
# # Hình cho phần huấn luyện trên dữ liệu mô phỏng (Hình 31)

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

MAU_CACH = {"A_that": "#9aa5b1", "B_mo_phong": "#257de0", "C_gop": "#00b894"}
NHAN_CACH = {"A_that": "A. Chỉ 15 ca thật",
             "B_mo_phong": "B. Chỉ 500 ca mô phỏng",
             "C_gop": "C. Gộp cả hai"}
THU_TU = ["Logistic Regression", "Decision Tree", "Random Forest",
          "Gradient Boosting", "SVM (RBF)"]


def save(fig, ten):
    fig.savefig(HINH / f"{ten}.png", bbox_inches="tight")
    plt.close(fig)
    print("đã lưu", ten)


kq = pd.read_csv(HINH / "mp_that_chi_tiet.csv")

# %% [markdown]
# ## Hình 31. Huấn luyện bằng dữ liệu mô phỏng giúp được gì
#
# Trái: AUC trên 16 bệnh nhân thật theo ba cách huấn luyện. Mỗi hộp là 20 lần
# lặp. Tập kiểm tra luôn là bệnh nhân bị bỏ ra, chưa từng góp phần sinh dữ liệu.
# Phải: mức thay đổi AUC so với cách chỉ dùng dữ liệu thật.

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6),
                               gridspec_kw={"width_ratios": [1.55, 1]})

rong, khoang = 0.24, 0.26
for k, cach in enumerate(["A_that", "B_mo_phong", "C_gop"]):
    vi_tri = np.arange(len(THU_TU)) + (k - 1) * khoang
    dulieu = [kq[(kq.cach_huan_luyen == cach) & (kq.mo_hinh == m)].auc.values for m in THU_TU]
    bp = ax1.boxplot(dulieu, positions=vi_tri, widths=rong, patch_artist=True,
                     showfliers=False, medianprops=dict(color="white", lw=1.4))
    for hop in bp["boxes"]:
        hop.set(facecolor=MAU_CACH[cach], edgecolor=MAU_CACH[cach], alpha=0.95)
    for bo_phan in ("whiskers", "caps"):
        for v in bp[bo_phan]:
            v.set(color=MAU_CACH[cach], lw=1.1)
    # phương án nào không dao động thì hộp dẹt thành đường, vẽ thêm vạch cho thấy rõ
    for x0, d in zip(vi_tri, dulieu):
        ax1.plot([x0 - rong / 2, x0 + rong / 2], [np.mean(d)] * 2,
                 color=MAU_CACH[cach], lw=2.6, solid_capstyle="butt")
    ax1.plot([], [], color=MAU_CACH[cach], lw=7, label=NHAN_CACH[cach])

ax1.axhline(0.5, color="#b0b0b0", ls="--", lw=1)
ax1.text(len(THU_TU) - 0.55, 0.512, "đoán mò", fontsize=8, color="#888888")
ax1.set_xticks(range(len(THU_TU)))
ax1.set_xticklabels([t.replace(" (RBF)", "\n(RBF)").replace(" ", "\n", 1) for t in THU_TU])
ax1.set_ylabel("AUC trên 16 bệnh nhân thật")
ax1.set_ylim(0.12, 1.06)
ax1.set_title("Ba cách huấn luyện, cùng một cách kiểm tra", loc="left", fontsize=11)
ax1.legend(loc="lower center", ncol=3, fontsize=8.5, columnspacing=1.0,
           handlelength=1.4)
ax1.set_xlim(-0.55, len(THU_TU) - 0.45)

chenh = []
for m in THU_TU:
    a = kq[(kq.cach_huan_luyen == "A_that") & (kq.mo_hinh == m)].sort_values("lan").auc.values
    for cach in ("B_mo_phong", "C_gop"):
        x = kq[(kq.cach_huan_luyen == cach) & (kq.mo_hinh == m)].sort_values("lan").auc.values
        chenh.append((m, cach, (x - a).mean()))

y = np.arange(len(THU_TU))
for k, cach in enumerate(["B_mo_phong", "C_gop"]):
    gt = [c for (_, cc, c) in chenh if cc == cach]
    ax2.barh(y + (0.5 - k) * 0.21, gt, height=0.2, color=MAU_CACH[cach],
             label=NHAN_CACH[cach])
    for j, v in enumerate(gt):
        ax2.text(v + (0.012 if v >= 0 else -0.012), y[j] + (0.5 - k) * 0.21,
                 f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)

ax2.axvline(0, color="#555555", lw=1)
ax2.set_yticks(y)
ax2.set_yticklabels([t.replace(" (RBF)", "") for t in THU_TU])
ax2.invert_yaxis()
ax2.set_xlabel("Thay đổi AUC so với cách A")
ax2.set_title("Thêm dữ liệu mô phỏng được lợi bao nhiêu", loc="left", fontsize=11)
ax2.set_xlim(-0.12, 0.62)
ax2.legend(loc="center right", fontsize=9, bbox_to_anchor=(1.0, 0.42))
ax2.grid(axis="y", visible=False)

save(fig, "fig31_mp_that")
