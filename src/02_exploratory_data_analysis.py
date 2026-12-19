# %% [markdown]
# # Nhiệm vụ 3: Phân tích khám phá (EDA)
#
# Câu hỏi chính: bệnh nhân lui bệnh bền vững và bệnh nhân tái phát có khác nhau không?
#
# Phần này chỉ dùng pandas, matplotlib và vài kiểm định phi tham số. Dữ liệu lấy từ `cart_cleaned.csv`.
# Hình lưu trong thư mục `figures/`.
#
# Lưu ý: nhóm tái phát chỉ có 3 người (đều ALL), kháng trị có 1 người (BN05). Nên các giá trị p ở đây
# chỉ để tham khảo.

# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from scipy.stats import mannwhitneyu, spearmanr, fisher_exact, chi2

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#888888", "legend.frameon": False})

# màu theo NHÓM KẾT QUẢ – cố định trong mọi biểu đồ
COL = {"Durable CR": "#257de0", "Relapse": "#f47230", "Refractory": "#00b894"}
LAB = {"Durable CR": "Lui bệnh bền vững", "Relapse": "Tái phát", "Refractory": "Kháng trị"}
MK = {"ALL": "o", "NHL": "s"}

df = pd.read_csv("data/cart_cleaned.csv")
base = df[df.timepoint == "baseline"]
S = base.pivot_table(index="patient_id", columns="variable", values="value", aggfunc="first")
T = base.pivot_table(index="patient_id", columns="variable", values="value_text", aggfunc="first")
for c in ["diagnosis", "sex", "outcome_group", "disease_status"]:
    S[c] = T[c]
print(S["outcome_group"].groupby(S["diagnosis"]).value_counts().unstack(fill_value=0))


def save(fig, name):
    fig.savefig(f"figures/{name}.png", bbox_inches="tight")


def legend_outcome(ax, groups=("Durable CR", "Relapse", "Refractory"), **kw):
    h = [plt.Line2D([], [], color=COL[g], lw=2, marker="o", ms=5, label=LAB[g]) for g in groups]
    ax.legend(handles=h, **kw)

# %% [markdown]
# ## Đặc điểm 16 bệnh nhân
# Biến liên tục ghi trung vị (nhỏ nhất - lớn nhất).

# %%
def med(x):
    x = x.dropna()
    return f"{x.median():.3g} ({x.min():.3g}–{x.max():.3g})"


rows = {}
for d, g in S.groupby("diagnosis"):
    rows[d] = {
        "Tuổi": med(g.age), "Nam": int((g.sex == "Male").sum()),
        "Số phác đồ trước": med(g.n_prior_lines), "Liều CAR-T (triệu/kg)": med(g.cart_dose),
        "Có CRS / CRS độ ≥3": f"{int(g.crs_any.sum())} / {int((g.crs_grade >= 3).sum())}",
        "ICANS độ 1": int((g.icans_grade >= 1).sum()),
        "Tocilizumab / corticoid": f"{int(g.tocilizumab.sum())} / {int(g.steroid.sum())}",
        "Nhiệt độ max (BN có CRS)": med(g.temp_max),
        "Lui bệnh bền vững / tái phát / kháng trị":
            " / ".join(str(int((g.outcome_group == k).sum())) for k in ["Durable CR", "Relapse", "Refractory"]),
        "Theo dõi (ngày)": med(g.followup_days),
    }
tab = pd.DataFrame(rows)
print(tab.to_string())
tab.to_csv("figures/table_patient_characteristics.csv", encoding="utf-8-sig")

# %% [markdown]
# ## Tính các chỉ số của CAR-T
# Đỉnh CAR-T (cmax) và ngày đạt đỉnh (tmax), AUC 0-30 ngày (tính theo hình thang, cho D0 = 0),
# và lượng CAR-T còn lại ở D60, D90, D180.

# %%
cart = df[(df.variable == "cart_pb") & df.day.notna()].copy()
bcell = df[(df.variable == "bcell_pb") & df.day.notna()].copy()


def auc30(g):
    g = g[g.day <= 30].sort_values("day")
    x = np.r_[0, g.day.values]
    y = np.r_[0, g.value.values]
    return np.trapezoid(y, x)


K = pd.DataFrame({
    "cmax": cart.groupby("patient_id").value.max(),
    "tmax": cart.loc[cart.groupby("patient_id").value.idxmax()].set_index("patient_id").day,
    "auc30": cart.groupby("patient_id").apply(auc30, include_groups=False),
})
for d in [60, 90, 180]:
    K[f"cart_d{d}"] = cart[cart.day == d].set_index("patient_id").value
S = S.join(K)
print(S[["diagnosis", "outcome_group", "cmax", "tmax", "auc30", "cart_d60", "cart_d90", "cart_d180"]]
      .round(1).sort_values(["diagnosis", "outcome_group"]).to_string())
print("\nNgày đạt đỉnh – số bệnh nhân:", S.tmax.value_counts().sort_index().to_dict())

# %% [markdown]
# ## Biểu đồ 1. CAR-T của từng bệnh nhân theo thời gian
# Có phải ai cũng đạt đỉnh vào khoảng ngày 10-14 không?

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, d in zip(axes, ["ALL", "NHL"]):
    for pid, g in cart[cart.diagnosis == d].groupby("patient_id"):
        g = g.sort_values("day")
        grp = S.loc[pid, "outcome_group"]
        ax.plot(g.day, g.value, color=COL[grp], lw=1.6, marker=MK[d], ms=4, alpha=0.9,
                zorder=3 if grp != "Durable CR" else 2)
        if grp != "Durable CR":
            ax.annotate(pid, (g.day.iloc[-1], g.value.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=8, color="#333333", va="center")
    ax.axvspan(10, 14, color="#f2f2f2", zorder=0)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xticks([0, 3.5, 7, 10, 14, 21, 30, 60, 90, 180])
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yscale("log")
    ax.set_title(f"{d} (n = 8)")
    ax.set_xlabel("Ngày sau truyền")
axes[0].set_ylabel("CAR-T máu ngoại vi (cells/µL, log)")
legend_outcome(axes[1], loc="upper right")
fig.suptitle("Biểu đồ 1. Động học tế bào CAR-T trong máu ngoại vi (vùng xám: ngày 10–14)", x=0.01, ha="left")
fig.tight_layout()
save(fig, "fig01_cart_kinetics")
plt.show()
n1014 = S.tmax.between(10, 14).sum()
print(f"{n1014}/16 bệnh nhân đạt đỉnh trong ngày 10–14; ngoại lệ:",
      S.loc[~S.tmax.between(10, 14), "tmax"].to_dict())

# %% [markdown]
# ## Biểu đồ 2. Tế bào B theo thời gian
# Ai hồi phục tế bào B (vượt 50 cells/µL) và hồi phục lúc nào? Giá trị 0 vẽ ở 0.01 cho hiện được trên trục log.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, d in zip(axes, ["ALL", "NHL"]):
    for pid, g in bcell[bcell.diagnosis == d].groupby("patient_id"):
        g = g.sort_values("day")
        grp = S.loc[pid, "outcome_group"]
        ax.plot(g.day, g.value.clip(lower=0.01), color=COL[grp], lw=1.6, marker=MK[d], ms=4, alpha=0.9)
        if g.value.max() >= 50:
            ax.annotate(pid, (g.day.iloc[-1], g.value.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=8, color="#333333", va="center")
    ax.axhline(50, color="#555555", ls="--", lw=1)
    ax.text(0.2, 60, "50 cells/µL", fontsize=8, color="#555555")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xticks([0, 3.5, 7, 14, 30, 60, 90, 180])
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yscale("log")
    ax.set_title(f"{d} (n = 8)")
    ax.set_xlabel("Ngày sau truyền (0 = trước truyền)")
axes[0].set_ylabel("Tế bào B máu ngoại vi (cells/µL, log)")
legend_outcome(axes[1], loc="upper left")
fig.suptitle("Biểu đồ 2. Tế bào B trong máu ngoại vi sau truyền CAR-T", x=0.01, ha="left")
fig.tight_layout()
save(fig, "fig02_bcell_kinetics")
plt.show()

post = bcell[bcell.day >= 7]
rec = post[post.value >= 50].groupby("patient_id").day.min()
print("Hồi phục tế bào B (≥ 50 cells/µL, từ D7 trở đi):",
      {p: f"D{int(d)} – {S.loc[p, 'outcome_group']}" for p, d in rec.items()} or "không có")
print("Trước truyền, số BN đã < 50 cells/µL:", int((bcell[bcell.day == 0].value < 50).sum()), "/ 16")

# %% [markdown]
# ## Biểu đồ 3. IL-6 trong đợt CRS
# IL-6 tăng bao nhiêu khi bị CRS? Chỉ có 13 người bị CRS. IL-6 cao nhất không biết ngày nên để thành một cột riêng.

# %%
order = ["il6_pre", "il6_crs_onset", "il6_pre_toci", "il6_peak", "il6_crs_end"]
names = ["Trước truyền", "Bắt đầu CRS", "Trước Toci", "Cao nhất", "Kết thúc CRS"]
il6 = df[df.variable == "il6"].pivot_table(index="patient_id", columns="timepoint", values="value")[order]
crs_ids = S.index[S.crs_any == 1]
fig, ax = plt.subplots(figsize=(8, 4.4))
x = np.arange(len(order))
for pid in crs_ids:
    y = il6.loc[pid].values
    m = ~np.isnan(y)
    grp = S.loc[pid, "outcome_group"]
    ax.plot(x[m], y[m], color=COL[grp], lw=1.4, marker=MK[S.loc[pid, "diagnosis"]], ms=5, alpha=0.85)
meds = il6.loc[crs_ids].median()
ax.plot(x, meds.values, color="#191919", lw=3, marker="D", ms=7, label="Trung vị", zorder=5)
ax.set_xticks(x, names)
ax.set_yscale("log")
ax.set_ylabel("IL-6 (pg/mL, log)")
h = [plt.Line2D([], [], color=COL[g], lw=2, label=LAB[g]) for g in COL] + \
    [plt.Line2D([], [], color="#191919", lw=3, marker="D", label="Trung vị")]
ax.legend(handles=h, loc="upper left")
ax.set_title("Biểu đồ 3. IL-6 tại các mốc của đợt CRS (13 BN có CRS)", loc="left")
fig.tight_layout()
save(fig, "fig03_il6_crs")
plt.show()
print("Trung vị IL-6 (pg/mL):", dict(zip(names, meds.round(1))))
fold = (il6.loc[crs_ids, "il6_peak"] / il6.loc[crs_ids, "il6_pre"])
print(f"IL-6 cao nhất gấp trung vị {fold.median():.0f} lần so với trước truyền "
      f"(nhỏ nhất {fold.min():.0f}, lớn nhất {fold.max():.0f})")

# %% [markdown]
# ## Biểu đồ 4. Nhiệt độ cao nhất theo độ CRS

# %%
fig, ax = plt.subplots(figsize=(6.2, 4))
rng = np.random.default_rng(1)
for gr in [1, 2, 3]:
    sub = S[S.crs_grade == gr]
    for pid, r in sub.iterrows():
        ax.scatter(gr + rng.uniform(-0.12, 0.12), r.temp_max, s=60, color=COL[r.outcome_group],
                   marker=MK[r.diagnosis], edgecolor="white", lw=1.5, zorder=3)
    if len(sub) > 1:
        ax.hlines(sub.temp_max.median(), gr - 0.25, gr + 0.25, color="#191919", lw=2)
ax.set_xticks([1, 2, 3], [f"Độ {g}\n(n = {(S.crs_grade == g).sum()})" for g in [1, 2, 3]])
ax.set_ylabel("Nhiệt độ cao nhất (°C)")
ax.axhline(38, color="#999999", ls=":", lw=1)
h = [plt.Line2D([], [], ls="", marker=MK[d], color="#666666", label=d) for d in MK]
ax.legend(handles=h, loc="lower right")
ax.set_title("Biểu đồ 4. Nhiệt độ cao nhất theo mức độ CRS", loc="left")
fig.tight_layout()
save(fig, "fig04_temp_by_crs")
plt.show()
r = spearmanr(S.crs_grade[S.crs_any == 1], S.temp_max[S.crs_any == 1])
print(f"Spearman độ CRS – nhiệt độ (13 BN): rho = {r.statistic:.2f}, p = {r.pvalue:.2f}")
print("Lưu ý: 11/13 ca là độ 1, chỉ 1 ca độ 2 và 1 ca độ 3.")

# %% [markdown]
# ## Biểu đồ 5, 6, 7. CAR-T theo kết quả điều trị
# So đỉnh CAR-T, AUC 0-30 và lượng CAR-T ở D60/D90/D180. Tái phát chỉ có ở ALL nên kiểm định
# Mann-Whitney chỉ làm trong nhóm ALL (5 lui bệnh bền vững và 3 tái phát).

# %%
def strip(ax, col, title, ylabel):
    groups = ["Durable CR", "Relapse", "Refractory"]
    for i, g in enumerate(groups):
        sub = S[S.outcome_group == g]
        for pid, r in sub.iterrows():
            ax.scatter(i + rng.uniform(-0.12, 0.12), r[col], s=55, color=COL[g], marker=MK[r.diagnosis],
                       edgecolor="white", lw=1.5, zorder=3)
        if len(sub) > 1:
            ax.hlines(sub[col].median(), i - 0.25, i + 0.25, color="#191919", lw=2)
    ax.set_xticks(range(3), [f"{LAB[g]}\n(n = {(S.outcome_group == g).sum()})" for g in groups])
    ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10)


def mwu_all(col):
    a = S[(S.diagnosis == "ALL") & (S.outcome_group == "Durable CR")][col].dropna()
    b = S[(S.diagnosis == "ALL") & (S.outcome_group == "Relapse")][col].dropna()
    p = mannwhitneyu(a, b, alternative="two-sided").pvalue
    return a.median(), b.median(), p


fig, axes = plt.subplots(1, 2, figsize=(11, 4))
strip(axes[0], "cmax", "Biểu đồ 5. Đỉnh CAR-T (C_max)", "cells/µL (log)")
strip(axes[1], "auc30", "Biểu đồ 6. Tổng lượng CAR-T 30 ngày đầu (AUC₀₋₃₀)", "cells/µL × ngày (log)")
h = [plt.Line2D([], [], ls="", marker=MK[d], color="#666666", label=d) for d in MK]
axes[1].legend(handles=h, loc="upper right")
fig.tight_layout()
save(fig, "fig05_06_cmax_auc30")
plt.show()
for col, nm in [("cmax", "Đỉnh CAR-T"), ("auc30", "AUC0-30")]:
    a, b, p = mwu_all(col)
    print(f"{nm} (chỉ ALL): trung vị lui bệnh bền vững = {a:.0f}, tái phát = {b:.0f}, Mann–Whitney p = {p:.2f}")
print(f"BN05 (kháng trị) có đỉnh CAR-T cao nhất: {S.loc['BN05', 'cmax']:.0f} cells/µL")

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
for ax, d in zip(axes, [60, 90, 180]):
    strip(ax, f"cart_d{d}", f"D{d}", "CAR-T (cells/µL, log)" if d == 60 else "")
fig.suptitle("Biểu đồ 7. Số lượng CAR-T còn lại ở D60, D90, D180", x=0.01, ha="left")
fig.tight_layout()
save(fig, "fig07_cart_persistence")
plt.show()
for d in [60, 90]:
    a, b, p = mwu_all(f"cart_d{d}")
    print(f"CAR-T D{d} (chỉ ALL): lui bệnh bền vững = {a:.2f}, tái phát = {b:.2f}, p = {p:.2f}")
print("D180: nhóm tái phát chỉ còn", S[(S.outcome_group == 'Relapse')].cart_d180.notna().sum(),
      "BN có mẫu → không kiểm định.")

# %% [markdown]
# ## Biểu đồ 8. Tiến trình từng bệnh nhân
# Mỗi thanh là thời gian theo dõi của 1 người, có đánh dấu lúc hồi phục tế bào B, tái phát, tử vong.
# Muốn xem tế bào B hồi phục sớm có đi kèm tái phát không.

# %%
ord_ids = S.sort_values(["diagnosis", "outcome_group", "followup_days"]).index
fig, ax = plt.subplots(figsize=(10, 5.6))
for i, pid in enumerate(ord_ids):
    r = S.loc[pid]
    ax.barh(i, r.followup_days, color=COL[r.outcome_group], height=0.6, alpha=0.85)
    if pid in rec.index:
        ax.scatter(rec[pid], i, marker="^", s=70, color="#191919", zorder=4)
    if not np.isnan(r.relapse_day):
        ax.scatter(r.relapse_day, i, marker="X", s=80, color="#c0392b", edgecolor="white", zorder=4)
    if r.death == 1:
        ax.scatter(r.death_day, i, marker="s", s=45, color="#191919", zorder=4)
    else:
        ax.annotate("", (r.followup_days + 25, i), (r.followup_days, i),
                    arrowprops=dict(arrowstyle="->", color="#666666"))
ax.set_yticks(range(len(ord_ids)), [f"{p} ({S.loc[p, 'diagnosis']})" for p in ord_ids])
ax.axhline(7.5, color="#bbbbbb", lw=1)
ax.set_xlabel("Ngày sau truyền CAR-T")
ax.set_title("Biểu đồ 8. Tiến trình theo dõi từng bệnh nhân", loc="left")
h = [plt.Rectangle((0, 0), 1, 1, color=COL[g], label=LAB[g]) for g in COL] + [
    plt.Line2D([], [], ls="", marker="^", color="#191919", label="Tế bào B hồi phục (≥ 50/µL)"),
    plt.Line2D([], [], ls="", marker="X", color="#c0392b", label="Tái phát"),
    plt.Line2D([], [], ls="", marker="s", color="#191919", label="Tử vong"),
    plt.Line2D([], [], color="#666666", marker=">", label="Còn sống, đang theo dõi")]
ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "fig08_swimmer")
plt.show()
# B-cell trước khi tái phát?
for pid in S.index[S.outcome_group == "Relapse"]:
    g = bcell[(bcell.patient_id == pid) & (bcell.day >= 7) & (bcell.day <= S.loc[pid, "relapse_day"])]
    print(f"{pid}: tái phát D{S.loc[pid, 'relapse_day']:.0f}; tế bào B cao nhất trước tái phát = "
          f"{g.value.max():.2f} cells/µL")

# %% [markdown]
# ## Biểu đồ 9. IgG theo thời gian
# Đường đứt là 700 mg/dL, coi như mức hồi phục.

# %%
igg = df[df.variable == "igg"].copy()
fig, ax = plt.subplots(figsize=(9, 4.3))
for pid, g in igg.groupby("patient_id"):
    g = g.sort_values("day")
    grp = S.loc[pid, "outcome_group"]
    ax.plot(g.day, g.value, color=COL[grp], lw=1.4, marker=MK[S.loc[pid, "diagnosis"]], ms=4, alpha=0.85)
    lod = g[g.below_lod]
    ax.scatter(lod.day, lod.value, marker="v", s=60, facecolor="white", edgecolor="#191919", zorder=4)
ax.axhline(700, color="#555555", ls="--", lw=1)
ax.text(5, 720, "700 mg/dL", fontsize=8, color="#555555")
ax.set_xlabel("Ngày sau truyền (0 = baseline)")
ax.set_ylabel("IgG (mg/dL)")
legend_outcome(ax, loc="upper right")
ax.set_title("Biểu đồ 9. IgG huyết thanh sau truyền CAR-T (▽: dưới ngưỡng phát hiện)", loc="left")
fig.tight_layout()
save(fig, "fig09_igg")
plt.show()
b0 = igg[igg.timepoint == "baseline"].set_index("patient_id").value
nadir = igg[igg.timepoint == "follow_up"].groupby("patient_id").value.min()
drop = (1 - nadir / b0) * 100
print(f"IgG baseline trung vị {b0.median():.0f} mg/dL; thấp nhất sau truyền trung vị {nadir.median():.0f} mg/dL "
      f"(giảm trung vị {drop.median():.0f}%). Chỉ {int(S.igg_recovered.sum())}/16 BN hồi phục IgG > 700.")

# %% [markdown]
# ## Biểu đồ 10. Tương quan Spearman giữa các biến
# 3 người không bị CRS thì không sốt nên em xếp nhiệt độ của họ ở hạng thấp nhất.

# %%
il6pk = il6["il6_peak"]
M = pd.DataFrame({
    "Tuổi": S.age, "Số phác đồ": S.n_prior_lines, "Liều CAR-T": S.cart_dose,
    "B trước truyền": bcell[bcell.day == 0].set_index("patient_id").value,
    "IgG baseline": b0, "Đỉnh CAR-T": S.cmax, "AUC₀₋₃₀": S.auc30,
    "IL-6 max": il6pk, "Nhiệt độ max": S.temp_max.fillna(S.temp_max.min() - 1), "Độ CRS": S.crs_grade,
})
R = M.corr(method="spearman")
P = pd.DataFrame(np.ones(R.shape), index=R.index, columns=R.columns)
for a in R.index:
    for b in R.columns:
        if a != b:
            P.loc[a, b] = spearmanr(M[a], M[b], nan_policy="omit").pvalue
fig, ax = plt.subplots(figsize=(7.6, 6.4))
im = ax.imshow(R.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(R)), R.columns, rotation=45, ha="right")
ax.set_yticks(range(len(R)), R.index)
for i in range(len(R)):
    for j in range(len(R)):
        if i != j:
            ax.text(j, i, f"{R.iat[i, j]:.2f}" + ("*" if P.iat[i, j] < 0.05 else ""), ha="center", va="center",
                    fontsize=7.5, color="white" if abs(R.iat[i, j]) > 0.6 else "#191919")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8, label="Hệ số Spearman ρ")
ax.set_title("Biểu đồ 10. Tương quan Spearman (16 BN; * p < 0,05)", loc="left")
fig.tight_layout()
save(fig, "fig10_spearman")
plt.show()
pairs = [(a, b, R.loc[a, b], P.loc[a, b]) for i, a in enumerate(R.index) for b in R.columns[i + 1:]]
top = sorted(pairs, key=lambda t: -abs(t[2]))[:6]
for a, b, r_, p_ in top:
    print(f"{a} – {b}: rho = {r_:.2f}, p = {p_:.3f}")

# %% [markdown]
# ## Thêm: Kaplan-Meier cho OS và PFS
# Máy không có lifelines nên em tự viết hàm Kaplan-Meier và log-rank.

# %%
def km(t, e):
    t, e = np.asarray(t, float), np.asarray(e, int)
    times = np.unique(t[e == 1])
    s, out = 1.0, [(0, 1.0)]
    for u in times:
        n = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        s *= 1 - d / n
        out.append((u, s))
    return out


def logrank(t1, e1, t2, e2):
    t = np.r_[t1, t2]; e = np.r_[e1, e2]; g = np.r_[np.zeros(len(t1)), np.ones(len(t2))]
    O = E = V = 0
    for u in np.unique(t[e == 1]):
        at = t >= u
        n, n1 = at.sum(), (at & (g == 0)).sum()
        d = ((t == u) & (e == 1)).sum()
        d1 = ((t == u) & (e == 1) & (g == 0)).sum()
        O += d1; E += d * n1 / n
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    stat = (O - E) ** 2 / V
    return 1 - chi2.cdf(stat, 1)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
dcol = {"ALL": "#257de0", "NHL": "#f47230"}
for ax, (tc, ec, nm) in zip(axes, [("os_days", "os_event", "Sống còn toàn bộ (OS)"),
                                    ("pfs_days", "pfs_event", "Sống không tiến triển (PFS)")]):
    for d in ["ALL", "NHL"]:
        g = S[S.diagnosis == d]
        c = km(g[tc], g[ec])
        xs = [p[0] for p in c] + [g[tc].max()]
        ys = [p[1] for p in c] + [c[-1][1]]
        ax.step(xs, ys, where="post", color=dcol[d], lw=2, label=f"{d} (n = 8)")
        cen = g[g[ec] == 0]
        ax.scatter(cen[tc], [[p[1] for p in c if p[0] <= x][-1] for x in cen[tc]], marker="|", s=80,
                   color=dcol[d])
    a, b = S[S.diagnosis == "ALL"], S[S.diagnosis == "NHL"]
    p = logrank(a[tc], a[ec], b[tc], b[ec])
    ax.set_title(f"{nm} – log-rank p = {p:.2f}", loc="left", fontsize=10)
    ax.set_xlabel("Ngày sau truyền")
    ax.set_ylim(0, 1.05)
axes[0].set_ylabel("Xác suất")
axes[0].legend(loc="lower left")
fig.tight_layout()
save(fig, "fig11_kaplan_meier")
plt.show()

# %% [markdown]
# ## Fisher: tỷ lệ CRS và dùng tocilizumab ở ALL so với NHL

# %%
for col, nm in [("crs_any", "Có CRS"), ("tocilizumab", "Dùng tocilizumab")]:
    t = pd.crosstab(S.diagnosis, S[col])
    p = fisher_exact(t.values).pvalue
    print(f"{nm}: ALL {int(t.loc['ALL', 1])}/8, NHL {int(t.loc['NHL', 1])}/8 – Fisher p = {p:.2f}")

# %% [markdown]
# ## Nhận xét
# In ra mấy con số chính để đưa vào báo cáo.

# %%
s = []
s.append(f"- {n1014}/16 BN đạt đỉnh CAR-T trong ngày 10–14; trung vị ngày đạt đỉnh là D{S.tmax.median():g}.")
a, b, p = mwu_all("cmax")
s.append(f"- Ở ALL, đỉnh CAR-T của nhóm tái phát (trung vị {b:.0f}) và nhóm lui bệnh bền vững ({a:.0f}) "
         f"không khác biệt rõ (p = {p:.2f}).")
a, b, p = mwu_all("cart_d60")
s.append(f"- CAR-T ở D60: lui bệnh bền vững {a:.1f} vs tái phát {b:.1f} cells/µL (p = {p:.2f}).")
s.append(f"- Hồi phục tế bào B ≥ 50 cells/µL: {', '.join(f'{k} (D{int(v)})' for k, v in rec.items())}; "
         "cả hai đều thuộc nhóm lui bệnh bền vững, 3 BN tái phát vẫn bất sản B đến khi tái phát.")
s.append(f"- IL-6 cao nhất gấp trung vị {fold.median():.0f} lần mức trước truyền; Spearman nhiệt độ – IL-6 = "
         f"{R.loc['Nhiệt độ max', 'IL-6 max']:.2f}.")
s.append(f"- IgG giảm trung vị {drop.median():.0f}% và chỉ {int(S.igg_recovered.sum())}/16 BN hồi phục.")
print("\n".join(s))
S.to_csv("figures/patient_level_summary.csv", encoding="utf-8-sig")
