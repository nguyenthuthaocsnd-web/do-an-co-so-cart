# %% [markdown]
# # Phần tìm hiểu thêm: Latent ODE-LSTM – tổng hợp kết quả
#
# Notebook này đọc kết quả đã chạy trong thư mục `results/` và vẽ bảng, hình cho báo cáo.
#
# Máy làm đồ án không có PyTorch nên em tự viết lại các mô hình bằng NumPy (`src/npgrad.py`,
# `src/latent_models.py`), theo đúng kiến trúc trong bài báo. Gradient đã được kiểm tra bằng sai phân hữu hạn.
# Code gốc của tác giả thì chạy bằng notebook `05_latent_ode_lstm_tac_gia_colab.ipynb` trên Colab.
#
# Hai phần:
# 1. **Spiral** (`src/spiral_experiment.py`): tái hiện so sánh Latent ODE-RNN và Latent ODE-LSTM.
# 2. **CAR-T** (`src/cart_forecast.py`): dự báo CAR-T ngày 60 và 90 từ lịch sử tới ngày 30,
#    đánh giá kiểu leave-one-patient-out, so với LOCF, GRU, Latent ODE-RNN, và thử cải tiến.
#
# Muốn chạy lại từ đầu: trong thư mục `src/`, chạy `python spiral_experiment.py <model> <N> <seed>` và
# `python cart_forecast.py <model> <seed> <full|missing>` cho từng cấu hình (khoảng 1 giờ trên laptop 2 nhân).

# %%
import json, glob, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False})
os.makedirs("figures", exist_ok=True)
MAU = {"rnn": "#f47230", "lstm": "#257de0", "lstm_gc": "#00b894"}
TEN = {"rnn": "Latent ODE-RNN", "lstm": "Latent ODE-LSTM", "lstm_gc": "Latent ODE-LSTM + GC"}

# %% [markdown]
# ## 1. Spiral
# 300 spiral để train, 100 spiral mới để test. N là số điểm lấy mẫu ngẫu nhiên trong cửa sổ 100 điểm.
# MSE tái tạo đo tại 100 điểm của cửa sổ, MSE ngoại suy đo ở 50 điểm tiếp theo, đều so với quỹ đạo thật không nhiễu.
# Mỗi cấu hình chạy 3 seed, báo trung bình ± độ lệch chuẩn (giống bài báo báo mean ± sd với 3 lần chạy).

# %%
sp = pd.DataFrame([json.load(open(f)) for f in glob.glob("results/spiral_*.json")])
print("Số lần chạy:", len(sp), "| bị phân kỳ (loss = nan):", int(sp.diverged.sum()))
tab = sp.groupby(["N", "model"]).agg(rec_mean=("mse_rec", "mean"), rec_sd=("mse_rec", "std"),
                                     ext_mean=("mse_ext", "mean"), ext_sd=("mse_ext", "std"),
                                     gmax=("max_gnorm", "max"), gmed=("median_gnorm", "median"),
                                     giay=("seconds", "mean")).reset_index()
tab["model"] = tab.model.map(TEN)
print(tab.round(3).to_string(index=False))
tab.round(4).to_csv("figures/spiral_results.csv", index=False, encoding="utf-8-sig")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, col, ttl in zip(axes, ["mse_rec", "mse_ext"], ["Tái tạo (trong cửa sổ)", "Ngoại suy (50 điểm sau)"]):
    for k, m in enumerate(["rnn", "lstm", "lstm_gc"]):
        g = sp[sp.model == m].groupby("N")[col]
        x = np.array(sorted(sp.N.unique())) + (k - 1) * 3
        ax.errorbar(x, g.mean().values, yerr=g.std().values, fmt="o-", color=MAU[m], label=TEN[m], capsize=4)
    ax.set_xticks(sorted(sp.N.unique()))
    ax.set_xlabel("Số điểm lấy mẫu N")
    ax.set_ylabel("MSE (test)")
    ax.set_title(ttl, loc="left")
axes[0].legend(frameon=False)
plt.tight_layout()
plt.savefig("figures/fig20_spiral_mse.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# Quỹ đạo học được trên 1 spiral test (N = 30), giống Hình 5 trong bài báo.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, m in zip(axes, ["rnn", "lstm", "lstm_gc"]):
    r = sp[(sp.model == m) & (sp.N == 30) & (sp.seed == 0)].iloc[0]
    ex = r.example
    tr, ob, pr = np.array(ex["true"]), np.array(ex["obs"]), np.array(ex["pred"])
    ax.plot(tr[:, 0], tr[:, 1], color="#2e7d32", lw=2, label="quỹ đạo thật")
    ax.scatter(ob[:, 0], ob[:, 1], s=10, color="#555555", label="điểm lấy mẫu (có nhiễu)")
    ax.plot(pr[:100, 0], pr[:100, 1], color=MAU[m], lw=2, label="tái tạo")
    ax.plot(pr[100:, 0], pr[100:, 1], color=MAU[m], lw=2, ls="--", label="ngoại suy t > cửa sổ")
    ax.set_title(f"{TEN[m]}\nMSE tái tạo {r.mse_rec:.2f}, ngoại suy {r.mse_ext:.2f}", loc="left", fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
axes[0].legend(fontsize=8, frameon=False)
plt.tight_layout()
plt.savefig("figures/fig21_spiral_example.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# Đường loss khi train (seed 0): xem có bị dao động, phân kỳ không.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for ax, N in zip(axes, [30, 50, 100]):
    for m in ["rnn", "lstm", "lstm_gc"]:
        r = sp[(sp.model == m) & (sp.N == N) & (sp.seed == 0)].iloc[0]
        ax.plot(np.arange(len(r.loss_curve)) * 10, r.loss_curve, color=MAU[m], label=TEN[m])
    ax.set_yscale("log")
    ax.set_title(f"N = {N}", loc="left")
    ax.set_xlabel("Vòng lặp")
axes[0].set_ylabel("-ELBO (log)")
axes[0].legend(frameon=False)
plt.tight_layout()
plt.savefig("figures/fig22_spiral_loss.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2. CAR-T: dự báo ngày 60 và 90 từ lịch sử tới ngày 30
# - Giá trị: log10(CAR-T + 1). MAE = sai số tuyệt đối trung bình trên thang log10 (MAE 0,3 ≈ lệch khoảng 2 lần).
# - Leave-one-patient-out: 16 lần, mỗi lần giữ kín 1 bệnh nhân; ngày 60 và 90 của người đó không bao giờ được dùng khi train.
# - `full`: đủ 6 lần đo lịch sử. `missing`: xóa ngẫu nhiên 2/6 lần đo lịch sử của người test.
# - Mỗi mô hình chạy 5 seed để xem độ ổn định.

# %%
TEN_C = {"locf": "Giữ giá trị cuối (LOCF)", "median": "Trung vị quần thể", "gru": "GRU",
         "ode_rnn": "Latent ODE-RNN", "ode_lstm": "Latent ODE-LSTM", "ode_lstm_gc": "Latent ODE-LSTM + GC",
         "ode_lstm_cov": "Latent ODE-LSTM + thông tin nền", "ode_lstm_cov_gc": "Latent ODE-LSTM + nền + GC"}
ORDER = list(TEN_C)
ct = pd.DataFrame([json.load(open(f)) for f in glob.glob("results/cart_*.json")])
ct["diverged"] = ct.stability.map(lambda s: s["diverged"])
ct["gmax"] = ct.stability.map(lambda s: s["max_gnorm_max"])
ct["gmed"] = ct.stability.map(lambda s: s["max_gnorm_median"])
print("Số lần chạy:", len(ct))


def bang(scen):
    d = ct[ct.scenario == scen]
    t = d.groupby("model").agg(MAE_60=("mae_d60", "mean"), sd_60=("mae_d60", "std"),
                               MAE_90=("mae_d90", "mean"), sd_90=("mae_d90", "std"),
                               MAE=("mae", "mean"), sd=("mae", "std"), phan_ky=("diverged", "sum"),
                               grad_max=("gmax", "max"), giay=("seconds", "mean")).reindex(ORDER)
    t.index = t.index.map(TEN_C)
    return t


for scen in ["full", "missing"]:
    print(f"\n=== Tình huống: {scen} ===")
    t = bang(scen)
    print(t.round(3).to_string())
    t.round(4).to_csv(f"figures/cart_forecast_{scen}.csv", encoding="utf-8-sig")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, scen, ttl in zip(axes, ["full", "missing"], ["Đủ lịch sử", "Thiếu 2/6 lần đo lịch sử"]):
    d = ct[ct.scenario == scen]
    vals = [d[d.model == m].mae.values for m in ORDER]
    ax.boxplot(vals, orientation="horizontal", tick_labels=[TEN_C[m] for m in ORDER], widths=0.55, patch_artist=True,
               boxprops=dict(facecolor="#dbe9fa"), medianprops=dict(color="black"))
    ax.axvline(d[d.model == "locf"].mae.mean(), color="#f47230", ls="--", lw=1)
    ax.set_xlabel("MAE log10 (trung bình ngày 60 và 90), 5 seed")
    ax.set_title(ttl, loc="left")
axes[0].invert_yaxis()
plt.tight_layout()
plt.savefig("figures/fig23_cart_forecast_mae.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Dự báo cho từng bệnh nhân (tình huống đủ lịch sử, trung bình 5 seed)

# %%
rows = []
for _, r in ct[ct.scenario == "full"].iterrows():
    for x in r.rows:
        rows.append(dict(model=r.model, seed=r.seed, **x))
P = pd.DataFrame(rows)
avg = P.groupby(["model", "patient_id", "day"])[["true", "pred"]].mean().reset_index()
show = ["locf", "gru", "ode_rnn", "ode_lstm", "ode_lstm_cov"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, day in zip(axes, [60, 90]):
    for m in show:
        d = avg[(avg.model == m) & (avg.day == day)]
        ax.scatter(d.true, d.pred, s=28, label=TEN_C[m], alpha=0.8)
    lim = [avg.true.min() - 0.3, avg[["true", "pred"]].max().max() + 0.3]
    ax.plot(lim, lim, color="gray", lw=1)
    ax.set_xlabel("Giá trị thật log10(CAR-T + 1)")
    ax.set_title(f"Ngày {day}", loc="left")
axes[0].set_ylabel("Dự báo")
axes[1].legend(fontsize=8, frameon=False)
plt.tight_layout()
plt.savefig("figures/fig24_cart_pred_vs_true.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Kiểm tra riêng tác dụng của thông tin nền và gradient clipping
# So từng cặp trên cùng seed và cùng bệnh nhân: hiệu MAE (âm là cải tiến tốt hơn).

# %%
def cap(a, b, scen):
    da = P_all[(P_all.model == a) & (P_all.scenario == scen)].set_index(["seed", "patient_id", "day"]).abs_err
    db = P_all[(P_all.model == b) & (P_all.scenario == scen)].set_index(["seed", "patient_id", "day"]).abs_err
    diff = (db - da).dropna()
    return diff.mean(), (diff < 0).mean()


rows = []
for _, r in ct.iterrows():
    for x in r.rows:
        rows.append(dict(model=r.model, seed=r.seed, scenario=r.scenario, abs_err=abs(x["pred"] - x["true"]),
                         patient_id=x["patient_id"], day=x["day"]))
P_all = pd.DataFrame(rows)
ab = []
for scen in ["full", "missing"]:
    for a, b, ten in [("ode_lstm", "ode_lstm_gc", "Thêm gradient clipping"),
                      ("ode_lstm", "ode_lstm_cov", "Thêm thông tin nền"),
                      ("ode_lstm", "ode_lstm_cov_gc", "Thêm cả hai"),
                      ("ode_rnn", "ode_lstm", "RNN → LSTM trong encoder")]:
        dm, win = cap(a, b, scen)
        ab.append(dict(tinh_huong=scen, thay_doi=ten, hieu_MAE=dm, ty_le_du_bao_tot_hon=win))
ab = pd.DataFrame(ab)
print(ab.round(3).to_string(index=False))
ab.round(4).to_csv("figures/cart_ablation.csv", index=False, encoding="utf-8-sig")

# %% [markdown]
# ### Độ ổn định huấn luyện qua các lần chạy

# %%
st = ct[ct.model.isin(["gru", "ode_rnn", "ode_lstm", "ode_lstm_gc", "ode_lstm_cov", "ode_lstm_cov_gc"])]
st = st.groupby("model").agg(so_lan_chay=("seed", "count"), phan_ky=("diverged", "sum"),
                             grad_norm_lon_nhat=("gmax", "max"), grad_norm_trung_vi=("gmed", "median"),
                             sd_MAE_giua_seed=("mae", "std")).reindex(ORDER[2:])
st.index = st.index.map(TEN_C)
print(st.round(3).to_string())
st.round(4).to_csv("figures/cart_stability.csv", encoding="utf-8-sig")
