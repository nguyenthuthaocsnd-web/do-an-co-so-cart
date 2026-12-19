"""Dự báo CAR-T ngày 60 và 90 từ lịch sử tới ngày 30.

- Dữ liệu: CAR-T máu ngoại vi (cells/µL) của 16 bệnh nhân, lấy từ cart_cleaned.csv,
  đổi sang log10(x + 1). Lịch sử: ngày 3.5, 7, 10, 14, 21, 30 (cách đều không bằng nhau).
- Đánh giá theo bệnh nhân (leave-one-patient-out): mỗi lần giữ kín 1 bệnh nhân, train trên 15 người còn lại.
  Với người bị giữ kín, mô hình chỉ được thấy lịch sử tới ngày 30; ngày 60 và 90 hoàn toàn giữ kín.
- Hai tình huống: 'full' (đủ 6 lần đo lịch sử) và 'missing' (xóa ngẫu nhiên 2/6 lần đo lịch sử của người test).
- Khi train các mô hình học máy, mỗi vòng lặp xóa ngẫu nhiên 30% lần đo lịch sử để mô hình quen với dữ liệu thiếu.

Cách chạy: python cart_forecast.py <model> <seed> <scenario>
model: locf | median | gru | ode_rnn | ode_lstm | ode_lstm_gc | ode_lstm_cov | ode_lstm_cov_gc
"""
import sys, json, time
import numpy as np
import pandas as pd
import npgrad as ng
from latent_models import LatentODE, latent_loss, GRUForecaster

HIST_DAYS = [3.5, 7, 10, 14, 21, 30]
FUT_DAYS = [60, 90]
SCALE = 30.0           # thời gian tính theo đơn vị 30 ngày
ITERS, LR, CLIP = 400, 0.01, 10.0
DROP_TRAIN = 0.3


def load():
    d = pd.read_csv("../data/cart_cleaned.csv")
    c = d[(d.variable == "cart_pb") & d.day.notna()].pivot_table(index="patient_id", columns="day", values="value")
    Y = np.log10(c[HIST_DAYS + FUT_DAYS].values + 1.0)
    F = pd.read_csv("../data/model_features.csv", index_col=0).loc[c.index]
    cov = np.column_stack([F.nhom_ALL, F.tuoi, F.lieu_cart, np.log10(F.bcell_gan_tach + 0.01)])
    return list(c.index), Y, cov


def drop_mask(n, rng, p=None, k=None):
    """mask lịch sử: p = xác suất xóa mỗi lần đo, hoặc k = số lần đo xóa mỗi người. Luôn giữ ít nhất 2 lần đo."""
    m = np.ones((n, len(HIST_DAYS)))
    for i in range(n):
        if k is not None:
            m[i, rng.choice(len(HIST_DAYS), k, replace=False)] = 0
        else:
            m[i] = (rng.random(len(HIST_DAYS)) > p).astype(float)
            if m[i].sum() < 2:
                m[i, rng.choice(len(HIST_DAYS), 2, replace=False)] = 1
    return m


def fit_predict(model, Ytr, Ctr, Xte, Mte, Cte, seed):
    """Train trên (Ytr, Ctr), dự báo [ngày 60, ngày 90] cho người test. Trả về (dự báo log10, thông tin train)."""
    rng = np.random.default_rng(seed)
    nh = len(HIST_DAYS)
    if model == "median":
        return np.median(Ytr[:, nh:], axis=0), {}
    if model == "locf":
        last = Xte[np.where(Mte > 0)[0][-1]]
        return np.array([last, last]), {}
    # chuẩn hóa theo tập train
    mu, sd = Ytr.mean(), Ytr.std()
    Z = (Ytr - mu) / sd
    cm, cs = Ctr.mean(0), Ctr.std(0) + 1e-8
    Cz, Cte_z = (Ctr - cm) / cs, (Cte - cm) / cs
    th = np.array(HIST_DAYS) / SCALE
    tf = np.array(FUT_DAYS) / SCALE
    t_all = list(th) + list(tf)
    n = len(Ytr)
    info = {"loss": [], "gnorm": []}
    if model == "gru":
        m = GRUForecaster(1, 2, n_h=16, seed=seed)
    else:
        m = LatentODE(1, cell="rnn" if model == "ode_rnn" else "lstm", n_h=16, latent=4, n_hid=16,
                      n_cov=4 if "cov" in model else 0, seed=seed, enc_step=0.1, dec_step=0.1)
    opt = ng.Adam(m.params(), lr=LR)
    clip = CLIP if model.endswith("_gc") else None
    use_cov = "cov" in model
    for it in range(ITERS):
        mk = drop_mask(n, rng, p=DROP_TRAIN)
        x = Z[:, :nh, None]
        if model == "gru":
            out = m(x, mk, th)
            loss = ng.tsum(ng.square(out - Z[:, nh:])) * (1 / n)
        else:
            preds, qm, qlv = m.forward(x, mk, th, t_all, Cz if use_cov else None, sample=True)
            tmask = [mk[:, k] for k in range(nh)] + [np.ones(n), np.ones(n)]
            loss = latent_loss(preds, [Z[:, k:k + 1] for k in range(nh + 2)], tmask, qm, qlv, sigma=0.3, beta=1.0)
        loss.backward()
        gn = opt.step(clip=clip)
        info["loss"].append(float(loss.data))
        info["gnorm"].append(gn)
        if not np.isfinite(loss.data):
            break
    xz = ((Xte - mu) / sd)[None, :, None]
    if model == "gru":
        pz = m(xz, Mte[None], th).data[0]
    else:
        preds, _, _ = m.forward(xz, Mte[None], th, t_all, Cte_z[None] if use_cov else None, sample=False)
        pz = np.array([preds[nh].data[0, 0], preds[nh + 1].data[0, 0]])
    return pz * sd + mu, info


def run(model, seed, scenario):
    pids, Y, C = load()
    nh = len(HIST_DAYS)
    rng = np.random.default_rng(500 + seed)
    Mtest = drop_mask(len(pids), rng, k=2) if scenario == "missing" else np.ones((len(pids), nh))
    rows, t0 = [], time.time()
    stab = {"max_gnorm": [], "final_loss": [], "diverged": 0}
    for i, pid in enumerate(pids):
        tr = [j for j in range(len(pids)) if j != i]
        pred, info = fit_predict(model, Y[tr], C[tr], Y[i, :nh], Mtest[i], C[i], seed)
        if info:
            stab["max_gnorm"].append(float(np.max(info["gnorm"])))
            stab["final_loss"].append(info["loss"][-1])
            stab["diverged"] += int(not np.isfinite(info["loss"][-1]))
        for k, day in enumerate(FUT_DAYS):
            rows.append({"patient_id": pid, "day": day, "true": float(Y[i, nh + k]), "pred": float(pred[k])})
    df = pd.DataFrame(rows)
    df["abs_err"] = (df.pred - df.true).abs()
    res = {"model": model, "seed": seed, "scenario": scenario,
           "mae_d60": float(df[df.day == 60].abs_err.mean()), "mae_d90": float(df[df.day == 90].abs_err.mean()),
           "mae": float(df.abs_err.mean()), "seconds": round(time.time() - t0, 1), "rows": rows,
           "stability": {"max_gnorm_median": float(np.median(stab["max_gnorm"])) if stab["max_gnorm"] else None,
                         "max_gnorm_max": float(np.max(stab["max_gnorm"])) if stab["max_gnorm"] else None,
                         "final_loss_median": float(np.median(stab["final_loss"])) if stab["final_loss"] else None,
                         "diverged": stab["diverged"]}}
    return res


if __name__ == "__main__":
    model, seed, scen = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    r = run(model, seed, scen)
    json.dump(r, open(f"../results/cart_{model}_{scen}_s{seed}.json", "w"))
    print(model, scen, seed, "MAE60 %.3f MAE90 %.3f" % (r["mae_d60"], r["mae_d90"]), r["seconds"], "s")
