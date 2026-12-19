"""Tái hiện thí nghiệm spiral của bài báo (mục 3.1) ở quy mô nhỏ hơn, bằng npgrad.

Dữ liệu sinh đúng như hàm generate_spiral2d trong code của tác giả (xoắn ốc cùng và ngược chiều kim đồng hồ,
nhiễu Gauss). Mỗi chuỗi lấy một cửa sổ 100 điểm liên tiếp, rồi chọn ngẫu nhiên N điểm trong đó
(N = 30, 50, 100) để tạo dữ liệu lấy mẫu không đều, giống bài báo.

Đo trên tập test (spiral mới, chưa thấy khi train):
- MSE tái tạo: tại 100 điểm của cửa sổ, so với quỹ đạo thật (không nhiễu);
- MSE ngoại suy: 50 điểm tiếp theo sau cửa sổ (t > 0) so với quỹ đạo thật.

Cách chạy: python spiral_experiment.py <model> <N> <seed>   (model: rnn | lstm | lstm_gc)
"""
import sys, json, time
import numpy as np
import npgrad as ng
from latent_models import LatentODE, latent_loss


def make_spirals(n, rng, ntotal=1000, nwin=100, nextra=50, stop=6 * np.pi, noise=0.3, a=0.0, b=0.3):
    ts = np.linspace(0, stop, ntotal)
    zs_cw = stop + 1.0 - ts
    rs_cw = a + b * 50.0 / zs_cw
    cw = np.stack([rs_cw * np.cos(zs_cw) - 5.0, rs_cw * np.sin(zs_cw)], 1)
    rs_cc = a + b * ts
    cc = np.stack([rs_cc * np.cos(ts) + 5.0, rs_cc * np.sin(ts)], 1)
    true, noisy = [], []
    for _ in range(n):
        t0 = rng.integers(nwin, ntotal - 2 * nwin)
        traj = cc if rng.random() > 0.5 else cw
        seg = traj[t0:t0 + nwin + nextra].copy()
        true.append(seg)
        noisy.append(seg[:nwin] + rng.normal(0, noise, (nwin, 2)))
    return np.array(true), np.array(noisy), ts[:nwin + nextra] - ts[0]


def run(model, N, seed, n_train=300, n_test=100, iters=400, lr=0.01, clip=500.0):
    rng = np.random.default_rng(1000 + seed)
    tr_true, tr_noisy, tt = make_spirals(n_train, rng)
    te_true, te_noisy, _ = make_spirals(n_test, rng)
    idx = np.sort(rng.choice(100, N, replace=False))          # N thời điểm lấy mẫu không đều
    t_obs = tt[idx]
    # tỷ lệ thời gian để mỗi bước RK4 khoảng 1 khoảng lấy mẫu
    m = LatentODE(2, cell="rnn" if model == "rnn" else "lstm", n_h=20, latent=4, n_hid=20, seed=seed,
                  enc_step=0.05, dec_step=0.05)
    opt = ng.Adam(m.params(), lr=lr)
    use_clip = clip if model == "lstm_gc" else None
    x_tr = tr_noisy[:, idx, :]
    mask_tr = np.ones((n_train, N))
    hist = {"loss": [], "gnorm": []}
    t_start = time.time()
    for it in range(iters):
        preds, mu, lv = m.forward(x_tr, mask_tr, t_obs, list(t_obs), sample=True)
        loss = latent_loss(preds, [x_tr[:, k] for k in range(N)], [mask_tr[:, k] for k in range(N)], mu, lv,
                           sigma=0.3, beta=1.0)
        loss.backward()
        gn = opt.step(clip=use_clip)
        hist["loss"].append(float(loss.data))
        hist["gnorm"].append(gn)
        if not np.isfinite(loss.data):
            break
    # đánh giá
    x_te = te_noisy[:, idx, :]
    t_rec = list(tt[:100])
    t_ext = list(tt[100:150])
    preds, _, _ = m.forward(x_te, np.ones((n_test, N)), t_obs, t_rec + t_ext, sample=False)
    P = np.stack([p.data for p in preds], 1)
    mse_rec = float(np.mean((P[:, :100] - te_true[:, :100]) ** 2))
    mse_ext = float(np.mean((P[:, 100:] - te_true[:, 100:150]) ** 2))
    return {"model": model, "N": N, "seed": seed, "mse_rec": mse_rec, "mse_ext": mse_ext,
            "final_loss": hist["loss"][-1], "max_gnorm": float(np.max(hist["gnorm"])),
            "median_gnorm": float(np.median(hist["gnorm"])), "diverged": not np.isfinite(hist["loss"][-1]),
            "seconds": round(time.time() - t_start, 1), "loss_curve": hist["loss"][::10],
            "example": {"true": te_true[0].tolist(), "obs": x_te[0].tolist(), "pred": P[0].tolist(),
                        "true_cc": te_true[1].tolist(), "obs_cc": x_te[1].tolist(), "pred_cc": P[1].tolist()}}


if __name__ == "__main__":
    model, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 400
    r = run(model, N, seed, iters=iters)
    out = f"../results/spiral_{model}_N{N}_s{seed}.json"
    json.dump(r, open(out, "w"))
    print(model, N, seed, round(r["mse_rec"], 3), round(r["mse_ext"], 3), r["seconds"], "s")
