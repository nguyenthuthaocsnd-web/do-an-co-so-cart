"""Latent ODE-RNN, Latent ODE-LSTM và GRU viết bằng npgrad (NumPy).

Kiến trúc làm theo bài báo Coelho và cộng sự (2024):
- encoder đọc chuỗi NGƯỢC thời gian; giữa hai lần đo, trạng thái ẩn h trôi theo một Neural ODE;
  tại mỗi lần đo thì cập nhật bằng ô RNN (ODE-RNN) hoặc ô LSTM (ODE-LSTM);
- từ trạng thái ẩn cuối ra mu, logvar -> lấy mẫu z0 -> decoder là Neural ODE giải từ t0 -> các thời điểm cần.

Khác với code gốc của tác giả:
- ô LSTM dùng 4 bộ trọng số riêng cho 4 cổng (code gốc dùng chung một lớp i2h cho cả 4 cổng);
- thời gian giữa hai lần đo lấy theo thời gian thật (code gốc dùng [t-1, t] theo chỉ số);
- có mặt nạ (mask) cho lần đo bị thiếu: thiếu thì h chỉ trôi theo ODE, không cập nhật;
- tùy chọn đưa thông tin nền của bệnh nhân vào bước tính mu, logvar (phần cải tiến).
"""
import numpy as np
import npgrad as ng


class MLP:
    def __init__(self, n_in, n_hid, n_out, rng, act="tanh"):
        self.l1 = ng.Linear(n_in, n_hid, rng)
        self.l2 = ng.Linear(n_hid, n_out, rng, scale=0.5)
        self.act = ng.tanh if act == "tanh" else ng.relu

    def __call__(self, x):
        return self.l2(self.act(self.l1(x)))

    def params(self):
        return self.l1.params() + self.l2.params()


def rk4_step(f, h, dt):
    k1 = f(h)
    k2 = f(h + k1 * (dt / 2))
    k3 = f(h + k2 * (dt / 2))
    k4 = f(h + k3 * dt)
    return h + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6)


def odeint(f, h, dt, max_step):
    """Giải dh/dt = f(h) trong khoảng dài dt bằng RK4 bước cố định."""
    if dt <= 0:
        return h
    n = int(np.ceil(dt / max_step - 1e-9))
    for _ in range(n):
        h = rk4_step(f, h, dt / n)
    return h


class ODERNNCell:
    def __init__(self, d_in, n_h, rng):
        self.lin = ng.Linear(d_in + n_h, n_h, rng)

    def __call__(self, x, h, c):
        return ng.tanh(self.lin(ng.concat([x, h]))), None

    def params(self):
        return self.lin.params()


class ODELSTMCell:
    def __init__(self, d_in, n_h, rng):
        self.n = n_h
        self.lin = ng.Linear(d_in + n_h, 4 * n_h, rng)
        self.lin.b.data[n_h:2 * n_h] = 1.0     # cổng quên khởi tạo nghiêng về "nhớ"

    def __call__(self, x, h, c):
        z = self.lin(ng.concat([x, h]))
        n = self.n
        i = ng.sigmoid(z[:, :n])
        f = ng.sigmoid(z[:, n:2 * n])
        o = ng.sigmoid(z[:, 2 * n:3 * n])
        ct = ng.tanh(z[:, 3 * n:])
        c = f * c + i * ct
        return o * ng.tanh(c), c

    def params(self):
        return self.lin.params()


class LatentODE:
    """cell = 'rnn' (Latent ODE-RNN) hoặc 'lstm' (Latent ODE-LSTM). n_cov > 0: dùng thông tin nền."""

    def __init__(self, d_obs, cell="lstm", n_h=20, latent=4, n_hid=20, n_cov=0, seed=0,
                 enc_step=0.25, dec_step=0.25):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.cell_type = cell
        self.n_h, self.latent, self.n_cov = n_h, latent, n_cov
        self.enc_f = MLP(n_h, n_hid, n_h, rng)
        self.cell = ODELSTMCell(d_obs + 1, n_h, rng) if cell == "lstm" else ODERNNCell(d_obs + 1, n_h, rng)
        self.to_q = MLP(n_h + n_cov, n_hid, 2 * latent, rng)
        self.dec_f = MLP(latent, n_hid, latent, rng)
        self.out = MLP(latent, n_hid, d_obs, rng, act="relu")
        self.enc_step, self.dec_step = enc_step, dec_step

    def params(self):
        return (self.enc_f.params() + self.cell.params() + self.to_q.params() + self.dec_f.params()
                + self.out.params())

    def encode(self, x, mask, times, cov=None):
        """x: (B, T, d), mask: (B, T), times: (T,). Đọc ngược thời gian."""
        B, Tn, _ = x.shape
        h = ng.T(np.zeros((B, self.n_h)))
        c = ng.T(np.zeros((B, self.n_h)))
        t_prev = times[-1]
        for k in reversed(range(Tn)):
            h = odeint(self.enc_f, h, t_prev - times[k], self.enc_step)
            m = mask[:, k:k + 1]
            xk = ng.T(np.concatenate([x[:, k, :] * m, m], axis=1))
            h_new, c_new = self.cell(xk, h, c)
            mt = ng.T(m)
            h = h_new * mt + h * (1 - m)
            if c_new is not None:
                c = c_new * mt + c * (1 - m)
            t_prev = times[k]
        hq = h if cov is None else ng.concat([h, ng.T(cov)])
        q = self.to_q(hq)
        return q[:, :self.latent], q[:, self.latent:]

    def decode(self, z0, t0, t_out):
        """Giải ODE ẩn từ t0 tới từng thời điểm trong t_out (tăng dần), trả về list dự đoán."""
        preds, z, t = [], z0, t0
        for tt in t_out:
            z = odeint(self.dec_f, z, tt - t, self.dec_step)
            t = tt
            preds.append(self.out(z))
        return preds

    def forward(self, x, mask, times, t_out, cov=None, sample=True):
        mu, logvar = self.encode(x, mask, times, cov)
        logvar = logvar * 1.0
        if sample:
            eps = self.rng.standard_normal(mu.shape)
            z0 = mu + ng.exp(logvar * 0.5) * eps
        else:
            z0 = mu
        return self.decode(z0, min(times[0], t_out[0]), t_out), mu, logvar


def latent_loss(preds, targets, tmask, mu, logvar, sigma=0.3, beta=1.0):
    """-ELBO / số mẫu: sai số tái tạo (Gauss, sigma cố định, có mặt nạ) + beta * KL(q(z0) || N(0, I))."""
    B = mu.shape[0]
    rec = 0
    for p, y, m in zip(preds, targets, tmask):
        diff = (p - y) * m[:, None]
        rec = rec + ng.tsum(ng.square(diff)) * (1 / (2 * sigma ** 2))
    kl = ng.tsum(ng.exp(logvar) + ng.square(mu) - logvar - 1) * 0.5
    return (rec + kl * beta) * (1 / B)


class GRUForecaster:
    """GRU thường: đầu vào mỗi bước = [giá trị, mask, khoảng thời gian], đọc xuôi, ra trực tiếp các giá trị tương lai."""

    def __init__(self, d_obs, n_out, n_h=16, seed=0):
        rng = np.random.default_rng(seed)
        self.n = n_h
        d = d_obs + 2
        self.zr = ng.Linear(d + n_h, 2 * n_h, rng)
        self.hh = ng.Linear(d + n_h, n_h, rng)
        self.head = ng.Linear(n_h, n_out, rng)

    def params(self):
        return self.zr.params() + self.hh.params() + self.head.params()

    def __call__(self, x, mask, times):
        B, Tn, _ = x.shape
        h = ng.T(np.zeros((B, self.n)))
        t_prev = 0.0
        for k in range(Tn):
            m = mask[:, k:k + 1]
            inp = ng.T(np.concatenate([x[:, k, :] * m, m, np.full((B, 1), times[k] - t_prev)], axis=1))
            zr = ng.sigmoid(self.zr(ng.concat([inp, h])))
            z, r = zr[:, :self.n], zr[:, self.n:]
            hc = ng.tanh(self.hh(ng.concat([inp, r * h])))
            h = (1 - z) * h + z * hc
            t_prev = times[k]
        return self.head(h)
