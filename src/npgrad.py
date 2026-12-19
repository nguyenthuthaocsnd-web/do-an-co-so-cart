"""Bộ tính gradient tự động (reverse-mode) viết bằng NumPy.

Máy làm đồ án không có PyTorch nên em tự viết phần này để huấn luyện được
Latent ODE-RNN / Latent ODE-LSTM / GRU. Chỉ có những phép tính cần dùng.
Đã kiểm tra gradient bằng sai phân hữu hạn (xem check_grad ở cuối file).
"""
import numpy as np


class T:
    """Tensor có lưu gradient."""

    def __init__(self, data, prev=(), back=None, param=False):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None
        self.prev = prev
        self.back = back
        self.param = param

    @property
    def shape(self):
        return self.data.shape

    def __add__(self, o): return add(self, o)
    def __radd__(self, o): return add(o, self)
    def __sub__(self, o): return add(self, neg(o))
    def __rsub__(self, o): return add(o, neg(self))
    def __mul__(self, o): return mul(self, o)
    def __rmul__(self, o): return mul(o, self)
    def __matmul__(self, o): return matmul(self, o)
    def __neg__(self): return neg(self)
    def __getitem__(self, idx): return getitem(self, idx)

    def backward(self):
        # sắp xếp topo không đệ quy (đồ thị của chuỗi dài rất sâu)
        order, seen, stack = [], {id(self)}, [(self, iter(self.prev))]
        while stack:
            v, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop()
                order.append(v)
            elif id(nxt) not in seen:
                seen.add(id(nxt))
                stack.append((nxt, iter(nxt.prev)))
        for v in order:
            if not v.param:
                v.grad = None
        self.grad = np.ones_like(self.data)
        for v in reversed(order):
            if v.back is not None and v.grad is not None:
                v.back(v.grad)


def as_t(x):
    return x if isinstance(x, T) else T(x)


def unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


def acc(t, g):
    t.grad = g if t.grad is None else t.grad + g


def add(a, b):
    a, b = as_t(a), as_t(b)
    out = T(a.data + b.data, (a, b))

    def back(g):
        acc(a, unbroadcast(g, a.shape))
        acc(b, unbroadcast(g, b.shape))
    out.back = back
    return out


def neg(a):
    a = as_t(a)
    out = T(-a.data, (a,))
    out.back = lambda g: acc(a, -g)
    return out


def mul(a, b):
    a, b = as_t(a), as_t(b)
    out = T(a.data * b.data, (a, b))

    def back(g):
        acc(a, unbroadcast(g * b.data, a.shape))
        acc(b, unbroadcast(g * a.data, b.shape))
    out.back = back
    return out


def matmul(a, b):
    out = T(a.data @ b.data, (a, b))

    def back(g):
        acc(a, g @ b.data.T)
        acc(b, a.data.T @ g)
    out.back = back
    return out


def tanh(a):
    y = np.tanh(a.data)
    out = T(y, (a,))
    out.back = lambda g: acc(a, g * (1 - y ** 2))
    return out


def sigmoid(a):
    y = 1 / (1 + np.exp(-np.clip(a.data, -30, 30)))
    out = T(y, (a,))
    out.back = lambda g: acc(a, g * y * (1 - y))
    return out


def relu(a):
    m = a.data > 0
    out = T(a.data * m, (a,))
    out.back = lambda g: acc(a, g * m)
    return out


def exp(a):
    y = np.exp(np.clip(a.data, -30, 30))
    out = T(y, (a,))
    out.back = lambda g: acc(a, g * y)
    return out


def square(a):
    out = T(a.data ** 2, (a,))
    out.back = lambda g: acc(a, 2 * g * a.data)
    return out


def absval(a):
    out = T(np.abs(a.data), (a,))
    out.back = lambda g: acc(a, g * np.sign(a.data))
    return out


def tsum(a):
    out = T(a.data.sum(), (a,))
    out.back = lambda g: acc(a, np.ones_like(a.data) * g)
    return out


def concat(ts, axis=-1):
    ts = [as_t(t) for t in ts]
    out = T(np.concatenate([t.data for t in ts], axis=axis), tuple(ts))
    sizes = np.cumsum([t.shape[axis] for t in ts])[:-1]

    def back(g):
        for t, gg in zip(ts, np.split(g, sizes, axis=axis)):
            acc(t, gg)
    out.back = back
    return out


def getitem(a, idx):
    out = T(a.data[idx], (a,))

    def back(g):
        z = np.zeros_like(a.data)
        np.add.at(z, idx, g)
        acc(a, z)
    out.back = back
    return out


# ---------------------------------------------------------------- lớp mạng
class Linear:
    def __init__(self, n_in, n_out, rng, scale=1.0):
        lim = scale * np.sqrt(6 / (n_in + n_out))
        self.W = T(rng.uniform(-lim, lim, (n_in, n_out)), param=True)
        self.b = T(np.zeros(n_out), param=True)

    def __call__(self, x):
        return x @ self.W + self.b

    def params(self):
        return [self.W, self.b]


class Adam:
    def __init__(self, params, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def grad_norm(self):
        return float(np.sqrt(sum(((p.grad if p.grad is not None else 0) ** 2).sum() for p in self.p)))

    def step(self, clip=None):
        """clip = ngưỡng norm gradient clipping (None = không clip). Trả về norm trước khi clip."""
        norm = self.grad_norm()
        scale = 1.0
        if clip is not None and norm > clip:
            scale = clip / (norm + 1e-12)
        self.t += 1
        for i, p in enumerate(self.p):
            if p.grad is None:
                continue
            g = p.grad * scale
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g ** 2
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.data -= self.lr * mh / (np.sqrt(vh) + self.eps)
            p.grad = None
        return norm


def check_grad(f, params, eps=1e-6, n=6, seed=0):
    """So gradient tính tự động với sai phân trung tâm; trả về sai số tương đối lớn nhất."""
    rng = np.random.default_rng(seed)
    loss = f()
    loss.backward()
    worst = 0.0
    for p in params:
        g = p.grad.copy()
        for _ in range(n):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            old = p.data[idx]
            p.data[idx] = old + eps
            lp = f().data
            p.data[idx] = old - eps
            lm = f().data
            p.data[idx] = old
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - g[idx]) / max(1e-8, abs(num) + abs(g[idx])))
        p.grad = None
    return worst
