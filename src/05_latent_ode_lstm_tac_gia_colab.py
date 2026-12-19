# %% [markdown]
# # Phần tìm hiểu thêm: chạy code gốc của tác giả trên dữ liệu spiral (Google Colab)
#
# Notebook này chạy đúng code của nhóm Coelho và cộng sự (2024) tại
# https://github.com/CeciliaCoelho/LatentODELSTM, để so sánh Latent ODE-RNN với Latent ODE-LSTM.
#
# **Cách chạy:** mở trên Google Colab, chọn Runtime > Change runtime type > GPU (T4), rồi Run all.
# Mỗi lần train mất vài phút trên GPU. Muốn nhanh thì giảm `NITERS`.
#
# Em sửa code gốc bằng `sed`, chỉ ở 3 chỗ, để chạy được nhiều cấu hình:
# 1. truyền số điểm lấy mẫu N vào hàm sinh dữ liệu (code gốc gọi hàm mà không truyền nsample, nên luôn là 100);
# 2. bật gradient clipping bằng biến môi trường `GC=1` (code gốc để dòng này trong comment);
# 3. khởi tạo lại ô nhớ `c` trước khi vẽ (code gốc dùng lại `c` của vòng train cuối).

# %%
!git clone -q https://github.com/CeciliaCoelho/LatentODELSTM
!pip -q install torchdiffeq
%cd LatentODELSTM

# %%
import re, os, subprocess, json
import matplotlib.pyplot as plt

for f in ["latentODE_RNN_workingSpiral.py", "latentODE_LSTM_workingSpiral.py"]:
    s = open(f).read()
    # 1. số điểm lấy mẫu lấy từ biến môi trường NSAMPLE
    s = s.replace("noise_std=noise_std,\n        a=a, b=b\n    )",
                  "noise_std=noise_std,\n        a=a, b=b, nsample=int(os.environ.get('NSAMPLE', 100))\n    )")
    s = s.replace("samp_ts = orig_ts[:nsample]", "samp_ts = orig_ts[:nsample]")
    # 2. gradient clipping bật/tắt bằng GC=1
    s = s.replace("            loss.backward()\n",
                  "            loss.backward()\n            if os.environ.get('GC') == '1':\n"
                  "                torch.nn.utils.clip_grad_norm_(params, 2.0)\n", 1)
    # 3. khởi tạo lại c trước khi vẽ (chỉ bản LSTM có c)
    if "LSTM" in f:
        s = s.replace("            h = rec.initHidden().to(device)\n            for t in reversed(range(samp_trajs.size(1))):\n"
                      "                obs = samp_trajs[:, t, :]\n                out, h , c",
                      "            h = rec.initHidden().to(device)\n            c = rec.initHidden().to(device)\n"
                      "            for t in reversed(range(samp_trajs.size(1))):\n"
                      "                obs = samp_trajs[:, t, :]\n                out, h , c")
    open(f, "w").write(s)
print("Đã sửa xong 2 file")
!grep -n "NSAMPLE\|GC'\|c = rec.initHidden" latentODE_*_workingSpiral.py

# %% [markdown]
# ## Chạy các cấu hình
# 3 mô hình (Latent ODE-RNN, Latent ODE-LSTM, Latent ODE-LSTM + GC) × N = 30, 50, 100.
# Bài báo dùng 750 vòng lặp. Mỗi lần chạy lưu đường ELBO và hình quỹ đạo học được.

# %%
NITERS = 750
CONFIGS = [("Latent ODE-RNN", "latentODE_RNN_workingSpiral.py", "0"),
           ("Latent ODE-LSTM", "latentODE_LSTM_workingSpiral.py", "0"),
           ("Latent ODE-LSTM + GC", "latentODE_LSTM_workingSpiral.py", "1")]
results = {}
for N in [30, 50, 100]:
    for name, script, gc in CONFIGS:
        env = dict(os.environ, NSAMPLE=str(N), GC=gc)
        out = subprocess.run(["python", script, "--niters", str(NITERS), "--visualize", "True"],
                             capture_output=True, text=True, env=env)
        elbo = [float(x) for x in re.findall(r"running avg elbo: (-?[\d.]+|nan)", out.stdout)]
        results[(name, N)] = elbo
        os.rename("vis.png", f"vis_{name.replace(' ', '_').replace('+', 'GC')}_N{N}.png")
        print(f"{name:22s} N={N:3d}  ELBO cuối = {elbo[-1] if elbo else 'lỗi'}")
        if not elbo:
            print(out.stderr[-2000:])
json.dump({f"{k[0]}|{k[1]}": v for k, v in results.items()}, open("elbo_curves.json", "w"))

# %% [markdown]
# ## Đường ELBO khi train (càng cao càng tốt)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, N in zip(axes, [30, 50, 100]):
    for name, _, _ in CONFIGS:
        ax.plot(results[(name, N)], label=name)
    ax.set_title(f"N = {N}")
    ax.set_xlabel("Vòng lặp")
axes[0].set_ylabel("ELBO trung bình trượt")
axes[0].legend()
plt.tight_layout()
plt.savefig("elbo_so_sanh.png", dpi=150)
plt.show()

# %% [markdown]
# ## Quỹ đạo học được (giống Hình 2–5 trong bài báo)
# Xanh lá: quỹ đạo thật; chấm: dữ liệu lấy mẫu có nhiễu; đỏ: ngoại suy t > 0; xanh dương nhạt: ngoại suy t < 0.

# %%
from PIL import Image
for N in [30, 50, 100]:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (name, _, _) in zip(axes, CONFIGS):
        ax.imshow(Image.open(f"vis_{name.replace(' ', '_').replace('+', 'GC')}_N{N}.png"))
        ax.set_title(f"{name}, N = {N}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()
