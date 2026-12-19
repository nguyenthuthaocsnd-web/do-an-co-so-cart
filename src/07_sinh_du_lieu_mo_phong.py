# %% [markdown]
# # Nhiệm vụ 4 mở rộng: sinh dữ liệu mô phỏng để so sánh mô hình
#
# Lý do: dữ liệu thật chỉ có 16 bệnh nhân nên không kết luận được mô hình nào
# tốt hơn (AUC dao động từ 0,33 tới 1,0 khi chia lại dữ liệu). Thầy cho phép
# tự sinh thêm dữ liệu, nên file này làm một bộ sinh dữ liệu mô phỏng:
#
#  - Phân phối của 10 biến đầu vào lấy theo đúng 16 bệnh nhân VinCART.
#  - Nhãn "cần tocilizumab" sinh theo một cơ chế nguy cơ do em đặt ra, có cả
#    phần tuyến tính, phần ngưỡng và phần tương tác, cộng thêm nhiễu.
#  - Vì em biết trước cơ chế sinh nhãn nên có thể kiểm tra xem mô hình nào
#    học lại được cơ chế đó.
#
# Lưu ý quan trọng: đây là dữ liệu giả lập, dùng để so sánh mô hình với nhau,
# không phải bằng chứng y học.

# %%
import json
from pathlib import Path

import numpy as np
import pandas as pd

RNG_MAC_DINH = 2026
try:                                   # chạy bằng python src/...py
    GOC = Path(__file__).resolve().parent
except NameError:                      # chạy trong notebook
    GOC = Path.cwd() / "src"
THU_MUC = GOC.parent
DATA = THU_MUC / "data"

# %% [markdown]
# ## 1. Đọc dữ liệu thật để lấy tham số phân phối

# %%
that = pd.read_csv(DATA / "model_features.csv")
print("Dữ liệu thật:", that.shape)

BIEN = [
    "nhom_ALL", "tuoi", "nam", "so_phac_do", "khang_tri", "lieu_cart",
    "igg_nen", "il6_truoc", "bcell_gan_tach", "bcell_truoc_truyen",
]

# Cách lấy mẫu: em dùng "bootstrap có làm mượt". Với mỗi bệnh nhân giả lập,
# em bốc ngẫu nhiên một bệnh nhân thật rồi cộng thêm một chút nhiễu quanh giá
# trị của người đó (trên thang log với các biến lệch mạnh). Cách này giữ được
# hình dạng phân phối thật, kể cả khi phân phối không giống chuẩn hay log-chuẩn.

DO_MUOT = 0.45          # nhiễu bằng 45% độ lệch chuẩn của dữ liệu thật


def boc_log(rng, x, n, do_muot=DO_MUOT, nho_nhat=1e-3, gioi_han=(0.7, 1.3)):
    """Bootstrap có làm mượt trên thang log."""
    v = np.log(np.clip(np.asarray(x, dtype=float), nho_nhat, None))
    goc = rng.choice(v, size=n, replace=True)
    ra = np.exp(goc + rng.normal(0, do_muot * v.std(ddof=1), n))
    return np.clip(ra, x.min() * gioi_han[0], x.max() * gioi_han[1])


def boc_thuong(rng, x, n, do_muot=DO_MUOT, gioi_han=None):
    goc = rng.choice(np.asarray(x, dtype=float), size=n, replace=True)
    ra = goc + rng.normal(0, do_muot * np.std(x, ddof=1), n)
    if gioi_han:
        ra = np.clip(ra, *gioi_han)
    return ra


THAM_SO = {
    "ty_le_ALL": float(that.nhom_ALL.mean()),
    "ty_le_nam": float(that.nam.mean()),
    "ty_le_khang_tri": float(that.khang_tri.mean()),
    "LOD_IL6": 1.5,          # dưới ngưỡng thì file gốc ghi "< 1,50", lấy nửa ngưỡng
    "do_muot": DO_MUOT,
}

# %% [markdown]
# ## 2. Cơ chế sinh nhãn
#
# Em đặt nguy cơ cần tocilizumab theo ba phần, dựa trên những gì quan sát được
# ở dữ liệu thật và trên hiểu biết y sinh:
#
# 1. **Phần tuyến tính**: tế bào B lúc gạn tách càng nhiều thì CAR-T càng có
#    nhiều mục tiêu để tấn công, tiết nhiều cytokine hơn. Liều CAR-T cao và
#    IL-6 nền cao cũng làm tăng nguy cơ. Tuổi cao làm giảm nhẹ (người lớn trong
#    dữ liệu ít phải dùng thuốc hơn).
# 2. **Phần ngưỡng và tương tác**: chỉ khi tế bào B vượt một mức nào đó *và*
#    IgG nền còn cao thì nguy cơ mới tăng vọt. Đây chính là dạng luật mà cây
#    quyết định tìm ra trên dữ liệu thật.
# 3. **Nhiễu**: mỗi bệnh nhân cộng thêm một phần ngẫu nhiên, để không mô hình
#    nào đạt được AUC bằng 1.
#
# Vì cơ chế có cả phần tuyến tính lẫn phần ngưỡng nên không ưu ái sẵn cho
# nhóm mô hình nào.

# %%
HE_SO = dict(
    chan=-1.78,
    bcell=0.80,        # log10(tế bào B gạn tách + 1)
    lieu=0.55,
    il6=0.45,          # log10(IL-6 trước truyền)
    tuoi=-0.025,
    ALL=0.30,
    tuong_tac=1.70,    # tế bào B cao VÀ IgG nền cao
    nguong_bcell=1.5,  # cells/µL
    nguong_igg=640.0,  # mg/dL
    do_nhieu=0.90,
)


def xac_suat(df, hs=HE_SO):
    """Xác suất cần tocilizumab theo cơ chế em đặt ra."""
    b = np.log10(df.bcell_gan_tach.values + 1.0)
    i6 = np.log10(df.il6_truoc.values)
    z = (
        hs["chan"]
        + hs["bcell"] * b
        + hs["lieu"] * (df.lieu_cart.values - 1.8)
        + hs["il6"] * i6
        + hs["tuoi"] * (df.tuoi.values - 30.0)
        + hs["ALL"] * df.nhom_ALL.values
    )
    cao = (df.bcell_gan_tach.values > hs["nguong_bcell"]) & (df.igg_nen.values > hs["nguong_igg"])
    z = z + hs["tuong_tac"] * cao
    return 1.0 / (1.0 + np.exp(-z)), z


def sinh_du_lieu(n, seed=RNG_MAC_DINH, hs=HE_SO):
    """Sinh n bệnh nhân giả lập bằng bootstrap có làm mượt từ 16 bệnh nhân thật."""
    rng = np.random.default_rng(seed)
    p = THAM_SO

    nhom_ALL = rng.binomial(1, p["ty_le_ALL"], n)
    # tuổi bốc riêng theo nhóm bệnh, vì ALL đa số là trẻ em còn NHL là người lớn
    tuoi = np.empty(n)
    for nhom, mask in [(1, nhom_ALL == 1), (0, nhom_ALL == 0)]:
        goc = that.loc[that.nhom_ALL == nhom, "tuoi"]
        tuoi[mask] = boc_thuong(rng, goc, int(mask.sum()), gioi_han=(3, 70))
    tuoi = tuoi.round(0)

    nam = rng.binomial(1, p["ty_le_nam"], n)
    khang_tri = rng.binomial(1, p["ty_le_khang_tri"], n)
    so_phac_do = np.clip(boc_thuong(rng, that.so_phac_do, n).round(0), 1, 6)
    lieu_cart = boc_thuong(rng, that.lieu_cart, n, gioi_han=(0.6, 2.4)).round(2)

    igg_nen = boc_log(rng, that.igg_nen, n).round(1)

    il6 = boc_log(rng, that.il6_truoc, n)
    il6 = np.where(il6 < p["LOD_IL6"], p["LOD_IL6"] / 2, il6).round(2)

    bcell_gt = boc_log(rng, that.bcell_gan_tach, n).round(3)
    # tế bào B trước truyền luôn thấp hơn lúc gạn tách vì đã hóa trị dọn chỗ
    ty_le = that.bcell_truoc_truyen.values / np.clip(that.bcell_gan_tach.values, 1e-3, None)
    bcell_tt = bcell_gt * np.clip(boc_log(rng, np.clip(ty_le, 1e-3, None), n), 0, 1)
    # không cho vượt quá mức cao nhất quan sát được ở dữ liệu thật
    bcell_tt = np.clip(bcell_tt, 0, that.bcell_truoc_truyen.max() * 1.3).round(3)

    df = pd.DataFrame({
        "nhom_ALL": nhom_ALL, "tuoi": tuoi, "nam": nam,
        "so_phac_do": so_phac_do, "khang_tri": khang_tri, "lieu_cart": lieu_cart,
        "igg_nen": igg_nen, "il6_truoc": il6,
        "bcell_gan_tach": bcell_gt, "bcell_truoc_truyen": bcell_tt,
    })

    pr, z = xac_suat(df, hs)
    z_nhieu = z + rng.normal(0, hs["do_nhieu"], n)
    df["tocilizumab"] = rng.binomial(1, 1.0 / (1.0 + np.exp(-z_nhieu)))
    df["xac_suat_that"] = pr.round(4)
    df.insert(0, "patient_id", [f"MP{i + 1:04d}" for i in range(n)])
    return df


# %% [markdown]
# ## 3. Sinh bộ dữ liệu chính và kiểm tra xem có giống dữ liệu thật không

# %%
mp = sinh_du_lieu(500, seed=RNG_MAC_DINH)
print("Dữ liệu mô phỏng:", mp.shape)
print("Tỷ lệ cần tocilizumab:", round(mp.tocilizumab.mean(), 3),
      "| dữ liệu thật:", round(that.tocilizumab.mean(), 3))

# So trung vị từng biến giữa mô phỏng và thật
so_sanh = pd.DataFrame({
    "That_trung_vi": that[BIEN].median(),
    "MoPhong_trung_vi": mp[BIEN].median(),
    "That_min": that[BIEN].min(),
    "MoPhong_min": mp[BIEN].min(),
    "That_max": that[BIEN].max(),
    "MoPhong_max": mp[BIEN].max(),
}).round(2)
print(so_sanh.to_string())

# %%
mp.drop(columns=["xac_suat_that"]).to_csv(DATA / "mo_phong_500.csv", index=False)
so_sanh.to_csv(DATA / "mo_phong_so_sanh_phan_phoi.csv")

# Bộ thứ hai để kiểm tra độ bền: cơ chế chỉ có phần tuyến tính, không có ngưỡng.
hs_tuyen_tinh = dict(HE_SO, tuong_tac=0.0, bcell=1.30, il6=0.70)
mp_tt = sinh_du_lieu(500, seed=RNG_MAC_DINH + 1, hs=hs_tuyen_tinh)
mp_tt.drop(columns=["xac_suat_that"]).to_csv(DATA / "mo_phong_500_tuyen_tinh.csv", index=False)
print("Bộ tuyến tính, tỷ lệ dương:", round(mp_tt.tocilizumab.mean(), 3))

with open(DATA / "mo_phong_tham_so.json", "w", encoding="utf-8") as f:
    json.dump({"tham_so_phan_phoi": THAM_SO, "he_so_nguy_co": HE_SO}, f,
              indent=2, ensure_ascii=False)
print("Đã lưu mo_phong_500.csv, mo_phong_500_tuyen_tinh.csv")
