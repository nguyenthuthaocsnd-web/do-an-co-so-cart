# %% [markdown]
# # Bổ sung: huấn luyện trên dữ liệu mô phỏng, kiểm tra trên 16 bệnh nhân thật
#
# Thầy yêu cầu tìm thêm dữ liệu để huấn luyện rồi kiểm tra lại trên bộ dữ liệu
# VinCART. File này làm đúng việc đó.
#
# Vì sao phải dùng dữ liệu mô phỏng chứ không dùng bộ dữ liệu y khoa khác:
# muốn huấn luyện trên bộ này rồi kiểm tra trên bộ kia thì hai bộ phải có cùng
# bộ biến đầu vào. Bộ Diabetes hay Breast Cancer ở file 10 có biến hoàn toàn
# khác (đường huyết, BMI...) nên không ghép được. Bộ mô phỏng ở file 07 thì
# có đúng 10 biến giống bộ VinCART nên ghép được.
#
# Thiết kế quan trọng nhất: **không để rò rỉ thông tin**. Dữ liệu mô phỏng sinh
# ra từ phân phối của bệnh nhân thật, nên nếu sinh từ cả 16 người rồi lại kiểm
# tra trên chính 16 người đó thì bệnh nhân trong tập kiểm tra đã góp phần tạo ra
# tập huấn luyện. Để tránh, em làm theo kiểu bỏ một ra:
#
#   với mỗi bệnh nhân thứ i trong 16 người:
#       - lấy 15 người còn lại làm nguồn
#       - sinh dữ liệu mô phỏng CHỈ từ 15 người đó
#       - huấn luyện mô hình
#       - dự đoán cho bệnh nhân thứ i
#
# Bệnh nhân được dự đoán chưa từng đóng góp gì vào tập huấn luyện.
#
# Ba cách huấn luyện được so sánh, cùng một cách kiểm tra:
#   A. chỉ 15 bệnh nhân thật      (đây là cách của Nhiệm vụ 4)
#   B. chỉ dữ liệu mô phỏng       (sinh từ 15 người đó)
#   C. gộp 15 người thật + mô phỏng
#
# Cuối file có thêm thiết kế có rò rỉ để cho thấy nó thổi phồng kết quả ra sao.

# %%
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

SEED = 2026
SO_MO_PHONG = 500      # số bệnh nhân mô phỏng sinh ra ở mỗi lần
SO_LAN_LAP = 20        # lặp lại với 20 hạt giống khác nhau

try:
    GOC = Path(__file__).resolve().parent
except NameError:
    GOC = Path.cwd() / "src"
THU_MUC = GOC.parent
DATA = THU_MUC / "data"
HINH = THU_MUC / "figures"
HINH.mkdir(exist_ok=True)

BIEN = [
    "nhom_ALL", "tuoi", "nam", "so_phac_do", "khang_tri", "lieu_cart",
    "igg_nen", "il6_truoc", "bcell_gan_tach", "bcell_truoc_truyen",
]

that = pd.read_csv(DATA / "model_features.csv")
print("Dữ liệu thật:", that.shape, "| cần tocilizumab:", int(that.tocilizumab.sum()))

# %% [markdown]
# ## 1. Bộ sinh dữ liệu, nhưng cho phép chọn nguồn
#
# Giống hệt file 07, khác một chỗ: nhận vào một bảng nguồn thay vì luôn dùng
# cả 16 bệnh nhân. Nhờ vậy mới sinh được dữ liệu chỉ từ 15 người.

# %%
DO_MUOT = 0.45

HE_SO = dict(
    chan=-1.78, bcell=0.80, lieu=0.55, il6=0.45, tuoi=-0.025, ALL=0.30,
    tuong_tac=1.70, nguong_bcell=1.5, nguong_igg=640.0, do_nhieu=0.90,
)


def boc_log(rng, x, n, do_muot=DO_MUOT, nho_nhat=1e-3, gioi_han=(0.7, 1.3)):
    x = np.asarray(x, dtype=float)
    v = np.log(np.clip(x, nho_nhat, None))
    goc = rng.choice(v, size=n, replace=True)
    ra = np.exp(goc + rng.normal(0, do_muot * v.std(ddof=1), n))
    return np.clip(ra, x.min() * gioi_han[0], x.max() * gioi_han[1])


def boc_thuong(rng, x, n, do_muot=DO_MUOT, gioi_han=None):
    x = np.asarray(x, dtype=float)
    goc = rng.choice(x, size=n, replace=True)
    ra = goc + rng.normal(0, do_muot * np.std(x, ddof=1), n)
    if gioi_han:
        ra = np.clip(ra, *gioi_han)
    return ra


def xac_suat(df, hs=HE_SO):
    b = np.log10(df.bcell_gan_tach.values + 1.0)
    i6 = np.log10(df.il6_truoc.values)
    z = (hs["chan"] + hs["bcell"] * b + hs["lieu"] * (df.lieu_cart.values - 1.8)
         + hs["il6"] * i6 + hs["tuoi"] * (df.tuoi.values - 30.0)
         + hs["ALL"] * df.nhom_ALL.values)
    cao = (df.bcell_gan_tach.values > hs["nguong_bcell"]) & (df.igg_nen.values > hs["nguong_igg"])
    return z + hs["tuong_tac"] * cao


def sinh_tu_nguon(nguon, n, seed, hs=HE_SO):
    """Sinh n bệnh nhân mô phỏng từ bảng `nguon` (có thể là 15 hoặc 16 người)."""
    rng = np.random.default_rng(seed)
    ty_ALL = float(nguon.nhom_ALL.mean())

    nhom_ALL = rng.binomial(1, ty_ALL, n)
    tuoi = np.empty(n)
    for nhom in (0, 1):
        mask = nhom_ALL == nhom
        if mask.sum() == 0:
            continue
        goc = nguon.loc[nguon.nhom_ALL == nhom, "tuoi"]
        if len(goc) < 2:                      # nhóm quá ít thì lấy chung cả bảng
            goc = nguon["tuoi"]
        tuoi[mask] = boc_thuong(rng, goc, int(mask.sum()), gioi_han=(3, 70))
    tuoi = tuoi.round(0)

    nam = rng.binomial(1, float(nguon.nam.mean()), n)
    khang_tri = rng.binomial(1, float(nguon.khang_tri.mean()), n)
    so_phac_do = np.clip(boc_thuong(rng, nguon.so_phac_do, n).round(0), 1, 6)
    lieu_cart = boc_thuong(rng, nguon.lieu_cart, n, gioi_han=(0.6, 2.4)).round(2)
    igg_nen = boc_log(rng, nguon.igg_nen, n).round(1)

    il6 = boc_log(rng, nguon.il6_truoc, n)
    il6 = np.where(il6 < 1.5, 0.75, il6).round(2)

    bcell_gt = boc_log(rng, nguon.bcell_gan_tach, n).round(3)
    ty_le = nguon.bcell_truoc_truyen.values / np.clip(nguon.bcell_gan_tach.values, 1e-3, None)
    bcell_tt = bcell_gt * np.clip(boc_log(rng, np.clip(ty_le, 1e-3, None), n), 0, 1)
    bcell_tt = np.clip(bcell_tt, 0, nguon.bcell_truoc_truyen.max() * 1.3).round(3)

    df = pd.DataFrame({
        "nhom_ALL": nhom_ALL, "tuoi": tuoi, "nam": nam,
        "so_phac_do": so_phac_do, "khang_tri": khang_tri, "lieu_cart": lieu_cart,
        "igg_nen": igg_nen, "il6_truoc": il6,
        "bcell_gan_tach": bcell_gt, "bcell_truoc_truyen": bcell_tt,
    })
    z = xac_suat(df, hs) + rng.normal(0, hs["do_nhieu"], n)
    df["tocilizumab"] = rng.binomial(1, 1.0 / (1.0 + np.exp(-z)))
    return df


def tao_mo_hinh(seed=SEED):
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=2, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=seed)),
    }


TEN_MO_HINH = list(tao_mo_hinh().keys())

# %% [markdown]
# ## 2. Thí nghiệm chính: bỏ một bệnh nhân ra, không rò rỉ
#
# Với mỗi bệnh nhân thật, em sinh dữ liệu mô phỏng chỉ từ 15 người còn lại,
# huấn luyện, rồi dự đoán cho người bị bỏ ra. Ba cách huấn luyện được so sánh
# trên cùng một tập kiểm tra.

# %%
X_that = that[BIEN].values
y_that = that.tocilizumab.values
N = len(that)


def mot_lan_lap(seed):
    """Trả về điểm dự đoán của 16 bệnh nhân, cho từng mô hình và từng cách huấn luyện."""
    diem = {(c, m): np.zeros(N) for c in ("A_that", "B_mo_phong", "C_gop") for m in TEN_MO_HINH}
    for i in range(N):
        giu_lai = np.ones(N, dtype=bool)
        giu_lai[i] = False
        nguon = that.loc[giu_lai]                      # 15 người, chưa thấy người thứ i
        mp = sinh_tu_nguon(nguon, SO_MO_PHONG, seed * 1000 + i)

        X15, y15 = nguon[BIEN].values, nguon.tocilizumab.values
        Xmp, ymp = mp[BIEN].values, mp.tocilizumab.values
        Xgop = np.vstack([X15, Xmp])
        ygop = np.concatenate([y15, ymp])
        x_test = X_that[i:i + 1]

        for cach, (Xtr, ytr) in {
            "A_that": (X15, y15),
            "B_mo_phong": (Xmp, ymp),
            "C_gop": (Xgop, ygop),
        }.items():
            for ten, mh in tao_mo_hinh(seed).items():
                if len(np.unique(ytr)) < 2:
                    diem[(cach, ten)][i] = 0.5
                    continue
                mh.fit(Xtr, ytr)
                diem[(cach, ten)][i] = mh.predict_proba(x_test)[0, 1]
    return diem


print(f"Chạy {SO_LAN_LAP} lần lặp, mỗi lần {N} lượt bỏ một ra...", flush=True)
ket_qua = []
for lan in range(SO_LAN_LAP):
    diem = mot_lan_lap(SEED + lan)
    for (cach, ten), d in diem.items():
        ket_qua.append({
            "lan": lan, "cach_huan_luyen": cach, "mo_hinh": ten,
            "auc": roc_auc_score(y_that, d),
        })
    print(f"  lần {lan + 1}/{SO_LAN_LAP} xong", flush=True)

kq = pd.DataFrame(ket_qua)
kq.to_csv(HINH / "mp_that_chi_tiet.csv", index=False)

TEN_CACH = {
    "A_that": "A. Chỉ 15 bệnh nhân thật",
    "B_mo_phong": f"B. Chỉ {SO_MO_PHONG} ca mô phỏng",
    "C_gop": f"C. 15 ca thật + {SO_MO_PHONG} ca mô phỏng",
}

tom_tat = (kq.groupby(["cach_huan_luyen", "mo_hinh"])["auc"]
             .agg(trung_binh="mean", do_lech="std", thap_nhat="min", cao_nhat="max")
             .round(4).reset_index())
tom_tat["cach_huan_luyen"] = tom_tat["cach_huan_luyen"].map(TEN_CACH)
tom_tat.to_csv(HINH / "mp_that_tom_tat.csv", index=False)
print(tom_tat.to_string(index=False))

# %% [markdown]
# ## 3. Kiểm định: gộp dữ liệu mô phỏng có thật sự giúp ích không
#
# Với mỗi mô hình, em so cách C (gộp) với cách A (chỉ dữ liệu thật) trên 20 lần
# lặp, dùng kiểm định Wilcoxon ghép cặp.

# %%
from scipy.stats import wilcoxon

so_sanh = []
for ten in TEN_MO_HINH:
    a = kq[(kq.cach_huan_luyen == "A_that") & (kq.mo_hinh == ten)].sort_values("lan").auc.values
    b = kq[(kq.cach_huan_luyen == "B_mo_phong") & (kq.mo_hinh == ten)].sort_values("lan").auc.values
    c = kq[(kq.cach_huan_luyen == "C_gop") & (kq.mo_hinh == ten)].sort_values("lan").auc.values
    for nhan, x in (("B so với A", b), ("C so với A", c)):
        hieu = x - a
        p = np.nan if np.allclose(hieu, 0) else wilcoxon(x, a).pvalue
        so_sanh.append({
            "mo_hinh": ten, "so_sanh": nhan,
            "chenh_lech_auc": round(float(hieu.mean()), 4),
            "p_value": None if np.isnan(p) else round(float(p), 4),
        })
ss = pd.DataFrame(so_sanh)
ss.to_csv(HINH / "mp_that_kiem_dinh.csv", index=False)
print(ss.to_string(index=False))

# %% [markdown]
# ## 4. Thiết kế có rò rỉ, để đối chiếu
#
# Sinh dữ liệu mô phỏng từ cả 16 bệnh nhân, huấn luyện, rồi kiểm tra lại trên
# chính 16 người đó. Đây là cách làm dễ nghĩ ra nhất nhưng sai, vì bệnh nhân
# trong tập kiểm tra đã góp phần tạo ra tập huấn luyện. Em chạy để cho thấy
# cách sai này thổi phồng kết quả lên bao nhiêu.

# %%
ro_ri = []
for lan in range(SO_LAN_LAP):
    mp = sinh_tu_nguon(that, SO_MO_PHONG, 99000 + lan)      # sinh từ CẢ 16 người
    for ten, mh in tao_mo_hinh(SEED + lan).items():
        mh.fit(mp[BIEN].values, mp.tocilizumab.values)
        ro_ri.append({
            "lan": lan, "mo_hinh": ten,
            "auc": roc_auc_score(y_that, mh.predict_proba(X_that)[:, 1]),
        })
rr = (pd.DataFrame(ro_ri).groupby("mo_hinh")["auc"]
        .agg(trung_binh="mean", do_lech="std").round(4).reset_index())
rr.to_csv(HINH / "mp_that_ro_ri.csv", index=False)
print("\nThiết kế CÓ rò rỉ (không dùng để kết luận):")
print(rr.to_string(index=False))

# %%
sach = tom_tat[tom_tat.cach_huan_luyen == TEN_CACH["B_mo_phong"]].set_index("mo_hinh")
gop = {
    "so_benh_nhan_that": int(N),
    "so_ca_mo_phong": SO_MO_PHONG,
    "so_lan_lap": SO_LAN_LAP,
    "cach_tot_nhat": {},
    "chenh_lech_ro_ri": {},
}
for cach, nhan in TEN_CACH.items():
    con = tom_tat[tom_tat.cach_huan_luyen == nhan]
    tot = con.loc[con.trung_binh.idxmax()]
    gop["cach_tot_nhat"][nhan] = {"mo_hinh": tot.mo_hinh, "auc": float(tot.trung_binh)}
for ten in TEN_MO_HINH:
    gop["chenh_lech_ro_ri"][ten] = round(
        float(rr.set_index("mo_hinh").loc[ten, "trung_binh"] - sach.loc[ten, "trung_binh"]), 4)

(HINH / "mp_that_tom_tat.json").write_text(
    json.dumps(gop, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nĐã lưu kết quả vào figures/")
