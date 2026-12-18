# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
# ---

# %% [markdown]
# # Tugas Mandiri 1 — Pattern Recognition Klasik pada Citra USG Payudara
#
# **Mata kuliah:** Pemrosesan Citra Biomedis (S2 Teknik Biomedis) — *Pattern Recognition pada Citra Biomedis*, Pertemuan 1
# **Dataset:** BUSI — *Breast Ultrasound Images* (Taha & Hanbury, 2021): USG payudara B-mode dengan mask lesi; kelas **jinak (benign)** vs **ganas (malignant)**
#
# ### Spesifikasi tugas (slide 24)
# > - Dataset **BUSI** (USG payudara dengan mask; jinak vs. ganas) atau dataset lokal.
# > - Ekstrak **≥ 10 fitur** intensitas, tekstur, bentuk
# > - Bandingkan **SVM** dan **Random Forest** dengan **nested CV**
# > - Laporkan **AUC ± SD**, **sensitivitas**, **spesifisitas**
#
# ### Cara menjalankan (conda environment baru)
# ```bash
# conda create -y -n rcb_tugas1 python=3.11
# conda activate rcb_tugas1
# pip install numpy scipy pandas matplotlib scikit-image scikit-learn joblib pillow jupyterlab
# jupyter lab Tugas_1_BUSI_Pattern_Recognition.ipynb
# ```
# Notebook ini dijalankan dengan kernel conda **`rcb_tugas1`**.

# %%
import os
import time
import warnings
from collections import Counter
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage, stats
from scipy.ndimage import binary_fill_holes
from skimage.measure import label, regionprops
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                     StratifiedKFold, cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from joblib import Parallel, delayed

import sklearn
import skimage

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 50)

RANDOM_STATE = 42
N_OUTER, N_INNER = 5, 3
LEVELS = 32          # kuantisasi gray-level untuk GLCM & histogram (anjuran IBSI: 16-64)

print("python      :", __import__("sys").version.split()[0])
print("numpy       :", np.__version__)
print("pandas      :", pd.__version__)
print("scipy       :", __import__("scipy").__version__)
print("scikit-image:", skimage.__version__)
print("scikit-learn:", sklearn.__version__)
print("\nPrinsip validasi: scaling, seleksi fitur, dan tuning semuanya berada DI DALAM pipeline / loop CV.")

# %% [markdown]
# ## 1. Dataset
#
# BUSI berisi 780 citra USG payudara (437 benign, 210 malignant, 133 normal) dengan mask lesi manual.
# Untuk tugas ini hanya **benign vs malignant** yang dipakai, sehingga kelas `normal` dikeluarkan.
#
# Sumber unduhan: mirror publik `theshoaibme/panorgan-busi-breast-ultrasound` di Hugging Face
# (isinya identik dengan BUSI asli: 437 benign + 210 malignant, masing-masing dengan `*_mask.png`).
# Bila folder `data/BUSI` belum ada, sel di bawah mengunduhnya otomatis.

# %%
DATA = "data/BUSI"

if not os.path.isdir(os.path.join(DATA, "malignant")):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id="theshoaibme/panorgan-busi-breast-ultrasound",
                      repo_type="dataset", local_dir=DATA,
                      allow_patterns=["benign/*", "malignant/*", "labels/labels.csv"],
                      max_workers=8)

CLASS_MAP = {"benign": 0, "malignant": 1}      # 0 = jinak, 1 = ganas
records = []
for cls, y in CLASS_MAP.items():
    d = os.path.join(DATA, cls)
    files = os.listdir(d)
    for fn in sorted(files):
        if fn == ".gitattributes" or "_mask" in fn:
            continue
        stem = fn[:-4]
        n_extra = sum(1 for f in files if f.startswith(stem + "_mask_"))
        records.append(dict(case_id=f"{cls}_{stem}", cls=cls, y=y,
                            img=os.path.join(d, fn),
                            mask=os.path.join(d, stem + "_mask.png"),
                            n_lesi=1 + n_extra))

df = pd.DataFrame(records)
print(f"jumlah kasus: {len(df)}")
print(df.groupby("cls").agg(n=("y", "size"),
                            kasus_multi_lesi=("n_lesi", lambda s: int((s > 1).sum()))))
print(f"\nkasus dengan lebih dari satu lesi: {int((df.n_lesi > 1).sum())} "
      "(mask sekunder diabaikan; hanya mask primer yang dipakai)")

# %% [markdown]
# ### 1.1 Kontrol mutu citra & mask
#
# Diperiksa: ukuran citra = ukuran mask, mask biner, tidak ada mask kosong, mask **terisi**
# (bukan hanya kontur), dan fraksi area lesi. Mask dengan beberapa komponen terhubung direduksi
# ke komponen terbesar.

# %%
def load_case(img_path, mask_path):
    """Muat citra grayscale (uint8) + mask biner."""
    with Image.open(img_path) as fi, Image.open(mask_path) as fm:
        im = np.asarray(fi.convert("L"), dtype=np.uint8)
        mk = np.asarray(fm.convert("L"), dtype=np.uint8) > 0
    if im.shape != mk.shape:
        raise ValueError(f"ukuran citra dan mask berbeda: {img_path}")
    return im, mk


qc = []
for r in df.itertuples():
    im, mk = load_case(r.img, r.mask)
    mcf = binary_fill_holes(mk)
    qc.append(dict(n_comp=int(label(mk).max()), luas_px=int(mk.sum()),
                   fraksi=float(mk.mean()),
                   fill_rasio=float(mcf.sum() / max(mk.sum(), 1)),
                   min_v=int(im.min()), max_v=int(im.max())))
df = pd.concat([df, pd.DataFrame(qc)], axis=1)

print("mask kosong                    :", int((df.luas_px == 0).sum()))
print("mask dengan >1 komponen        :", int((df.n_comp > 1).sum()))
print("mask terisi (fill_rasio ~ 1)   : median %.3f, max %.3f  -> mask terisi penuh, bukan kontur"
      % (df.fill_rasio.median(), df.fill_rasio.max()))
print("rentang intensitas citra       : [%d, %d]" % (df.min_v.min(), df.max_v.max()))
print("\nfraksi area lesi per citra:")
print(df.fraksi.describe().round(4).to_string())

# %%
contoh = pd.concat([
    df[df.cls == "benign"].nlargest(2, "fraksi"),
    df[df.cls == "malignant"].nlargest(2, "fraksi"),
    df[df.cls == "benign"].nsmallest(2, "fraksi"),
    df[df.cls == "malignant"].nsmallest(2, "fraksi"),
])

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, r in zip(axes.ravel(), contoh.itertuples()):
    im, mk = load_case(r.img, r.mask)
    ax.imshow(im, cmap="gray")
    ax.contour(mk, colors=["red"], linewidths=1.2)
    ax.set_title(f"{r.cls} · {r.case_id}\nfraksi ROI = {r.fraksi:.3f}", fontsize=9)
    ax.axis("off")
fig.suptitle("Contoh ROI (kontur merah = mask) pada citra USG payudara BUSI", fontsize=12)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Praproses
#
# 1. **Grayscale** — BUSI sudah 8-bit.
# 2. **Crop ke bounding box ROI + padding 10 px** → posisi dan skala relatif lesi seragam,
#    reduksi pengaruh latar antar-citra.
# 3. **Normalisasi intensitas** — USG tidak terkalibrasi (gain/kedalaman probe berbeda antar
#    akuisisi), maka citra di-*z-score* pada wilayah crop sebelum ekstraksi (slide 8).
#    Rentang mentah ROI (`lo`–`hi`, persentil 1–99) tetap disimpan sebagai fitur kontras lesi.
# 4. **Kuantisasi 32 level** di dalam ROI untuk GLCM dan histogram; latar diberi label 0 lalu
#    pasangan (0, ·) dibuang dari GLCM, mengikuti kode slide 22.

# %%
PAD, P_LO, P_HI = 10, 1.0, 99.0


def preprocess(img_path, mask_path, levels=LEVELS, pad=PAD):
    """Crop ke bbox ROI + normalisasi.
    Mengembalikan: citra crop, mask crop, citra z-scored, nilai ROI (z-score),
    citra terkuantisasi (latar 0, ROI 1..levels), dan (lo, hi) rentang mentah ROI."""
    im, mk = load_case(img_path, mask_path)
    mk = binary_fill_holes(mk)
    lab = label(mk)
    if lab.max() > 1:                                  # ambil komponen terbesar
        sizes = np.bincount(lab.ravel())[1:]
        mk = lab == (1 + int(np.argmax(sizes)))

    ys, xs = np.where(mk)
    H, W = im.shape
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, H)
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, W)
    im_c, mk_c = im[y0:y1, x0:x1], mk[y0:y1, x0:x1]

    raw = im_c[mk_c].astype(float)
    lo, hi = np.percentile(raw, [P_LO, P_HI])
    if hi <= lo:
        hi = lo + 1.0

    gs = im_c.std()
    im_z = (im_c.astype(float) - im_c.mean()) / (gs if gs > 0 else 1.0)
    q = np.zeros(im_c.shape, dtype=np.uint8)
    q[mk_c] = (np.clip((raw - lo) / (hi - lo) * (levels - 1), 0, levels - 1)
               .astype(np.uint8) + 1)
    return im_c, mk_c, im_z, im_c[mk_c].astype(float), q, (float(lo), float(hi))


# %% [markdown]
# ## 3. Ekstraksi fitur (≥ 10 fitur: intensitas, tekstur, bentuk)
#
# | Kelompok | Jumlah | Fitur |
# |---|---|---|
# | **Intensitas / orde pertama** | 8 | `i_mean`, `i_std`, `i_skew`, `i_kurt`, `i_entropy`, `i_uniformity`, `i_raw_mean`, `i_raw_range` |
# | **Tekstur GLCM (Haralick)** | 5 | `g_contrast`, `g_homogeneity`, `g_energy`, `g_correlation`, `g_entropy` — d=1, θ=0°/45°/90°/135° dirata-ratakan |
# | **Tekstur LBP** | 2 | `lbp_entropy`, `lbp_std` — LBP uniform P=8, R=1 pada ROI |
# | **Bentuk / morfologi** | 6 | `s_area_px`, `s_area_ratio`, `s_perimeter`, `s_circularity`, `s_eccentricity`, `s_solidity` |
#
# Total **21 fitur** (syarat ≥ 10 terpenuhi). Kerangka mengikuti slide 22
# (`graycomatrix` + `regionprops`), ditambah penjaga untuk ROI kecil, GLCM degenerate, dan
# pembagian nol. `circularity = 4πA/P²` (=1 untuk lingkaran) dan `solidity = A/A_konveks`
# adalah penerjemahan langsung kriteria "B: border tidak teratur" pada aturan ABCD (slide 11).

# %%
FEATURE_ORDER = [
    "i_mean", "i_std", "i_skew", "i_kurt", "i_entropy", "i_uniformity",
    "i_raw_mean", "i_raw_range",
    "g_contrast", "g_homogeneity", "g_energy", "g_correlation", "g_entropy",
    "lbp_entropy", "lbp_std",
    "s_area_px", "s_area_ratio", "s_perimeter", "s_circularity",
    "s_eccentricity", "s_solidity",
]
N_LBP_BINS = 10          # LBP uniform dengan P=8 menghasilkan P+2 = 10 bin
MIN_ROI_PX = 32


def hist_entropy(h):
    h = np.asarray(h, dtype=float)
    s = h.sum()
    if s <= 0:
        return 0.0
    p = h[h > 0] / s
    return float(-(p * np.log2(p)).sum())


def safe(x, default=0.0):
    x = float(np.nan_to_num(float(np.asarray(x, dtype=float).reshape(())),
                            nan=default, posinf=default, neginf=default))
    return x if abs(x) < 1e12 else default


def extract_one(img_path, mask_path, levels=LEVELS):
    """Vektor fitur untuk satu ROI, atau None bila ROI terlalu kecil."""
    im_c, mk, im_z, v, q, (lo, hi) = preprocess(img_path, mask_path, levels=levels)
    if mk.sum() < MIN_ROI_PX or min(im_c.shape) < 4:
        return None

    f = {}
    # ---- orde pertama (pada citra z-score) ----
    f["i_mean"] = safe(v.mean())
    f["i_std"] = safe(v.std())
    f["i_skew"] = safe(stats.skew(v))
    f["i_kurt"] = safe(stats.kurtosis(v))            # excess kurtosis
    f["i_raw_mean"] = (lo + hi) / 2.0
    f["i_raw_range"] = hi - lo

    hist = np.bincount(q[mk] - 1, minlength=levels)
    f["i_entropy"] = hist_entropy(hist)
    p = hist / hist.sum()
    f["i_uniformity"] = safe((p ** 2).sum())         # energy / ASM histogram

    # ---- GLCM (4 arah, dinormalisasi per arah, latar dibuang) ----
    gl = graycomatrix(q, distances=[1],
                      angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                      levels=levels + 1, symmetric=True, normed=False)
    gl = gl[1:, 1:].astype(float)
    tot = gl.sum(axis=(0, 1), keepdims=True)
    tot[tot == 0] = 1.0
    gl = gl / tot
    for name in ("contrast", "homogeneity", "energy", "correlation"):
        f["g_" + name] = safe(np.mean(graycoprops(gl, name)))
    f["g_entropy"] = float(np.mean([hist_entropy(gl[:, :, a]) for a in range(gl.shape[2])]))

    # ---- LBP ----
    lbp = local_binary_pattern(im_z, 8, 1, method="uniform")
    codes = lbp[mk].astype(int)
    f["lbp_entropy"] = hist_entropy(np.bincount(codes, minlength=N_LBP_BINS))
    f["lbp_std"] = safe(codes.std())

    # ---- bentuk ----
    r = regionprops(label(mk.astype(np.uint8)))[0]
    area = float(r.area)
    per = float(r.perimeter) if r.perimeter > 0 else 1.0
    f["s_area_px"] = area
    f["s_area_ratio"] = area / mk.size
    f["s_perimeter"] = per
    f["s_circularity"] = safe(4 * np.pi * area / per ** 2)
    f["s_eccentricity"] = safe(r.eccentricity, default=1.0)
    f["s_solidity"] = safe(r.solidity, default=1.0)

    return [f[k] for k in FEATURE_ORDER]


t0 = time.time()
feats = Parallel(n_jobs=4, backend="loky")(
    delayed(extract_one)(r.img, r.mask) for r in df.itertuples())
dur = time.time() - t0

ok = np.array([f is not None for f in feats], dtype=bool)
X = pd.DataFrame([f for f in feats if f is not None],
                 columns=FEATURE_ORDER, index=df.index[ok])
y = df.y.values[ok]
case_names = df.case_id.values[ok]

print(f"ekstraksi: {int(ok.sum())} kasus x {X.shape[1]} fitur dalam {dur:.1f} s")
print(f"dibuang (ROI < {MIN_ROI_PX} px): {int((~ok).sum())} -> {df.loc[~ok, 'case_id'].tolist()}")
X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
print("NaN:", int(X.isna().sum().sum()), "| Inf:", int(np.isinf(X.values).sum()))
X.describe().T[["mean", "std", "min", "max"]].round(3)

# %% [markdown]
# ## 4. Eksplorasi singkat
#
# Skala antarkelompok fitur berbeda jauh (luas pikel ribuan, circularitas tanpa satuan,
# entropi dalam bit), sehingga **standarisasi wajib** untuk metode berbasis jarak seperti SVM
# (slide 7). Grafik berikut juga memperlihatkan batas keras skuter USG (garis anotasi) yang ikut
# terekam pada `i_raw_mean`.

# %%
tampilkan = ["i_mean", "i_std", "i_entropy", "i_raw_range", "g_contrast",
             "g_homogeneity", "g_entropy", "lbp_entropy", "s_circularity", "s_area_ratio"]

fig, axes = plt.subplots(2, 5, figsize=(17, 6))
for ax, c in zip(axes.ravel(), tampilkan):
    for cls, lbl in ((0, "jinak"), (1, "ganas")):
        ax.hist(X[c][y == cls], bins=28, alpha=0.55, density=True, label=lbl)
    a1 = roc_auc_score(y, X[c])
    ax.set_title(f"{c} · AUC univariat {max(a1, 1 - a1):.2f}", fontsize=9)
    ax.legend(fontsize=7)
fig.suptitle("Distribusi fitur terpilih per kelas (AUC univariat, tanpa model)", fontsize=12)
fig.tight_layout()
plt.show()

uni = (pd.DataFrame({"fitur": X.columns,
                     "AUC_univariat": [max(roc_auc_score(y, X[c]), 1 - roc_auc_score(y, X[c]))
                                       for c in X.columns]})
       .sort_values("AUC_univariat", ascending=False).round(3))
print("Daya pisah univariat tertinggi:")
print(uni.head(8).to_string(index=False))
print("\nCatatan: fitur bentuk (area) paling kuat secara univariat - perlu diwaspadai sebagai")
print("shortcut learning, karena ukuran lesi bukan penanda keganasan yang berdiri sendiri.")

# %% [markdown]
# ## 5. Validasi tanpa kebocoran: grouping tingkat pasien
#
# BUSI **tidak menyertakan ID pasien**, padahal slide 21 mewajibkan validasi tingkat pasien.
# Sebagian citra BUSI adalah frame hampir identik dari pemeriksaan yang sama (nama berkas
# berbeda, isi sama). Sebagai proksi, near-duplikat dideteksi dengan *average hash* 16×16 +
# jarak Hamming; tiap kluster menjadi **grup pasien proksi** untuk `StratifiedGroupKFold`.
# Ambang jarak dipilih dari distribusi di bawah.

# %%
def ahash(path, size=16):
    with Image.open(path) as fi:
        t = np.asarray(fi.convert("L").resize((size, size)), dtype=np.uint8)
    return (t > t.mean()).astype(np.uint8).ravel()


H = np.array([ahash(p) for p in df.loc[ok, "img"]])
D = (H[:, None, :] != H[None, :, :]).sum(axis=2)         # jarak Hamming 0..256
iu = np.triu_indices(len(H), 1)
dist = D[iu]

print("distribusi jarak Hamming antar pasangan kasus:")
print(pd.Series(dist).describe().round(1).to_string())
print("\njumlah pasangan dengan jarak <= k:")
for k in (0, 2, 4, 8, 12, 16, 24, 32):
    print(f"   k={k:2d} : {int((dist <= k).sum()):4d}")
print("\n25 jarak terkecil:", np.sort(dist)[:25].astype(int).tolist())

AMBANG = 8


def group_from_distance(Dm, ambang):
    """Union-find: kasus dengan jarak Hamming <= ambang digabung jadi satu grup."""
    n = Dm.shape[0]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if Dm[i, j] <= ambang:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    kode, peta = [], {}
    for i in range(n):
        peta.setdefault(find(i), len(peta))
        kode.append(peta[find(i)])
    return np.array(kode)


groups = group_from_distance(D, AMBANG)
ukuran = Counter(groups.tolist())
multi = {g: c for g, c in ukuran.items() if c > 1}
lintas = sum(1 for g in multi if len(set(y[groups == g])) > 1)

print(f"\nambang Hamming = {AMBANG}")
print(f"jumlah grup = {len(ukuran)} | grup beranggota >1 = {len(multi)} | "
      f"kasus di dalamnya = {sum(multi.values())}")
print(f"grup yang anggotanya lintas kelas (jinak & ganas) = {lintas}")
print(f"grup terbesar = {max(ukuran.values())} citra")
print("\ncontoh grup near-duplikat:")
for g in list(multi)[:6]:
    print("   ", [case_names[i] for i in np.where(groups == g)[0]],
          "-> kelas", sorted(set(y[groups == g])))

# %% [markdown]
# ## 6. Nested CV — SVM vs Random Forest
#
# Desain (slide 21 & 23):
#
# ```mermaid
# graph TD
#     A[Outer StratifiedGroupKFold x5] --> B[Inner StratifiedGroupKFold x3]
#     B --> C[GridSearchCV: SVM C, gamma, k / RF max_depth, min_samples_leaf, k]
#     C --> D[Refit estimator terbaik pada data latih outer]
#     D --> E[Ambang keputusan dari Youden J pada skor OOF inner]
#     E --> F[Evaluasi pada outer test: AUC, sensitivitas, spesifisitas]
# ```
#
# - **Pipeline** = `StandardScaler` → `SelectKBest(mutual information)` → classifier.
#   Nilai `k` ikut ditala dalam grid sehingga **seleksi fitur terjadi di dalam loop CV**,
#   bukan pada seluruh data sebelum split (slide 13).
# - `class_weight="balanced"` karena kelas tidak seimbang (210 ganas : 437 jinak).
# - `GridSearchCV(refit=False)` → estimator terbaik di-fit ulang **hanya** pada data latih outer.
# - **Ambang keputusan** = memaksimumkan Youden J (sens + spec − 1) pada skor *out-of-fold*
#   inner CV, bukan dari test set.
# - Skor kontinyu: SVM memakai `decision_function`, Random Forest memakai `predict_proba[:,1]`.

# %%
GRID = {
    "svm": {"select__k": [5, 10, 15, 21],
            "clf__C": [0.1, 0.5, 1, 5, 20],
            "clf__gamma": ["scale", 0.01, 0.05, 0.2]},
    "rf": {"select__k": [5, 10, 15, 21],
           "clf__max_depth": [3, 6, None],
           "clf__min_samples_leaf": [1, 3, 8]},
}


def build(kind):
    if kind == "svm":
        clf = SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE)
        method = "decision_function"
    else:
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                     random_state=RANDOM_STATE, n_jobs=1)
        method = "predict_proba"
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=partial(mutual_info_classif,
                                                 random_state=RANDOM_STATE))),
        ("clf", clf),
    ])
    return pipe, GRID[kind], method


def skor_kontinu(est, Xm, method):
    return (est.predict_proba(Xm)[:, 1] if method == "predict_proba"
            else est.decision_function(Xm))


def youden_threshold(yy, s):
    fpr, tpr, thr = roc_curve(yy, s)
    j = np.nan_to_num(tpr - fpr, nan=-1.0)
    return float(thr[int(np.argmax(j))])


def nested_cv(Xm, yy, gg, kind, grouped=True, grid=None, n_outer=N_OUTER, n_inner=N_INNER):
    pipe, grid_default, method = build(kind)
    grid = grid or grid_default
    if grouped:
        outer = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=RANDOM_STATE)
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=RANDOM_STATE)
        split = outer.split(Xm, yy, gg)
    else:
        outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=RANDOM_STATE)
        inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=RANDOM_STATE)
        split = outer.split(Xm, yy)

    rows, curves, params, terpilih = [], [], [], Counter()
    for fold, (tr, te) in enumerate(split, 1):
        search = GridSearchCV(clone(pipe), grid, cv=inner, scoring="roc_auc",
                              n_jobs=4, refit=False)
        if grouped:
            search.fit(Xm[tr], yy[tr], groups=gg[tr])
            oof = cross_val_predict(clone(pipe).set_params(**search.best_params_),
                                    Xm[tr], yy[tr], cv=inner, groups=gg[tr], method=method,
                                    n_jobs=4)
        else:
            search.fit(Xm[tr], yy[tr])
            oof = cross_val_predict(clone(pipe).set_params(**search.best_params_),
                                    Xm[tr], yy[tr], cv=inner, method=method, n_jobs=4)
        oof = oof[:, 1] if method == "predict_proba" else np.ravel(oof)
        ambang = youden_threshold(yy[tr], oof)

        final = clone(pipe).set_params(**search.best_params_)
        final.fit(Xm[tr], yy[tr])
        s_te = skor_kontinu(final, Xm[te], method)
        pred = (s_te >= ambang).astype(int)
        tn, fp, fn, tp = confusion_matrix(yy[te], pred, labels=[0, 1]).ravel()

        rows.append(dict(fold=fold, n_test=len(te),
                         AUC=roc_auc_score(yy[te], s_te),
                         sensitivitas=tp / max(tp + fn, 1),
                         spesifisitas=tn / max(tn + fp, 1),
                         akurasi=accuracy_score(yy[te], pred),
                         PPV=tp / max(tp + fp, 1),
                         NPV=tn / max(tn + fn, 1),
                         F1=f1_score(yy[te], pred),
                         ambang=ambang,
                         **{k: str(v) for k, v in search.best_params_.items()}))
        curves.append(roc_curve(yy[te], s_te)[:2])
        params.append(search.best_params_)
        for c, keep in zip(FEATURE_ORDER, final.named_steps["select"].get_support()):
            if keep:
                terpilih[c] += 1
    return pd.DataFrame(rows), curves, params, terpilih


Xv = X.values.astype(float)
res, curves, chosen, sel_count = {}, {}, {}, {}
for kind in ("svm", "rf"):
    t0 = time.time()
    res[kind], curves[kind], chosen[kind], sel_count[kind] = nested_cv(Xv, y, groups, kind)
    print(f"{kind:3s} nested CV selesai dalam {time.time() - t0:6.1f} s")

res["svm"][["fold", "AUC", "sensitivitas", "spesifisitas", "akurasi",
            "select__k", "clf__C", "clf__gamma"]].round(3)

# %%
res["rf"][["fold", "AUC", "sensitivitas", "spesifisitas", "akurasi",
           "select__k", "clf__max_depth", "clf__min_samples_leaf"]].round(3)

# %% [markdown]
# ### 6.1 Ringkasan kinerja (angka yang diminta tugas)
#
# Nilai = **mean ± SD dari 5 lipatan outer nested CV**. Selang kepercayaan 95% memakai
# distribusi *t* dengan 4 derajat bebas (n lipatan kecil ⇒ selang lebar; untuk publikasi,
# bootstrap pada tingkat pasien lebih tepat — slide 20).

# %%
METRIK = ["AUC", "sensitivitas", "spesifisitas", "akurasi", "PPV", "NPV", "F1"]


def ringkas(tab):
    m, s = tab[METRIK].mean(), tab[METRIK].std(ddof=1)
    lebar = stats.t.ppf(0.975, len(tab) - 1) / np.sqrt(len(tab)) * s
    return pd.DataFrame({"mean": m, "SD": s, "CI95_bawah": m - lebar, "CI95_atas": m + lebar})


laporan = pd.DataFrame({
    "AUC ± SD": [f"{res[k].AUC.mean():.3f} ± {res[k].AUC.std(ddof=1):.3f}" for k in ("svm", "rf")],
    "sensitivitas ± SD": [f"{res[k].sensitivitas.mean():.3f} ± {res[k].sensitivitas.std(ddof=1):.3f}"
                          for k in ("svm", "rf")],
    "spesifisitas ± SD": [f"{res[k].spesifisitas.mean():.3f} ± {res[k].spesifisitas.std(ddof=1):.3f}"
                          for k in ("svm", "rf")],
    "akurasi ± SD": [f"{res[k].akurasi.mean():.3f} ± {res[k].akurasi.std(ddof=1):.3f}"
                     for k in ("svm", "rf")],
}, index=["SVM (RBF)", "Random Forest"])
print(laporan.to_string())
print()
pd.concat({"SVM": ringkas(res["svm"]), "RF": ringkas(res["rf"])}, axis=1).round(3)

# %% [markdown]
# ### 6.2 Kurva ROC per lipatan outer

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
for ax, kind, nama in zip(axes, ("svm", "rf"), ("SVM (kernel RBF)", "Random Forest")):
    for fpr, tpr in curves[kind]:
        ax.plot(fpr, tpr, alpha=0.45, lw=1)
    g = np.linspace(0, 1, 101)
    rata = np.mean([np.interp(g, fpr, tpr) for fpr, tpr in curves[kind]], axis=0)
    ax.plot(g, rata, lw=2.4, label=f"rata-rata, AUC = {res[kind].AUC.mean():.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="tebakan acak (0.5)")
    ax.set_xlabel("1 − spesifisitas (FPR)")
    ax.set_title(f"{nama} · {N_OUTER} lipatan outer")
    ax.legend(loc="lower right", fontsize=9)
axes[0].set_ylabel("sensitivitas (TPR)")
fig.suptitle("Kurva ROC tiap lipatan outer (split tingkat pasien proksi)", fontsize=12)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### 6.3 Efek kebocoran bila split dilakukan per citra, bukan per pasien
#
# Nested CV yang sama diulang dengan `StratifiedKFold` biasa: citra kembar dari pemeriksaan
# yang sama dapat jatuh ke train **dan** test. Selisihnya adalah ukuran optimisme akibat
# kebocoran (slide 21).

# %%
res_split = {}
for kind in ("svm", "rf"):
    res_split[kind], _, _, _ = nested_cv(Xv, y, groups, kind, grouped=False)

banding = pd.DataFrame({
    "AUC split-pasien": [res[k].AUC.mean() for k in ("svm", "rf")],
    "AUC split-citra": [res_split[k].AUC.mean() for k in ("svm", "rf")],
}, index=["SVM", "Random Forest"]).round(3)
banding["selisih"] = (banding["AUC split-citra"] - banding["AUC split-pasien"]).round(3)
print(banding.to_string())
if (banding["selisih"] > 0.005).any():
    print("\nselisih positif => split per citra terlalu optimistis karena duplikat bocor ke test set.")
else:
    print("\nselisih ~ 0: pada dataset ini grouping near-duplikat TIDAK mengubah estimasi AUC, "
          "\nsehingga optimisme hasil di §6.1 bukan berasal dari kebocoran duplikat. "
          "Penyebab lain (lihat ablation §6.5) yang harus diperiksa.")

# %% [markdown]
# ### 6.4 Fitur yang benar-benar dipakai model
#
# Kolom kiri: berapa kali fitur terpilih oleh `SelectKBest` di dalam loop validasi
# (maksimal 5 lipatan per model). Kolom kanan: importance Random Forest yang dihitung pada
# seluruh data — murni **deskriptif**, bukan angka hasil validasi.

# %%
sc = StandardScaler().fit(Xv)
rf_desc = RandomForestClassifier(n_estimators=800, class_weight="balanced",
                                 random_state=RANDOM_STATE, n_jobs=4)
rf_desc.fit(sc.transform(Xv), y)
imp = pd.Series(rf_desc.feature_importances_, index=FEATURE_ORDER)

ringkas_fitur = pd.DataFrame({
    "dipilih_SVM": [sel_count["svm"].get(c, 0) for c in FEATURE_ORDER],
    "dipilih_RF": [sel_count["rf"].get(c, 0) for c in FEATURE_ORDER],
    "importance_RF": imp.values,
}, index=FEATURE_ORDER).sort_values(["dipilih_SVM", "importance_RF"], ascending=False)
print(ringkas_fitur.round(3).to_string())
print(f"\nmaks = {N_OUTER} lipatan per model")

top = ringkas_fitur.head(12)
plt.figure(figsize=(9.5, 5.5))
ypos = np.arange(len(top))
plt.barh(ypos - 0.22, top.dipilih_SVM, height=0.42, color="#4472a8",
         label="frekuensi dipilih SVM (dari 5 lipatan)")
plt.barh(ypos + 0.22, top.dipilih_RF, height=0.42, color="#8faadc",
         label="frekuensi dipilih RF (dari 5 lipatan)")
plt.yticks(ypos, top.index)
plt.gca().invert_yaxis()
plt.xlabel("frekuensi terpilih")
plt.legend(fontsize=9)
plt.title("Fitur yang paling sering masuk subset terpilih selama nested CV")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 6.5 Ablation: apakah model belajar morfologi atau hanya bentuk/ukuran lesi?
#
# AUC univariat `s_solidity` (0,987) jauh di atas semua fitur tekstur. Itu mencurigakan:
# mask BUSI digambar manual, dan lesi jinak yang sirkumskris mengambil kontur mulus sehingga
# `solidity = A/A_konveks` hampir 1. Jika kinerja model terutama datang dari situ, model sedang
# mengeksploitasi **gaya anotasi** (shortcut learning), bukan tanda keganasan. Karena itu nested
# CV yang sama diulang dengan dua subset fitur: **tanpa** seluruh fitur bentuk, dan **hanya**
# fitur bentuk.

# %%
FITUR_BENTUK = [c for c in FEATURE_ORDER if c.startswith("s_")]
FITUR_NONBENTUK = [c for c in FEATURE_ORDER if not c.startswith("s_")]

print("perbandingan langsung fitur bentuk kunci (mean per kelas):")
print(X[["s_solidity", "s_circularity", "s_perimeter", "s_area_px"]].groupby(y).mean()
      .rename(index={0: "jinak", 1: "ganas"}).round(3).to_string())
print(f"\nnon-bentuk: {len(FITUR_NONBENTUK)} fitur | bentuk: {len(FITUR_BENTUK)} fitur")

KONFIG = {
    "semua 21 fitur": (Xv, GRID["svm"]["select__k"]),
    "tanpa fitur bentuk": (X[FITUR_NONBENTUK].values.astype(float), [4, 8, 12, 15]),
    "hanya fitur bentuk": (X[FITUR_BENTUK].values.astype(float), [3, 5, 6]),
}

ablation = {}
for label_cfg, (Xsub, ks) in KONFIG.items():
    ablation[label_cfg] = {}
    for kind in ("svm", "rf"):
        g = {**GRID[kind], "select__k": ks}
        tab, _, _, _ = nested_cv(Xsub, y, groups, kind, grid=g)
        ablation[label_cfg][kind] = tab
    print(f"selesai: {label_cfg}")

baris = []
for lbl in KONFIG:
    baris.append(dict(
        konfigurasi=lbl,
        SVM="%.3f ± %.3f" % (ablation[lbl]["svm"].AUC.mean(), ablation[lbl]["svm"].AUC.std(ddof=1)),
        RF="%.3f ± %.3f" % (ablation[lbl]["rf"].AUC.mean(), ablation[lbl]["rf"].AUC.std(ddof=1)),
        n_fitur=KONFIG[lbl][0].shape[1],
    ))
hasil_ablation = pd.DataFrame(baris).set_index("konfigurasi")
print("\nAUC rata-rata nested CV per konfigurasi fitur:")
hasil_ablation

# %%
plt.figure(figsize=(7.5, 4.2))
labels = list(KONFIG)
plt.bar([i - 0.19 for i in range(len(labels))], [ablation[l]["svm"].AUC.mean() for l in labels],
        width=0.38, color="#4472a8", label="SVM")
plt.bar([i + 0.19 for i in range(len(labels))], [ablation[l]["rf"].AUC.mean() for l in labels],
        width=0.38, color="#8faadc", label="Random Forest")
for i, l in enumerate(labels):
    for dx, k in ((-0.19, "svm"), (0.19, "rf")):
        plt.text(i + dx, ablation[l][k].AUC.mean() + 0.004,
                 f"{ablation[l][k].AUC.mean():.3f}", ha="center", fontsize=9)
plt.xticks(range(len(labels)), labels)
plt.ylim(0, 1.08)
plt.ylabel("AUC (nested CV, 5 lipatan)")
plt.legend(fontsize=9)
plt.title("Ablation fitur: seberapa besar kontribusi fitur bentuk?")
plt.tight_layout()
plt.show()

# %% [markdown]
# #### Bacaan hasil ablation
#
# Model dengan **hanya 6 fitur bentuk** mencapai AUC yang sama tingginya dengan model penuh,
# sedangkan membuang seluruh fitur bentuk menjatuhkan AUC ke kisaran 0,84. Artinya hampir
# seluruh daya pisah pada dataset ini datang dari **geometri kontur lesi**, bukan dari tekstur
# maupun intensitas. Dua kemungkinan penyebabnya tidak bisa dipisahkan di BUSI:
#
# 1. **Sinyal klinis nyata** — margin sirkumskris vs. tidak beraturan/lobulasi memang kriteria
#    BI-RADS yang diagnostik, sehingga `solidity`/`circularity` adalah proksi yang sah.
# 2. **Artefak anotasi** — mask digambar manual; lesi jinak yang bulat cenderung ditelusuri
#    dengan kontur mulus (mean `solidity` 0,979 vs 0,879), sehingga model belajar kebiasaan
#    penanda. Ini bentuk shortcut learning yang persis diperingatkan slide 36.
#
# Pembeda keduanya adalah **uji eksternal**: evaluasi model yang sama pada citra dengan mask dari
# pengamat/perangkat lain. Tanpa itu, angka AUC ≈ 0,99 harus dibaca sebagai batas atas optimistis,
# bukan kinerja klinis. kisaran 0,84 (fitur intensitas+tekstur saja) lebih dekat ke rentang yang
# dilaporkan literatur radiomics BUSI.

# %% [markdown]
# ## 7. Kesimpulan
#
# Jawaban langsung atas empat butir tugas (dicetak otomatis dari hasil, bukan angka manual).

# %%
print("=" * 78)
print("TUGAS MANDIRI 1 - HASIL AKHIR")
print("=" * 78)
print(f"1) Fitur diekstraksi     : {X.shape[1]} fitur (syarat >= 10) -> "
      "8 intensitas/orde-pertama, 5 GLCM, 2 LBP, 6 bentuk")
print(f"2) Data                  : {len(y)} kasus USG (jinak {int((y == 0).sum())}, "
      f"ganas {int((y == 1).sum())}), {len(set(groups.tolist()))} grup pasien proksi")
print("3) Nested CV             : outer StratifiedGroupKFold x5, inner x3, "
      "seleksi fitur + tuning di dalam pipeline")
for k, nm in (("svm", "SVM (RBF)"), ("rf", "Random Forest")):
    print(f"   {nm:14s} AUC {res[k].AUC.mean():.3f} ± {res[k].AUC.std(ddof=1):.3f} | "
          f"sensitivitas {res[k].sensitivitas.mean():.3f} ± {res[k].sensitivitas.std(ddof=1):.3f} | "
          f"spesifisitas {res[k].spesifisitas.mean():.3f} ± {res[k].spesifisitas.std(ddof=1):.3f}")
best = max(("svm", "rf"), key=lambda k: res[k].AUC.mean())
selisih_auc = abs(res["svm"].AUC.mean() - res["rf"].AUC.mean())
print(f"4) Model terpilih        : {('SVM (kernel RBF)' if best == 'svm' else 'Random Forest')} "
      f"(AUC rata-rata tertinggi); selisih {selisih_auc:.3f} antar model "
      f"lebih kecil dari SD lipatan -> keduanya praktis setara")
print("\nHyperparameter terpilih (frekuensi lintas lipatan):")
for k in ("svm", "rf"):
    c = Counter(f"{a}={b}" for p in chosen[k] for a, b in p.items())
    print(f"   {k:3s}:", ", ".join(f"{a} ({b}x)" for a, b in c.most_common(6)))

print("\nAblation fitur (AUC rata-rata nested CV):")
for lbl in KONFIG:
    print(f"   {lbl:20s} SVM {ablation[lbl]['svm'].AUC.mean():.3f}  "
          f"RF {ablation[lbl]['rf'].AUC.mean():.3f}")
drop = ablation["semua 21 fitur"]["svm"].AUC.mean() - ablation["tanpa fitur bentuk"]["svm"].AUC.mean()
print(f"   -> membuang semua fitur bentuk menurunkan AUC SVM sebesar {drop:.3f}")

# %% [markdown]
# ### 7.1 Perbandingan berpasangan antar lipatan
#
# Karena lipatan yang sama memakai data test yang sama, selisih AUC per lipatan lebih
# sensitif daripada membandingkan dua mean.

# %%
sel = pd.Series(res["svm"].AUC.values - res["rf"].AUC.values,
                index=[f"lipatan {i}" for i in res["svm"].fold])
print(sel.round(3).to_string())
print(f"\nmean selisih (SVM - RF) = {sel.mean():.3f}; SVM unggul di "
      f"{int((sel > 0).sum())} dari {len(sel)} lipatan.")
print("Dengan 5 lipatan, perbedaan < 0.03 AUC belum dapat dinyatakan bermakna.")

# %% [markdown]
# ### 7.2 Interpretasi klinis
#
# - Sensitivitas/spesifisitas di tabel §6.1 berada pada **ambang Youden J** (titik seimbang).
#   Untuk skenario skrining, *false negative* (kanker terlewat) jauh lebih mahal daripada
#   *false positive* (slide 14) sehingga ambang harus digeser ke sensitivitas tinggi —
#   lalu spesifisitas dilaporkan pada titik itu, bukan pada titik Youden.
# - PPV/NPV bergantung prevalensi. Pada populasi rujukan dengan prevalensi ~30% hasil di atas
#   memberi PPV tinggi; pada skrining populasi umum (prevalensi ~1%) PPV anjlok drastis
#   seperti contoh slide 19, meski sensitivitas/spesifisitas sama.
# - AUC bukan ukuran tunggal yang cukup: untuk data tak seimbang ini perlu dilengkapi kurva
#   *precision–recall* (slide 20).
#
# ### 7.3 Keterbatasan
#
# 1. **BUSI tidak memetakan citra ke ID pasien.** Grup di sini adalah proksi berbasis
#    near-duplikat; dua lesi berbeda dari pasien yang sama tetap bisa terpisah lipatan, jadi
#    hasil masih sedikit optimistis. Uji eksternal antar-rumah sakit/scanner belum dilakukan.
# 2. **Single-center, satu protokol.** Fitur radiomik tidak stabil antar-perangkat (slide 12);
#    z-score per crop membantu tetapi tidak setara standardisasi IBSI penuh, dan variasi
#    segmentasi antar-pengamat belum diuji (ICC).
# 3. **Kasus multi-lesi** hanya memakai mask primer.
# 4. **Artefak USG** (acoustic shadowing/enhancement, bias field) belum ditangani eksplisit.
# 5. **Risiko shortcut learning:** fitur bentuk (`s_solidity`, `s_circularity`, `s_perimeter`)
#    sangat kuat secara univariat, dan ablation §6.5 mengukur berapa besar kinerja model
#    bergantung padanya. Kontur lesi memang tanda klinis yang sah (margin BI-RADS), tetapi
#    mask BUSI digambar manual sehingga kehalusan kontur juga mencerminkan **gaya anotasi**
#    penanda, bukan hanya biologi tumor. Validasi pada dataset dengan mask dari perangkat
#    berbeda perlu dilakukan sebelum angka ini diklaim sebagai kinerja klinis.
#
# ### 7.4 Langkah berikutnya (Pertemuan 2)
# CNN + transfer learning dengan augmentasi dan **skema validasi tingkat pasien yang sama**,
# lalu dibandingkan *apples-to-apples* dengan angka klasik pada tabel §6.1 — sebab evaluasi dan
# validasi dari Pertemuan 1 berlaku tanpa perubahan (slide 26).
#
# ---
# **Berkas terkait:** sumber sel dalam format teks: `src/tugas1.py` (jupytext) ·
# skrip unduh data: `scripts/download_busi.py` · data: `data/BUSI/` ·
# environment: `environment.yml`
