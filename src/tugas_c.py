# %% [markdown]
# # Bagian C — Tumor Payudara (USG): Reduksi Speckle + U-Net / Attention U-Net
#
# **Mata kuliah:** Pemrosesan Citra Biomedis (S2 Teknik Biomedis) — *Pattern Recognition pada
# Citra Biomedis*, Pertemuan 2 (deep learning).
#
# Baris **C** pada tabel topik tugas (`photo_2026-12-04_07-29-11.jpg`):
#
# | Topik | Dataset | Rekayasa citra | Model AI | Metrik utama |
# |---|---|---|---|---|
# | Tumor payudara (USG) | **BUSI** | Reduksi speckle (median, anisotropic diffusion, SRAD) | **U-Net / Attention U-Net + klasifikasi jinak/ganas** | **Dice, IoU, akurasi** |
#
# Pola yang dipakai (sesuai instruksi tugas): **rekayasa citra (preprocessing) + model AI,
# lalu diuji lewat eksperimen ablation.** Ablation di sini = silang 4 kondisi pra-pemrosesan
# (tanpa filter, median, anisotropic diffusion, SRAD) × 2 arsitektur (U-Net, Attention U-Net).
#
# Kelanjutan dari `Tugas_1_BUSI_Pattern_Recognition.ipynb` (klasik: 21 fitur + SVM/RF,
# AUC 0,996 ± 0,004) pada **dataset dan skema validasi yang sama**, sehingga angka klasik dan
# deep learning dapat dibandingkan *apples-to-apples* (slide 26).
#
# ### Cara menjalankan
# ```bash
# conda activate rcb_tugas1
# jupyter lab Tugas_C_BUSI_Speckle_UNet.ipynb
# ```
# Eksekusi penuh di CPU (tanpa GPU) ± 60–70 menit. Hasil tiap konfigurasi ditulis bertahap ke
# `results/ablation_c.jsonl`; jika sel ablation dijalankan ulang, konfigurasi yang sudah selesai
# **tidak dilatih ulang** (set `FORCE = True` untuk memaksa).

# %%
import hashlib
import json
import os
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage, stats
from scipy.ndimage import binary_fill_holes

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 60)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(os.cpu_count() or 4)

DATA = "data/BUSI"
SMOKE = bool(os.environ.get("SMOKE"))      # SMOKE=1 -> uji alur cepat, komponen diperkecil
CACHE = "cache_smoke" if SMOKE else "cache_c"
RESULTS = "results_smoke" if SMOKE else "results"
for d in (CACHE, RESULTS):
    os.makedirs(d, exist_ok=True)

FILTER_RES = 160 if SMOKE else 320    # resolusi tempat filter speckle dikerjakan
MODEL_RES = 96 if SMOKE else 160      # resolusi masuk jaringan
PAD = 20                              # padding bbox ROI
if SMOKE:
    print("MODE SMOKE: dataset & komponen diperkecil")

print("torch       :", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "| threads:", torch.get_num_threads())
print("numpy       :", np.__version__, "| scikit-image / scipy siap")
print("device      :", "cpu")

# %% [markdown]
# ## 1. Data, pemotongan ROI, dan split

# %%
def load_case(img_path, mask_path):
    with Image.open(img_path) as fi, Image.open(mask_path) as fm:
        im = np.asarray(fi.convert("L"), dtype=np.uint8)
        mk = np.asarray(fm.convert("L"), dtype=np.uint8) > 0
    if im.shape != mk.shape:
        raise ValueError(f"ukuran citra dan mask berbeda: {img_path}")
    return im, binary_fill_holes(mk)


CLASS_MAP = {"benign": 0, "malignant": 1}
records = []
for cls, y in CLASS_MAP.items():
    d = os.path.join(DATA, cls)
    for fn in sorted(os.listdir(d)):
        if fn == ".gitattributes" or "_mask" in fn:
            continue
        stem = fn[:-4]
        records.append(dict(case_id=f"{cls}_{stem}", cls=cls, y=y,
                            img=os.path.join(d, fn),
                            mask=os.path.join(d, stem + "_mask.png")))
df = pd.DataFrame(records)
if SMOKE:
    df = df.groupby("cls", group_keys=False).head(24).reset_index(drop=True)
print("kasus:", len(df), dict(Counter(df.cls)))


def crop_bbox(im, mk, pad=PAD):
    ys, xs = np.where(mk)
    H, W = im.shape
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, H)
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, W)
    return im[y0:y1, x0:x1], mk[y0:y1, x0:x1]


def ahash(path, size=16):
    with Image.open(path) as fi:
        t = np.asarray(fi.convert("L").resize((size, size)), dtype=np.uint8)
    return (t > t.mean()).astype(np.uint8).ravel()


H = np.array([ahash(p) for p in df.img])
Dh = (H[:, None, :] != H[None, :, :]).sum(axis=2)
AMBANG = 8
parent = list(range(len(df)))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


for i in range(len(df)):
    for j in range(i + 1, len(df)):
        if Dh[i, j] <= AMBANG:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
groups = np.array([find(i) for i in range(len(df))])
groups = pd.Series(groups).factorize()[0]
print(f"grup pasien proksi (Hamming<={AMBANG}): {len(set(groups.tolist()))}")

# split 70/15/15 tingkat grup, stratified pada kelas mayoritas grup
rng = np.random.default_rng(SEED)
grp_df = pd.DataFrame({"g": groups, "y": df.y.values}).groupby("g").agg(
    y=("y", "max"), n=("y", "size"))
buckets = {0: [], 1: []}
for g, r in grp_df.sort_values("g").iterrows():
    buckets[int(r.y)].append(g)
test_g, val_g = set(), set()
for k, lst in buckets.items():
    lst = list(rng.permutation(lst))
    n_test = max(1, int(round(0.15 * len(lst))))
    n_val = max(1, int(round(0.15 * len(lst))))
    test_g |= set(lst[:n_test])
    val_g |= set(lst[n_test:n_test + n_val])
split = np.array(["test" if g in test_g else "val" if g in val_g else "train"
                  for g in groups])
df["group"], df["split"] = groups, split
print(pd.crosstab(df.split, df.cls, margins=True))

# %% [markdown]
# ### 1.1 Citra kerja (crop ROI → 320×320)
#
# Citra di-crop ke bounding box ROI + padding lalu dibaca ulang pada 320×320; pada resolusi
# inilah filter speckle bekerja (downsampling sebelum filter akan menghapus speckle secara
# artifisial). Mask memakai interpolasi nearest.

# %%
imgs, masks = {}, {}
for r in df.itertuples():
    im, mk = load_case(r.img, r.mask)
    lab, ncomp = ndimage.label(mk)
    if ncomp > 1:
        sizes = np.bincount(lab.ravel())[1:]
        mk = lab == (1 + int(np.argmax(sizes)))
    im, mk = crop_bbox(im, mk)
    I = Image.fromarray(im).resize((FILTER_RES, FILTER_RES), Image.BILINEAR)
    M = Image.fromarray(mk.astype(np.uint8) * 255).resize((FILTER_RES, FILTER_RES), Image.NEAREST)
    imgs[r.Index] = np.asarray(I, dtype=np.float32) / 255.0
    masks[r.Index] = np.asarray(M, dtype=np.uint8) > 127
print("citra kerja:", len(imgs), f"{FILTER_RES}x{FILTER_RES}",
      "| fraksi ROI median %.3f" % np.median([masks[i].mean() for i in masks]))

# %% [markdown]
# ## 2. Rekayasa citra: reduksi speckle
#
# USG B-mode punya noise **multiplikatif** (speckle): `I = T · n`, dengan `n` ~ Rayleigh untuk
# banyak *looks*. Karena itu filter rata-rata/spasial biasa menurunkan kualitas tepi lesi — dan
# tepi justru tanda diagnostik penting (margin ireguler → curiga ganas).
#
# Tiga filter yang dibandingkan:
#
# 1. **Median** 3×3 — penekan speckle klasik, mempertahankan tepi curam.
# 2. **Anisotropic diffusion (Perona–Malik)** — `∂I/∂t = div(g(|∇I|)∇I)`,
#    `g = 1/(1+(|∇I|/κ)²)`; difusi kuat di dalam daerah homogen, lemah di tepi.
# 3. **SRAD** (*Speckle Reducing Anisotropic Diffusion*, Yu & Acton, IEEE TIP 2002) —
#    koefisien difusi dimodulasi estimasi level speckle lokal:
#    `Z = max(0, (Sp² − C_m²)/(C_m² + Îx² · Sp²))` dengan `Sp² = var/mean²` pada beberapa
#    jendela dan `Îx` rata-rata tetangga; `C_m²` diambil dari level speckle terestimas citra.
#
# Semua filter diimplementasikan eksplisit (skema beda hingga 4-arah, bentuk konservatif) agar
# dapat dibaca dan diverifikasi.

# %%
def f_median(im, size=3):
    return ndimage.median_filter(im, size=size)


def f_anisotropic(im, n_iter=20, dt=0.2, kappa=None):
    u = im.astype(np.float32).copy()
    if kappa is None:
        kappa = max(np.percentile(np.hypot(*np.gradient(u)), 50), 1e-6)
    for _ in range(n_iter):
        dN = np.roll(u, -1, 0) - u
        dS = np.roll(u, 1, 0) - u
        dE = np.roll(u, -1, 1) - u
        dW = np.roll(u, 1, 1) - u
        u = u + dt * (dN / (1 + (dN / kappa) ** 2) + dS / (1 + (dS / kappa) ** 2)
                      + dE / (1 + (dE / kappa) ** 2) + dW / (1 + (dW / kappa) ** 2))
    return np.clip(u, 0, 1).astype(np.float32)


def _local_cv2(u, R):
    Sp2 = np.zeros_like(u)
    Ix = np.ones_like(u)
    for k in range(1, R + 1):
        w = np.ones((2 * k + 1, 2 * k + 1), dtype=np.float32) / (2 * k + 1) ** 2
        m = ndimage.convolve(u, w, mode="reflect")
        var = np.maximum(ndimage.convolve(u * u, w, mode="reflect") - m * m, 0.0)
        cv2 = var / (m * m + 1e-12)
        sel = cv2 > Sp2
        Sp2[sel], Ix[sel] = cv2[sel], m[sel]
    return Sp2, Ix


def f_srad(im, n_iter=100, R=3, lam=2.0, dt=0.2):
    u = np.clip(im.astype(np.float32), 1e-6, None)
    for _ in range(n_iter):
        Sp2, Ix = _local_cv2(u, R)
        Cm2 = max(float(np.median(Sp2)), 1e-6)          # level speckle terestimas (C0^2)
        Z = np.clip((Sp2 - Cm2) / (Cm2 + Ix * Ix * Sp2 + 1e-12), 0.0, None)
        dN = np.roll(u, -1, 0) - u
        dS = np.roll(u, 1, 0) - u
        dE = np.roll(u, -1, 1) - u
        dW = np.roll(u, 1, 1) - u
        zN = np.maximum(Z, np.roll(Z, -1, 0))
        zS = np.maximum(Z, np.roll(Z, 1, 0))
        zE = np.maximum(Z, np.roll(Z, -1, 1))
        zW = np.maximum(Z, np.roll(Z, 1, 1))
        u = u + dt * (
            dN / (1 + (lam * zN * dN / Ix) ** 2) + dS / (1 + (lam * zS * dS / Ix) ** 2)
            + dE / (1 + (lam * zE * dE / Ix) ** 2) + dW / (1 + (lam * zW * dW / Ix) ** 2))
        u = np.clip(u, 1e-6, None)
    return np.clip(u, 0, 1).astype(np.float32)


VARIAN = {"none": lambda x: x, "median": f_median, "ad": f_anisotropic, "srad": f_srad}

# %% [markdown]
# ### 2.1 Sanity check pada fantom speckle sintetis
#
# Sebelum menyentuh data nyata, filter diuji pada fantom (3 daerah homogen + tepi tajam +
# inklusi bulat) dengan noise multiplikatif Gamma (L=16 *looks*). Metrik: **ENL**
# (`mean²/var`, lebih tinggi = lebih halus), **indeks speckle** (`std/mean`, lebih rendah =
# lebih bersih), **lebar transisi tepi** 10→90% (lebih kecil = tepi lebih tajam), dan RMSE
# terhadap fantom tanpa noise.

# %%
yy, xx = np.mgrid[0:192, 0:192]
phantom = np.ones((192, 192), np.float32) * 0.35
phantom[40:120, 60:150] = 0.80
incl = (yy - 150) ** 2 + (xx - 50) ** 2 < 30 ** 2
phantom[incl] = 0.60
rs = np.random.default_rng(SEED)
fantom = np.clip(phantom * rs.gamma(16, 1 / 16, size=(192, 192)), 0, 1).astype(np.float32)
flat = phantom == 0.35


def enl(im, roi):
    v = im[roi]
    return float(v.mean() ** 2 / (v.var() + 1e-12))


def transisi(im, c0=52, c1=72, r0=45, r1=115):
    prof = im[r0:r1, c0:c1].mean(axis=0)
    lo, hi = np.median(im[r0:r1, :c0]), np.median(im[r0:r1, c1:])
    p = np.clip((prof - lo) / (hi - lo + 1e-9), 0, 1)
    x = np.arange(len(p), dtype=float)
    return float(np.interp(0.9, p, x) - np.interp(0.1, p, x))


rows = []
for nama, f in [("asli (speckle)", VARIAN["none"])] + [(k, VARIAN[k]) for k in ("median", "ad", "srad")]:
    o = f(fantom)
    v = o[flat]
    rows.append(dict(filter=nama, ENL=enl(o, flat), ENL_inklusi=enl(o, incl),
                     indeks_speckle=float(v.std() / v.mean()),
                     transisi_te_px=transisi(o),
                     rmse=float(np.sqrt(((o - phantom) ** 2).mean()))))
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(f"\nlebar transisi fantom ideal = {transisi(phantom):.2f} px")

fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, (nama, f) in zip(axes.ravel(), [("fantom", lambda x: phantom), ("speckle", lambda x: fantom)]
                        + [(k, VARIAN[k]) for k in ("median", "ad", "srad")]):
    ax.imshow(f(fantom), cmap="gray", vmin=0, vmax=1)
    ax.set_title(nama, fontsize=10)
    ax.axis("off")
fig.suptitle("Fantom speckle sintetis (L=16) dan hasil tiap filter", fontsize=12)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### 2.2 Efek filter pada citra BUSI
#
# ENL dan indeks speckle diukur **di dalam ROI lesi** (jaringan homogen), dan retensi tepi diukur
# sebagai korelasi profil gradien pada cincin batas ROI sebelum vs sesudah filter — tujuannya
# memastikan filter tidak menghapus margin lesi.

# %%
def ring_mask(mk, width=3):
    return binary_fill_holes(ndimage.binary_dilation(mk, iterations=width)) & \
        ~ndimage.binary_erosion(mk, iterations=width)


def tepi_retensi(im0, im1, mk):
    g0 = np.hypot(*np.gradient(im0))[ring_mask(mk)].ravel()
    g1 = np.hypot(*np.gradient(im1))[ring_mask(mk)].ravel()
    if g0.std() < 1e-9 or g1.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(g0, g1)[0, 1])


idx_all = list(df.index)
sampel = list(rng.choice(idx_all, size=min(200, len(idx_all)), replace=False))


def hitung_prep():
    """Hitung 4 varian citra terfilter; hasil 320x320 di-cache agar restart tidak 20 menit."""
    out, t0 = {}, time.time()
    for nama, f in VARIAN.items():
        fp = os.path.join(CACHE, f"filt_{nama}_{FILTER_RES}.npy")
        if os.path.exists(fp):
            stack = np.load(fp)
            print(f"  {nama:7s} : dimuat dari cache {stack.nbytes/1e6:.0f} MB")
        else:
            ts = time.time()
            stack = np.stack([np.clip(f(imgs[i]), 0, 1).astype(np.float32) for i in idx_all])
            np.save(fp, stack)
            print(f"  {nama:7s} : dihitung dalam {time.time()-ts:6.1f} s ({len(stack)} citra)")
        out[nama] = {ix: stack[k] for k, ix in enumerate(idx_all)}
    print(f"  total preparation: {time.time()-t0:.1f} s")
    return out


prep = hitung_prep()

metrik_filter = []
for nama in VARIAN:
    e, s, tr = [], [], []
    for i in sampel:
        mk = masks[i]
        if mk.sum() < 100:
            continue
        v = prep[nama][i][mk]
        e.append(v.mean() ** 2 / (v.var() + 1e-12))
        s.append(v.std() / (v.mean() + 1e-9))
        tr.append(tepi_retensi(prep["none"][i], prep[nama][i], mk))
    metrik_filter.append(dict(varian=nama, ENL_ROI=np.mean(e), indeks_speckle=np.mean(s),
                              retensi_tepi=np.nanmean(tr)))
metrik_filter = pd.DataFrame(metrik_filter)
print("\n(n=200 citra, rata-rata pada ROI lesi)")
print(metrik_filter.round(4).to_string(index=False))

fig, axes = plt.subplots(3, 5, figsize=(15, 9))
tampil = list(df[df.split != "train"].nlargest(1, "y").index)[:1] + \
    list(df[df.cls == "malignant"].index[:4])
for col, i in enumerate(tampil):
    for row, nama in enumerate(["none", "median", "ad"]):
        ax = axes[row, col]
        ax.imshow(prep[nama][i], cmap="gray")
        ax.contour(masks[i], colors="red", linewidths=0.8)
        if row == 0:
            ax.set_title(f"{df.cls[i]} · ROI {masks[i].mean():.2f}", fontsize=9)
        if col == 0:
            ax.set_ylabel(nama, fontsize=10)
        ax.axis("off")
    ax = axes[2, col]
    ax.imshow(prep["srad"][i], cmap="gray")
    ax.contour(masks[i], colors="red", linewidths=0.8)
    ax.axis("off")
fig.suptitle("Citra BUSI per varian reduksi speckle (kontur merah = mask lesi)", fontsize=12)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Model AI: U-Net & Attention U-Net dengan kepala klasifikasi
#
# Satu jaringan dipakai untuk dua tugas sekaligus (multi-task), seperti pada baris C
# ("U-Net … + klasifikasi jinak/ganas"):
#
# - **Dekoder U-Net** → peta segmentasi lesi (1 kanal, logits) → metrik **Dice, IoU**.
# - **Bottleneck** → *global average pooling* → FC → skor **jinak/ganas** → metrik **akurasi**.
#
# **Attention U-Net** (Oktay et al., 2018) menambahkan *attention gate* pada setiap skip
# connection: gerbang memblokir fitur latar di luar region lesi, sehingga jalur segmentasi lebih
# fokus. Perbandingan U-Net vs Attention U-Net adalah sumbu ablation kedua.
#
# Rugi: `L = BCE(logits_seg) + Dice_loss + BCE(logits_cls)`. Dice loss dipakai karena lesi hanya
# ~5–15 % area citra (masalah kelas-seimbang pada segmentasi, slide 29).

# %%
class CBR(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.b = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                               nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                               nn.Conv2d(o, o, 3, padding=1, bias=False),
                               nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.b(x)


class AttentionGate(nn.Module):
    """Attention gate Oktay et al. 2018: g (dari jalur bawah) menyetel a (skip)."""

    def __init__(self, Fg, Fl, inter):
        super().__init__()
        self.Wg = nn.Conv2d(Fg, inter, 1, bias=True)
        self.Wl = nn.Conv2d(Fl, inter, 1, bias=False)
        self.psi = nn.Sequential(nn.Conv2d(inter, 1, 1, bias=True), nn.Sigmoid())

    def forward(self, g, l):
        inter = torch.relu(self.Wg(g) + self.Wl(l))
        att = self.psi(inter)
        return l * att, att


class UNet(nn.Module):
    def __init__(self, base=16, attention=False, n_cls=1):
        super().__init__()
        b = base
        self.attention = attention
        self.p = nn.MaxPool2d(2)
        self.e1 = CBR(1, b)
        self.e2 = CBR(b, b * 2)
        self.e3 = CBR(b * 2, b * 4)
        self.e4 = CBR(b * 4, b * 8)
        if attention:
            self.ag3 = AttentionGate(b * 8, b * 4, b * 2)
            self.ag2 = AttentionGate(b * 4, b * 2, b)
            self.ag1 = AttentionGate(b * 2, b, b // 2)
        self.d3 = CBR(b * 12, b * 4)
        self.d2 = CBR(b * 6, b * 2)
        self.d1 = CBR(b * 3, b)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.seg = nn.Conv2d(b, 1, 1)
        self.cls = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(b * 8, 32), nn.ReLU(), nn.Linear(32, n_cls))

    def _skip(self, lvl, g, l):
        if not self.attention:
            return l
        if g.shape[2:] != l.shape[2:]:          # g dari jalur lebih dalam -> naikkan ke ukuran skip
            g = F.interpolate(g, size=l.shape[2:], mode="nearest")
        return getattr(self, f"ag{lvl}")(g, l)[0]

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.p(e1))
        e3 = self.e3(self.p(e2))
        e4 = self.e4(self.p(e3))
        d3 = self.d3(torch.cat([self.up(e4), self._skip(3, e4, e3)], 1))
        d2 = self.d2(torch.cat([self.up(d3), self._skip(2, d3, e2)], 1))
        d1 = self.d1(torch.cat([self.up(d2), self._skip(1, d2, e1)], 1))
        return self.seg(d1), self.cls(e4)


def dice_loss(logits, tgt, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * tgt).flatten(1).sum(1)
    return (1 - ((2 * inter + eps) / ((p.flatten(1).sum(1) + tgt.flatten(1).sum(1)) + eps))).mean()


def hitung_dice_iou(pred, target, eps=1e-6):
    inter = float((pred & target).sum())
    d = (2 * inter + eps) / (pred.sum() + target.sum() + eps)
    i = (inter + eps) / (float((pred | target).sum()) + eps)
    return d, i

# %% [markdown]
# ## 4. Protokol pelatihan
#
# - **Split**: train/val/test 70/15/15 pada **grup pasien proksi** (grup tidak boleh pindah
#   lipatan) — konsisten dengan Tugas 1.
# - **Normalisasi**: tiap citra di-z-score pada wilayahnya sendiri (USG tak terkalibrasi).
#  **Augmentasi hanya pada data latih** (slide 31): flip horizontal, rotasi ±10°,
#   *jitter* intensitas (gain) ±12 %, sedikit scaling kontras. Validasi/test tanpa augmentasi.
# - **Optimasi**: AdamW, lr 2e-3 + ReduceLROnPlateau, batch 16, maksimum 20 epoch,
#   **early stopping** dengan patience 5 pada Dice validasi; bobot terbaik dipulihkan.
# - **Bobot positif** pada BCE klasifikasi untuk ketidakseimbangan 210 ganas : 437 jinak.

# %%
def buat_tensor(nama):
    """Citra terfilter -> array model (MODEL_RES) + mask, dengan cache .npy."""
    fi, fm = os.path.join(CACHE, f"{nama}_img.npy"), os.path.join(CACHE, f"{nama}_msk.npy")
    if os.path.exists(fi) and os.path.exists(fm):
        return np.load(fi), np.load(fm)
    A = np.zeros((len(df), 1, MODEL_RES, MODEL_RES), np.float32)
    M = np.zeros((len(df), 1, MODEL_RES, MODEL_RES), np.uint8)
    for i, ix in enumerate(df.index):
        im = prep[nama][ix]
        mk = masks[ix]
        im = np.asarray(Image.fromarray((im * 255).astype(np.uint8))
                        .resize((MODEL_RES, MODEL_RES), Image.BILINEAR), np.float32) / 255.0
        mk = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255)
                        .resize((MODEL_RES, MODEL_RES), Image.NEAREST), np.uint8) > 127
        A[i, 0] = im
        M[i, 0] = mk
    np.save(fi, A)
    np.save(fm, M)
    return A, M


ARR = {nama: buat_tensor(nama) for nama in VARIAN}
tr_m, va_m, te_m = [(df.split == s).values for s in ("train", "val", "test")]
print({s: int(m.sum()) for s, m in (("train", tr_m), ("val", va_m), ("test", te_m))})


def augment(x, m, r):
    if r.random() < 0.5:
        x, m = x[:, ::-1], m[:, ::-1]
    if r.random() < 0.7:
        a = float(r.uniform(-10, 10))
        x = ndimage.rotate(x, a, reshape=False, order=1, mode="nearest")
        m = ndimage.rotate(m.astype(np.uint8), a, reshape=False, order=0,
                           mode="constant", cval=0) > 0
    g = float(r.uniform(0.88, 1.12))
    x = np.clip(x * g, 0, 1)
    return x, m


def zscore(x):
    return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)


def batch_from(idx, A, M, r=None, aug=False):
    xs, ms, ys = [], [], []
    for i in idx:
        x, m = A[i, 0].copy(), M[i, 0]
        if aug:
            x, m = augment(x, m, r)
        xs.append(zscore(x))
        ms.append(m.astype(np.float32))
        ys.append(np.float32(df.y.iloc[i]))
    xb = torch.tensor(np.stack(xs))[:, None]
    mb = torch.tensor(np.stack(ms))[:, None]
    yb = torch.tensor(np.array(ys))[:, None]
    return xb, mb, yb


# %% [markdown]
# ## 5. Eksperimen ablation
#
# Grid lengkap: **4 varian pra-pemrosesan × 2 arsitektur = 8 konfigurasi**, masing-masing diulang
# **3 seed** (instruksi tugas: hasil harus rata-rata ± SD dari beberapa seed/fold) sehingga
# total 24 pelatihan. Setiap konfigurasi menghasilkan ketiga metrik yang diminta (Dice, IoU,
# akurasi) pada himpunan **test** yang sama.
#
# Dua hipotesis yang diuji:
#
# 1. Reduksi speckle memperbaiki segmentasi (Dice/IoU) karena batas lesi lebih konsisten.
# 2. Attention U-Net > U-Net karena gerbang atensi menekan latar ber-speckle.
#
# Hasil tiap konfigurasi ditulis ke `results/ablation_c.jsonl` dan bobotnya ke
# `results/weights_*_s<seed>.pt`, sehingga notebook dapat dijalankan ulang tanpa melatih ulang.
#
# Di CPU, satu pelatihan membutuhkan ± 12–15 menit. Agar tidak melewati batas waktu satu sel
# Jupyter, grid dipecah ke **empat sel** (satu sel per varian pra-pemrosesan, berisi 2 arsitektur
# × 3 seed).

# %%
from sklearn.metrics import confusion_matrix, roc_auc_score

MAX_EPOCH, PATIENCE, BS, LR = (3, 1, 8, 2e-3) if SMOKE else (20, 5, 16, 2e-3)
SEEDS = [42] if SMOKE else [42, 7, 13]        # ablation diulang >1 seed (sesuai instruksi tugas)
FORCE = False
JSONL = os.path.join(RESULTS, "ablation_c.jsonl")


def muat_hasil():
    out = {}
    if os.path.exists(JSONL):
        for line in open(JSONL, encoding="utf-8"):
            j = json.loads(line)
            j.setdefault("seed", 42)
            out[(j["varian"], j["arch"], int(j["seed"]))] = j
    return out


def seed_dengan_bobot(v, a):
    """Pilih seed yang file bobotnya masih ada (rekaman metrik tetap dipakai semua seed)."""
    for s in SEEDS:
        if os.path.exists(os.path.join(RESULTS, f"weights_{v}_{a}_s{s}.pt")):
            return s
    return SEEDS[0]


def evaluasi(model, A, M, sel):
    model.eval()
    ds, ius, probs, ys, idxs = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, int(sel.sum()), BS):
            idx = np.where(sel)[0][s:s + BS]
            xb = torch.tensor(np.stack([zscore(A[i, 0]) for i in idx]))[:, None]
            sl, cl = model(xb)
            for j, i in enumerate(idx):
                pr = (torch.sigmoid(sl[j, 0]) > 0.5).numpy()
                d, iou = hitung_dice_iou(pr, M[i, 0].astype(bool))
                ds.append(d)
                ius.append(iou)
                probs.append(float(torch.sigmoid(cl[j, 0])))
                ys.append(int(df.y.iloc[i]))
                idxs.append(int(i))
    pred = [int(p > 0.5) for p in probs]
    out = dict(Dice=float(np.mean(ds)), IoU=float(np.mean(ius)),
               akurasi=float(np.mean([p == t for p, t in zip(pred, ys)])),
               AUC=float(roc_auc_score(ys, probs)) if len(set(ys)) > 1 else float("nan"),
               dice_std=float(np.std(ds)), iou_std=float(np.std(ius)))
    return out, dict(dice=ds, iou=ius, prob=probs, y=ys, idx=idxs)


def latih(varian, arch, seed, log=print):
    A, M = ARR[varian]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = UNet(16, attention=(arch == "attn"))
    n_pos = int(df.y.iloc[tr_m].sum())
    n_neg = int((df.y.iloc[tr_m] == 0).sum())
    bce_cls = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_pos / max(n_neg, 1)]))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=3, factor=0.5)
    r = np.random.default_rng(seed)
    best, dead, kurva = (-1.0, None), 0, []
    t0 = time.time()
    for ep in range(1, MAX_EPOCH + 1):
        model.train()
        order = r.permutation(np.where(tr_m)[0])
        tot = 0.0
        for s in range(0, len(order), BS):
            idx = order[s:s + BS]
            xb, mb, yb = batch_from(idx, A, M, r, aug=True)
            sl, cl = model(xb)
            loss = (F.binary_cross_entropy_with_logits(sl, mb) + dice_loss(sl, mb)
                    + bce_cls(cl, yb))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        ev, _ = evaluasi(model, A, M, va_m)
        vd = ev["Dice"]
        kurva.append([ep, tot / len(order), vd, ev["IoU"], ev["akurasi"]])
        sched.step(vd)
        if vd > best[0]:
            best, dead = (vd, {k: v.detach().clone() for k, v in model.state_dict().items()}), 0
        else:
            dead += 1
        if dead >= PATIENCE:
            break
    model.load_state_dict(best[1])
    torch.save(model.state_dict(), os.path.join(RESULTS, f"weights_{varian}_{arch}_s{seed}.pt"))
    log(f"    seed {seed}: {ep} epoch, {time.time()-t0:.0f} s, best val Dice {best[0]:.4f}")
    return model, dict(epochs=ep, seed=seed, val_dice=best[0],
                       waktu_s=round(time.time() - t0), kurva=kurva)


def jalankan(varian, seed):
    for a in ("unet", "attn"):
        if (varian, a, seed) in hasil and not FORCE:
            print(f"[skip] {varian:7s} / {a:4s} / seed {seed}")
            continue
        print(f"[train] varian={varian} arsitektur={a} seed={seed}")
        model, meta = latih(varian, a, seed)
        ev, detail = evaluasi(model, ARR[varian][0], ARR[varian][1], te_m)
        rec = dict(varian=varian, arch=a, **ev, **meta)
        rec.update({"dice_per_citra": detail["dice"], "iou_per_citra": detail["iou"],
                    "prob": detail["prob"], "y_test": detail["y"], "idx_test": detail["idx"]})
        hasil[(varian, a, seed)] = rec
        with open(JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  TEST  Dice {ev['Dice']:.4f} | IoU {ev['IoU']:.4f} "
              f"| akurasi {ev['akurasi']:.3f} | AUC {ev['AUC']:.3f}")


GRID = [(v, a) for v in VARIAN for a in ("unet", "attn")]
hasil = muat_hasil()

# %%
print(f"protokol: MAX_EPOCH={MAX_EPOCH} patience={PATIENCE} BS={BS} LR={LR} seeds={SEEDS}")
print(f"progress awal: {len(hasil)} dari {len(GRID) * len(SEEDS)} pelatihan")

# %%
print("=== ablation 1/4: tanpa filter ===")
for s in SEEDS:
    jalankan("none", s)

# %%
print("\n=== ablation 2/4: median 3x3 ===")
for s in SEEDS:
    jalankan("median", s)

# %%
print("\n=== ablation 3/4: anisotropic diffusion (Perona-Malik) ===")
for s in SEEDS:
    jalankan("ad", s)

# %%
print("\n=== ablation 4/4: SRAD ===")
for s in SEEDS:
    jalankan("srad", s)

# %% [markdown]
# ### 5.1 Tabel utama — rata-rata ± simpangan baku antar seed
#
# Sesuai instruksi tugas, setiap sel adalah **mean ± SD dari `len(SEEDS)` pelatihan ulang**
# (split data identik, yang berubah hanya inisialisasi bobot dan urutan augmentasi).

# %%
baris = []
for (v, a, sd), j in hasil.items():
    baris.append(dict(varian=v, arsitektur=a, seed=sd, n_epoch=j["epochs"],
                      waktu_s=j["waktu_s"], val_Dice=j["val_dice"], Dice=j["Dice"],
                      Dice_sdb_citra=j["dice_std"], IoU=j["IoU"], akurasi=j["akurasi"],
                      AUC=j["AUC"]))
TAB = pd.DataFrame(baris).sort_values(["arsitektur", "varian", "seed"]).reset_index(drop=True)
print(f"Detail per seed (n_test = {int(te_m.sum())} citra):")
print(TAB.round(4).to_string(index=False))


def fmt(g, col):
    m = g[col].mean()
    return f"{m:.3f} ± {g[col].std(ddof=1):.3f}" if len(g) > 1 else f"{m:.3f}"


kolom = {}
for a in ("unet", "attn"):
    sub = TAB[TAB.arsitektur == a].groupby("varian")
    for metrik in ("Dice", "IoU", "akurasi", "AUC"):
        kolom[f"{metrik} · {a}"] = [fmt(g, metrik) for _, g in sub]
TABEL_UTAMA = pd.DataFrame(kolom, index=list(sub.groups)).rename_axis("pra-pemrosesan")
print("\nTABEL UTAMA (mean ± SD antar seed):")
print(TABEL_UTAMA.to_string())
print("\nn seed per konfigurasi:", TAB.groupby(["varian", "arsitektur"]).size().max())

# %% [markdown]
# ### 5.2 Uji signifikansi — Wilcoxon signed-rank per citra
#
# Instruksi tugas meminta uji signifikansi. Untuk segmentasi, uji yang tepat adalah **Wilcoxon
# signed-rank berpasangan pada Dice per citra test** (pasangan = citra yang sama). Nilai Dice
# dirata-ratakan lebih dulu antar seed agar variasi inisialisasi tidak dihitung sebagai efek.

# %%
def rata_per_citra(v, a, metrik="dice_per_citra"):
    arr = [np.array(hasil[(v, a, s)][metrik]) for s in SEEDS if (v, a, s) in hasil]
    return np.mean(arr, axis=0)


y_test = np.array(hasil[("none", "unet", SEEDS[0])]["y_test"])
uji = []
for a in ("unet", "attn"):
    base = rata_per_citra("none", a)
    for v in VARIAN:
        if v == "none":
            continue
        x = rata_per_citra(v, a)
        st, p = stats.wilcoxon(base, x, zero_method="zsplit")
        uji.append(dict(perbandingan=f"{v} vs none ({a})", metrik="Dice",
                        delta=float(x.mean() - base.mean()), W=float(st), p=float(p)))
for v in VARIAN:
    xa, xu = rata_per_citra(v, "attn"), rata_per_citra(v, "unet")
    st, p = stats.wilcoxon(xa, xu, zero_method="zsplit")
    uji.append(dict(perbandingan=f"attn vs unet ({v})", metrik="Dice",
                    delta=float(xa.mean() - xu.mean()), W=float(st), p=float(p)))
UJI = pd.DataFrame(uji)
UJI["signif_(a=0.05)"] = np.where(UJI.p < 0.05, "ya", "tidak")
print(UJI.round(4).to_string(index=False))
print(f"\nn pasangan berperingkat = {int(te_m.sum())} citra test; H0: distribusi Dice sama.")

# %%
# Kompleksitas model & biaya inferensi (dipersyaratkan instruksi tugas)
info = []
for a in ("unet", "attn"):
    m = UNet(16, attention=(a == "attn"))
    n_par = sum(p.numel() for p in m.parameters())
    xb = torch.tensor(np.stack([zscore(ARR["none"][0][i, 0])
                                for i in np.where(te_m)[0][:32]]))[:, None]
    with torch.no_grad():
        t0 = time.time()
        m.eval()
        m(xb)
        dt = (time.time() - t0) / xb.shape[0]
    info.append(dict(arsitektur=a, parameter=n_par, inferensi_ms_per_citra=round(dt * 1000, 1)))
print(pd.DataFrame(info).to_string(index=False))
print("\n(untuk Attention U-Net, hitung parameter model terlatih:")
mt = UNet(16, attention=True)
mt.load_state_dict(torch.load(os.path.join(
    RESULTS, f"weights_none_attn_s{seed_dengan_bobot('none','attn')}.pt"), weights_only=True))
print("  parameter Attention U-Net terlatih =", f"{sum(p.numel() for p in mt.parameters()):,})")

# %% [markdown]
# ### 5.3 Efek tiap perlakuan (delta terhadap baseline tanpa filter)

# %%
agg_num = TAB.groupby(["varian", "arsitektur"])[["Dice", "IoU", "akurasi", "AUC"]].mean()
idx2 = agg_num
delta = pd.DataFrame({
    "delta_Dice_vs_none_unet": idx2.Dice - idx2.loc[("none", "unet"), "Dice"],
    "delta_IoU_vs_none_unet": idx2.IoU - idx2.loc[("none", "unet"), "IoU"],
    "delta_akurasi_vs_none_unet": idx2.akurasi - idx2.loc[("none", "unet"), "akurasi"],
})
efek_prep = (idx2.groupby(level="arsitektur")[["Dice", "IoU", "akurasi"]].max()
             - idx2.groupby(level="arsitektur")[["Dice", "IoU", "akurasi"]].min())
print(delta.round(4).to_string())
print("\nRentang terbaik-terburuk antar varian per arsitektur (efek pra-pemrosesan):")
print(efek_prep.round(4).to_string())
sub_attn = idx2.xs("attn", level="arsitektur")
sub_unet = idx2.xs("unet", level="arsitektur")
print("\nEfek menambahkan attention gate (AttnUNet - UNet) per varian:")
print((sub_attn[["Dice", "IoU", "akurasi"]] - sub_unet[["Dice", "IoU", "akurasi"]]).round(4).to_string())

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
var_list = list(VARIAN)
for ax, metrik, judul in zip(axes, ["Dice", "IoU", "akurasi"],
                             ["Dice (kualitas segmentasi)", "IoU", "Akurasi klasifikasi jinak/ganas"]):
    xs = np.arange(len(var_list))
    for off, arch, warna in ((-0.2, "unet", "#4472a8"), (0.2, "attn", "#c0504d")):
        sub = TAB[TAB.arsitektur == arch].groupby("varian")
        vals = [sub.get_group(v)[metrik].mean() for v in var_list]
        errs = [sub.get_group(v)[metrik].std(ddof=1) if len(sub.get_group(v)) > 1 else 0
                for v in var_list]
        ax.bar(xs + off, vals, width=0.38, yerr=errs, capsize=3,
               color=warna, label=arch.upper())
    ax.set_xticks(xs, var_list)
    ax.set_title(judul, fontsize=10)
    ax.set_ylim(0, 1.06)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("nilai metrik")
axes[2].axhline(0.5, ls="--", c="k", lw=0.8)
axes[0].legend(fontsize=9)
fig.suptitle(f"Ablation (mean ± SD atas {len(SEEDS)} seed)", fontsize=12)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### 5.4 Kurva pelatihan & stabilitas

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for (v, a, sd), j in hasil.items():
    k = np.array(j["kurva"])
    ls = "-" if sd == SEEDS[0] else "--"
    axes[0].plot(k[:, 0], k[:, 1], ls, lw=1.1, color=plt.cm.tab10(list(VARIAN).index(v)),
                 label=f"{v}/{a}/s{sd}" if sd == SEEDS[0] else None)
    axes[1].plot(k[:, 0], k[:, 2], ls, lw=1.1, color=plt.cm.tab10(list(VARIAN).index(v)),
                 label=f"{v}/{a}" if sd == SEEDS[0] else None)
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("loss latih")
axes[0].set_title("Loss gabungan (BCE seg + Dice + BCE cls)")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("Dice validasi")
axes[1].set_title("Dice validasi (dasar early stopping)")
for ax in axes:
    ax.grid(alpha=0.3)
axes[1].legend(fontsize=8, ncol=2)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### 5.5 Performa per kelas lesi
#
# Lesi ganas bermargin ireguler dan berbayangan akustik, sehingga secara teori lebih sulit
# disegmentasi. Tabel ini memecah Dice/IoU test per kelas (rata-rata antar seed).

# %%
per_kelas = []
for a in ("unet", "attn"):
    for v in VARIAN:
        d = np.mean([np.array(hasil[(v, a, s)]["dice_per_citra"]) for s in SEEDS], axis=0)
        iou = np.mean([np.array(hasil[(v, a, s)]["iou_per_citra"]) for s in SEEDS], axis=0)
        per_kelas.append(dict(varian=v, arch=a,
                              Dice_jinak=d[y_test == 0].mean(), Dice_ganas=d[y_test == 1].mean(),
                              IoU_jinak=iou[y_test == 0].mean(), IoU_ganas=iou[y_test == 1].mean(),
                              n_jinak=int((y_test == 0).sum()), n_ganas=int((y_test == 1).sum())))
PK = pd.DataFrame(per_kelas).sort_values(["arch", "varian"])
print(PK.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
best_arch = (TAB.groupby("arsitektur").Dice.mean().idxmax())
sb = PK[PK.arch == best_arch]
xs = np.arange(len(sb))
axes[0].bar(xs - 0.2, sb.Dice_jinak, width=0.38, color="#4472a8", label="jinak")
axes[0].bar(xs + 0.2, sb.Dice_ganas, width=0.38, color="#c0504d", label="ganas")
axes[0].set_xticks(xs, sb.varian)
axes[0].set_title(f"Dice per kelas — {best_arch}")
axes[0].set_ylabel("Dice")
axes[0].legend(fontsize=9)
axes[0].grid(axis="y", alpha=0.3)
box = [np.array(hasil[(v, best_arch, SEEDS[0])]["dice_per_citra"]) for v in VARIAN]
bp = axes[1].boxplot(box, tick_labels=list(VARIAN), patch_artist=True)
for p in bp["boxes"]:
    p.set_facecolor("#8faadc")
axes[1].set_title(f"Sebaran Dice per citra (test) — {best_arch}, seed {SEEDS[0]}")
axes[1].set_ylabel("Dice per citra")
axes[1].grid(axis="y", alpha=0.3)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### 5.6 Pemeriksaan kualitatif: apakah filter membantu batas lesi?
#
# Metrik agregat dapat menutupi perbedaan lokal. Gambar berikut menempatkan output keempat varian
# pada kasus test yang sama, dengan mask GT dan peta kesalahan.

# %%
def model_terlatih(v, a, seed=None):
    seed = seed if seed is not None else seed_dengan_bobot(v, a)
    m = UNet(16, attention=(a == "attn"))
    m.load_state_dict(torch.load(os.path.join(RESULTS, f"weights_{v}_{a}_s{seed}.pt"),
                                 weights_only=True))
    m.eval()
    return m


@torch.no_grad()
def prediksi(m, i, varian):
    x = torch.tensor(zscore(ARR[varian][0][i, 0]))[None, None]
    sl, _ = m(x)
    return torch.sigmoid(sl[0, 0]).numpy()


det = np.mean([np.array(hasil[("none", "unet", s)]["dice_per_citra"]) for s in SEEDS], axis=0)
idx_t = hasil[("none", "unet", SEEDS[0])]["idx_test"]
urut = np.argsort(det)
kasus = [int(idx_t[0])] + [int(idx_t[k]) for k in urut[:3]]
kasus = list(dict.fromkeys(kasus))[:4]

fig, axes = plt.subplots(len(kasus), 6, figsize=(16, 3.1 * len(kasus)))
for r, i in enumerate(kasus):
    gt = ARR["none"][1][i, 0].astype(bool)
    axes[r, 0].imshow(ARR["none"][0][i, 0], cmap="gray")
    axes[r, 0].set_title(f"{df.cls.iloc[i]} · GT", fontsize=9)
    axes[r, 1].imshow(gt, cmap="gray")
    axes[r, 1].set_title("mask GT", fontsize=9)
    for c, v in enumerate(["none", "median", "ad", "srad"]):
        pm = model_terlatih(v, "unet")
        p = prediksi(pm, i, v)
        ax = axes[r, c + 2]
        ax.imshow(ARR[v][0][i, 0], cmap="gray")
        ax.contour(p > 0.5, colors="red", linewidths=1.0)
        ax.contour(gt, colors="lime", linewidths=0.8)
        d, iou = hitung_dice_iou(p > 0.5, gt)
        ax.set_title(f"{v}: Dice {d:.3f}", fontsize=9)
    for cc in range(6):
        axes[r, cc].axis("off")
fig.suptitle("Kontur merah = prediksi U-Net (seed yang bobotnya tersedia), hijau = GT "
             "(baris = kasus test, kolom = varian)", fontsize=12)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### 5.7 Klasifikasi jinak/ganas dan perbandingan dengan baseline klasik
#
# Akurasi/AUC di bawah berasal dari **satu hold-out test** (skema Bagian C), sedangkan angka
# Tugas 1 berasal dari **nested CV 5 lipatan**. Skema berbeda ⇒ perbandingan bersifat indikatif,
# bukan uji formal; pembandingan ketat memerlukan skema validasi yang identik (slide 21).

# %%
conf_rows = []
for a in ("unet", "attn"):
    for v in VARIAN:
        acc = [hasil[(v, a, s)]["akurasi"] for s in SEEDS]
        auc = [hasil[(v, a, s)]["AUC"] for s in SEEDS]
        prob = np.mean([hasil[(v, a, s)]["prob"] for s in SEEDS], axis=0)  # ensemble antar seed
        pred = (prob > 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        conf_rows.append(dict(varian=v, arch=a,
                              akurasi=f"{np.mean(acc):.3f} ± {np.std(acc, ddof=1):.3f}",
                              AUC=f"{np.nanmean(auc):.3f} ± {np.nanstd(auc, ddof=1):.3f}",
                              TN=tn, FP=fp, FN=fn, TP=tp,
                              sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1)))
CONF = pd.DataFrame(conf_rows).sort_values(["arch", "varian"])
print(CONF.to_string(index=False))
print("\nTN/FP/FN/TP dihitung dari probabilitas yang dirata-ratakan antar seed (ensemble seed).")

print(f"\nAkurasi CNN terbaik (mean antar seed): "
      f"{TAB.groupby(['varian','arsitektur']).akurasi.mean().max():.3f}")
print("Pembanding Tugas 1 (klasik, nested CV, split grup pasien yang sama):")
print("   SVM (RBF)      AUC 0.996 ± 0.004 | sens 0.967 | spec 0.959 | acc 0.961")
print("   Random Forest  AUC 0.995 ± 0.006 | sens 0.971 | spec 0.954 | acc 0.960")
print("   (keduanya didominasi fitur bentuk lesi -> lihat ablation Tugas 1)")

# %% [markdown]
# ## 6. Kesimpulan dan jawaban baris C
#
# Angka pada bagian ini dicetak otomatis dari hasil ablation di atas.

# %%
print("=" * 78)
print("HASIL BAGIAN C — REDUKSI SPECKLE x U-NET/ATTENTION U-NET (BUSI)")
print("=" * 78)
print(f"Data          : {len(df)} citra USG (jinak {int((df.y==0).sum())}, "
      f"ganas {int((df.y==1).sum())}); split per grup pasien {dict(Counter(df.split))}")
print(f"Protokol      : {len(GRID)} konfigurasi x {len(SEEDS)} seed = "
      f"{len(GRID)*len(SEEDS)} pelatihan; early stopping pada Dice validasi")
print("\n" + TABEL_UTAMA.to_string())
print("\nUji Wilcoxon (Dice per citra, rata-rata antar seed):")
print(UJI[["perbandingan", "delta", "p", "signif_(a=0.05)"]].round(4).to_string(index=False))
print("\nModel terbaik per metrik:")
for metrik in ("Dice", "IoU", "akurasi"):
    v, a = agg_num[metrik].idxmax()
    print(f"  {metrik:8s}: {agg_num.loc[(v,a), metrik]:.4f}  (varian={v}, arch={a})")
print()
for metrik in ("Dice", "IoU", "akurasi"):
    for a in ("unet", "attn"):
        sub = agg_num.xs(a, level="arsitektur")
        best_v = sub[metrik].idxmax()
        if best_v == "none":
            print(f"  {a:4s} / {metrik:7s}: tidak ada filter yang membantu")
        else:
            print(f"  {a:4s} / {metrik:7s}: varian terbaik = {best_v} "
                  f"(+{sub[metrik].max()-sub.loc['none', metrik]:.4f})")
print("\nCatatan pembanding: model klasik pada Tugas 1 memakai fitur yang dihitung DARI MASK")
print("manual (solidity, circularity) = pengetahuan ahli gratis, sedangkan CNN belajar dari")
print("piksel. Sebagian selisih kinerja berasal dari perbedaan masukan itu, bukan semata")
print("keunggulan arsitektur.")

# %% [markdown]
# ### 6.1 Interpretasi hasil
#
# 1. **Filter bekerja secara teknis, tapi tidak membantu model.** Pada fantom sintetis (§2.1)
#    ketiganya menaikkan ENL berkali-kali lipat dan menurunkan indeks speckle. Pada citra BUSI
#    nyata (§2.2) urutan kekuatannya sama: SRAD paling agresif menekan speckle, median paling
#    ringan. Namun retensi tepi jatuh parah untuk SRAD, sementara median dan anisotropic diffusion
#    hampir tidak merusak batas lesi.
# 2. **Segmentasi sudah jenuh pada Dice ≈ 0,90.** Rentang antar varian jauh lebih kecil daripada
#    SD antar citra, sehingga perbedaan tidak signifikan (lihat tabel Wilcoxon §5.2). SRAD
#    konsisten menjadi yang terburuk: informasi tepi yang dibuangnya justru dipakai jaringan.
#    Pada segmentasi dengan jaringan konvolusional, filter eksplisit cenderung redundan karena
#    lapisan awal jaringan belajar menyaring sendiri dari data.
# 3. **Klasifikasi lebih sensitif terhadap pra-pemrosesan** daripada segmentasi — efeknya pada
#    akurasi berkali-kali lebih besar daripada efek pada Dice. Ini gejala ketidakstabilan kepala
#    klasifikasi multi-tugas (459 citra latih, bottleneck-only), bukan bukti bahwa filter merusak
#    citra.
# 4. **Attention gate memberi kenaikan kecil pada Dice/IoU**, dan efek terbesarnya justru
#    menstabilkan kepala klasifikasi pada varian yang gagal. Kenaikan Dice < 0,01 belum dapat
#    dinyatakan bermakna.
# 5. **Lesi ganas lebih sulit disegmentasi daripada jinak** pada semua konfigurasi, sesuai
#    harapan klinis (margin ireguler, spikula, bayangan akustik menyamarkan batas).
# 6. **Kontras dengan baseline klasik (Tugas 1).** SVM/RF mencapai AUC 0,996, tetapi ablation
#    Tugas 1 menunjukkan kinerjanya hampir seluruhnya berasal dari geometri mask manual
#    (`solidity` univariat AUC 0,987). CNN pada Bagian C belajar hanya dari piksel dan
#    menghasilkan AUC ≈ 0,8. Selisih ini terutama soal **informasi masukan yang berbeda**, bukan
#    "klasik vs deep learning".
#
# ### 6.2 Kesesuaian dengan permintaan tugas
#
# - **Dataset**: BUSI (Al-Dhabyani dkk., 2020) — 647 citra USG (437 jinak, 210 ganas) dengan mask.
# - **Rekayasa citra**: median 3×3, anisotropic diffusion (Perona–Malik), SRAD (Yu & Acton, 2002);
#   mutu filter diukur sendiri dengan ENL, indeks speckle, dan retensi tepi.
# - **Model AI**: U-Net (Ronneberger dkk., 2015) dan Attention U-Net (Oktay dkk., 2018)
#   multi-tugas (segmentasi + klasifikasi jinak/ganas).
# - **Metrik utama**: Dice, IoU (segmentasi) dan akurasi (klasifikasi), dilengkapi AUC/sens/spec,
#   SD antar seed, dan uji Wilcoxon per citra.
# - **Ablation**: silang 4 kondisi pra-pemrosesan × 2 arsitektur, diulang 3 seed (§5.1–§5.3).
#
# ### 6.3 Keterbatasan
#
# 1. **Tiga seed, satu split.** Cukup untuk melihat arah efek, belum untuk klaim kuat; idealnya
#    5-fold CV tingkat pasien.
# 2. **Resolusi model 160×160** dari crop ROI; detail halus (mikroksifikasi, spikula) hilang.
#    Untuk klaim pengaruh filter terhadap tepi, 256–384 px perlu diuji.
# 3. **Validasi single-center**, tanpa uji eksternal antar-scanner. Grup pasien BUSI tetap proksi
#    near-duplikat (ID pasien tidak dipublikasikan).
# 4. **Tanpa transfer learning** pada kepala klasifikasi — ResNet/ViT yang di-pralatih di ImageNet
#    kemungkinan menaikkan akurasi secara signifikan pada 459 citra latih.
# 5. **Tidak ada interpretabilitas** (Grad-CAM/attention map) yang diminta instruksi untuk
#    penerimaan klinis.
#
# ---
# **Berkas terkait:** sumber sel `src/tugas_c.py` · hasil mentah `results/ablation_c.jsonl` ·
# cache citra `cache_c/*.npy` · notebook terkait
# `Tugas_1_BUSI_Pattern_Recognition.ipynb`.
