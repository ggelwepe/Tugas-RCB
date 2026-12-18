"""Hitung ulang mutu filter speckle dari cache dan simpan ke results/filter_quality.json.

Nilai harus sama dengan tabel §2.2 notebook; skrip ini sumber tunggal angka mutu filter.
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.ndimage import binary_fill_holes

import importlib.util as _ilu  # noqa: F401  (tidak dipakai; jaga urutan impor tetap rapi)

DATA = "data/BUSI"
CACHE = "cache_c"
FILTER_RES = 320
PAD = 20
SEED = 42
N_SAMPEL = 200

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


def load_case(ip, mp):
    with Image.open(ip) as fi, Image.open(mp) as fm:
        im = np.asarray(fi.convert("L"), dtype=np.uint8)
        mk = np.asarray(fm.convert("L"), dtype=np.uint8) > 0
    return im, binary_fill_holes(mk)


def crop_bbox(im, mk, pad=PAD):
    ys, xs = np.where(mk)
    H, W = im.shape
    return (im[max(int(ys.min()) - pad, 0):min(int(ys.max()) + pad + 1, H),
               max(int(xs.min()) - pad, 0):min(int(xs.max()) + pad + 1, W)],
            mk[max(int(ys.min()) - pad, 0):min(int(ys.max()) + pad + 1, H),
               max(int(xs.min()) - pad, 0):min(int(xs.max()) + pad + 1, W)])


imgs, masks = {}, {}
for r in df.itertuples():
    im, mk = load_case(r.img, r.mask)
    lab, ncomp = ndimage.label(mk)
    if ncomp > 1:
        sizes = np.bincount(lab.ravel())[1:]
        mk = lab == (1 + int(np.argmax(sizes)))
    im, mk = crop_bbox(im, mk)
    imgs[r.Index] = np.asarray(Image.fromarray(im).resize((FILTER_RES, FILTER_RES),
                                                          Image.BILINEAR), np.float32) / 255.0
    masks[r.Index] = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255)
                                .resize((FILTER_RES, FILTER_RES), Image.NEAREST), np.uint8) > 127

# urutan pemakaian rng harus identik dengan notebook: permutation per bucket, lalu choice
groups = pd.read_json(os.path.join(CACHE, "groups.json"), typ="series").values if os.path.exists(
    os.path.join(CACHE, "groups.json")) else None
if groups is None:
    def ahash(p, size=16):
        with Image.open(p) as fi:
            t = np.asarray(fi.convert("L").resize((size, size)), dtype=np.uint8)
        return (t > t.mean()).astype(np.uint8).ravel()

    H = np.array([ahash(p) for p in df.img])
    Dh = (H[:, None, :] != H[None, :, :]).sum(axis=2)
    parent = list(range(len(df)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            if Dh[i, j] <= 8:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    groups = pd.Series([find(i) for i in range(len(df))]).factorize()[0]
    np.save(os.path.join(CACHE, "groups.npy"), groups)

grp_df = pd.DataFrame({"g": groups, "y": df.y.values}).groupby("g").agg(y=("y", "max"), n=("y", "size"))
rng = np.random.default_rng(SEED)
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
split = np.array(["test" if g in test_g else "val" if g in val_g else "train" for g in groups])

idx_all = list(df.index)
sampel = list(rng.choice(idx_all, size=min(N_SAMPEL, len(idx_all)), replace=False))


def ring_mask(mk, width=3):
    return binary_fill_holes(ndimage.binary_dilation(mk, iterations=width)) & \
        ~ndimage.binary_erosion(mk, iterations=width)


def tepi_retensi(im0, im1, mk):
    g0 = np.hypot(*np.gradient(im0))[ring_mask(mk)].ravel()
    g1 = np.hypot(*np.gradient(im1))[ring_mask(mk)].ravel()
    if g0.std() < 1e-9 or g1.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(g0, g1)[0, 1])


prep = {}
for nama in ("none", "median", "ad", "srad"):
    fp = os.path.join(CACHE, f"filt_{nama}_{FILTER_RES}.npy")
    prep[nama] = np.load(fp)

out = {"n_sampel": len(sampel), "varian": {},
       "n_total": int(len(df)), "n_jinak_total": int((df.y == 0).sum()),
       "n_ganas_total": int((df.y == 1).sum()), "n_grup": int(len(set(groups.tolist()))),
       "split": {}}
for s in ("train", "val", "test"):
    out["split"][s] = {"jinak": int(((split == s) & (df.y.values == 0)).sum()),
                       "ganas": int(((split == s) & (df.y.values == 1)).sum()),
                       "total": int((split == s).sum())}
for k, nama in enumerate(("none", "median", "ad", "srad")):
    e, s, tr = [], [], []
    stack = prep[nama]
    for i in sampel:
        mk = masks[i]
        if mk.sum() < 100:
            continue
        v = stack[i][mk]
        e.append(v.mean() ** 2 / (v.var() + 1e-12))
        s.append(v.std() / (v.mean() + 1e-9))
        tr.append(tepi_retensi(prep["none"][i], stack[i], mk))
    out["varian"][nama] = dict(ENL_ROI=float(np.mean(e)), indeks_speckle=float(np.mean(s)),
                               retensi_tepi=float(np.nanmean(tr)))
    print(nama, out["varian"][nama])

json.dump(out, open(os.path.join("results", "filter_quality.json"), "w", encoding="utf-8"),
          indent=1)
print("split:", out["split"], "| grup:", out["n_grup"])
print("tersimpan -> results/filter_quality.json")
