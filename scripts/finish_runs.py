"""Tuntaskan pelatihan konfigurasi yang belum ada di results/ablation_c.jsonl.

Versi ringan dari src/tugas_c.py: memakai cache 160x160 (cache_c/*_img.npy, *_msk.npy) dan
grup pasien tersimpan (cache_c/groups.npy), sehingga tidak perlu memuat/memfilter ulang citra
320x320. Fungsi model, augmentasi, rugi, dan evaluasi disalin identik dari notebook agar
hasilnya dapat digabungkan. Jalan berulang: konfigurasi yang sudah selesai akan dilewati.
"""
import json
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.ndimage import binary_fill_holes

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, roc_auc_score

SEED = 42
DATA, CACHE, RESULTS = "data/BUSI", "cache_c", "results"
VARIAN = ["none", "median", "ad", "srad"]
ARCH = ["unet", "attn"]
SEEDS = [42, 7, 13]
MAX_EPOCH, PATIENCE, BS, LR = 20, 5, 16, 2e-3
MODEL_RES = 160
JSONL = os.path.join(RESULTS, "ablation_c.jsonl")

torch.set_num_threads(os.cpu_count() or 4)


# ------------------------------------------------------------------ data & split (identik)
def load_case(ip, mp):
    with Image.open(ip) as fi, Image.open(mp) as fm:
        im = np.asarray(fi.convert("L"), dtype=np.uint8)
        mk = np.asarray(fm.convert("L"), dtype=np.uint8) > 0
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
                            img=os.path.join(d, fn), mask=os.path.join(d, stem + "_mask.png")))
df = pd.DataFrame(records)

groups = np.load(os.path.join(CACHE, "groups.npy"))
grp_df = pd.DataFrame({"g": groups, "y": df.y.values}).groupby("g").agg(y=("y", "max"),
                                                                       n=("y", "size"))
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
df["group"], df["split"] = groups, split
assert {s: int((split == s).sum()) for s in ("train", "val", "test")} == {"train": 459, "val": 94,
                                                                         "test": 94}, "split bergeser"
ARR = {v: (np.load(os.path.join(CACHE, f"{v}_img.npy")),
           np.load(os.path.join(CACHE, f"{v}_msk.npy"))) for v in VARIAN}
tr_m, va_m, te_m = [(df.split == s).values for s in ("train", "val", "test")]
print("data siap:", {s: int(m.sum()) for s, m in (("train", tr_m), ("val", va_m), ("test", te_m))})


# ------------------------------------------------------------------ model (salinan identik)
class CBR(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.b = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                               nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1, bias=False),
                               nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.b(x)


class AttentionGate(nn.Module):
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
        if g.shape[2:] != l.shape[2:]:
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


def augment(x, m, r):
    if r.random() < 0.5:
        x, m = x[:, ::-1], m[:, ::-1]
    if r.random() < 0.7:
        a = float(r.uniform(-10, 10))
        x = ndimage.rotate(x, a, reshape=False, order=1, mode="nearest")
        m = ndimage.rotate(m.astype(np.uint8), a, reshape=False, order=0, mode="constant",
                           cval=0) > 0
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
    return (torch.tensor(np.stack(xs))[:, None], torch.tensor(np.stack(ms))[:, None],
            torch.tensor(np.array(ys))[:, None])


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


def latih(varian, arch, seed):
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
    ep = 0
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
        print(f"    {varian}/{arch}/s{seed} epoch {ep:2d} loss {tot/len(order):.4f} "
              f"valDice {vd:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if dead >= PATIENCE:
            break
    model.load_state_dict(best[1])
    torch.save(model.state_dict(), os.path.join(RESULTS, f"weights_{varian}_{arch}_s{seed}.pt"))
    return model, dict(epochs=ep, seed=seed, val_dice=best[0],
                       waktu_s=round(time.time() - t0), kurva=kurva)


def muat():
    out = {}
    if os.path.exists(JSONL):
        for line in open(JSONL, encoding="utf-8"):
            j = json.loads(line)
            j.setdefault("seed", 42)
            out[(j["varian"], j["arch"], int(j["seed"]))] = j
    return out


hasil = muat()
kurang = [(v, a, s) for v in VARIAN for a in ARCH for s in SEEDS if (v, a, s) not in hasil]
print(f"total {len(hasil)} sudah ada, {len(kurang)} belum: {kurang}", flush=True)

for v, a, s in kurang:
    model, meta = latih(v, a, s)
    ev, detail = evaluasi(model, ARR[v][0], ARR[v][1], te_m)
    rec = dict(varian=v, arch=a, **ev, **meta)
    rec.update({"dice_per_citra": detail["dice"], "iou_per_citra": detail["iou"],
                "prob": detail["prob"], "y_test": detail["y"], "idx_test": detail["idx"]})
    with open(JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"SELESAI {v}/{a}/s{s}: TEST Dice {ev['Dice']:.4f} IoU {ev['IoU']:.4f} "
          f"acc {ev['akurasi']:.3f} AUC {ev['AUC']:.3f} ({meta['waktu_s']}s)", flush=True)
    hasil[(v, a, s)] = rec

print("selesai semua:", len(hasil), "konfigurasi")
print(Counter((k[0], k[1]) for k in hasil))
