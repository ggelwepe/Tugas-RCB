"""Validasi & tuning filter reduksi speckle pada fantom speckle sintetis."""
import numpy as np
from scipy import ndimage

rng = np.random.default_rng(0)
H = W = 192
yy, xx = np.mgrid[0:H, 0:W]
phantom = np.ones((H, W)) * 0.35
phantom[40:120, 60:150] = 0.80
cy, cx = 150, 50
incl = (yy - cy) ** 2 + (xx - cx) ** 2 < 30 ** 2
phantom[incl] = 0.60
L = 16
img = np.clip(phantom * rng.gamma(shape=L, scale=1.0 / L, size=(H, W)), 0, 1)


def median_f(im, size=3):
    return ndimage.median_filter(im, size=size)


def perona_malik(im, n_iter=100, dt=0.2, kappa=None):
    u = im.astype(float).copy()
    if kappa is None:
        kappa = max(np.percentile(np.hypot(*np.gradient(u)), 90), 1e-6)
    for _ in range(n_iter):
        dN = np.roll(u, -1, 0) - u
        dS = np.roll(u, 1, 0) - u
        dE = np.roll(u, -1, 1) - u
        dW = np.roll(u, 1, 1) - u
        u = u + dt * (dN / (1 + (dN / kappa) ** 2) + dS / (1 + (dS / kappa) ** 2)
                      + dE / (1 + (dE / kappa) ** 2) + dW / (1 + (dW / kappa) ** 2))
    return u


def local_cv2(u, R):
    Sp2 = np.zeros_like(u)
    Ix = np.ones_like(u)
    for k in range(1, R + 1):
        w = np.ones((2 * k + 1, 2 * k + 1)) / (2 * k + 1) ** 2
        m = ndimage.convolve(u, w, mode="reflect")
        var = np.maximum(ndimage.convolve(u * u, w, mode="reflect") - m * m, 0.0)
        cv2 = var / (m * m + 1e-12)
        sel = cv2 > Sp2
        Sp2[sel], Ix[sel] = cv2[sel], m[sel]
    return Sp2, Ix


def srad(im, n_iter=100, R=3, lam=1.0, C0=None, dt=0.2):
    u = np.clip(im.astype(float), 1e-6, None)
    for _ in range(n_iter):
        Sp2, Ix = local_cv2(u, R)
        c0 = C0 if C0 is not None else np.sqrt(max(np.median(Sp2), 1e-6))
        Cm2 = c0 ** 2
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
    return u


flat = phantom == 0.35


def transisi_width(o, col_lo=52, col_hi=70, row_lo=45, row_hi=115):
    """Lebar naik 10->90% pada profil melintasi tepi vertikal (rata-rata baris)."""
    prof = o[row_lo:row_hi, col_lo:col_hi].mean(axis=0)
    lo, hi = np.median(o[row_lo:row_hi, :col_lo]), np.median(o[row_lo:row_hi, col_hi:])
    p = np.clip((prof - lo) / (hi - lo + 1e-9), 0, 1)
    x = np.arange(len(p))
    try:
        i10 = np.interp(0.1, p, x)
        i90 = np.interp(0.9, p, x)
        return float(i90 - i10)
    except Exception:
        return np.nan


print(f"{'filter':20s} {'ENL flat':>9s} {'ENL incl':>9s} {'idx spk':>8s} "
      f"{'trans(px)':>10s} {'RMSE':>7s}")
cfgs = [("asli", lambda x: x), ("median3", median_f), ("median5", lambda x: median_f(x, 5)),
        ("PM n=100", perona_malik), ("PM n=200", lambda x: perona_malik(x, 200))]
for lam in (0.5, 1.0, 2.0):
    for it in (100, 200, 400):
        cfgs.append((f"SRAD lam={lam} n={it}", lambda x, l=lam, i=it: srad(x, i, lam=l)))
for nama, f in cfgs:
    o = f(img)
    print(f"{nama:20s} {float(o[flat].mean()**2/o[flat].var()):9.1f} "
          f"{float(o[incl].mean()**2/o[incl].var()):9.1f} "
          f"{float(o[flat].std()/o[flat].mean()):8.4f} "
          f"{transisi_width(o):10.2f} {float(np.sqrt(((o-phantom)**2).mean())):7.4f}")
print(f"\ntransisi fantom asli = {transisi_width(phantom):.2f} px (ideal 0)")
