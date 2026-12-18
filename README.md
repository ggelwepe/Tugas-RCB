# Pattern Recognition pada Citra Biomedis — BUSI (Tumor Payudara, USG)

Dua notebook untuk satu dataset yang sama (BUSI), dengan skema validasi yang identik sehingga
hasilnya dapat dibandingkan:

| Notebook | Cakupan | Metrik utama |
|---|---|---|
| `Tugas_1_BUSI_Pattern_Recognition.ipynb` | **Tugas Mandiri 1** (Pertemuan 1): ekstraksi 21 fitur intensitas/tekstur/bentuk + SVM vs Random Forest dengan nested CV | AUC ± SD, sensitivitas, spesifisitas |
| `Tugas_C_BUSI_Speckle_UNet.ipynb` | **Bagian C** (Pertemuan 2): reduksi speckle (median, anisotropic diffusion, SRAD) + U-Net & Attention U-Net multi-tugas (segmentasi + klasifikasi jinak/ganas), diuji lewat ablation 4×2×3 seed | Dice, IoU, akurasi |

## Berkas

| Berkas | Isi |
|---|---|
| `Tugas_1_BUSI_Pattern_Recognition.ipynb` | Notebook Tugas 1, sudah berisi output & grafik |
| `Tugas_C_BUSI_Speckle_UNet.ipynb` | Notebook Bagian C, sudah berisi output & grafik |
| `src/tugas1.py`, `src/tugas_c.py` | Sumber sel dalam format teks (jupytext `py:percent`) |
| `scripts/download_busi.py` | Unduh dataset BUSI ke `data/BUSI/` (±213 MB) |
| `scripts/set_kernel.py` | Pasang kernelspec `rcb_tugas1` ke metadata notebook |
| `scripts/check_nb.py` | Periksa sel error & simpan transkrip output ke `nb_out.txt` |
| `scripts/smoke_test.py` | Smoke test notebook Tugas 1 (CV diperkecil) |
| `scripts/probe_filters.py` | Validasi filter speckle pada fantom sintetis |
| `scripts/filter_quality.py` | Ukur mutu filter (ENL, indeks speckle, retensi tepi) → `results/filter_quality.json` |
| `scripts/start_jupyter.ps1` | Jalankan JupyterLab di latar belakang |
| `cache_c/*.npy` | Citra BUSI per varian speckle (320² untuk filter, 160² untuk model) |
| `results/ablation_c.jsonl`, `results/weights_*.pt` | Hasil mentah + bobot tiap konfigurasi ablation |
| `environment.yml` | Definisi conda environment |

## Hasil utama Bagian C (test set n=94, split grup pasien proksi)

Mutu filter, diukur pada ROI lesi (n=200 citra):

| Varian | ENL ROI | Indeks speckle | Retensi tepi |
|---|---|---|---|
| tanpa filter | 5,24 | 0,655 | 1,000 |
| median 3×3 | 5,31 | 0,652 | 0,986 |
| anisotropic diffusion | 5,47 | 0,646 | 0,957 |
| SRAD | **6,92** | **0,618** | 0,550 |

Ablation model (4 pra-pemrosesan × 2 arsitektur × 3 seed = **24 pelatihan**; rata-rata ± SD antar
seed pada himpunan uji):

| Varian | U-Net Dice / IoU / Acc / AUC | Attn U-Net Dice / IoU / Acc / AUC |
|---|---|---|
| tanpa filter | 0,906±0,003 / 0,834±0,005 / 0,777±0,011 / 0,849±0,014 | 0,907±0,004 / 0,833±0,006 / 0,766±0,018 / 0,843±0,032 |
| median | 0,907±0,003 / 0,834±0,005 / 0,741±0,016 / 0,830±0,017 | **0,910±0,004 / 0,838±0,007** / 0,748±0,027 / 0,830±0,025 |
| anisotropic | 0,906±0,005 / 0,833±0,008 / 0,699±0,129 / 0,811±0,021 | 0,907±0,002 / 0,835±0,003 / 0,716±0,027 / 0,821±0,010 |
| SRAD | 0,900±0,003 / 0,824±0,004 / 0,738±0,016 / 0,788±0,017 | 0,895±0,004 / 0,816±0,005 / 0,748±0,012 / 0,789±0,031 |

Kesimpulan: filter bekerja secara teknis (ENL naik, speckle turun) tetapi **tidak memperbaiki**
segmentasi — rentang Dice antar varian (0,007–0,015) lebih kecil daripada SD antar citra
(±0,05–0,08). Uji Wilcoxon berpasangan pada Dice per citra (n=94): hanya **SRAD** berbeda signifikan
terhadap baseline di kedua arsitektur (negatif; p = 0,013 dan p < 0,001); median pada Attention U-Net
juga signifikan tetapi hanya +0,003 — tidak relevan secara praktis. SRAD merusak batas lesi
(retensi tepi 0,55). Efek pra-pemrosesan terbesar ada pada **klasifikasi** — anisotropic diffusion
membuat klasifikasi tidak stabil (Acc 0,699±0,129). Per-class: Dice jinak ≈0,92, ganas ≈0,86.
Bandingkan dengan baseline klasik (Tugas 1, AUC 0,996) yang kinerjanya didominasi geometri mask
manual — lihat §6.1 notebook.

## 1. Conda environment

```bash
conda env create -f environment.yml
# atau manual:
conda create -y -n rcb_tugas1 python=3.11
conda activate rcb_tugas1
pip install numpy scipy pandas matplotlib scikit-image scikit-learn joblib pillow \
            huggingface_hub jupyterlab notebook ipykernel jupytext
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Bagian C (tanpa GPU)
python -m ipykernel install --name rcb_tugas1 --display-name "Python (rcb_tugas1)"
```

## 2. Dataset

```bash
python scripts/download_busi.py     # -> data/BUSI/{benign,malignant}
```
437 benign + 210 malignant beserta `*_mask.png`. Notebook juga mengunduh otomatis bila folder
`data/BUSI` belum ada.

## 3. Buka lewat browser (JupyterLab)

```bash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_jupyter.ps1
# -> http://localhost:8899/lab    (hentikan: jupyter server stop --port 8899)
```

atau langsung:

```bash
conda activate rcb_tugas1
jupyter lab Tugas_C_BUSI_Speckle_UNet.ipynb
```

Pilih kernel **Python (rcb_tugas1)**.

## 4. Eksekusi dari baris perintah

```bash
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=7200 \
    --ExecutePreprocessor.kernel_name=rcb_tugas1 \
    Tugas_C_BUSI_Speckle_UNet.ipynb
```

Catatan waktu (CPU 8 core, tanpa GPU):

- Tugas 1: ± 12 menit (ekstraksi fitur + nested CV + ablation fitur).
- Bagian C: ± 2,5 jam pada CPU 8 core untuk menjalankan penuh (20 menit filtering SRAD +
  8 pelatihan U-Net/Attention U-Net @ ±12–15 menit). Setelah cache terisi, menjalankan ulang
  notebook hanya ± 5 menit karena tiap konfigurasi disimpan ke `results/ablation_c.jsonl` dan
  dilewati bila sudah ada (`FORCE = True` untuk melatih ulang semua). Uji cepat seluruh alur:
  `SMOKE=1`.

Regenerasi `.ipynb` bila sumber di `src/` diedit:

```bash
jupytext --to ipynb src/tugas_c.py -o Tugas_C_BUSI_Speckle_UNet.ipynb
python scripts/set_kernel.py Tugas_C_BUSI_Speckle_UNet.ipynb
```
