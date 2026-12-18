"""Unduh subset dataset BUSI (benign + malignant + labels) ke data/BUSI.

Mirror publik di Hugging Face yang isinya identik dengan BUSI asli
(Taha & Hanbury, "Breast Ultrasound Images Dataset", Data in Brief 2021):
437 benign + 210 malignant, masing-masing dengan file *_mask.png.
"""
from huggingface_hub import snapshot_download

local = snapshot_download(
    repo_id="theshoaibme/panorgan-busi-breast-ultrasound",
    repo_type="dataset",
    local_dir="data/BUSI",
    allow_patterns=[
        "benign/*",
        "malignant/*",
        "labels/labels.csv",
        "splits/*.csv",
        "statistics/dataset_statistics.json",
    ],
    max_workers=8,
)
print("dataset tersimpan di:", local)
