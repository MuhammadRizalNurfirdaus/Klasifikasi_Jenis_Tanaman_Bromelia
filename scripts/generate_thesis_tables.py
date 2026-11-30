#!/usr/bin/env python3
"""Hasilkan tabel Markdown siap tempel untuk Bab III & IV dari reports/*.csv (Fase 4 PRD).
Tidak mengubah isi reports/ dan tidak mengarang angka yang belum tersedia."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
OUT_PATH = ROOT / "docs" / "tabel_skripsi.md"


def csv_to_md(path: Path) -> str:
    if not path.exists():
        return f"*belum tersedia* (`{path.name}` belum ada; jalankan `main.ipynb` di Colab)"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return f"*belum tersedia* (`{path.name}` kosong)"
    header, body = rows[0], rows[1:]
    sep = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in body:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def first_existing(*names: str) -> Path:
    for n in names:
        p = REPORTS / n
        if p.exists():
            return p
    return REPORTS / names[0]


def main() -> None:
    sections = [
        ("# Tabel Bahan Skripsi (Bab III & Bab IV)", "Dihasilkan otomatis dari `reports/` tanpa mengubah data sumber.\n"),
        ("## Bab III — Pembersihan & Pembagian Data", ""),
        ("### Ringkasan Pembersihan (`cleaning_summary.csv`)", csv_to_md(REPORTS / "cleaning_summary.csv")),
        ("### Ringkasan Pembagian Dataset (`split_summary.csv`)", csv_to_md(REPORTS / "split_summary.csv")),
        ("### Daftar Nama Kelas (`class_names.csv`)", csv_to_md(REPORTS / "class_names.csv")),
        ("## Bab IV — Rumusan Masalah 1 & 2 (Kinerja Model)", ""),
        ("### Metrik Validation per Seed (`validation_metrics.csv`)", csv_to_md(REPORTS / "validation_metrics.csv")),
        ("### Metrik Test Agregat (`evaluation_metrics.csv`)", csv_to_md(first_existing("evaluation_metrics.csv", "test_overall.csv"))),
        ("### Metrik Test Per Kelas (`per_class_metrics.csv`)", csv_to_md(first_existing("per_class_metrics.csv", "test_per_class.csv"))),
        ("## Bab IV — Rumusan Masalah 3 (Kondisi Lingkungan)", ""),
        ("### Analisis per Kondisi IoU (`condition_analysis_iou.csv`)", csv_to_md(REPORTS / "condition_analysis_iou.csv")),
        ("## Bab IV — Analisis Kesalahan", ""),
        ("### Pasangan Kelas Tertukar (`confusing_pairs.csv`)", csv_to_md(REPORTS / "confusing_pairs.csv")),
        ("### Ringkasan Error (`error_analysis.csv`)", csv_to_md(REPORTS / "error_analysis.csv")),
    ]

    # Gambar & lampiran
    media = [
        ("Confusion Matrix", first_existing("confusion_matrix_best.png", "confusion_matrix.png")),
        ("Galeri Error", first_existing(
            "error_gallery.png", "error_gallery_false_positive.png",
            "error_gallery_false_negative.png", "error_gallery_misclassification.png",
        )),
        ("Sampel Inferensi", REPORTS / "inference_samples.png"),
    ]
    media_lines = ["| Artefak | Status |", "|---|---|"]
    for label, p in media:
        status = f"tersedia (`{p.relative_to(ROOT)}`)" if p.exists() else "belum tersedia"
        media_lines.append(f"| {label} | {status} |")
    sections.append(("## Gambar & Lampiran", "\n".join(media_lines)))

    run_info = REPORTS / "run_info.json"
    if run_info.exists():
        info_txt = "```json\n" + json.dumps(json.loads(run_info.read_text(encoding="utf-8")), indent=2) + "\n```"
    else:
        info_txt = "*belum tersedia* (`run_info.json` belum ada)"
    sections.append(("### Konfigurasi & Reproduktibilitas (`run_info.json`)", info_txt))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n\n".join(f"{t}\n{b}" if b else t for t, b in sections) + "\n", encoding="utf-8")
    print(f"Tabel skripsi ditulis ke {OUT_PATH}")


if __name__ == "__main__":
    main()
