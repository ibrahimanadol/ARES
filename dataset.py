"""Dataset yükleme (YOLO / Roboflow yapısı), kaydetme ve istatistik."""
import csv
from dataclasses import dataclass
from pathlib import Path

import yaml
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "val", "test")


@dataclass
class Item:
    img: Path
    lbl: Path
    split: str


@dataclass
class Dataset:
    root: Path
    names: list[str]
    items: list[Item]
    yaml_path: Path | None
    classes_path: Path


def read_yolo(lbl: Path) -> list[tuple[int, float, float]]:
    """(sınıf, genişlik_oranı, yükseklik_oranı) listesi. Polygon ise kapsayan kutu alınır."""
    out = []
    if not lbl.exists():
        return out
    for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        try:
            c = int(float(p[0]))
            v = [float(x) for x in p[1:]]
        except ValueError:
            continue
        if len(v) == 4:
            w, h = v[2], v[3]
        else:
            xs, ys = v[0::2], v[1::2]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
        out.append((c, w, h))
    return out


def _load_yaml(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8", errors="ignore"))
    return data if isinstance(data, dict) else {}


def _names_from(data: dict) -> list[str]:
    names = data.get("names", [])
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
    return [str(n) for n in names or []]


def _split_dirs(root: Path) -> list[tuple[str, Path]]:
    found = [(name, root / name) for name in SPLITS if (root / name).is_dir()]
    if found:
        return found
    if (root / "images").is_dir():
        return [("-", root)]
    if any(p.suffix.lower() in IMG_EXT for p in root.iterdir() if p.is_file()):
        return [("-", root)]
    return []


def load_dataset(root: Path) -> Dataset:
    yaml_path = next((p for p in (root / "data.yaml", root / "data.yml") if p.exists()), None)
    data = _load_yaml(yaml_path)
    classes_path = root / "classes.txt"

    names = _names_from(data)
    if not names and classes_path.exists():
        names = [l.strip() for l in classes_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    items: list[Item] = []
    for split, d in _split_dirs(root):
        if (d / "images").is_dir():
            img_dir, lbl_dir = d / "images", d / "labels"
        else:
            img_dir = lbl_dir = d
        imgs = sorted((p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT),
                      key=lambda p: p.name.lower())
        items.extend(Item(p, lbl_dir / (p.stem + ".txt"), split) for p in imgs)

    return Dataset(root, names, items, yaml_path, classes_path)


def save_names(ds: Dataset, names: list[str]) -> None:
    if ds.yaml_path:
        data = _load_yaml(ds.yaml_path)
        data["names"] = names
        data["nc"] = len(names)
        ds.yaml_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    ds.classes_path.write_text("\n".join(names) + ("\n" if names else ""), encoding="utf-8")


def compute_stats(items: list[Item], names: list[str]) -> dict:
    n = len(names)
    boxes = [0] * n
    imgs = [0] * n
    area = [0.0] * n
    splits: dict[str, dict] = {}
    unknown = labeled = empty = unlabeled = 0

    for it in items:
        sp = splits.setdefault(it.split, {"images": 0, "labeled": 0, "boxes": 0})
        sp["images"] += 1
        if not it.lbl.exists():
            unlabeled += 1
            continue
        labeled += 1
        sp["labeled"] += 1
        rows = read_yolo(it.lbl)
        if not rows:
            empty += 1
        seen = set()
        for c, w, h in rows:
            sp["boxes"] += 1
            if 0 <= c < n:
                boxes[c] += 1
                area[c] += w * h
                seen.add(c)
            else:
                unknown += 1
        for c in seen:
            imgs[c] += 1

    total = sum(boxes)
    classes = [{
        "id": i, "name": name, "boxes": boxes[i],
        "pct": 100 * boxes[i] / total if total else 0.0,
        "images": imgs[i],
        "avg_area": 100 * area[i] / boxes[i] if boxes[i] else 0.0,
    } for i, name in enumerate(names)]
    nz = [b for b in boxes if b > 0]

    return {
        "images": len(items), "labeled": labeled, "empty": empty, "unlabeled": unlabeled,
        "boxes": total, "unknown": unknown, "splits": splits, "classes": classes,
        "zero": [names[i] for i, b in enumerate(boxes) if b == 0],
        "imbalance": (max(nz) / min(nz)) if len(nz) > 1 else None,
    }


class StatsDialog(QDialog):
    def __init__(self, parent, items: list[Item], names: list[str]):
        super().__init__(parent)
        self.setWindowTitle("Dataset istatistikleri")
        self.resize(820, 600)
        self.stats = compute_stats(items, names)
        s = self.stats

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            f"Görsel: {s['images']}  |  Etiketli: {s['labeled']}  |  "
            f"Boş işaretli: {s['empty']}  |  Etiketsiz: {s['unlabeled']}  |  Toplam kutu: {s['boxes']}"))
        for sp, v in s["splits"].items():
            lay.addWidget(QLabel(f"• {sp}: {v['images']} görsel, {v['labeled']} etiketli, {v['boxes']} kutu"))
        if s["zero"]:
            lay.addWidget(QLabel("⚠ Hiç kutusu olmayan sınıflar: " + ", ".join(s["zero"])))
        if s["imbalance"]:
            r = s["imbalance"]
            warn = " (ciddi dengesizlik)" if r > 10 else ""
            lay.addWidget(QLabel(f"Dengesizlik oranı (en çok / en az): {r:.1f}x{warn}"))
        if s["unknown"]:
            lay.addWidget(QLabel(f"⚠ classes listesinde olmayan sınıf id'li kutu: {s['unknown']}"))

        table = QTableWidget(len(s["classes"]), 6)
        table.setHorizontalHeaderLabels(["ID", "Sınıf", "Kutu", "Oran", "Görsel", "Ort. alan %"])
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for r, c in enumerate(s["classes"]):
            table.setItem(r, 0, QTableWidgetItem(str(c["id"])))
            table.setItem(r, 1, QTableWidgetItem(c["name"]))
            table.setItem(r, 2, QTableWidgetItem(str(c["boxes"])))
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(round(c["pct"]))
            bar.setFormat(f"{c['pct']:.1f}%")
            table.setCellWidget(r, 3, bar)
            table.setItem(r, 4, QTableWidgetItem(str(c["images"])))
            table.setItem(r, 5, QTableWidgetItem(f"{c['avg_area']:.2f}"))
        lay.addWidget(table)

        row = QHBoxLayout()
        b_csv = QPushButton("CSV dışa aktar")
        b_csv.clicked.connect(self.export_csv)
        b_close = QPushButton("Kapat")
        b_close.clicked.connect(self.accept)
        row.addStretch()
        row.addWidget(b_csv)
        row.addWidget(b_close)
        lay.addLayout(row)

    def export_csv(self):
        p, _ = QFileDialog.getSaveFileName(self, "CSV kaydet", "istatistik.csv", "CSV (*.csv)")
        if not p:
            return
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "sinif", "kutu", "oran_yuzde", "gorsel", "ort_alan_yuzde"])
            for c in self.stats["classes"]:
                w.writerow([c["id"], c["name"], c["boxes"], f"{c['pct']:.2f}",
                            c["images"], f"{c['avg_area']:.2f}"])