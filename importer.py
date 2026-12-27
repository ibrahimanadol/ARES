"""YOLO / Roboflow ZIP veri setlerini incele ve mevcut dataset'e içe aktar."""
import zipfile
from dataclasses import dataclass
from pathlib import Path

import yaml
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
KNOWN_SPLITS = ("train", "valid", "val", "test")
SKIP_DIR = "__macosx"
SKIP_TEXT = "- atla -"


@dataclass
class Entry:
    split: str
    kind: str      # "img" veya "lbl"
    member: str    # zip içindeki tam yol
    fname: str     # dosya adı


@dataclass
class ZipInfo:
    path: Path
    names: list[str]
    splits: dict[str, dict]
    class_counts: list[int]
    entries: list[Entry]
    error: str = ""


def _names_from(data: dict) -> list[str]:
    names = data.get("names", [])
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
    return [str(n) for n in names or []]


def _classify(member: str):
    parts = [p for p in member.replace("\\", "/").split("/") if p]
    if len(parts) < 2 or ".." in parts:
        return None
    if parts[0].lower() == SKIP_DIR or parts[0].startswith("."):
        return None
    fname = parts[-1]
    ext = Path(fname).suffix.lower()
    if ext in IMG_EXT:
        kind = "img"
    elif ext == ".txt" and fname.lower() not in ("classes.txt", "readme.txt"):
        kind = "lbl"
    else:
        return None
    folders = [p for p in parts[:-1] if p.lower() not in ("images", "labels")]
    known = [p for p in folders if p.lower() in KNOWN_SPLITS]
    if known:
        split = known[-1].lower()
    elif folders:
        split = folders[-1]
    else:
        split = "-"
    return split, kind, fname


def inspect_zip(path: Path) -> ZipInfo:
    info = ZipInfo(path, [], {}, [], [])
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as ex:
        info.error = f"ZIP açılamadı: {ex}"
        return info

    with zf:
        members = [m for m in zf.namelist() if not m.endswith("/")]
        yaml_m = next((m for m in members
                       if m.lower().endswith(("data.yaml", "data.yml")) and m.count("/") <= 1), None)
        if yaml_m:
            data = yaml.safe_load(zf.read(yaml_m).decode("utf-8", "ignore"))
            if isinstance(data, dict):
                info.names = _names_from(data)

        for m in members:
            c = _classify(m)
            if c is None:
                continue
            split, kind, fname = c
            info.entries.append(Entry(split, kind, m, fname))

        counts: list[int] = []
        for e in info.entries:
            sp = info.splits.setdefault(e.split, {"images": 0, "labels": 0, "boxes": 0})
            if e.kind == "img":
                sp["images"] += 1
                continue
            sp["labels"] += 1
            for line in zf.read(e.member).decode("utf-8", "ignore").splitlines():
                tok = line.split()
                if len(tok) < 5:
                    continue
                try:
                    cid = int(float(tok[0]))
                except ValueError:
                    continue
                if cid < 0:
                    continue
                sp["boxes"] += 1
                while len(counts) <= cid:
                    counts.append(0)
                counts[cid] += 1

    while len(info.names) < len(counts):
        info.names.append(f"sinif_{len(info.names)}")
    info.class_counts = counts + [0] * (len(info.names) - len(counts))
    if not info.entries:
        info.error = "ZIP içinde YOLO görsel/etiket bulunamadı."
    return info


def plan_classes(target: list[str], incoming: list[str]) -> list[int]:
    """Varsayılan eşleme: aynı isimli sınıf eşleşir, diğerleri yeni eklenir."""
    lookup = {n.strip().lower(): i for i, n in enumerate(target)}
    out, extra = [], len(target)
    for name in incoming:
        k = name.strip().lower()
        if k in lookup:
            out.append(lookup[k])
        else:
            out.append(extra)
            lookup[k] = extra
            extra += 1
    return out


def _target_dirs(root: Path, split: str) -> tuple[Path, Path]:
    d = root / split
    if (d / "images").is_dir():
        return d / "images", d / "labels"
    if d.is_dir() and not (d / "labels").is_dir() and any(
            p.suffix.lower() in IMG_EXT for p in d.iterdir() if p.is_file()):
        return d, d
    return d / "images", d / "labels"


def import_zip(info: ZipInfo, root: Path, split_map: dict[str, str | None],
               cmap: list[int]) -> dict:
    """split_map: gelen bölüm -> hedef bölüm (None = atla). cmap: gelen sınıf id -> hedef id."""
    stats = {"images": 0, "labels": 0, "skipped": 0}
    renamed: dict[tuple[str, str], str] = {}
    counter = 0

    with zipfile.ZipFile(info.path) as zf:
        by_split: dict[str, list[Entry]] = {}
        for e in info.entries:
            by_split.setdefault(e.split, []).append(e)

        for src, entries in by_split.items():
            dst = split_map.get(src)
            if not dst:
                stats["skipped"] += len([e for e in entries if e.kind == "img"])
                continue
            img_dir, lbl_dir = _target_dirs(root, dst)
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            for e in entries:
                if e.kind != "img":
                    continue
                target = img_dir / e.fname
                if target.exists():
                    counter += 1
                    target = img_dir / f"imp{counter}_{e.fname}"
                target.write_bytes(zf.read(e.member))
                renamed[(src, Path(e.fname).stem)] = target.stem
                stats["images"] += 1

            for e in entries:
                if e.kind != "lbl":
                    continue
                stem = Path(e.fname).stem
                new_stem = renamed.get((src, stem))
                if new_stem is None:
                    continue
                out = []
                for line in zf.read(e.member).decode("utf-8", "ignore").splitlines():
                    tok = line.split()
                    if len(tok) < 5:
                        continue
                    try:
                        cid = int(float(tok[0]))
                    except ValueError:
                        continue
                    if not (0 <= cid < len(cmap)):
                        continue
                    tok[0] = str(cmap[cid])
                    out.append(" ".join(tok))
                (lbl_dir / f"{new_stem}.txt").write_text(
                    "\n".join(out) + ("\n" if out else ""), encoding="utf-8")
                stats["labels"] += 1
    return stats


class ImportDialog(QDialog):
    def __init__(self, parent, info: ZipInfo, target_names: list[str], target_splits: list[str]):
        super().__init__(parent)
        self.setWindowTitle("Veriseti içe aktar")
        self.resize(860, 640)
        self.info = info
        self.target_names = list(target_names)
        self.target_splits = list(target_splits)

        lay = QVBoxLayout(self)
        total_img = sum(v["images"] for v in info.splits.values())
        total_box = sum(v["boxes"] for v in info.splits.values())
        lay.addWidget(QLabel(
            f"<b>{info.path.name}</b>  —  {len(info.splits)} bölüm, {total_img} görsel, "
            f"{total_box} kutu, {len(info.names)} sınıf"))

        lay.addWidget(QLabel("Bölüm eşleme (hedef adını yazabilir ya da listeden seçebilirsin):"))
        self.split_tbl = QTableWidget(len(info.splits), 4)
        self.split_tbl.setHorizontalHeaderLabels(["Gelen bölüm", "Görsel", "Kutu", "Hedef bölüm"])
        self.split_tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        self.split_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.split_combos: dict[str, QComboBox] = {}
        for r, (sp, v) in enumerate(info.splits.items()):
            self.split_tbl.setItem(r, 0, QTableWidgetItem(sp))
            self.split_tbl.setItem(r, 1, QTableWidgetItem(str(v["images"])))
            self.split_tbl.setItem(r, 2, QTableWidgetItem(str(v["boxes"])))
            cb = QComboBox()
            cb.setEditable(True)
            cb.addItem(SKIP_TEXT)
            options = list(dict.fromkeys(self.target_splits + [sp]))
            cb.addItems(options)
            default = sp if sp in options else options[0]
            cb.setCurrentText(default)
            self.split_tbl.setCellWidget(r, 3, cb)
            self.split_combos[sp] = cb
        self.split_tbl.setMinimumHeight(max(120, 34 * (len(info.splits) + 1)))
        lay.addWidget(self.split_tbl)

        lay.addWidget(QLabel("Sınıf eşleme (aynı isim otomatik eşleşir, yoksa yeni sınıf olarak eklenir):"))
        self.cls_tbl = QTableWidget(len(info.names), 4)
        self.cls_tbl.setHorizontalHeaderLabels(["Gelen id", "Gelen sınıf", "Kutu", "Hedef sınıf"])
        self.cls_tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        self.cls_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cls_combos: list[QComboBox] = []
        default_map = plan_classes(self.target_names, info.names)
        for i, name in enumerate(info.names):
            self.cls_tbl.setItem(i, 0, QTableWidgetItem(str(i)))
            self.cls_tbl.setItem(i, 1, QTableWidgetItem(name))
            cnt = info.class_counts[i] if i < len(info.class_counts) else 0
            self.cls_tbl.setItem(i, 2, QTableWidgetItem(str(cnt)))
            cb = QComboBox()
            for j, t in enumerate(self.target_names):
                cb.addItem(f"{j}: {t}")
            cb.addItem(f"+ yeni: {name}")
            cb.setCurrentIndex(default_map[i])
            self.cls_tbl.setCellWidget(i, 3, cb)
            self.cls_combos.append(cb)
        lay.addWidget(self.cls_tbl)

        self.warn = QLabel("")
        self.warn.setWordWrap(True)
        lay.addWidget(self.warn)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("İçe aktar")
        btns.button(QDialogButtonBox.Cancel).setText("Vazgeç")
        btns.accepted.connect(self.on_accept)
        btns.rejected.connect(self.reject)
        lay.addLayout(self._row(btns))

        self._result = None

    @staticmethod
    def _row(w):
        h = QHBoxLayout()
        h.addStretch()
        h.addWidget(w)
        return h

    def on_accept(self):
        split_map = {}
        for sp, cb in self.split_combos.items():
            t = cb.currentText().strip()
            split_map[sp] = None if t == SKIP_TEXT or not t else t

        names = list(self.target_names)
        cmap = []
        for i, cb in enumerate(self.cls_combos):
            k = cb.currentIndex()
            if k < len(self.target_names):
                cmap.append(k)
            else:
                names.append(self.info.names[i])
                cmap.append(len(names) - 1)

        if not any(split_map.values()):
            self.warn.setText("En az bir bölüm seçilmeli.")
            return
        self.warn.setText("")
        self._result = {"split_map": split_map, "cmap": cmap, "names": names}
        self.accept()

    def plan(self) -> dict | None:
        return self._result