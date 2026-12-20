"""ARES ek araçları: kalite kontrolü, yinelenen görseller, ZIP, grafik, tema."""
import hashlib
import zipfile
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
    QVBoxLayout, QWidget,
)

EDGE_EPS = 1e-4


def read_norm(lbl: Path) -> list[tuple[int, float, float, float, float]]:
    """(sınıf, x1, y1, x2, y2) normalize kutular (0-1). Polygon ise kapsayan kutu."""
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
            xc, yc, w, h = v
            out.append((c, xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
        else:
            xs, ys = v[0::2], v[1::2]
            out.append((c, min(xs), min(ys), max(xs), max(ys)))
    return out


def write_norm(lbl: Path, rows) -> None:
    lines = []
    for c, x1, y1, x2, y2 in rows:
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        lines.append(f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {w:.6f} {h:.6f}")
    lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def clamp_rows(rows):
    return [(c, min(max(x1, 0.0), 1.0), min(max(y1, 0.0), 1.0),
             min(max(x2, 0.0), 1.0), min(max(y2, 0.0), 1.0)) for c, x1, y1, x2, y2 in rows]


def iou(a, b) -> float:
    """a, b = (x1, y1, x2, y2). Ölçekten bağımsız."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def overlaps(rows, thr: float) -> list[tuple[int, int]]:
    """rows: (cls, x1, y1, x2, y2). Aynı sınıfta IoU > thr olan indeks çiftleri."""
    pairs = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if rows[i][0] == rows[j][0] and iou(rows[i][1:], rows[j][1:]) > thr:
                pairs.append((i, j))
    return pairs


def merge_overlaps(rows, thr: float):
    """Çakışan aynı sınıf kutularını birleşim kutusuyla tek kutuya indirir."""
    rows = list(rows)
    again = True
    while again:
        again = False
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if a[0] == b[0] and iou(a[1:], b[1:]) > thr:
                    rows[i] = (a[0], min(a[1], b[1]), min(a[2], b[2]),
                               max(a[3], b[3]), max(a[4], b[4]))
                    del rows[j]
                    again = True
                    break
            if again:
                break
    return rows


def scan(pairs, names, iou_thr: float, min_frac: float, max_frac: float):
    """pairs: (img, lbl). Döner: (img, açıklama) listesi."""
    def nm(c):
        return names[c] if 0 <= c < len(names) else str(c)

    issues = []
    for img, lbl in pairs:
        rows = read_norm(lbl)
        for c, x1, y1, x2, y2 in rows:
            if min(x1, y1) < -EDGE_EPS or max(x2, y2) > 1 + EDGE_EPS:
                issues.append((img, f"kenar taşması: {nm(c)}"))
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if area < min_frac:
                issues.append((img, f"çok küçük ({area * 100:.3f}%): {nm(c)}"))
            elif area > max_frac:
                issues.append((img, f"çok büyük ({area * 100:.1f}%): {nm(c)}"))
        for i, j in overlaps(rows, iou_thr):
            v = iou(rows[i][1:], rows[j][1:])
            issues.append((img, f"çakışma IoU={v:.2f}: {nm(rows[i][0])}"))
    return issues


def find_duplicates(paths) -> list[list[Path]]:
    by: dict[str, list[Path]] = {}
    for p in paths:
        h = hashlib.md5(p.read_bytes()).hexdigest()
        by.setdefault(h, []).append(p)
    return [v for v in by.values() if len(v) > 1]


def export_zip(pairs, root: Path, dest: Path, extra) -> int:
    n = 0
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for img, lbl in pairs:
            z.write(img, arcname=img.relative_to(root).as_posix())
            z.write(lbl, arcname=lbl.relative_to(root).as_posix())
            n += 1
        for f in extra:
            z.write(f, arcname=f.relative_to(root).as_posix())
    return n


class ListDialog(QDialog):
    """rows: (metin, veri). Çift tıklanınca on_pick(veri) çağrılır."""

    def __init__(self, parent, title: str, rows, on_pick=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(720, 480)
        self.on_pick = on_pick
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"{len(rows)} kayıt. Çift tıklayınca görsele gider."))
        self.list = QListWidget()
        for text, data in rows:
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, data)
            self.list.addItem(it)
        self.list.itemDoubleClicked.connect(self._pick)
        lay.addWidget(self.list)
        close = QPushButton("Kapat")
        close.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(close)
        lay.addLayout(row)

    def _pick(self, it):
        data = it.data(Qt.UserRole)
        if self.on_pick and data is not None:
            self.on_pick(data)


class ClassChart(QWidget):
    """rows: (ad, sayı, QColor) listesi için yatay çubuk grafik."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self.setMinimumHeight(120)

    def set_data(self, rows):
        self.rows = rows
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), self.palette().base().color())
        if not self.rows:
            p.setPen(self.palette().text().color())
            p.drawText(self.rect(), Qt.AlignCenter, "Veri yok")
            p.end()
            return
        mx = max(c for _, c, _ in self.rows) or 1
        fm = p.fontMetrics()
        labw = min(160, max(fm.horizontalAdvance(n) for n, _, _ in self.rows) + 8)
        rowh = max(18, min(28, (self.height() - 8) // max(1, len(self.rows))))
        y = 4
        for name, cnt, col in self.rows:
            p.setPen(self.palette().text().color())
            p.drawText(QRectF(4, y, labw, rowh), Qt.AlignVCenter | Qt.AlignLeft, name)
            avail = max(10, self.width() - labw - 70)
            bw = avail * cnt / mx
            p.fillRect(QRectF(labw + 8, y + 4, bw, rowh - 8), col)
            p.setPen(self.palette().text().color())
            p.drawText(QRectF(labw + 12 + bw, y, 60, rowh), Qt.AlignVCenter, str(cnt))
            y += rowh
        p.end()


def apply_theme(app, dark: bool) -> None:
    app.setStyle("Fusion")
    if not dark:
        app.setPalette(app.style().standardPalette())
        return
    pal = QPalette()
    colors = {
        QPalette.Window: QColor(45, 45, 48),
        QPalette.WindowText: QColor(230, 230, 230),
        QPalette.Base: QColor(30, 30, 32),
        QPalette.AlternateBase: QColor(40, 40, 44),
        QPalette.Text: QColor(230, 230, 230),
        QPalette.Button: QColor(55, 55, 60),
        QPalette.ButtonText: QColor(230, 230, 230),
        QPalette.ToolTipBase: QColor(30, 30, 32),
        QPalette.ToolTipText: QColor(230, 230, 230),
        QPalette.Highlight: QColor(42, 130, 218),
        QPalette.HighlightedText: QColor(255, 255, 255),
    }
    for role, col in colors.items():
        pal.setColor(role, col)
    app.setPalette(pal)