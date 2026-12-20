#!/usr/bin/env python3
"""ARES - YOLO için manuel etiketleme aracı (PySide6)."""
import sys
import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QDockWidget, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
    QListWidget, QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
CFG_PATH = APP_DIR / "ares_config.json"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TRASH = "_silinen"
HANDLE_R = 10


# ---------- Yardımcılar ----------
def load_cfg() -> dict:
    try:
        return json.loads(CFG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_cfg(cfg: dict) -> None:
    try:
        CFG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def read_names(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def color_for(cls: int) -> QColor:
    return QColor.fromHsv((cls * 67) % 360, 200, 255)


@dataclass
class Box:
    cls: int
    x1: float
    y1: float
    x2: float
    y2: float


def parse_label(path: Path, w: int, h: int) -> list[Box]:
    """YOLO satırlarını (bbox veya polygon) piksel kutularına çevirir."""
    out: list[Box] = []
    if w <= 0 or not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        try:
            c = int(float(p[0]))
            v = [float(x) for x in p[1:]]
        except ValueError:
            continue
        if len(v) == 4:
            xc, yc, bw, bh = v
            x1, x2 = (xc - bw / 2) * w, (xc + bw / 2) * w
            y1, y2 = (yc - bh / 2) * h, (yc + bh / 2) * h
        else:  # segmentasyon poligonu -> kapsayan kutu
            xs, ys = v[0::2], v[1::2]
            x1, x2 = min(xs) * w, max(xs) * w
            y1, y2 = min(ys) * h, max(ys) * h
        out.append(Box(c, x1, y1, x2, y2))
    return out


def write_label(path: Path, boxes: list[Box], w: int, h: int) -> None:
    lines = []
    for b in boxes:
        x1 = max(0.0, min(b.x1, b.x2)); x2 = min(float(w), max(b.x1, b.x2))
        y1 = max(0.0, min(b.y1, b.y2)); y2 = min(float(h), max(b.y1, b.y2))
        bw, bh = x2 - x1, y2 - y1
        if bw < 1 or bh < 1:
            continue
        lines.append(f"{b.cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ---------- Tuval ----------
class Canvas(QWidget):
    changed = Signal()        # kutular değişti (kaydet)
    edit_started = Signal()   # değişiklik başlıyor (geri al için anlık görüntü)
    selected = Signal(int)    # kullanıcı bir kutuya tıkladı

    def __init__(self, names: list[str]):
        super().__init__()
        self.names = names
        self.setMouseTracking(True)
        self.pixmap: QPixmap | None = None
        self.boxes: list[Box] = []
        self.sel = -1
        self.active_cls = 0
        self.scale = 1.0
        self.off = QPointF(0, 0)
        self.need_fit = False
        self.mode = None
        self.start = QPointF()
        self.start_off = QPointF()
        self.start_box: Box | None = None
        self.anchor = QPointF()
        self.draft: QRectF | None = None

    # --- görsel yönetimi ---
    def set_image(self, path: Path) -> bool:
        pm = QPixmap(str(path))
        if pm.isNull():
            self.pixmap = None
            return False
        self.pixmap = pm
        self.boxes = []
        self.sel = -1
        self.need_fit = True
        self.fit()
        return True

    def clear(self):
        self.pixmap = None
        self.boxes = []
        self.sel = -1
        self.update()

    def img_size(self) -> tuple[int, int]:
        return (self.pixmap.width(), self.pixmap.height()) if self.pixmap else (0, 0)

    def fit(self):
        if self.pixmap is None or self.width() < 10 or self.height() < 10:
            return
        iw, ih = self.img_size()
        self.scale = min(self.width() / iw, self.height() / ih)
        self.off = QPointF((self.width() - iw * self.scale) / 2, (self.height() - ih * self.scale) / 2)
        self.need_fit = False
        self.update()

    def set_selected(self, i: int):
        self.sel = i if 0 <= i < len(self.boxes) else -1
        self.update()

    def label_name(self, cls: int) -> str:
        return self.names[cls] if 0 <= cls < len(self.names) else str(cls)

    # --- koordinat dönüşümleri ---
    def to_img(self, p: QPointF) -> QPointF:
        return QPointF((p.x() - self.off.x()) / self.scale, (p.y() - self.off.y()) / self.scale)

    def rect_w(self, x1, y1, x2, y2) -> QRectF:
        s, o = self.scale, self.off
        return QRectF(QPointF(x1 * s + o.x(), y1 * s + o.y()),
                      QPointF(x2 * s + o.x(), y2 * s + o.y())).normalized()

    def clamp_img(self, p: QPointF) -> QPointF:
        iw, ih = self.img_size()
        return QPointF(min(max(p.x(), 0), iw), min(max(p.y(), 0), ih))

    @staticmethod
    def corners(r: QRectF):
        return [r.topLeft(), r.topRight(), r.bottomRight(), r.bottomLeft()]

    def hit_handle(self, wp: QPointF):
        if self.sel < 0:
            return None
        b = self.boxes[self.sel]
        for i, pt in enumerate(self.corners(self.rect_w(b.x1, b.y1, b.x2, b.y2))):
            if (pt - wp).manhattanLength() <= HANDLE_R:
                return i
        return None

    def hit_box(self, wp: QPointF) -> int:
        ip = self.to_img(wp)
        for i in reversed(range(len(self.boxes))):
            b = self.boxes[i]
            if b.x1 <= ip.x() <= b.x2 and b.y1 <= ip.y() <= b.y2:
                return i
        return -1

    # --- olaylar ---
    def fit_event(self):
        if self.need_fit:
            self.fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit_event()

    def wheelEvent(self, e):
        if self.pixmap is None:
            return
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        pos = e.position()
        ip = self.to_img(pos)
        self.scale = max(0.05, min(self.scale * f, 50))
        self.off = QPointF(pos.x() - ip.x() * self.scale, pos.y() - ip.y() * self.scale)
        self.update()

    def mousePressEvent(self, e):
        if self.pixmap is None:
            return
        wp = e.position()
        if e.button() == Qt.MiddleButton or (e.button() == Qt.RightButton and self.hit_box(wp) < 0):
            self.mode = "pan"; self.start = wp; self.start_off = QPointF(self.off)
            return
        if e.button() == Qt.RightButton:
            i = self.hit_box(wp)
            if i >= 0:
                self.edit_started.emit()
                del self.boxes[i]
                self.sel = -1
                self.selected.emit(-1)
                self.changed.emit()
            return
        if e.button() != Qt.LeftButton:
            return

        h = self.hit_handle(wp)
        if h is not None:
            self.edit_started.emit()
            b = self.boxes[self.sel]
            ax = b.x2 if h in (0, 3) else b.x1
            ay = b.y2 if h in (0, 1) else b.y1
            self.anchor = QPointF(ax, ay)
            self.mode = "resize"
            return

        i = self.hit_box(wp)
        if i >= 0:
            if i != self.sel:
                self.sel = i
                self.selected.emit(i)
            self.edit_started.emit()
            self.mode = "move"
            self.start = self.to_img(wp)
            self.start_box = replace(self.boxes[i])
            self.update()
            return

        # boş alan -> yeni kutu çiz
        self.sel = -1
        self.selected.emit(-1)
        self.mode = "draw"
        self.start = self.clamp_img(self.to_img(wp))
        self.draft = QRectF(self.start, self.start)
        self.update()

    def mouseMoveEvent(self, e):
        wp = e.position()
        if self.mode == "pan":
            self.off = self.start_off + (wp - self.start)
            self.update()
            return
        if self.mode == "draw":
            self.draft = QRectF(self.start, self.clamp_img(self.to_img(wp))).normalized()
            self.update()
            return
        if self.mode == "move":
            s = self.start_box
            ip = self.to_img(wp)
            dx, dy = ip.x() - self.start.x(), ip.y() - self.start.y()
            iw, ih = self.img_size()
            w, h = s.x2 - s.x1, s.y2 - s.y1
            x1 = min(max(s.x1 + dx, 0), iw - w)
            y1 = min(max(s.y1 + dy, 0), ih - h)
            b = self.boxes[self.sel]
            b.x1, b.y1, b.x2, b.y2 = x1, y1, x1 + w, y1 + h
            self.update()
            return
        if self.mode == "resize":
            ip = self.clamp_img(self.to_img(wp))
            b = self.boxes[self.sel]
            b.x1, b.x2 = sorted((self.anchor.x(), ip.x()))
            b.y1, b.y2 = sorted((self.anchor.y(), ip.y()))
            self.update()
            return

        # imleç şekli
        if self.pixmap is None:
            return
        h = self.hit_handle(wp)
        if h is not None:
            self.setCursor(Qt.SizeFDiagCursor if h in (0, 2) else Qt.SizeBDiagCursor)
        elif self.hit_box(wp) >= 0:
            self.setCursor(Qt.SizeAllCursor)
        else:
            self.setCursor(Qt.CrossCursor)

    def mouseReleaseEvent(self, e):
        if self.mode == "draw" and self.draft is not None:
            r = self.draft
            if self.names and r.width() >= 3 and r.height() >= 3:
                self.edit_started.emit()
                self.boxes.append(Box(self.active_cls, r.left(), r.top(), r.right(), r.bottom()))
                self.sel = len(self.boxes) - 1
                self.selected.emit(self.sel)
                self.changed.emit()
        elif self.mode in ("move", "resize") and 0 <= self.sel < len(self.boxes):
            b = self.boxes[self.sel]
            if b.x2 - b.x1 < 2 or b.y2 - b.y1 < 2:
                del self.boxes[self.sel]
                self.sel = -1
                self.selected.emit(-1)
            self.changed.emit()
        self.mode = None
        self.draft = None
        self.update()

    # --- çizim ---
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(28, 28, 30))
        if self.pixmap is None:
            p.setPen(QColor(180, 180, 180))
            p.drawText(self.rect(), Qt.AlignCenter, "Ctrl+O ile görsel klasörü açın")
            p.end()
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        iw, ih = self.img_size()
        p.drawPixmap(QRectF(self.off.x(), self.off.y(), iw * self.scale, ih * self.scale),
                     self.pixmap, QRectF(0, 0, iw, ih))

        for i, b in enumerate(self.boxes):
            col = color_for(b.cls)
            r = self.rect_w(b.x1, b.y1, b.x2, b.y2)
            if i == self.sel:
                fill = QColor(col); fill.setAlpha(45)
                p.fillRect(r, fill)
            p.setPen(QPen(col, 3 if i == self.sel else 2))
            p.setBrush(Qt.NoBrush)
            p.drawRect(r)

            name = self.label_name(b.cls)
            tag = QRectF(r.left(), r.top() - 18, p.fontMetrics().horizontalAdvance(name) + 8, 18)
            p.fillRect(tag, col)
            p.setPen(QColor(0, 0, 0))
            p.drawText(tag.adjusted(4, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, name)

            if i == self.sel:
                p.setPen(QPen(QColor(255, 255, 255), 1))
                p.setBrush(col)
                for pt in self.corners(r):
                    p.drawRect(QRectF(pt.x() - 4, pt.y() - 4, 8, 8))
                p.setBrush(Qt.NoBrush)

        if self.draft is not None:
            r = self.rect_w(self.draft.left(), self.draft.top(), self.draft.right(), self.draft.bottom())
            p.setPen(QPen(color_for(self.active_cls), 2, Qt.DashLine))
            p.drawRect(r)

        if not self.names:
            p.setPen(QColor(255, 200, 80))
            p.drawText(12, 24, "Önce sol/sağ panelden sınıf ekleyin")
        p.end()


# ---------- Ana pencere ----------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ARES – YOLO Etiketleyici")
        self.resize(1450, 880)
        self.cfg = load_cfg()
        self.img_dir: Path | None = None
        self.lbl_dir: Path | None = None
        self.cls_path: Path | None = None
        self.images: list[Path] = []
        self.idx = -1
        self.names: list[str] = []
        self.undo_stack: list[list[Box]] = []
        self.model = None

        self.canvas = Canvas(self.names)
        self.setCentralWidget(self.canvas)
        self.canvas.changed.connect(self.on_changed)
        self.canvas.edit_started.connect(self.push_undo)
        self.canvas.selected.connect(self.select_box)

        self.img_list = QListWidget()
        self.img_list.currentRowChanged.connect(self.goto)
        left = QDockWidget("Görseller")
        left.setWidget(self.img_list)
        self.addDockWidget(Qt.LeftDockWidgetArea, left)

        self.cls_list = QListWidget()
        self.cls_list.currentRowChanged.connect(self.apply_class)
        self.box_list = QListWidget()
        self.box_list.currentRowChanged.connect(self.on_box_list)

        rw = QWidget()
        v = QVBoxLayout(rw)
        v.addWidget(QLabel("Sınıflar (tık: aktif sınıf / seçili kutuya uygula)"))
        v.addWidget(self.cls_list)
        r1 = QHBoxLayout()
        b_add = QPushButton("Ekle"); b_ren = QPushButton("Yeniden adlandır")
        r1.addWidget(b_add); r1.addWidget(b_ren)
        v.addLayout(r1)
        v.addWidget(QLabel("Kutular"))
        v.addWidget(self.box_list)
        r2 = QHBoxLayout()
        b_del = QPushButton("Seçiliyi sil"); b_clr = QPushButton("Tümünü sil")
        r2.addWidget(b_del); r2.addWidget(b_clr)
        v.addLayout(r2)
        b_add.clicked.connect(self.add_class)
        b_ren.clicked.connect(self.rename_class)
        b_del.clicked.connect(self.delete_selected)
        b_clr.clicked.connect(self.clear_boxes)
        right = QDockWidget("Etiketler")
        right.setWidget(rw)
        self.addDockWidget(Qt.RightDockWidgetArea, right)

        self.build_menu()
        self.lbl_info = QLabel()
        self.statusBar().addPermanentWidget(self.lbl_info)
        self.statusBar().showMessage("Hazır")

        last = self.cfg.get("last")
        if last and Path(last).is_dir():
            self.set_images_dir(Path(last))

    # ----- menü & kısayollar -----
    def _act(self, menu, text, slot, keys=None):
        a = QAction(text, self)
        if keys:
            seqs = keys if isinstance(keys, list) else [keys]
            a.setShortcuts([QKeySequence(k) for k in seqs])
        a.triggered.connect(lambda *_: slot())
        self.addAction(a)
        menu.addAction(a)
        return a

    def build_menu(self):
        mb = self.menuBar()
        f = mb.addMenu("Dosya")
        self._act(f, "Görsel klasörü aç", self.open_folder, "Ctrl+O")
        self._act(f, "Etiket klasörünü seç", self.pick_labels_dir)
        self._act(f, "classes.txt yükle", self.load_classes_file)
        self._act(f, "Kaydet", self.save_current, "Ctrl+S")
        f.addSeparator()
        self._act(f, "Çıkış", self.close, "Ctrl+Q")

        e = mb.addMenu("Düzenle")
        self._act(e, "Geri al", self.undo, "Ctrl+Z")
        self._act(e, "Seçili kutuyu sil", self.delete_selected, ["Delete", "Backspace"])
        self._act(e, "Bu görseldeki tüm kutuları sil", self.clear_boxes)
        self._act(e, "Bu görselin etiket dosyasını sil", self.delete_label_file)
        e.addSeparator()
        self._act(e, "Görseli sil (_silinen klasörüne taşı)", self.delete_image, "Ctrl+Shift+Delete")
        self._act(e, "Seçimi kaldır", lambda: self.select_box(-1), "Escape")

        g = mb.addMenu("Gezinme")
        self._act(g, "Önceki görsel", lambda: self.goto(self.idx - 1), ["A", "Left"])
        self._act(g, "Sonraki görsel", lambda: self.goto(self.idx + 1), ["D", "Right"])
        self._act(g, "Sonraki etiketsiz görsel", self.next_unlabeled, "N")

        s = mb.addMenu("Sınıf kısayolları")
        for n in range(1, 10):
            self._act(s, f"Sınıf {n}", lambda n=n: self.apply_class(n - 1), str(n))

        t = mb.addMenu("Araçlar")
        self._act(t, "YOLO modeli seç (.pt)", self.pick_model)
        self._act(t, "Bu görseli otomatik etiketle", self.auto_label_current, "Ctrl+L")
        self._act(t, "Etiketsizleri toplu otomatik etiketle", self.auto_label_all)

    # ----- klasör & görsel -----
    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Görsel klasörü", self.cfg.get("last", str(APP_DIR)))
        if d:
            self.set_images_dir(Path(d))

    def set_images_dir(self, d: Path):
        self.img_dir = d
        self.lbl_dir = d.parent / "labels" if d.name.lower() == "images" else d / "labels"
        self.images = sorted((p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT),
                             key=lambda p: p.name.lower())
        root = self.lbl_dir.parent
        self.cls_path = root / "classes.txt"
        if not self.cls_path.exists() and (d / "classes.txt").exists():
            self.cls_path = d / "classes.txt"
        self.names[:] = read_names(self.cls_path)
        self.cfg["last"] = str(d)
        save_cfg(self.cfg)
        self.idx = -1
        self.refresh_img_list()
        self.refresh_classes()
        if self.images:
            self.goto(0)
        else:
            self.canvas.clear()
            self.refresh_boxes()
            self.update_status()
            self.statusBar().showMessage("Bu klasörde görsel yok", 4000)

    def pick_labels_dir(self):
        if self.img_dir is None:
            return
        d = QFileDialog.getExistingDirectory(self, "Etiket klasörü", str(self.lbl_dir))
        if d:
            self.lbl_dir = Path(d)
            self.refresh_img_list()
            if self.idx >= 0:
                self.goto(self.idx)

    def label_path(self, img: Path) -> Path:
        return self.lbl_dir / (img.stem + ".txt")

    def status_text(self, img: Path) -> str:
        lp = self.label_path(img)
        if not lp.exists():
            return "·  "
        return "✓  " if lp.read_text(encoding="utf-8", errors="ignore").strip() else "∅  "

    def refresh_img_list(self):
        self.img_list.blockSignals(True)
        self.img_list.clear()
        for p in self.images:
            self.img_list.addItem(self.status_text(p) + p.name)
        if self.idx >= 0:
            self.img_list.setCurrentRow(self.idx)
        self.img_list.blockSignals(False)
        self.update_status()

    def refresh_item(self, i: int):
        it = self.img_list.item(i)
        if it:
            it.setText(self.status_text(self.images[i]) + self.images[i].name)
        self.update_status()

    def goto(self, i: int):
        if not (0 <= i < len(self.images)):
            return
        img = self.images[i]
        self.idx = i
        if not self.canvas.set_image(img):
            self.statusBar().showMessage(f"Görsel açılamadı: {img.name}", 4000)
            return
        w, h = self.canvas.img_size()
        self.canvas.boxes[:] = parse_label(self.label_path(img), w, h)
        self.canvas.sel = -1
        self.undo_stack.clear()
        self.img_list.blockSignals(True)
        self.img_list.setCurrentRow(i)
        self.img_list.blockSignals(False)
        self.refresh_boxes()
        self.update_status()
        self.statusBar().showMessage(img.name, 3000)

    def next_unlabeled(self):
        for i in range(self.idx + 1, len(self.images)):
            if not self.label_path(self.images[i]).exists():
                self.goto(i)
                return
        self.statusBar().showMessage("Sonraki etiketsiz görsel yok", 3000)

    def delete_image(self):
        if self.idx < 0:
            return
        img = self.images[self.idx]
        if QMessageBox.question(self, "Görseli sil",
                                f"{img.name} '{TRASH}' klasörüne taşınsın mı? Etiketi de taşınır.") != QMessageBox.Yes:
            return
        trash = self.img_dir / TRASH
        trash.mkdir(exist_ok=True)
        shutil.move(str(img), str(trash / img.name))
        lp = self.label_path(img)
        if lp.exists():
            lt = self.lbl_dir / TRASH
            lt.mkdir(parents=True, exist_ok=True)
            shutil.move(str(lp), str(lt / lp.name))
        idx = self.idx
        self.idx = -1  # kaydetmeyi engelle
        del self.images[idx]
        self.refresh_img_list()
        if self.images:
            self.goto(min(idx, len(self.images) - 1))
        else:
            self.canvas.clear()
            self.refresh_boxes()
            self.update_status()

    # ----- kaydetme & kutular -----
    def on_changed(self):
        self.save_current()
        self.refresh_boxes()
        self.canvas.update()

    def save_current(self):
        if self.idx < 0:
            return
        img = self.images[self.idx]
        w, h = self.canvas.img_size()
        write_label(self.label_path(img), self.canvas.boxes, w, h)
        self.refresh_item(self.idx)

    def push_undo(self):
        snap = [replace(b) for b in self.canvas.boxes]
        if self.undo_stack and self.undo_stack[-1] == snap:
            return
        self.undo_stack.append(snap)
        del self.undo_stack[:-200]

    def undo(self):
        if not self.undo_stack or self.idx < 0:
            return
        self.canvas.boxes[:] = self.undo_stack.pop()
        self.canvas.sel = -1
        self.on_changed()

    def select_box(self, i: int):
        self.canvas.set_selected(i)
        if 0 <= i < len(self.canvas.boxes):
            self.canvas.active_cls = self.canvas.boxes[i].cls
        self.refresh_boxes()
        self.sync_class_list()
        self.canvas.update()

    def on_box_list(self, row: int):
        if row != self.canvas.sel:
            self.select_box(row)

    def refresh_boxes(self):
        self.box_list.blockSignals(True)
        self.box_list.clear()
        for i, b in enumerate(self.canvas.boxes):
            self.box_list.addItem(f"{i + 1}. {self.canvas.label_name(b.cls)}")
        self.box_list.setCurrentRow(self.canvas.sel)
        self.box_list.blockSignals(False)
        self.update_status()

    def delete_selected(self):
        i = self.canvas.sel
        if i < 0 or self.idx < 0:
            return
        self.push_undo()
        del self.canvas.boxes[i]
        self.canvas.sel = -1
        self.on_changed()

    def clear_boxes(self):
        if self.idx < 0 or not self.canvas.boxes:
            return
        if QMessageBox.question(self, "Onay", "Bu görseldeki tüm kutular silinsin mi?") != QMessageBox.Yes:
            return
        self.push_undo()
        self.canvas.boxes.clear()
        self.canvas.sel = -1
        self.on_changed()

    def delete_label_file(self):
        if self.idx < 0:
            return
        lp = self.label_path(self.images[self.idx])
        if not lp.exists():
            return
        if QMessageBox.question(self, "Onay", "Bu görselin etiket dosyası silinsin mi? (Geri al ile geri gelir)") != QMessageBox.Yes:
            return
        lp.unlink()
        self.push_undo()
        self.canvas.boxes.clear()
        self.canvas.sel = -1
        self.refresh_boxes()
        self.refresh_item(self.idx)
        self.canvas.update()

    # ----- sınıflar -----
    def class_name_safe(self, cls: int) -> str:
        return self.names[cls] if 0 <= cls < len(self.names) else str(cls)

    def refresh_classes(self):
        self.cls_list.blockSignals(True)
        self.cls_list.clear()
        for i, n in enumerate(self.names):
            self.cls_list.addItem(f"[{i + 1}] {n}")
        self.cls_list.blockSignals(False)
        self.sync_class_list()

    def sync_class_list(self):
        self.cls_list.blockSignals(True)
        if 0 <= self.canvas.active_cls < self.cls_list.count():
            self.cls_list.setCurrentRow(self.canvas.active_cls)
        self.cls_list.blockSignals(False)
        self.update_status()

    def apply_class(self, n: int):
        if not (0 <= n < len(self.names)):
            return
        self.canvas.active_cls = n
        i = self.canvas.sel
        if 0 <= i < len(self.canvas.boxes) and self.canvas.boxes[i].cls != n:
            self.push_undo()
            self.canvas.boxes[i].cls = n
            self.on_changed()
        self.sync_class_list()
        self.canvas.update()

    def add_class(self):
        name, ok = QInputDialog.getText(self, "Sınıf ekle", "Sınıf adı:")
        name = name.strip()
        if not ok or not name:
            return
        if name in self.names:
            QMessageBox.information(self, "Bilgi", "Bu sınıf zaten var.")
            return
        self.names.append(name)
        self.save_classes()
        self.refresh_classes()
        self.canvas.update()

    def rename_class(self):
        r = self.cls_list.currentRow()
        if r < 0:
            return
        name, ok = QInputDialog.getText(self, "Yeniden adlandır", "Yeni ad:", text=self.names[r])
        if ok and name.strip():
            self.names[r] = name.strip()
            self.save_classes()
            self.refresh_classes()
            self.canvas.update()

    def save_classes(self):
        if self.cls_path is None:
            return
        self.cls_path.parent.mkdir(parents=True, exist_ok=True)
        self.cls_path.write_text("\n".join(self.names) + ("\n" if self.names else ""), encoding="utf-8")

    def load_classes_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "classes.txt seç", "", "Metin (*.txt)")
        if not p:
            return
        self.names[:] = read_names(Path(p))
        self.save_classes()
        self.refresh_classes()
        self.canvas.update()

    # ----- otomatik etiketleme (YOLO .pt) -----
    def load_model(self) -> bool:
        if self.model is not None:
            return True
        try:
            from ultralytics import YOLO
        except ImportError:
            QMessageBox.warning(self, "Eksik paket", "Otomatik etiketleme için: pip install ultralytics")
            return False
        path = self.cfg.get("model")
        if not path or not Path(path).exists():
            p, _ = QFileDialog.getOpenFileName(self, "YOLO11s .pt modeli seç", "", "PyTorch (*.pt)")
            if not p:
                return False
            path = p
            self.cfg["model"] = p
            save_cfg(self.cfg)
        self.statusBar().showMessage("Model yükleniyor...")
        QApplication.processEvents()
        self.model = YOLO(path)
        return True

    def pick_model(self):
        self.cfg.pop("model", None)
        self.model = None
        if self.load_model():
            QMessageBox.information(self, "Model", "Model yüklendi.")

    def ask_conf(self) -> float | None:
        v, ok = QInputDialog.getDouble(self, "Güven eşiği", "conf:",
                                       float(self.cfg.get("conf", 0.25)), 0.01, 0.99, 2)
        if not ok:
            return None
        self.cfg["conf"] = v
        save_cfg(self.cfg)
        return v

    def predict(self, img: Path, conf: float):
        import cv2
        import numpy as np
        arr = cv2.imdecode(np.fromfile(str(img), dtype=np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            return None
        h, w = arr.shape[:2]
        res = self.model.predict(arr, conf=conf, verbose=False)[0]
        out = []
        for xyxy, c in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist()):
            name = self.model.names[int(c)]
            out.append(Box(self.class_id_for(name), *xyxy))
        return out, w, h

    def class_id_for(self, name: str) -> int:
        if name in self.names:
            return self.names.index(name)
        self.names.append(name)
        self.save_classes()
        return len(self.names) - 1

    def auto_label_current(self):
        if self.idx < 0 or not self.load_model():
            return
        conf = self.ask_conf()
        if conf is None:
            return
        r = self.predict(self.images[self.idx], conf)
        if r is None:
            return
        boxes, _, _ = r
        self.push_undo()
        self.canvas.boxes.extend(boxes)
        self.refresh_classes()
        self.on_changed()

    def auto_label_all(self):
        if not self.images or not self.load_model():
            return
        conf = self.ask_conf()
        if conf is None:
            return
        todo = [i for i, p in enumerate(self.images) if not self.label_path(p).exists()]
        if not todo:
            QMessageBox.information(self, "Bilgi", "Etiketsiz görsel yok.")
            return
        if QMessageBox.question(self, "Toplu etiketleme",
                                f"{len(todo)} etiketsiz görsel otomatik etiketlensin mi?\n"
                                "Mevcut etiketlere dokunulmaz.") != QMessageBox.Yes:
            return
        done = 0
        for n, i in enumerate(todo, 1):
            self.statusBar().showMessage(f"Otomatik etiketleniyor {n}/{len(todo)}")
            QApplication.processEvents()
            r = self.predict(self.images[i], conf)
            if r is None:
                continue
            boxes, w, h = r
            write_label(self.label_path(self.images[i]), boxes, w, h)
            done += 1
        self.refresh_classes()
        self.refresh_img_list()
        if self.idx >= 0:
            self.goto(self.idx)
        self.statusBar().showMessage(f"{done} görsel etiketlendi", 6000)

    # ----- durum çubuğu -----
    def update_status(self):
        done = sum(1 for p in self.images if self.label_path(p).exists()) if self.lbl_dir else 0
        cur = f"{self.idx + 1}/{len(self.images)}" if self.idx >= 0 else "-"
        cls = self.class_name_safe(self.canvas.active_cls) if self.names else "-"
        self.lbl_info.setText(
            f"Görsel {cur}  |  Kutu: {len(self.canvas.boxes)}  |  Aktif sınıf: {cls}  |  "
            f"İşlenen: {done}/{len(self.images)}"
        )


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()