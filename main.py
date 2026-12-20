#!/usr/bin/env python3
"""ARES - YOLO manuel etiketleme aracı (PySide6)."""
import json
import random
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QAction, QColor, QImageReader, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDockWidget, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
    QListWidget, QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from dataset import StatsDialog, load_dataset, read_yolo, save_names
from tools import (
    ClassChart, ListDialog, apply_theme, clamp_rows, export_zip, find_duplicates,
    merge_overlaps, read_norm, scan, write_norm,
)

APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
CFG_PATH = APP_DIR / "ares_config.json"
TRASH = "_silinen"
HANDLE_R = 10
MAX_RECENT_DS = 10
MAX_RECENT_EDITS = 30

HELP_TEXT = """Gezinme
  A / ←        önceki görsel
  D / →        sonraki görsel
  N            sonraki etiketsiz görsel
  Ctrl+G       görsel numarasına git
  Ctrl+F       ada göre bul
  Ctrl+E       son düzenlenen görseller

Çizim
  Sol sürükle (boş alan)   yeni kutu
  Kutu içi sürükle         taşı
  Köşe sürükle             boyutlandır
  Sağ tık (kutu üstünde)   sil
  Sağ / orta sürükle       kaydır
  Tekerlek                 yakınlaştır
  1-9                      aktif sınıf (seçili kutuya uygulanır)
  H                        etiket yazılarını gizle / göster
  F                        görseli sığdır

Kutu düzenleme
  Ctrl+D                   seçili kutuyu çoğalt
  Delete / Backspace       seçili kutuyu sil
  Ctrl+Z                   geri al
  Alt+ok                   1 px kaydır
  Alt+Shift+ok             10 px kaydır
  Ctrl+Shift+C / V         kutuları kopyala / yapıştır
  Ctrl+Shift+P             önceki görselin kutularını yapıştır
  Escape                   seçimi kaldır

Dataset
  Ctrl+O   aç        Ctrl+I   istatistik     Ctrl+M   bölüme taşı
  Ctrl+R   yeniden adlandır    Ctrl+K   kalite taraması
  Ctrl+L   bu görseli otomatik etiketle      F5   yenile
"""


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
        else:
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
    changed = Signal()
    edit_started = Signal()
    selected = Signal(int)
    drawn = Signal()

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
        self.show_labels = True
        self.mode = None
        self.start = QPointF()
        self.start_off = QPointF()
        self.start_box: Box | None = None
        self.anchor = QPointF()
        self.draft: QRectF | None = None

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

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.need_fit:
            self.fit()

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
                self.drawn.emit()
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

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(28, 28, 30))
        if self.pixmap is None:
            p.setPen(QColor(180, 180, 180))
            p.drawText(self.rect(), Qt.AlignCenter, "Ctrl+O ile dataset klasörünü açın")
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

            if self.show_labels:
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
            p.drawText(12, 24, "Önce sağ panelden sınıf ekleyin")
        p.end()


# ---------- Ana pencere ----------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ARES – YOLO Etiketleyici")
        self.resize(1450, 880)
        self.cfg = load_cfg()
        self.ds = None
        self.all_imgs: list[Path] = []
        self.images: list[Path] = []
        self.lbl_map: dict[Path, Path] = {}
        self.splits: dict[Path, str] = {}
        self.counts: dict[Path, Counter] = {}
        self.idx = -1
        self.names: list[str] = []
        self.undo_stack: list[list[Box]] = []
        self.clip: list[Box] = []
        self.clip_size = (0, 0)
        self.model = None

        self.canvas = Canvas(self.names)
        self.setCentralWidget(self.canvas)
        self.canvas.changed.connect(self.on_changed)
        self.canvas.edit_started.connect(self.push_undo)
        self.canvas.selected.connect(self.select_box)
        self.canvas.drawn.connect(self.on_drawn)

        self.filter_box = QComboBox()
        self.filter_box.currentIndexChanged.connect(lambda *_: self.apply_filter())
        self.img_list = QListWidget()
        self.img_list.currentRowChanged.connect(self.goto)
        lw = QWidget()
        lv = QVBoxLayout(lw)
        lv.addWidget(QLabel("Filtre"))
        lv.addWidget(self.filter_box)
        lv.addWidget(self.img_list)
        left = QDockWidget("Görseller")
        left.setWidget(lw)
        self.addDockWidget(Qt.LeftDockWidgetArea, left)

        self.cls_list = QListWidget()
        self.cls_list.currentRowChanged.connect(self.apply_class)
        self.box_list = QListWidget()
        self.box_list.currentRowChanged.connect(self.on_box_list)

        rw = QWidget()
        v = QVBoxLayout(rw)
        v.addWidget(QLabel("Sınıflar (sayı = toplam kutu)"))
        v.addWidget(self.cls_list)
        r1 = QHBoxLayout()
        b_add = QPushButton("Ekle")
        b_ren = QPushButton("Yeniden adlandır")
        r1.addWidget(b_add); r1.addWidget(b_ren)
        v.addLayout(r1)
        v.addWidget(QLabel("Kutular"))
        v.addWidget(self.box_list)
        r2 = QHBoxLayout()
        b_del = QPushButton("Seçiliyi sil")
        b_clr = QPushButton("Tümünü sil")
        r2.addWidget(b_del); r2.addWidget(b_clr)
        v.addLayout(r2)
        b_add.clicked.connect(self.add_class)
        b_ren.clicked.connect(self.rename_class_dialog)
        b_del.clicked.connect(self.delete_selected)
        b_clr.clicked.connect(self.clear_boxes)
        right = QDockWidget("Etiketler")
        right.setWidget(rw)
        self.addDockWidget(Qt.RightDockWidgetArea, right)

        self.chart = ClassChart()
        chart_dock = QDockWidget("Sınıf dağılımı")
        chart_dock.setWidget(self.chart)
        self.addDockWidget(Qt.BottomDockWidgetArea, chart_dock)

        self.build_menu()
        self.lbl_info = QLabel()
        self.statusBar().addPermanentWidget(self.lbl_info)
        self.statusBar().showMessage("Hazır  (F1: kısayollar)")
        self.rebuild_class_menu()

        self.rebuild_filter()
        last = self.cfg.get("last")
        if last and Path(last).is_dir():
            self.set_dataset(Path(last))

    # ----- menü & kısayollar -----
    def _act(self, menu, text, slot, keys=None, checkable=False):
        a = QAction(text, self)
        if keys:
            seqs = keys if isinstance(keys, list) else [keys]
            a.setShortcuts([QKeySequence(k) for k in seqs])
        a.setCheckable(checkable)
        a.triggered.connect(lambda *_: slot())
        self.addAction(a)
        if menu is not None:
            menu.addAction(a)
        return a

    def build_menu(self):
        mb = self.menuBar()

        f = mb.addMenu("Dosya")
        self._act(f, "Dataset klasörünü aç", self.open_folder, "Ctrl+O")
        self.recent_menu = f.addMenu("Son açılan datasetler")
        self.recent_menu.aboutToShow.connect(self.fill_recent_menu)
        self._act(f, "Yenile (diskten yeniden oku)", self.reload_dataset, "F5")
        f.addSeparator()
        self._act(f, "Çıkış", self.close, "Ctrl+Q")

        e = mb.addMenu("Düzenle")
        self._act(e, "Geri al", self.undo, "Ctrl+Z")
        self._act(e, "Kutuları kopyala", self.copy_boxes, "Ctrl+Shift+C")
        self._act(e, "Kutuları yapıştır", self.paste_boxes, "Ctrl+Shift+V")
        self._act(e, "Önceki görselin kutularını yapıştır", self.paste_prev, "Ctrl+Shift+P")
        self._act(e, "Seçili kutuyu çoğalt", self.duplicate_selected, "Ctrl+D")
        self._act(e, "Seçili kutuyu sil", self.delete_selected, ["Delete", "Backspace"])
        self._act(e, "Bu görseldeki tüm kutuları sil", self.clear_boxes)
        e.addSeparator()
        self._act(e, "Görseli başka bölüme taşı", self.move_to_split, "Ctrl+M")
        self._act(e, "Görseli sil (_silinen klasörüne taşı)", self.delete_image, "Ctrl+Shift+Delete")
        self._act(e, "Seçimi kaldır", lambda: self.select_box(-1), "Escape")
        # Menüde görünmeyen, yalnızca kısayol olan kaydırmalar
        for keys, dx, dy in [("Alt+Left", -1, 0), ("Alt+Right", 1, 0), ("Alt+Up", 0, -1), ("Alt+Down", 0, 1),
                             ("Alt+Shift+Left", -10, 0), ("Alt+Shift+Right", 10, 0),
                             ("Alt+Shift+Up", 0, -10), ("Alt+Shift+Down", 0, 10)]:
            self._act(None, keys, lambda dx=dx, dy=dy: self.nudge(dx, dy), keys)

        g = mb.addMenu("Gezinme")
        self._act(g, "Önceki görsel", lambda: self.goto(self.idx - 1), ["A", "Left"])
        self._act(g, "Sonraki görsel", lambda: self.goto(self.idx + 1), ["D", "Right"])
        self._act(g, "Sonraki etiketsiz görsel", self.next_unlabeled, "N")
        self._act(g, "Sayfaya git (görsel numarası)", self.go_to_page, "Ctrl+G")
        self._act(g, "Ada göre bul", self.find_image, "Ctrl+F")
        self._act(g, "Son düzenlenen görseller", self.show_recent_edits, "Ctrl+E")

        gv = mb.addMenu("Görünüm")
        self._act(gv, "Etiket yazılarını gizle / göster", self.toggle_labels, "H")
        self._act(gv, "Görseli sığdır", lambda: self.canvas.fit(), "F")
        self._act(gv, "Koyu / açık tema", self.toggle_theme)

        s = mb.addMenu("Sınıf")
        self.apply_menu = s.addMenu("Aktif sınıf seç (1-9 kısayol)")
        s.addSeparator()
        self._act(s, "Seçili sınıfı yeniden adlandır", self.rename_class_dialog, "Ctrl+R")
        self._act(s, "Sınıfı başka sınıfa birleştir (tüm dataset)", self.merge_class)
        self._act(s, "Sınıfı tüm datasetten sil", self.delete_class)

        ds = mb.addMenu("Dataset")
        self._act(ds, "Rastgele bölme (bölümden bölüme oranla)", self.random_split)
        self._act(ds, "Görselleri toplu yeniden adlandır", self.bulk_rename)
        self._act(ds, "Yinelenen görselleri bul", self.show_duplicates)
        self._act(ds, "ZIP olarak dışa aktar (etiketli)", self.export_zip_dialog)
        self._act(ds, "İstatistikler", self.show_stats, "Ctrl+I")

        q = mb.addMenu("Kalite")
        self._act(q, "Kalite taraması (tüm dataset)", self.quality_scan, "Ctrl+K")
        self._act(q, "Bu görselde çakışan kutuları birleştir", self.merge_current)
        self._act(q, "Tam kopya kutuları temizle (tüm dataset)", self.dedupe_all)
        self._act(q, "Kenarları 0-1 sınırına kırp (tüm dataset)", self.fix_bounds_all)

        t = mb.addMenu("Araçlar")
        self.ask_cls_action = self._act(t, "Kutu çizince sınıf sor", self.toggle_ask_cls,
                                        checkable=True)
        self.ask_cls_action.setChecked(bool(self.cfg.get("ask_cls", False)))
        t.addSeparator()
        self._act(t, "YOLO modeli seç (.pt)", self.pick_model)
        self._act(t, "Bu görseli otomatik etiketle", self.auto_label_current, "Ctrl+L")
        self._act(t, "Etiketsizleri toplu otomatik etiketle", self.auto_label_all)

        h = mb.addMenu("Yardım")
        self._act(h, "Kısayollar", self.show_help, "F1")

    def show_help(self):
        QMessageBox.information(self, "Kısayollar", HELP_TEXT)

    def rebuild_class_menu(self):
        self.apply_menu.clear()
        if not self.names:
            a = QAction("(sınıf yok)", self.apply_menu)
            a.setEnabled(False)
            self.apply_menu.addAction(a)
            return
        for i, n in enumerate(self.names):
            a = QAction(f"{i + 1}. {n}", self.apply_menu)
            if i < 9:
                a.setShortcut(QKeySequence(str(i + 1)))
            a.triggered.connect(lambda _=False, k=i: self.apply_class(k))
            self.apply_menu.addAction(a)

    def fill_recent_menu(self):
        self.recent_menu.clear()
        paths = [p for p in self.cfg.get("recent", []) if Path(p).is_dir()]
        if not paths:
            a = QAction("(boş)", self); a.setEnabled(False); self.recent_menu.addAction(a)
            return
        for p in paths:
            a = QAction(p, self)
            a.triggered.connect(lambda _=False, p=p: self.set_dataset(Path(p)))
            self.recent_menu.addAction(a)

    def add_recent(self, root: Path):
        s = str(root)
        rec = [x for x in self.cfg.get("recent", []) if x != s]
        rec.insert(0, s)
        self.cfg["recent"] = rec[:MAX_RECENT_DS]

    def mark_edited(self, img: Path):
        s = str(img)
        rec = [x for x in self.cfg.get("recent_edits", []) if x != s]
        rec.insert(0, s)
        self.cfg["recent_edits"] = rec[:MAX_RECENT_EDITS]
        save_cfg(self.cfg)

    def toggle_theme(self):
        self.cfg["dark"] = not self.cfg.get("dark", False)
        save_cfg(self.cfg)
        apply_theme(QApplication.instance(), self.cfg["dark"])

    def toggle_ask_cls(self):
        self.cfg["ask_cls"] = self.ask_cls_action.isChecked()
        save_cfg(self.cfg)

    # ----- dataset yükleme -----
    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Dataset klasörü (data.yaml olan)",
                                             self.cfg.get("last", str(APP_DIR)))
        if d:
            self.set_dataset(Path(d))

    def reload_dataset(self):
        if self.ds is not None:
            self.set_dataset(self.ds.root)

    def set_dataset(self, root: Path):
        try:
            ds = load_dataset(root)
        except Exception as ex:
            QMessageBox.warning(self, "Hata", f"Dataset okunamadı:\n{ex}")
            return
        self.save_current()
        self.ds = ds
        self.all_imgs = [it.img for it in ds.items]
        self.lbl_map = {it.img: it.lbl for it in ds.items}
        self.splits = {it.img: it.split for it in ds.items}
        self.names[:] = ds.names
        self.cfg["last"] = str(root)
        self.add_recent(root)
        save_cfg(self.cfg)
        self.setWindowTitle(f"ARES – {root.name}")
        self.idx = -1
        self.undo_stack.clear()
        self.recount()
        self.rebuild_filter()
        k = self.filter_box.findData(self.cfg.get("filter", "all"))
        if k >= 0:
            self.filter_box.blockSignals(True)
            self.filter_box.setCurrentIndex(k)
            self.filter_box.blockSignals(False)
        self.refresh_classes()
        self.apply_filter()
        last_img = self.cfg.get("last_img")
        if last_img and Path(last_img) in self.lbl_map:
            self.open_image_path(Path(last_img))
        if not self.images:
            self.statusBar().showMessage("Görsel bulunamadı", 4000)

    def recount(self):
        self.counts = {p: Counter(r[0] for r in read_yolo(self.lbl_map[p])) for p in self.all_imgs}

    def label_path(self, img: Path) -> Path:
        return self.lbl_map[img]

    def reload_current(self):
        if 0 <= self.idx < len(self.images):
            img = self.images[self.idx]
            w, h = self.canvas.img_size()
            self.canvas.boxes[:] = parse_label(self.label_path(img), w, h)
            self.canvas.sel = -1
            self.undo_stack.clear()
            self.refresh_boxes()

    # ----- bölümler -----
    def split_names(self) -> list[str]:
        seen: list[str] = []
        for p in self.all_imgs:
            s = self.splits[p]
            if s not in seen:
                seen.append(s)
        return seen

    def split_dirs(self, split: str) -> tuple[Path, Path]:
        for p in self.all_imgs:
            if self.splits[p] == split:
                return p.parent, self.label_path(p).parent
        raise ValueError(split)

    def _move_item(self, img: Path, ch: str) -> Path | None:
        """Görsel + etiketini bölüm ch'ye taşır. Hedefte aynı isim varsa None döner."""
        img_dir, lbl_dir = self.split_dirs(ch)
        new_img = img_dir / img.name
        if new_img.exists():
            return None
        lp = self.label_path(img)
        new_lbl = lbl_dir / lp.name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(img), str(new_img))
        if lp.exists():
            shutil.move(str(lp), str(new_lbl))
        counts = self.counts.pop(img, Counter())
        self.all_imgs[self.all_imgs.index(img)] = new_img
        self.lbl_map.pop(img, None)
        self.lbl_map[new_img] = new_lbl
        self.splits.pop(img, None)
        self.splits[new_img] = ch
        self.counts[new_img] = counts
        return new_img

    # ----- filtre -----
    def rebuild_filter(self):
        prev = self.filter_box.currentData()
        self.filter_box.blockSignals(True)
        self.filter_box.clear()
        self.filter_box.addItem("Tümü", "all")
        self.filter_box.addItem("Etiketsiz", "unlabeled")
        self.filter_box.addItem("Boş (kutusuz)", "empty")
        for sp in self.split_names():
            n = sum(1 for p in self.all_imgs if self.splits[p] == sp)
            self.filter_box.addItem(f"Bölüm: {sp} ({n})", f"split:{sp}")
        for i, n in enumerate(self.names):
            self.filter_box.addItem(f"Sınıf: {n}", f"cls:{i}")
        k = self.filter_box.findData(prev)
        self.filter_box.setCurrentIndex(k if k >= 0 else 0)
        self.filter_box.blockSignals(False)

    def passes(self, img: Path, mode: str) -> bool:
        if mode == "all":
            return True
        if mode == "unlabeled":
            return not self.label_path(img).exists()
        if mode == "empty":
            return self.label_path(img).exists() and not self.counts.get(img)
        if mode.startswith("split:"):
            return self.splits.get(img) == mode[6:]
        if mode.startswith("cls:"):
            return self.counts.get(img, Counter()).get(int(mode[4:]), 0) > 0
        return True

    def apply_filter(self):
        self.save_current()
        cur = self.images[self.idx] if 0 <= self.idx < len(self.images) else None
        mode = self.filter_box.currentData() or "all"
        self.cfg["filter"] = mode
        save_cfg(self.cfg)
        self.images = [p for p in self.all_imgs if self.passes(p, mode)]
        if cur is not None and cur in self.images:
            self.idx = self.images.index(cur)
            self.refresh_img_list()
            self.update_status()
            return
        self.idx = -1
        self.refresh_img_list()
        if self.images:
            self.goto(0)
        else:
            self.canvas.clear()
            self.refresh_boxes()
            self.update_status()
            self.statusBar().showMessage("Bu filtrede görsel yok", 3000)

    def open_image_path(self, img: Path):
        if img not in self.all_imgs:
            return
        if img not in self.images:
            self.filter_box.blockSignals(True)
            self.filter_box.setCurrentIndex(0)
            self.filter_box.blockSignals(False)
            self.apply_filter()
        if img in self.images:
            self.goto(self.images.index(img))

    # ----- gezinme -----
    def go_to_page(self):
        n = len(self.images)
        if n == 0:
            return
        v, ok = QInputDialog.getInt(self, "Sayfaya git", f"Görsel numarası (1-{n}):",
                                    max(1, self.idx + 1), 1, n)
        if ok:
            self.goto(v - 1)

    def find_image(self):
        q, ok = QInputDialog.getText(self, "Ada göre bul", "Dosya adı içinde:")
        q = q.strip().lower()
        if not ok or not q:
            return
        hits = [p for p in self.all_imgs if q in p.name.lower()]
        if not hits:
            self.statusBar().showMessage("Eşleşen görsel yok", 3000)
            return
        self.statusBar().showMessage(f"{len(hits)} eşleşme, ilki açılıyor", 3000)
        self.open_image_path(hits[0])

    def show_recent_edits(self):
        items = [p for p in self.cfg.get("recent_edits", []) if Path(p) in self.lbl_map]
        if not items:
            self.statusBar().showMessage("Henüz düzenlenmiş görsel yok", 3000)
            return
        choice, ok = QInputDialog.getItem(self, "Son düzenlenen görseller", "Görsel:", items, 0, False)
        if ok:
            self.open_image_path(Path(choice))

    def toggle_labels(self):
        self.canvas.show_labels = not self.canvas.show_labels
        self.canvas.update()

    def next_unlabeled(self):
        for i in range(self.idx + 1, len(self.images)):
            if not self.label_path(self.images[i]).exists():
                self.goto(i)
                return
        self.statusBar().showMessage("Sonraki etiketsiz görsel yok", 3000)

    # ----- görsel listesi -----
    def status_text(self, img: Path) -> str:
        if not self.label_path(img).exists():
            return "·  "
        return "✓  " if self.counts.get(img) else "∅  "

    def item_text(self, i: int) -> str:
        img = self.images[i]
        return f"{self.status_text(img)}[{self.splits[img]}] {img.name}"

    def refresh_img_list(self):
        self.img_list.blockSignals(True)
        self.img_list.clear()
        for i in range(len(self.images)):
            self.img_list.addItem(self.item_text(i))
        if 0 <= self.idx < len(self.images):
            self.img_list.setCurrentRow(self.idx)
        self.img_list.blockSignals(False)
        self.update_status()

    def refresh_item(self, i: int):
        it = self.img_list.item(i)
        if it:
            it.setText(self.item_text(i))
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
        self.cfg["last_img"] = str(img)
        save_cfg(self.cfg)
        self.img_list.blockSignals(True)
        self.img_list.setCurrentRow(i)
        self.img_list.blockSignals(False)
        self.refresh_boxes()
        self.update_status()
        self.statusBar().showMessage(f"{img.name}  ({i + 1}/{len(self.images)})", 3000)

    # ----- dosya işlemleri -----
    def move_to_split(self):
        if self.idx < 0:
            return
        img = self.images[self.idx]
        cur = self.splits[img]
        targets = [s for s in self.split_names() if s != cur]
        if not targets:
            QMessageBox.information(self, "Bilgi", "Taşınacak başka bölüm yok.")
            return
        ch, ok = QInputDialog.getItem(self, "Bölüme taşı", f"Mevcut: {cur}. Hedef bölüm:",
                                      targets, 0, False)
        if not ok:
            return
        self.save_current()
        self.idx = -1
        new = self._move_item(img, ch)
        self.undo_stack.clear()
        self.rebuild_filter()
        self.apply_filter()
        if new is None:
            QMessageBox.warning(self, "Hata", f"Hedefte aynı isimde görsel var: {img.name}")
        else:
            self.statusBar().showMessage(f"{img.name} → {ch}", 4000)

    def random_split(self):
        if self.ds is None:
            return
        sps = self.split_names()
        if len(sps) < 2:
            QMessageBox.information(self, "Bilgi", "En az iki bölüm gerekli.")
            return
        src, ok = QInputDialog.getItem(self, "Rastgele bölme", "Kaynak bölüm:", sps, 0, False)
        if not ok:
            return
        others = [s for s in sps if s != src]
        ch, ok = QInputDialog.getItem(self, "Rastgele bölme", "Hedef bölüm:", others, 0, False)
        if not ok:
            return
        ratio, ok = QInputDialog.getDouble(self, "Rastgele bölme",
                                           "Taşınacak oran (0.05 - 0.95):", 0.2, 0.05, 0.95, 2)
        if not ok:
            return
        cands = [p for p in self.all_imgs if self.splits[p] == src]
        k = round(len(cands) * ratio)
        if k == 0:
            QMessageBox.information(self, "Bilgi", "Taşınacak görsel yok.")
            return
        if QMessageBox.question(self, "Rastgele bölme",
                                f"{k} görsel '{src}' → '{ch}' bölümüne taşınacak. Devam?") != QMessageBox.Yes:
            return
        pick = random.sample(cands, k)
        self.save_current()
        self.idx = -1
        moved = sum(1 for p in pick if self._move_item(p, ch))
        self.undo_stack.clear()
        self.rebuild_filter()
        self.apply_filter()
        self.statusBar().showMessage(f"{moved} görsel '{ch}' bölümüne taşındı", 6000)

    def bulk_rename(self):
        if not self.images:
            return
        prefix, ok = QInputDialog.getText(self, "Toplu yeniden adlandır", "Ön ek:", text="img")
        prefix = prefix.strip()
        if not ok or not prefix:
            return
        start, ok = QInputDialog.getInt(self, "Toplu yeniden adlandır", "Başlangıç numarası:", 1, 0, 10**7)
        if not ok:
            return
        group = list(self.images)
        plan = [(img, img.parent / f"{prefix}_{start + i:05d}{img.suffix.lower()}")
                for i, img in enumerate(group)]
        group_set = set(group)
        for _, new in plan:
            if new.exists() and new not in group_set:
                QMessageBox.warning(self, "Hata", f"Hedef isim zaten var: {new.name}")
                return
        if QMessageBox.question(self, "Toplu yeniden adlandır",
                                f"{len(plan)} görsel ve etiketi yeniden adlandırılacak. Devam?") != QMessageBox.Yes:
            return
        self.save_current()
        self.idx = -1

        temps = []
        for k, (old, _) in enumerate(plan):
            lp = self.lbl_map[old]
            t_img = old.parent / f"__ares_tmp_{k}{old.suffix}"
            t_lbl = lp.parent / f"__ares_tmp_{k}.txt"
            shutil.move(str(old), str(t_img))
            if lp.exists():
                shutil.move(str(lp), str(t_lbl))
            temps.append((t_img, t_lbl))

        for (old, new), (t_img, t_lbl) in zip(plan, temps):
            lp = self.lbl_map[old]
            new_lbl = lp.parent / (new.stem + ".txt")
            shutil.move(str(t_img), str(new))
            if t_lbl.exists():
                shutil.move(str(t_lbl), str(new_lbl))
            self.splits[new] = self.splits.pop(old)
            self.counts[new] = self.counts.pop(old, Counter())
            self.lbl_map.pop(old, None)
            self.lbl_map[new] = new_lbl

        mapping = {old: new for old, new in plan}
        self.all_imgs = [mapping.get(p, p) for p in self.all_imgs]
        self.undo_stack.clear()
        self.apply_filter()
        self.statusBar().showMessage(f"{len(plan)} görsel yeniden adlandırıldı", 5000)

    def delete_image(self):
        if self.idx < 0:
            return
        img = self.images[self.idx]
        if QMessageBox.question(self, "Görseli sil",
                                f"{img.name} '{TRASH}' klasörüne taşınsın mı? Etiketi de taşınır.") != QMessageBox.Yes:
            return
        trash = img.parent / TRASH
        trash.mkdir(exist_ok=True)
        shutil.move(str(img), str(trash / img.name))
        lp = self.label_path(img)
        if lp.exists():
            lt = lp.parent / TRASH
            lt.mkdir(exist_ok=True)
            shutil.move(str(lp), str(lt / lp.name))
        idx = self.idx
        self.idx = -1
        self.images.pop(idx)
        self.all_imgs.remove(img)
        self.lbl_map.pop(img, None)
        self.splits.pop(img, None)
        self.counts.pop(img, None)
        self.rebuild_filter()
        self.refresh_img_list()
        if self.images:
            self.goto(min(idx, len(self.images) - 1))
        else:
            self.canvas.clear()
            self.refresh_boxes()
            self.update_status()

    # ----- kaydetme, geri alma -----
    def on_changed(self):
        self.save_current()
        if 0 <= self.idx < len(self.images):
            self.mark_edited(self.images[self.idx])
        self.refresh_boxes()
        self.canvas.update()

    def save_current(self):
        if self.idx < 0 or self.idx >= len(self.images):
            return
        img = self.images[self.idx]
        w, h = self.canvas.img_size()
        write_label(self.label_path(img), self.canvas.boxes, w, h)
        self.counts[img] = Counter(b.cls for b in self.canvas.boxes)
        self.refresh_item(self.idx)
        self.refresh_class_counts()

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

    # ----- kutu işlemleri -----
    def copy_boxes(self):
        if self.idx < 0:
            return
        self.clip = [replace(b) for b in self.canvas.boxes]
        self.clip_size = self.canvas.img_size()
        self.statusBar().showMessage(f"{len(self.clip)} kutu kopyalandı", 3000)

    def paste_boxes(self):
        if self.idx < 0 or not self.clip:
            return
        self.push_undo()
        w, h = self.canvas.img_size()
        sw, sh = self.clip_size
        sx = w / sw if sw else 1.0
        sy = h / sh if sh else 1.0
        for b in self.clip:
            self.canvas.boxes.append(Box(b.cls, b.x1 * sx, b.y1 * sy, b.x2 * sx, b.y2 * sy))
        self.canvas.sel = -1
        self.on_changed()

    def paste_prev(self):
        if self.idx <= 0:
            return
        prev = self.images[self.idx - 1]
        size = QImageReader(str(prev)).size()
        if not size.isValid():
            self.statusBar().showMessage("Önceki görsel okunamadı", 3000)
            return
        rows = parse_label(self.label_path(prev), size.width(), size.height())
        if not rows:
            self.statusBar().showMessage("Önceki görselin kutusu yok", 3000)
            return
        self.clip = rows
        self.clip_size = (size.width(), size.height())
        self.paste_boxes()

    def duplicate_selected(self):
        i = self.canvas.sel
        if i < 0 or self.idx < 0:
            return
        self.push_undo()
        b = self.canvas.boxes[i]
        iw, ih = self.canvas.img_size()
        w, h = b.x2 - b.x1, b.y2 - b.y1
        x1 = max(0.0, min(b.x1 + 10, iw - w))
        y1 = max(0.0, min(b.y1 + 10, ih - h))
        self.canvas.boxes.append(Box(b.cls, x1, y1, x1 + w, y1 + h))
        self.canvas.sel = len(self.canvas.boxes) - 1
        self.on_changed()

    def nudge(self, dx: float, dy: float):
        i = self.canvas.sel
        if i < 0 or self.idx < 0:
            return
        b = self.canvas.boxes[i]
        iw, ih = self.canvas.img_size()
        w, h = b.x2 - b.x1, b.y2 - b.y1
        x1 = min(max(b.x1 + dx, 0), iw - w)
        y1 = min(max(b.y1 + dy, 0), ih - h)
        if x1 == b.x1 and y1 == b.y1:
            return
        self.push_undo()
        b.x1, b.y1, b.x2, b.y2 = x1, y1, x1 + w, y1 + h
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

    def on_drawn(self):
        """Yeni çizilen kutunun sınıfını, ayar açıksa sor."""
        if not self.cfg.get("ask_cls") or not self.names or not self.canvas.boxes:
            return
        items = [f"{i + 1}. {n}" for i, n in enumerate(self.names)]
        choice, ok = QInputDialog.getItem(self, "Sınıf seç", "Çizilen kutunun sınıfı:",
                                          items, self.canvas.active_cls, False)
        if ok:
            k = items.index(choice)
            self.canvas.active_cls = k
            self.canvas.boxes[-1].cls = k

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

    # ----- sınıflar -----
    def class_totals(self) -> list[int]:
        tot = [0] * len(self.names)
        for c in self.counts.values():
            for k, v in c.items():
                if 0 <= k < len(tot):
                    tot[k] += v
        return tot

    def refresh_chart(self):
        tot = self.class_totals()
        self.chart.set_data([(n, tot[i], color_for(i)) for i, n in enumerate(self.names)])

    def refresh_classes(self):
        self.cls_list.blockSignals(True)
        self.cls_list.clear()
        tot = self.class_totals()
        for i, n in enumerate(self.names):
            self.cls_list.addItem(f"[{i + 1}] {n}  ({tot[i]})")
        self.cls_list.blockSignals(False)
        self.sync_class_list()
        self.refresh_chart()
        self.rebuild_class_menu()

    def refresh_all_class_ui(self):
        self.refresh_classes()
        self.rebuild_filter()

    def refresh_class_counts(self):
        tot = self.class_totals()
        for i, n in enumerate(self.names):
            it = self.cls_list.item(i)
            if it:
                it.setText(f"[{i + 1}] {n}  ({tot[i]})")
        self.refresh_chart()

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

    def save_classes(self):
        if self.ds is not None:
            save_names(self.ds, self.names)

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
        self.refresh_all_class_ui()
        self.canvas.update()

    def rename_class_dialog(self):
        r = self.cls_list.currentRow()
        if r < 0 or r >= len(self.names):
            QMessageBox.information(self, "Bilgi", "Önce bir sınıf seçin.")
            return
        old = self.names[r]
        new, ok = QInputDialog.getText(
            self, "Sınıfı yeniden adlandır",
            "Yeni ad (tüm görsellerde, data.yaml ve classes.txt'de değişir):", text=old)
        new = new.strip()
        if not ok or not new or new == old:
            return
        if new in self.names:
            QMessageBox.information(self, "Bilgi", "Bu isimde bir sınıf zaten var.")
            return
        n = self.class_totals()[r]
        self.names[r] = new
        self.save_classes()
        self.refresh_all_class_ui()
        self.canvas.update()
        self.statusBar().showMessage(f"'{old}' → '{new}' ({n} kutu etkilendi)", 6000)

    def pick_class(self, title: str) -> int | None:
        if not self.names:
            return None
        items = [f"{i}: {n}" for i, n in enumerate(self.names)]
        choice, ok = QInputDialog.getItem(self, title, "Sınıf:", items, 0, False)
        if not ok:
            return None
        return int(choice.split(":")[0])

    def rewrite_labels(self, fn):
        """fn(eski_id) -> yeni_id veya None (satır silinir). Tüm etiket dosyalarına uygulanır."""
        self.save_current()
        for p in self.all_imgs:
            lp = self.label_path(p)
            if not lp.exists():
                continue
            out, changed = [], False
            for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                tok = line.split()
                if not tok:
                    continue
                try:
                    c = int(float(tok[0]))
                except ValueError:
                    out.append(line)
                    continue
                nc = fn(c)
                if nc != c:
                    changed = True
                if nc is None:
                    continue
                tok[0] = str(nc)
                out.append(" ".join(tok))
            if changed:
                lp.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
        self.recount()
        self.reload_current()
        self.undo_stack.clear()

    def drop_class_name(self, src: int):
        self.names.pop(src)
        self.save_classes()
        self.canvas.active_cls = min(max(0, self.canvas.active_cls), max(0, len(self.names) - 1))
        if self.canvas.active_cls == src:
            self.canvas.active_cls = 0

    def finish_class_op(self):
        self.refresh_all_class_ui()
        self.apply_filter()
        self.refresh_boxes()
        self.canvas.update()

    def merge_class(self):
        src = self.pick_class("Kaynak sınıf (silinecek)")
        if src is None:
            return
        dst = self.pick_class("Hedef sınıf (kutular buraya taşınır)")
        if dst is None or dst == src:
            return
        if QMessageBox.question(self, "Birleştir",
                                f"'{self.names[src]}' tüm datasetten silinip '{self.names[dst]}' "
                                "sınıfına taşınacak. Devam?") != QMessageBox.Yes:
            return
        target = dst if dst < src else dst - 1
        self.rewrite_labels(lambda c: target if c == src else (c - 1 if c > src else c))
        self.drop_class_name(src)
        self.finish_class_op()
        self.statusBar().showMessage("Sınıf birleştirildi", 5000)

    def delete_class(self):
        src = self.pick_class("Silinecek sınıf")
        if src is None:
            return
        if QMessageBox.question(self, "Sınıfı sil",
                                f"'{self.names[src]}' sınıfının TÜM kutuları tüm datasetten silinecek. "
                                "Bu işlem geri alınamaz. Devam?") != QMessageBox.Yes:
            return
        self.rewrite_labels(lambda c: None if c == src else (c - 1 if c > src else c))
        self.drop_class_name(src)
        self.finish_class_op()
        self.statusBar().showMessage("Sınıf silindi", 5000)

    # ----- kalite -----
    def merge_current(self):
        if self.idx < 0:
            return
        thr, ok = QInputDialog.getDouble(self, "Çakışan kutuları birleştir",
                                         "IoU eşiği (bu eşikten fazla çakışanlar birleşir):", 0.7, 0.1, 1.0, 2)
        if not ok:
            return
        rows = [(b.cls, b.x1, b.y1, b.x2, b.y2) for b in self.canvas.boxes]
        merged = merge_overlaps(rows, thr)
        n = len(rows) - len(merged)
        if n == 0:
            self.statusBar().showMessage("Çakışan kutu yok", 3000)
            return
        self.push_undo()
        self.canvas.boxes[:] = [Box(*r) for r in merged]
        self.canvas.sel = -1
        self.on_changed()
        self.statusBar().showMessage(f"{n} kutu birleştirildi", 4000)

    def quality_scan(self):
        if self.ds is None:
            return
        thr, ok = QInputDialog.getDouble(self, "Kalite taraması", "Çakışma IoU eşiği:", 0.7, 0.1, 1.0, 2)
        if not ok:
            return
        mn, ok = QInputDialog.getDouble(self, "Kalite taraması",
                                        "En küçük kutu alanı (% görsel):", 0.1, 0.0, 50.0, 3)
        if not ok:
            return
        mx, ok = QInputDialog.getDouble(self, "Kalite taraması",
                                        "En büyük kutu alanı (% görsel):", 90.0, 1.0, 100.0, 1)
        if not ok:
            return
        self.save_current()
        issues = scan([(p, self.lbl_map[p]) for p in self.all_imgs],
                      self.names, thr, mn / 100, mx / 100)
        if not issues:
            QMessageBox.information(self, "Kalite", "Sorun bulunmadı.")
            return
        rows = [(f"{self.splits[p]}/{p.name}: {t}", p) for p, t in issues]
        ListDialog(self, "Kalite sonuçları", rows, on_pick=self.open_image_path).exec()

    def fix_bounds_all(self):
        if self.ds is None:
            return
        if QMessageBox.question(self, "Kenar düzeltme",
                                "Tüm dataset'te taşan kutular 0-1 sınırına kırpılsın mı?") != QMessageBox.Yes:
            return
        self.save_current()
        fixed = 0
        for p in self.all_imgs:
            lp = self.label_path(p)
            rows = read_norm(lp)
            if not rows:
                continue
            cl = clamp_rows(rows)
            if cl != rows:
                write_norm(lp, cl)
                fixed += 1
        self.recount()
        self.reload_current()
        self.refresh_all_class_ui()
        self.apply_filter()
        self.statusBar().showMessage(f"{fixed} etiket dosyası düzeltildi", 5000)

    def dedupe_all(self):
        if self.ds is None:
            return
        if QMessageBox.question(self, "Tam kopya temizle",
                                "Aynı satırı birden fazla yazılmış kutular tüm dataset'te tek kutuya indirilsin mi?"
                                ) != QMessageBox.Yes:
            return
        self.save_current()
        removed = 0
        for p in self.all_imgs:
            lp = self.label_path(p)
            rows = read_norm(lp)
            uniq = list(dict.fromkeys(rows))
            if len(uniq) != len(rows):
                removed += len(rows) - len(uniq)
                write_norm(lp, uniq)
        self.recount()
        self.reload_current()
        self.refresh_all_class_ui()
        self.apply_filter()
        self.statusBar().showMessage(f"{removed} tam kopya kutu silindi", 5000)

    def show_duplicates(self):
        if not self.all_imgs:
            return
        groups = find_duplicates(self.all_imgs)
        if not groups:
            QMessageBox.information(self, "Yinelenen", "Yinelenen görsel bulunmadı.")
            return
        rows = []
        for g in groups:
            for p in g:
                rows.append((f"{self.splits[p]}/{p.name}  (aynı içerik: {len(g)})", p))
        ListDialog(self, "Yinelenen görseller", rows, on_pick=self.open_image_path).exec()

    def export_zip_dialog(self):
        if self.ds is None:
            return
        self.save_current()
        dest, _ = QFileDialog.getSaveFileName(self, "ZIP kaydet", f"{self.ds.root.name}.zip", "ZIP (*.zip)")
        if not dest:
            return
        root = self.ds.root
        pairs = [(p, self.lbl_map[p]) for p in self.all_imgs if self.counts.get(p)]
        extra = [x for x in (root / "data.yaml", root / "classes.txt") if x.exists()]
        n = export_zip(pairs, root, Path(dest), extra)
        self.statusBar().showMessage(f"{n} etiketli görsel ZIP'e yazıldı", 6000)

    def show_stats(self):
        if self.ds is None:
            return
        self.save_current()
        StatsDialog(self, self.ds.items, self.names).exec()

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
            p, _ = QFileDialog.getOpenFileName(self, "YOLO .pt modeli seç", "", "PyTorch (*.pt)")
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
        self.refresh_all_class_ui()
        self.on_changed()

    def auto_label_all(self):
        if not self.all_imgs or not self.load_model():
            return
        conf = self.ask_conf()
        if conf is None:
            return
        todo = [p for p in self.all_imgs if not self.label_path(p).exists()]
        if not todo:
            QMessageBox.information(self, "Bilgi", "Etiketsiz görsel yok.")
            return
        if QMessageBox.question(self, "Toplu etiketleme",
                                f"{len(todo)} etiketsiz görsel otomatik etiketlensin mi?\n"
                                "Mevcut etiketlere dokunulmaz.") != QMessageBox.Yes:
            return
        self.save_current()
        done = 0
        for n, p in enumerate(todo, 1):
            self.statusBar().showMessage(f"Otomatik etiketleniyor {n}/{len(todo)}")
            QApplication.processEvents()
            r = self.predict(p, conf)
            if r is None:
                continue
            boxes, w, h = r
            write_label(self.label_path(p), boxes, w, h)
            done += 1
        self.recount()
        self.refresh_all_class_ui()
        self.apply_filter()
        self.statusBar().showMessage(f"{done} görsel etiketlendi", 6000)

    # ----- durum çubuğu -----
    def update_status(self):
        done = sum(1 for p in self.all_imgs if self.label_path(p).exists()) if self.all_imgs else 0
        cur_img = self.images[self.idx] if 0 <= self.idx < len(self.images) else None
        cur = f"{self.idx + 1}/{len(self.images)}" if cur_img else "-"
        sp_txt = ""
        if cur_img:
            sp = self.splits[cur_img]
            sp_all = [p for p in self.all_imgs if self.splits[p] == sp]
            sp_done = sum(1 for p in sp_all if self.label_path(p).exists())
            sp_txt = f"Bölüm: {sp} ({sp_done}/{len(sp_all)})  |  "
        sel_txt = ""
        if 0 <= self.canvas.sel < len(self.canvas.boxes):
            b = self.canvas.boxes[self.canvas.sel]
            sel_txt = (f"Seçili: x={b.x1:.0f} y={b.y1:.0f} "
                       f"{b.x2 - b.x1:.0f}×{b.y2 - b.y1:.0f}  |  ")
        cls = self.names[self.canvas.active_cls] if 0 <= self.canvas.active_cls < len(self.names) else "-"
        self.lbl_info.setText(
            f"{sp_txt}Görsel {cur}  |  Kutu: {len(self.canvas.boxes)}  |  {sel_txt}"
            f"Aktif sınıf: {cls}  |  İşlenen: {done}/{len(self.all_imgs)}"
        )

    def closeEvent(self, e):
        self.save_current()
        if 0 <= self.idx < len(self.images):
            self.cfg["last_img"] = str(self.images[self.idx])
        save_cfg(self.cfg)
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    apply_theme(app, w.cfg.get("dark", False))
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()