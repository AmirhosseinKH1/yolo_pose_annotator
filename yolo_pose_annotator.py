#!/usr/bin/env python3
"""
YOLO Pose Annotator - PySide6 edition (v4)

Features:
- Modern dark desktop interface with per-class color palette & display toggles
- Dataset folder selection (supports dataset/images/train or any image folder)
- Custom label save folder selection (with optional label migration & reset to default)
- Per-class keypoint definitions, skeleton connections, and horizontal flip symmetry (flip_idx)
- Class management (add, rename, remove) & keypoint management with safe in-memory and disk .txt remapping
- Searchable class selection after drawing each bounding box
- Interactive editing without redrawing: resize bbox handles, drag boxes, drag keypoints, right-click menus
- Occluded keypoint support (v=1 via Shift+Click or Right-Click; v=2 via Left-Click; v=0 via N)
- Step-back during keypoint placement (Backspace / Ctrl+Z) and full Undo/Redo stack (Ctrl+Z / Ctrl+Y)
- Two-way selection highlighting between canvas and object list
- Copy annotations from previous image (C)
- Live cursor crosshairs, zoom % indicator, Fit image (F) and 100% (1) zoom reset
- Annotated status badges in image list & jump to next unannotated image (U)
- Optional Ultralytics YOLO Pose model-assisted pre-annotation (.pt / .onnx)
- Dataset export & train/val/test split generator with data.yaml & pose_config.json
- Unicode-safe image loading and autosave on navigation

Install:
    pip install pyside6 opencv-python numpy
    # Optional (for model-assisted pre-annotation):
    pip install ultralytics

Run:
    python yolo_pose_annotator_v4.py
"""

import copy
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from PySide6.QtCore import Qt, QPointF, QRectF, QSize
from PySide6.QtGui import (
    QAction, QColor, QBrush, QFont, QImage, QKeySequence, QPainter,
    QPen, QPixmap, QShortcut
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
    QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QInputDialog,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu,
    QMessageBox, QProgressDialog, QPushButton, QSpinBox, QSplitter,
    QStatusBar, QTabWidget, QToolBar, QVBoxLayout, QWidget
)

APP_STYLE = """
QMainWindow, QDialog, QWidget {
    background: #171a21; color: #e6e9ef; font-family: "Segoe UI"; font-size: 10pt;
}
QToolBar { background: #202530; border: 0; spacing: 5px; padding: 6px; }
QToolBar::separator { background: #343d4d; width: 1px; margin: 4px 6px; }
QPushButton {
    background: #2b3443; color: #edf2f7; border: 1px solid #3b4658;
    border-radius: 6px; padding: 6px 10px;
}
QPushButton:hover { background: #37445a; }
QPushButton:pressed { background: #465773; }
QPushButton:disabled { color: #77808e; background: #222833; }
QLineEdit, QComboBox, QListWidget, QSpinBox, QDoubleSpinBox {
    background: #202631; color: #e6e9ef; border: 1px solid #3b4658;
    border-radius: 5px; padding: 5px;
}
QListWidget::item { padding: 5px; }
QListWidget::item:selected { background: #315d91; }
QLabel#muted { color: #9aa5b5; }
QGroupBox {
    border: 1px solid #2e3746; border-radius: 6px; margin-top: 8px;
    padding-top: 10px; font-weight: bold; color: #b8c2d1;
}
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
QTabWidget::pane { border: 1px solid #2e3746; border-radius: 5px; }
QTabBar::tab {
    background: #202631; color: #b8c2d1; padding: 7px 14px;
    border-top-left-radius: 5px; border-top-right-radius: 5px; margin-right: 2px;
}
QTabBar::tab:selected { background: #2b3443; color: #ffffff; }
QMenu {
    background: #202631; color: #e6e9ef; border: 1px solid #3b4658; padding: 4px;
}
QMenu::item { padding: 6px 22px 6px 12px; border-radius: 4px; }
QMenu::item:selected { background: #315d91; }
QStatusBar { background: #202530; color: #b8c2d1; }
QToolButton { color: #e6e9ef; padding: 4px 6px; border-radius: 4px; }
QToolButton:hover { background: #2d3647; }
"""

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_CLASSES = ["object"]
DEFAULT_KEYPOINTS = ["point_1", "point_2", "point_3"]

CLASS_PALETTE = [
    "#42e88b", "#38bdf8", "#f472b6", "#facc15",
    "#a78bfa", "#fb923c", "#2dd4bf", "#f87171",
    "#818cf8", "#34d399", "#e879f9", "#fbbf24",
    "#60a5fa", "#a3e635", "#fb7185", "#22d3ee",
]


# ---------------------------------------------------------------------------
# Pure data / schema / IO helper functions
# ---------------------------------------------------------------------------

def class_color_hex(class_id: int) -> str:
    if class_id < 0:
        return "#9aa5b5"
    return CLASS_PALETTE[class_id % len(CLASS_PALETTE)]


def compute_global_keypoints(classes, keypoints_by_class):
    ordered = []
    for cls in classes:
        for kp in keypoints_by_class.get(cls, []):
            if kp not in ordered:
                ordered.append(kp)
    return ordered


def sanitize_flip_pairs(flip_pairs, valid_keypoints):
    valid_set = set(valid_keypoints)
    used = set()
    cleaned = []
    for pair in flip_pairs or []:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        a, b = pair
        if a == b or a not in valid_set or b not in valid_set:
            continue
        if a in used or b in used:
            continue
        cleaned.append((a, b))
        used.add(a)
        used.add(b)
    return cleaned


def compute_flip_idx(global_keypoints, flip_pairs):
    idx_map = {name: i for i, name in enumerate(global_keypoints)}
    flip_idx = list(range(len(global_keypoints)))
    for a, b in sanitize_flip_pairs(flip_pairs, global_keypoints):
        ia, ib = idx_map[a], idx_map[b]
        flip_idx[ia] = ib
        flip_idx[ib] = ia
    return flip_idx


def parse_yolo_pose_text(text, num_classes, max_keypoints, image_width, image_height):
    annotations = []
    expected = 5 + max_keypoints * 3
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            vals = list(map(float, parts))
            if len(vals) != expected:
                continue
            cid = int(vals[0])
            if not 0 <= cid < num_classes:
                continue
            x, y, w, h = vals[1:5]
            bbox = [
                (x - w / 2.0) * image_width,
                (y - h / 2.0) * image_height,
                (x + w / 2.0) * image_width,
                (y + h / 2.0) * image_height,
            ]
            pts = [
                [
                    vals[5 + i * 3] * image_width,
                    vals[6 + i * 3] * image_height,
                    int(vals[7 + i * 3]),
                ]
                for i in range(max_keypoints)
            ]
            annotations.append({"bbox": bbox, "keypoints": pts, "class_id": cid})
        except (ValueError, IndexError):
            continue
    return annotations


def format_yolo_pose_lines(annotations, max_keypoints, image_width, image_height):
    lines = []
    if image_width <= 0 or image_height <= 0:
        return lines
    for ann in annotations:
        x1, y1, x2, y2 = ann["bbox"]
        cid = int(ann["class_id"])
        cx = ((x1 + x2) / 2.0) / image_width
        cy = ((y1 + y2) / 2.0) / image_height
        w = (x2 - x1) / image_width
        h = (y2 - y1) / image_height
        vals = [cid, cx, cy, w, h]
        pts = list(ann.get("keypoints", []))
        if len(pts) < max_keypoints:
            pts += [[0.0, 0.0, 0] for _ in range(max_keypoints - len(pts))]
        for x, y, v in pts[:max_keypoints]:
            vi = int(v)
            if vi == 0:
                nx, ny = 0.0, 0.0
            else:
                nx, ny = x / image_width, y / image_height
            vals.extend([nx, ny, vi])
        lines.append(" ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in vals))
    return lines


def remap_keypoints_by_name(pts, old_global_kps, new_global_kps, empty_factory):
    by_name = {
        name: pts[i]
        for i, name in enumerate(old_global_kps)
        if i < len(pts)
    }
    return [by_name.get(name, empty_factory()) for name in new_global_kps]


def remap_keypoints_for_class(pts, old_global_kps, new_global_kps, class_kp_entries, empty_factory):
    """Remap a single annotation's global keypoint slots using per-class (orig_name, new_name) pairs."""
    old_idx = {name: i for i, name in enumerate(old_global_kps)}
    new_idx = {name: i for i, name in enumerate(new_global_kps)}
    out = [empty_factory() for _ in new_global_kps]
    for orig_name, new_name in class_kp_entries:
        if orig_name is None:
            continue
        oi = old_idx.get(orig_name)
        ni = new_idx.get(new_name)
        if oi is not None and ni is not None and oi < len(pts):
            val = pts[oi]
            out[ni] = list(val) if isinstance(val, list) else tuple(val)
    return out


def remap_label_file_text(
    text,
    old_global_kps,
    new_global_kps,
    old_to_new_id=None,
    kp_entries_by_class_id=None,
):
    """Remap YOLO pose lines after class or keypoint schema edits."""
    old_expected = 5 + len(old_global_kps) * 3
    new_lines = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            vals = list(map(float, parts))
            cid = int(vals[0])
        except ValueError:
            continue
        if len(vals) != old_expected:
            continue
        if old_to_new_id is not None:
            if cid not in old_to_new_id:
                continue
            new_cid = old_to_new_id[cid]
        else:
            new_cid = cid
        old_pts = [
            (vals[5 + i * 3], vals[6 + i * 3], int(vals[7 + i * 3]))
            for i in range(len(old_global_kps))
        ]
        if kp_entries_by_class_id is not None and new_cid in kp_entries_by_class_id:
            new_pts = remap_keypoints_for_class(
                old_pts,
                old_global_kps,
                new_global_kps,
                kp_entries_by_class_id[new_cid],
                lambda: (0.0, 0.0, 0),
            )
        else:
            new_pts = remap_keypoints_by_name(
                old_pts, old_global_kps, new_global_kps, lambda: (0.0, 0.0, 0)
            )
        out = [new_cid, vals[1], vals[2], vals[3], vals[4]]
        for x, y, v in new_pts:
            out.extend([0.0, 0.0, 0] if int(v) == 0 else [x, y, int(v)])
        new_lines.append(" ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in out))
    return "\n".join(new_lines)


def build_yaml_text(
    dataset_root: Path,
    classes,
    global_keypoints,
    flip_pairs,
    train_rel: str = "images/train",
    val_rel: str = "images/val",
    test_rel: str = None,
):
    count = len(global_keypoints)
    flip_idx = compute_flip_idx(global_keypoints, flip_pairs)
    lines = [
        f"path: {dataset_root.as_posix()}",
        f"train: {train_rel}",
        f"val: {val_rel}",
    ]
    if test_rel:
        lines.append(f"test: {test_rel}")
    lines.append("names:")
    for i, name in enumerate(classes):
        safe = str(name).replace("'", "''")
        lines.append(f"  {i}: '{safe}'")
    lines.extend([
        "",
        f"kpt_shape: [{count}, 3]",
        f"flip_idx: {flip_idx}",
        "",
    ])
    return "\n".join(lines)


def resolve_dynamic_yaml_paths(dataset_root: Path, image_dir: Path):
    """Determine accurate relative train/val paths for data.yaml based on the opened folder."""
    if not dataset_root or not image_dir:
        return "images/train", "images/val"
    try:
        rel = image_dir.relative_to(dataset_root).as_posix()
    except ValueError:
        return "images/train", "images/val"

    name_lower = image_dir.name.lower()
    parent = image_dir.parent
    if name_lower == "train":
        val_candidate = parent / "val"
        if val_candidate.exists():
            return rel, val_candidate.relative_to(dataset_root).as_posix()
        return rel, rel
    if name_lower == "val":
        train_candidate = parent / "train"
        if train_candidate.exists():
            return train_candidate.relative_to(dataset_root).as_posix(), rel
        return rel, rel
    # Arbitrary folder name (e.g. dataset/photos): check sibling val folder, else reuse rel.
    val_candidate = dataset_root / "images" / "val"
    if val_candidate.exists():
        return rel, val_candidate.relative_to(dataset_root).as_posix()
    sibling_val = parent / "val"
    if sibling_val.exists() and sibling_val != image_dir:
        return rel, sibling_val.relative_to(dataset_root).as_posix()
    return rel, rel


def resolve_label_dir(
    dataset_root: Path,
    image_dir: Path,
    pending_custom_dir: Path = None,
    config_custom_dir: str = None,
) -> Path:
    """Resolve the active label save directory (pending user choice > saved custom > default)."""
    default_dir = dataset_root / "labels" / image_dir.name
    if pending_custom_dir is not None:
        return Path(pending_custom_dir)
    if config_custom_dir:
        candidate = Path(config_custom_dir)
        if candidate.is_dir():
            return candidate
    return default_dir


def copy_matching_label_files(
    image_files,
    src_dir: Path,
    dst_dir: Path,
    overwrite: bool = True,
) -> int:
    """Copy existing YOLO .txt label files matching image_files from src_dir to dst_dir."""
    if not src_dir or not dst_dir or not src_dir.exists():
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for img_path in image_files:
        src_lbl = src_dir / f"{img_path.stem}.txt"
        if not src_lbl.is_file():
            continue
        dst_lbl = dst_dir / src_lbl.name
        if dst_lbl.exists() and not overwrite:
            continue
        shutil.copy2(src_lbl, dst_lbl)
        copied += 1
    return copied


def export_split_dataset(
    image_files,
    label_dir: Path,
    output_dir: Path,
    classes,
    keypoints_by_class,
    skeleton_by_class,
    flip_pairs,
    train_pct: int = 80,
    val_pct: int = 15,
    test_pct: int = 5,
    only_annotated: bool = True,
    seed: int = 42,
):
    """Split images & labels into train/val(/test) folders and write data.yaml + pose_config.json."""
    if train_pct + val_pct + test_pct != 100:
        raise ValueError("Train, Val, and Test percentages must sum to 100.")

    selected = []
    for img_path in image_files:
        lbl_path = label_dir / f"{img_path.stem}.txt"
        has_labels = False
        if lbl_path.exists():
            content = lbl_path.read_text(encoding="utf-8").strip()
            has_labels = bool(content)
        if only_annotated and not has_labels:
            continue
        selected.append((img_path, lbl_path if lbl_path.exists() else None))

    if not selected:
        raise ValueError("No images match the export criteria.")

    rng = random.Random(seed)
    items = list(selected)
    rng.shuffle(items)

    n = len(items)
    n_train = int(round(n * train_pct / 100.0))
    n_val = int(round(n * val_pct / 100.0))
    if n_train + n_val > n:
        n_val = max(0, n - n_train)
    n_test = n - n_train - n_val
    if test_pct == 0 and n_test > 0:
        n_train += n_test
        n_test = 0
    if val_pct > 0 and n_val == 0 and n >= 2:
        n_val = 1
        n_train = max(1, n_train - 1)
        n_test = n - n_train - n_val

    splits = {
        "train": items[:n_train],
        "val": items[n_train:n_train + n_val],
        "test": items[n_train + n_val:],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split_name, split_items in splits.items():
        if split_name == "test" and test_pct == 0 and not split_items:
            continue
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for img_path, lbl_path in split_items:
            shutil.copy2(img_path, img_out / img_path.name)
            dst_lbl = lbl_out / f"{img_path.stem}.txt"
            if lbl_path is not None and lbl_path.exists():
                shutil.copy2(lbl_path, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")
        counts[split_name] = len(split_items)

    global_kps = compute_global_keypoints(classes, keypoints_by_class)
    test_rel = "images/test" if "test" in counts else None
    yaml_text = build_yaml_text(
        output_dir,
        classes,
        global_kps,
        flip_pairs,
        train_rel="images/train",
        val_rel="images/val" if counts.get("val", 0) > 0 else "images/train",
        test_rel=test_rel,
    )
    (output_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    cfg = {
        "classes": classes,
        "keypoints_by_class": keypoints_by_class,
        "skeleton_by_class": skeleton_by_class,
        "flip_pairs": [list(p) for p in sanitize_flip_pairs(flip_pairs, global_kps)],
    }
    (output_dir / "pose_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return counts


def read_image_unicode(path: Path):
    """Read an image with cv2 safely even when the path contains non-ASCII characters."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return cv2.imread(str(path), cv2.IMREAD_COLOR)


def qimage_from_bgr(image: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


# ---------------------------------------------------------------------------
# Custom Graphics View (Zoom, Pan, Crosshair tracking, Mouse forwarding)
# ---------------------------------------------------------------------------

class AnnotationView(QGraphicsView):
    """Image canvas with zoom, pan, mouse tracking, and mouse-event forwarding."""
    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.owner = parent
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.TextAntialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setBackgroundBrush(QBrush(QColor("#11151c")))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setMouseTracking(True)
        self._panning = False
        self._pan_pos = None
        self._space_down = False

    def current_zoom(self) -> float:
        return max(float(self.transform().m11()), 1e-4)

    def wheelEvent(self, event):
        if self.scene().items():
            factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
            current = self.transform().m11()
            if 0.04 < current * factor < 25.0:
                self.scale(factor, factor)
                if self.owner:
                    self.owner.on_view_zoom_changed()
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and self._space_down
        ):
            self._panning = True
            self._pan_pos = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.owner:
            scene_pos = self.mapToScene(event.position().toPoint())
            self.owner.canvas_press(scene_pos, event.modifiers())
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton and self.owner:
            scene_pos = self.mapToScene(event.position().toPoint())
            self.owner.canvas_right_click(scene_pos, event.globalPosition().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._panning and self._pan_pos is not None:
            pos = event.position().toPoint()
            delta = pos - self._pan_pos
            self._pan_pos = pos
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        if self.owner:
            self.owner.canvas_move(self.mapToScene(event.position().toPoint()))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._panning:
            self._panning = False
            self._pan_pos = None
            self.setCursor(
                Qt.CursorShape.OpenHandCursor if self._space_down else Qt.CursorShape.ArrowCursor
            )
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.owner:
            self.owner.canvas_release(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        if self.owner:
            self.owner.hide_crosshairs()
        super().leaveEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = False
            if not self._panning:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().keyReleaseEvent(event)


# ---------------------------------------------------------------------------
# Dialogs
# ---------------------------------------------------------------------------

class ClassPickerDialog(QDialog):
    def __init__(self, classes, selected=0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select object class")
        self.setMinimumSize(360, 430)
        self.class_id = None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Search for a class"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Type to filter classes…")
        layout.addWidget(self.search)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        layout.addWidget(self.list, 1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept_selection)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.classes = list(classes)
        self.search.textChanged.connect(self.refresh)
        self.list.itemDoubleClicked.connect(lambda _: self.accept_selection())
        self.refresh()
        if 0 <= selected < len(self.classes):
            self._select_name(self.classes[selected])
        self.search.setFocus()

    def _select_name(self, name):
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole + 1) == name:
                self.list.setCurrentRow(i)
                break

    def refresh(self):
        query = self.search.text().casefold().strip()
        self.list.clear()
        for idx, name in enumerate(self.classes):
            if query in name.casefold():
                item = QListWidgetItem(f"{idx}   {name}")
                item.setForeground(QBrush(QColor(class_color_hex(idx))))
                item.setData(Qt.ItemDataRole.UserRole, idx)
                item.setData(Qt.ItemDataRole.UserRole + 1, name)
                self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)

    def accept_selection(self):
        item = self.list.currentItem()
        if item is None:
            return
        self.class_id = int(item.data(Qt.ItemDataRole.UserRole))
        self.accept()


class ClassEditorDialog(QDialog):
    def __init__(self, classes, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Manage classes")
        self.resize(430, 460)
        # Track (original_index_or_None, class_name) to preserve mappings on rename/remove.
        self.entries = [(i, name) for i, name in enumerate(classes)]
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Class order defines the YOLO class IDs."))
        self.list = QListWidget()
        layout.addWidget(self.list, 1)
        row = QHBoxLayout()
        add_btn = QPushButton("Add")
        rename_btn = QPushButton("Rename")
        self.remove_btn = QPushButton("Remove")
        row.addWidget(add_btn)
        row.addWidget(rename_btn)
        row.addWidget(self.remove_btn)
        layout.addLayout(row)
        add_btn.clicked.connect(self.add_class)
        rename_btn.clicked.connect(self.rename_class)
        self.remove_btn.clicked.connect(self.remove_class)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.refresh()

    @property
    def classes(self):
        return [name for _, name in self.entries]

    def refresh(self):
        self.list.clear()
        for i, (_, name) in enumerate(self.entries):
            item = QListWidgetItem(f"{i}: {name}")
            item.setForeground(QBrush(QColor(class_color_hex(i))))
            self.list.addItem(item)
        self.remove_btn.setEnabled(len(self.entries) > 1)

    def add_class(self):
        name, ok = QInputDialog.getText(self, "Add class", "Class name:")
        name = name.strip()
        if ok and name:
            if name in self.classes:
                QMessageBox.warning(self, "Duplicate", "That class already exists.")
            else:
                self.entries.append((None, name))
                self.refresh()
                self.list.setCurrentRow(len(self.entries) - 1)

    def rename_class(self):
        row = self.list.currentRow()
        if row < 0:
            return
        orig_idx, old = self.entries[row]
        name, ok = QInputDialog.getText(self, "Rename class", "New name:", text=old)
        name = name.strip()
        if ok and name:
            if name in self.classes and name != old:
                QMessageBox.warning(self, "Duplicate", "That class already exists.")
            else:
                self.entries[row] = (orig_idx, name)
                self.refresh()
                self.list.setCurrentRow(row)

    def remove_class(self):
        row = self.list.currentRow()
        if row < 0:
            return
        if len(self.entries) <= 1:
            QMessageBox.warning(self, "Cannot remove", "At least one class is required.")
            return
        self.entries.pop(row)
        self.refresh()
        if self.entries:
            self.list.setCurrentRow(min(row, len(self.entries) - 1))


class KeypointEditorDialog(QDialog):
    def __init__(self, classes, kp_map, skeleton_map, flip_pairs=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Keypoints, skeletons, and flip symmetry")
        self.resize(800, 640)
        self.classes = list(classes)
        # Track (original_kp_name_or_None, current_kp_name) per class for lossless remapping.
        self.kp_entries = {
            c: [(kp, kp) for kp in kp_map.get(c, [])]
            for c in self.classes
        }
        self.skeleton_map = {
            c: [tuple(x) for x in skeleton_map.get(c, [])]
            for c in self.classes
        }
        self.flip_pairs = sanitize_flip_pairs(flip_pairs or [], self._all_global_keypoints())

        root = QVBoxLayout(self)
        tabs = QTabWidget()
        root.addWidget(tabs, 1)

        # --- Tab 1: Per-class keypoints & skeleton ---
        tab_kp = QWidget()
        tab_kp_layout = QVBoxLayout(tab_kp)
        form = QFormLayout()
        self.class_combo = QComboBox()
        self.class_combo.addItems(self.classes)
        form.addRow("Class:", self.class_combo)
        tab_kp_layout.addLayout(form)

        split = QSplitter()
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addWidget(QLabel("Keypoints (order is important)"))
        self.kp_list = QListWidget()
        ll.addWidget(self.kp_list, 1)
        self.kp_name = QLineEdit()
        self.kp_name.setPlaceholderText("Type keypoint name and press Enter to add…")
        self.kp_name.returnPressed.connect(self.add_kp)
        ll.addWidget(self.kp_name)
        kp_buttons = QHBoxLayout()
        for label, fn in [
            ("Add", self.add_kp),
            ("Rename", self.rename_kp),
            ("Remove", self.remove_kp),
            ("↑", lambda: self.move_kp(-1)),
            ("↓", lambda: self.move_kp(1)),
        ]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            kp_buttons.addWidget(b)
        ll.addLayout(kp_buttons)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addWidget(QLabel("Skeleton connections"))
        self.connection_list = QListWidget()
        rl.addWidget(self.connection_list, 1)
        self.a_combo, self.b_combo = QComboBox(), QComboBox()
        rl.addWidget(QLabel("Connect keypoints"))
        cr = QHBoxLayout()
        cr.addWidget(self.a_combo)
        cr.addWidget(self.b_combo)
        rl.addLayout(cr)
        cb = QHBoxLayout()
        add_conn = QPushButton("Add connection")
        del_conn = QPushButton("Remove")
        add_conn.clicked.connect(self.add_connection)
        del_conn.clicked.connect(self.remove_connection)
        cb.addWidget(add_conn)
        cb.addWidget(del_conn)
        rl.addLayout(cb)

        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([400, 380])
        tab_kp_layout.addWidget(split, 1)
        tabs.addTab(tab_kp, "Keypoints & Skeletons")

        # --- Tab 2: Horizontal flip symmetry (flip_idx) ---
        tab_flip = QWidget()
        fl = QVBoxLayout(tab_flip)
        fl.addWidget(QLabel(
            "Define left/right symmetric keypoint pairs for horizontal flip augmentation (data.yaml flip_idx).\n"
            "Unpaired keypoints map to themselves."
        ))
        self.flip_list = QListWidget()
        fl.addWidget(self.flip_list, 1)
        pair_row = QHBoxLayout()
        self.flip_a_combo = QComboBox()
        self.flip_b_combo = QComboBox()
        pair_row.addWidget(self.flip_a_combo, 1)
        pair_row.addWidget(QLabel("⇄"))
        pair_row.addWidget(self.flip_b_combo, 1)
        fl.addLayout(pair_row)
        pair_btns = QHBoxLayout()
        add_pair_btn = QPushButton("Add symmetric pair")
        rem_pair_btn = QPushButton("Remove pair")
        add_pair_btn.clicked.connect(self.add_flip_pair)
        rem_pair_btn.clicked.connect(self.remove_flip_pair)
        pair_btns.addWidget(add_pair_btn)
        pair_btns.addWidget(rem_pair_btn)
        fl.addLayout(pair_btns)
        self.flip_preview = QLabel("")
        self.flip_preview.setObjectName("muted")
        self.flip_preview.setWordWrap(True)
        fl.addWidget(self.flip_preview)
        tabs.addTab(tab_flip, "Flip Symmetry (flip_idx)")

        note = QLabel(
            "YOLO Pose uses one fixed keypoint tensor for the dataset. "
            "The app maps class-specific names into a dataset-wide union; unused slots are written as 0 0 0."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        root.addWidget(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.class_combo.currentTextChanged.connect(self.refresh)
        self.refresh()

    @property
    def kp_map(self):
        return {c: [name for _, name in entries] for c, entries in self.kp_entries.items()}

    def _all_global_keypoints(self):
        return compute_global_keypoints(self.classes, self.kp_map)

    def current_class(self):
        return self.class_combo.currentText()

    def _class_points(self, cls=None):
        cls = cls or self.current_class()
        return [name for _, name in self.kp_entries.get(cls, [])]

    def refresh(self):
        name = self.current_class()
        points = self._class_points(name)
        self.kp_list.clear()
        for i, kp in enumerate(points):
            self.kp_list.addItem(f"{i}: {kp}")
        self.a_combo.clear()
        self.b_combo.clear()
        self.a_combo.addItems(points)
        self.b_combo.addItems(points)
        if len(points) > 1:
            self.b_combo.setCurrentIndex(1)
        self.connection_list.clear()
        for a, b in self.skeleton_map.get(name, []):
            self.connection_list.addItem(f"{a}  —  {b}")
        self._refresh_flip_tab()

    def _refresh_flip_tab(self):
        all_kps = self._all_global_keypoints()
        self.flip_pairs = sanitize_flip_pairs(self.flip_pairs, all_kps)
        self.flip_list.clear()
        for a, b in self.flip_pairs:
            ia, ib = all_kps.index(a), all_kps.index(b)
            self.flip_list.addItem(f"[{ia}] {a}  ⇄  [{ib}] {b}")
        cur_a, cur_b = self.flip_a_combo.currentText(), self.flip_b_combo.currentText()
        self.flip_a_combo.clear()
        self.flip_b_combo.clear()
        self.flip_a_combo.addItems(all_kps)
        self.flip_b_combo.addItems(all_kps)
        if cur_a in all_kps:
            self.flip_a_combo.setCurrentText(cur_a)
        if cur_b in all_kps:
            self.flip_b_combo.setCurrentText(cur_b)
        elif len(all_kps) > 1:
            self.flip_b_combo.setCurrentIndex(1)
        flip_idx = compute_flip_idx(all_kps, self.flip_pairs)
        self.flip_preview.setText(f"Generated flip_idx ({len(all_kps)} slots): {flip_idx}")

    def add_kp(self):
        name = self.kp_name.text().strip()
        if name:
            self.kp_name.clear()
        else:
            name, ok = QInputDialog.getText(self, "Add keypoint", "Name:")
            name = name.strip()
            if not ok or not name:
                return
        cls = self.current_class()
        points = self._class_points(cls)
        if name in points:
            QMessageBox.warning(self, "Duplicate", "Keypoint already exists in this class.")
            return
        self.kp_entries[cls].append((None, name))
        self.refresh()
        self.kp_list.setCurrentRow(len(self.kp_entries[cls]) - 1)

    def rename_kp(self):
        idx = self.kp_list.currentRow()
        if idx < 0:
            return
        cls = self.current_class()
        entries = self.kp_entries[cls]
        orig_name, old = entries[idx]
        name, ok = QInputDialog.getText(self, "Rename keypoint", "New name:", text=old)
        name = name.strip()
        if not ok or not name or name == old:
            return
        if name in self._class_points(cls):
            QMessageBox.warning(self, "Duplicate", "Keypoint already exists in this class.")
            return
        entries[idx] = (orig_name, name)
        self.skeleton_map[cls] = [
            (name if a == old else a, name if b == old else b)
            for a, b in self.skeleton_map[cls]
        ]
        # Update flip_pairs if no other class still references `old`.
        if old not in self._all_global_keypoints():
            self.flip_pairs = [
                (name if a == old else a, name if b == old else b)
                for a, b in self.flip_pairs
            ]
        self.refresh()
        self.kp_list.setCurrentRow(idx)

    def remove_kp(self):
        idx = self.kp_list.currentRow()
        if idx < 0:
            return
        cls = self.current_class()
        _, old = self.kp_entries[cls].pop(idx)
        self.skeleton_map[cls] = [
            (a, b) for a, b in self.skeleton_map[cls] if old not in (a, b)
        ]
        self.refresh()
        if self.kp_entries[cls]:
            self.kp_list.setCurrentRow(min(idx, len(self.kp_entries[cls]) - 1))

    def move_kp(self, delta):
        idx = self.kp_list.currentRow()
        cls = self.current_class()
        entries = self.kp_entries[cls]
        j = idx + delta
        if idx < 0 or not 0 <= j < len(entries):
            return
        entries[idx], entries[j] = entries[j], entries[idx]
        self.refresh()
        self.kp_list.setCurrentRow(j)

    def add_connection(self):
        a, b = self.a_combo.currentText(), self.b_combo.currentText()
        if not a or not b or a == b:
            return
        conns = self.skeleton_map[self.current_class()]
        if (a, b) not in conns and (b, a) not in conns:
            conns.append((a, b))
            self.refresh()

    def remove_connection(self):
        idx = self.connection_list.currentRow()
        if idx >= 0:
            self.skeleton_map[self.current_class()].pop(idx)
            self.refresh()

    def add_flip_pair(self):
        a, b = self.flip_a_combo.currentText(), self.flip_b_combo.currentText()
        if not a or not b or a == b:
            return
        used = {kp for pair in self.flip_pairs for kp in pair}
        if a in used or b in used:
            QMessageBox.warning(
                self, "Already paired",
                "One of those keypoints is already in a symmetric pair. Remove the existing pair first."
            )
            return
        self.flip_pairs.append((a, b))
        self._refresh_flip_tab()

    def remove_flip_pair(self):
        idx = self.flip_list.currentRow()
        if idx >= 0:
            self.flip_pairs.pop(idx)
            self._refresh_flip_tab()


class AutoAnnotateDialog(QDialog):
    def __init__(self, last_model_path="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Model-assisted pre-annotation (YOLO Pose)")
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)

        form = QFormLayout()
        model_row = QHBoxLayout()
        self.model_edit = QLineEdit(last_model_path)
        self.model_edit.setPlaceholderText("Select YOLO Pose model (.pt, .onnx, .engine)…")
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_model)
        model_row.addWidget(self.model_edit, 1)
        model_row.addWidget(browse_btn)
        form.addRow("Model file:", model_row)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.05, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        form.addRow("Box confidence:", self.conf_spin)

        self.kp_conf_spin = QDoubleSpinBox()
        self.kp_conf_spin.setRange(0.0, 0.99)
        self.kp_conf_spin.setSingleStep(0.05)
        self.kp_conf_spin.setValue(0.25)
        form.addRow("Keypoint confidence:", self.kp_conf_spin)

        self.scope_combo = QComboBox()
        self.scope_combo.addItems([
            "Current image only",
            "All unannotated images in folder",
            "All images in folder",
        ])
        form.addRow("Scope:", self.scope_combo)

        self.merge_combo = QComboBox()
        self.merge_combo.addItems([
            "Replace existing annotations",
            "Append to existing annotations",
        ])
        form.addRow("Existing labels:", self.merge_combo)
        layout.addLayout(form)

        note = QLabel(
            "Requires 'ultralytics' installed in this Python environment. "
            "Predictions are matched to classes by name first, then class index."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Pose model", "", "YOLO Models (*.pt *.onnx *.engine);;All Files (*)"
        )
        if path:
            self.model_edit.setText(path)

    def _validate_and_accept(self):
        path = Path(self.model_edit.text().strip())
        if not path.is_file():
            QMessageBox.warning(self, "Invalid model", "Please select an existing model file.")
            return
        self.accept()


class ExportSplitDialog(QDialog):
    def __init__(self, default_dir="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export & Split YOLO Pose Dataset")
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)

        form = QFormLayout()
        out_row = QHBoxLayout()
        self.out_edit = QLineEdit(default_dir)
        self.out_edit.setPlaceholderText("Choose export folder…")
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_dir)
        out_row.addWidget(self.out_edit, 1)
        out_row.addWidget(browse_btn)
        form.addRow("Output folder:", out_row)

        self.train_spin = QSpinBox()
        self.train_spin.setRange(0, 100)
        self.train_spin.setValue(80)
        self.train_spin.setSuffix(" %")
        form.addRow("Train split:", self.train_spin)

        self.val_spin = QSpinBox()
        self.val_spin.setRange(0, 100)
        self.val_spin.setValue(15)
        self.val_spin.setSuffix(" %")
        form.addRow("Validation split:", self.val_spin)

        self.test_spin = QSpinBox()
        self.test_spin.setRange(0, 100)
        self.test_spin.setValue(5)
        self.test_spin.setSuffix(" %")
        form.addRow("Test split:", self.test_spin)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        form.addRow("Random seed:", self.seed_spin)

        self.only_annotated_cb = QCheckBox("Export only annotated images")
        self.only_annotated_cb.setChecked(True)
        form.addRow("", self.only_annotated_cb)
        layout.addLayout(form)

        self.sum_label = QLabel("Total: 100%")
        self.sum_label.setObjectName("muted")
        layout.addWidget(self.sum_label)
        for sp in (self.train_spin, self.val_spin, self.test_spin):
            sp.valueChanged.connect(self._update_sum)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Select export destination folder")
        if folder:
            self.out_edit.setText(folder)

    def _update_sum(self):
        total = self.train_spin.value() + self.val_spin.value() + self.test_spin.value()
        color = "#6ee7b7" if total == 100 else "#f87171"
        self.sum_label.setText(f"<span style='color:{color}'>Total: {total}%</span>")

    def _validate_and_accept(self):
        if not self.out_edit.text().strip():
            QMessageBox.warning(self, "Missing folder", "Please choose an output folder.")
            return
        total = self.train_spin.value() + self.val_spin.value() + self.test_spin.value()
        if total != 100:
            QMessageBox.warning(self, "Invalid split", "Train + Val + Test must equal 100%.")
            return
        self.accept()


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class YOLOPoseAnnotator(QMainWindow):
    MAX_UNDO = 60

    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Pose Annotator — PySide6 (v4)")
        self.resize(1640, 960)
        self.setMinimumSize(QSize(1120, 720))

        self.classes = DEFAULT_CLASSES.copy()
        self.keypoints_by_class = {n: DEFAULT_KEYPOINTS.copy() for n in self.classes}
        self.skeleton_by_class = {n: [] for n in self.classes}
        self.flip_pairs = []
        self.selected_class = 0

        self.image_files = []
        self.image_index = 0
        self.image = None
        self.image_width = self.image_height = 0
        self.image_dir = self.dataset_root = self.label_dir = None
        self.default_label_dir = None
        self._pending_label_dir = None
        self._config_custom_label_dir = None
        self.image_counts = []  # annotated object count per image

        self.annotations = []
        self.selected_annotation_index = None
        self.current_annotation = None
        self.mode = "idle"  # idle, bbox, keypoints, reposition_kp
        self.reposition_target = None  # (ann_index, kp_name)

        self.bbox_start = None
        self.bbox_current = None
        self._drag_state = None
        self._last_model_path = ""

        # Undo / redo stacks (per current image)
        self.undo_stack = []
        self.redo_stack = []

        # Display preferences
        self.show_labels = True
        self.show_skeleton = True
        self.show_crosshairs = True
        self.dot_radius = 5
        self.font_size = 10

        # Scene item references
        self.image_pixmap_item = None
        self.overlay_items = []
        self._handle_items = []
        self._preview_rect_item = None
        self._crosshair_h = None
        self._crosshair_v = None

        self._build_ui()
        self._build_shortcuts()
        self._refresh_classes()

    @property
    def global_keypoints(self):
        return compute_global_keypoints(self.classes, self.keypoints_by_class)

    @property
    def max_keypoints(self):
        return len(self.global_keypoints)

    def class_keypoints(self, class_id):
        return self.keypoints_by_class[self.classes[class_id]]

    def class_skeleton(self, class_id):
        return self.skeleton_by_class.get(self.classes[class_id], [])

    def _build_ui(self):
        toolbar = QToolBar("Main")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        groups = [
            [
                ("Open folder", self.open_folder),
                ("Save folder", self.select_save_folder),
                ("Save", self.save_annotations),
                ("Export split", self.export_split_dialog),
            ],
            [
                ("Draw box", self.start_annotation),
                ("Undo", self.undo),
                ("Redo", self.redo),
                ("Copy prev", self.copy_from_previous),
                ("Auto-annotate", self.auto_annotate),
                ("Delete last", self.delete_last),
            ],
            [
                ("Previous", self.previous_image),
                ("Next", self.next_image),
                ("Next unannotated", self.next_unannotated_image),
            ],
            [
                ("Classes", self.edit_classes),
                ("Keypoints", self.edit_keypoints),
            ],
            [
                ("Fit image", self.fit_image),
                ("100%", self.reset_zoom_100),
            ],
        ]
        for gi, group in enumerate(groups):
            if gi > 0:
                toolbar.addSeparator()
            for label, fn in group:
                act = QAction(label, self)
                act.triggered.connect(fn)
                toolbar.addAction(act)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        # --- Left panel: dataset images ---
        left = QWidget()
        left.setMinimumWidth(220)
        left.setMaximumWidth(330)
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("DATASET IMAGES"))
        self.folder_label = QLabel("Images: No folder selected")
        self.folder_label.setObjectName("muted")
        self.folder_label.setWordWrap(True)
        left_layout.addWidget(self.folder_label)

        self.save_folder_label = QLabel("Save to: (auto)")
        self.save_folder_label.setObjectName("muted")
        self.save_folder_label.setWordWrap(True)
        left_layout.addWidget(self.save_folder_label)

        save_dir_row = QHBoxLayout()
        select_save_btn = QPushButton("Save folder…")
        select_save_btn.setToolTip("Choose folder where YOLO .txt label files are loaded and saved (Ctrl+L)")
        select_save_btn.clicked.connect(self.select_save_folder)
        self.reset_save_btn = QPushButton("Default")
        self.reset_save_btn.setToolTip("Reset label save folder back to the dataset default")
        self.reset_save_btn.setEnabled(False)
        self.reset_save_btn.clicked.connect(self.reset_save_folder)
        save_dir_row.addWidget(select_save_btn, 1)
        save_dir_row.addWidget(self.reset_save_btn)
        left_layout.addLayout(save_dir_row)
        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self.select_image_row)
        left_layout.addWidget(self.image_list, 1)
        nav = QHBoxLayout()
        prev_btn = QPushButton("← Previous")
        nxt_btn = QPushButton("Next →")
        prev_btn.clicked.connect(self.previous_image)
        nxt_btn.clicked.connect(self.next_image)
        nav.addWidget(prev_btn)
        nav.addWidget(nxt_btn)
        left_layout.addLayout(nav)
        unann_btn = QPushButton("Next unannotated (U)")
        unann_btn.clicked.connect(self.next_unannotated_image)
        left_layout.addWidget(unann_btn)

        # --- Center panel: canvas ---
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(2, 2, 2, 2)
        self.scene = QGraphicsScene(self)
        self.view = AnnotationView(self.scene, self)
        center_layout.addWidget(self.view, 1)
        hint = QLabel(
            "W: box  •  Shift/Right-click: occluded kp (v=1)  •  N: skip  •  Backspace: step back  •  "
            "C: copy prev  •  U: next unannotated  •  Ctrl+Z/Y: undo/redo  •  Wheel: zoom  •  Space/Mid: pan"
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        center_layout.addWidget(hint)

        # --- Right panel: annotations & display ---
        right = QWidget()
        right.setMinimumWidth(250)
        right.setMaximumWidth(360)
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("ANNOTATION"))
        right_layout.addWidget(QLabel("Active class"))
        self.active_class_combo = QComboBox()
        self.active_class_combo.currentIndexChanged.connect(self.set_active_class)
        right_layout.addWidget(self.active_class_combo)
        self.mode_label = QLabel("Mode: idle")
        self.mode_label.setObjectName("muted")
        self.mode_label.setWordWrap(True)
        right_layout.addWidget(self.mode_label)

        right_layout.addWidget(QLabel("Objects in this image (right-click to edit)"))
        self.annotation_list = QListWidget()
        self.annotation_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.annotation_list.currentRowChanged.connect(self.on_annotation_list_selected)
        self.annotation_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.annotation_list.customContextMenuRequested.connect(self.on_annotation_list_context_menu)
        right_layout.addWidget(self.annotation_list, 1)

        obj_btns = QHBoxLayout()
        chg_cls_btn = QPushButton("Change class")
        chg_cls_btn.clicked.connect(self.change_selected_class)
        del_btn = QPushButton("Delete selected")
        del_btn.clicked.connect(self.delete_selected)
        obj_btns.addWidget(chg_cls_btn)
        obj_btns.addWidget(del_btn)
        right_layout.addLayout(obj_btns)

        # Display controls group
        disp_group = QGroupBox("Display")
        disp_layout = QVBoxLayout(disp_group)
        cb_row = QHBoxLayout()
        self.cb_labels = QCheckBox("Labels")
        self.cb_labels.setChecked(self.show_labels)
        self.cb_labels.toggled.connect(self._on_display_changed)
        self.cb_skeleton = QCheckBox("Skeleton")
        self.cb_skeleton.setChecked(self.show_skeleton)
        self.cb_skeleton.toggled.connect(self._on_display_changed)
        self.cb_crosshairs = QCheckBox("Crosshairs")
        self.cb_crosshairs.setChecked(self.show_crosshairs)
        self.cb_crosshairs.toggled.connect(self._on_display_changed)
        cb_row.addWidget(self.cb_labels)
        cb_row.addWidget(self.cb_skeleton)
        cb_row.addWidget(self.cb_crosshairs)
        disp_layout.addLayout(cb_row)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Dot:"))
        self.dot_spin = QSpinBox()
        self.dot_spin.setRange(2, 16)
        self.dot_spin.setValue(self.dot_radius)
        self.dot_spin.valueChanged.connect(self._on_display_changed)
        size_row.addWidget(self.dot_spin)
        size_row.addWidget(QLabel("Font:"))
        self.font_spin = QSpinBox()
        self.font_spin.setRange(6, 24)
        self.font_spin.setValue(self.font_size)
        self.font_spin.valueChanged.connect(self._on_display_changed)
        size_row.addWidget(self.font_spin)
        disp_layout.addLayout(size_row)
        right_layout.addWidget(disp_group)

        self.progress_label = QLabel("No image loaded")
        self.progress_label.setWordWrap(True)
        self.progress_label.setObjectName("muted")
        right_layout.addWidget(self.progress_label)

        splitter.addWidget(left)
        splitter.addWidget(center)
        splitter.addWidget(right)
        splitter.setSizes([260, 1060, 310])

        status = QStatusBar()
        self.setStatusBar(status)
        self.status_label = QLabel("Open an image folder to begin")
        self.zoom_label = QLabel("Zoom: 100%")
        self.zoom_label.setObjectName("muted")
        status.addWidget(self.status_label, 1)
        status.addPermanentWidget(self.zoom_label)

    def _input_widget_focused(self):
        return isinstance(QApplication.focusWidget(), (QLineEdit, QSpinBox, QDoubleSpinBox))

    def _guard_shortcut(self, fn):
        def wrapper():
            if self._input_widget_focused():
                return
            fn()
        return wrapper

    def _build_shortcuts(self):
        single_key = [
            ("A", self.previous_image),
            ("D", self.next_image),
            ("W", self.start_annotation),
            ("S", self.save_annotations),
            ("N", self.skip_keypoint),
            ("C", self.copy_from_previous),
            ("U", self.next_unannotated_image),
            ("F", self.fit_image),
            ("1", self.reset_zoom_100),
            ("Backspace", self.step_back_keypoint),
            ("Delete", self.delete_selected),
        ]
        for key, fn in single_key:
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(self._guard_shortcut(fn))

        always_active = [
            ("Ctrl+S", self.save_annotations),
            ("Ctrl+L", self.select_save_folder),
            ("Ctrl+Z", self.undo),
            ("Ctrl+Y", self.redo),
            ("Ctrl+Shift+Z", self.redo),
            ("Ctrl+0", self.reset_zoom_100),
            ("Escape", self.cancel_annotation),
        ]
        for key, fn in always_active:
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(fn)

    def _on_display_changed(self):
        self.show_labels = self.cb_labels.isChecked()
        self.show_skeleton = self.cb_skeleton.isChecked()
        self.show_crosshairs = self.cb_crosshairs.isChecked()
        self.dot_radius = self.dot_spin.value()
        self.font_size = self.font_spin.value()
        if not self.show_crosshairs:
            self.hide_crosshairs()
        self._redraw()

    # ------------------------------------------------------------------
    # Undo / Redo
    # ------------------------------------------------------------------

    def _clear_undo(self):
        self.undo_stack.clear()
        self.redo_stack.clear()

    def _push_undo(self, snapshot=None):
        if snapshot is None:
            snapshot = (copy.deepcopy(self.annotations), self.selected_annotation_index)
        self.undo_stack.append(snapshot)
        if len(self.undo_stack) > self.MAX_UNDO:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self):
        if self.mode == "keypoints":
            self.step_back_keypoint()
            return
        if self.mode != "idle":
            self.cancel_annotation()
            return
        if not self.undo_stack:
            self.statusBar().showMessage("Nothing to undo", 1500)
            return
        self.redo_stack.append((copy.deepcopy(self.annotations), self.selected_annotation_index))
        self.annotations, self.selected_annotation_index = self.undo_stack.pop()
        self._clamp_selected_index()
        self._redraw()
        self._sync_current_image_badge()
        self.update_status()
        self.statusBar().showMessage("Undid last action", 1500)

    def redo(self):
        if self.mode != "idle" or not self.redo_stack:
            return
        self.undo_stack.append((copy.deepcopy(self.annotations), self.selected_annotation_index))
        self.annotations, self.selected_annotation_index = self.redo_stack.pop()
        self._clamp_selected_index()
        self._redraw()
        self._sync_current_image_badge()
        self.update_status()
        self.statusBar().showMessage("Redid action", 1500)

    def _clamp_selected_index(self):
        if self.selected_annotation_index is not None:
            if not (0 <= self.selected_annotation_index < len(self.annotations)):
                self.selected_annotation_index = None

    # ------------------------------------------------------------------
    # Classes & Keypoints configuration
    # ------------------------------------------------------------------

    def _refresh_classes(self):
        self.active_class_combo.blockSignals(True)
        self.active_class_combo.clear()
        self.active_class_combo.addItems(self.classes)
        if self.classes:
            self.selected_class = max(0, min(self.selected_class, len(self.classes) - 1))
            self.active_class_combo.setCurrentIndex(self.selected_class)
        self.active_class_combo.blockSignals(False)

    def set_active_class(self, idx):
        if idx >= 0:
            self.selected_class = idx

    def edit_classes(self):
        if self.mode != "idle":
            QMessageBox.warning(
                self, "Annotation in progress",
                "Finish or cancel the current annotation before editing classes."
            )
            return
        dlg = ClassEditorDialog(self.classes, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        old_classes = list(self.classes)
        old_kp, old_sk = self.keypoints_by_class, self.skeleton_by_class
        old_global_kps = self.global_keypoints

        old_to_new_id = {
            orig_idx: new_idx
            for new_idx, (orig_idx, _) in enumerate(dlg.entries)
            if orig_idx is not None
        }
        removed_indices = [i for i in range(len(old_classes)) if i not in old_to_new_id]

        update_disk_labels = False
        label_files = (
            list(self.label_dir.glob("*.txt"))
            if self.label_dir and self.label_dir.exists()
            else []
        )
        if removed_indices and label_files:
            removed_names = ", ".join(old_classes[i] for i in removed_indices)
            reply = QMessageBox.question(
                self,
                "Update existing labels?",
                f"Removed class(es): {removed_names}\n\n"
                f"Update existing label files in:\n{self.label_dir}\n"
                "to remove deleted classes and remap remaining class IDs?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Cancel:
                return
            update_disk_labels = reply == QMessageBox.StandardButton.Yes

        new_classes = []
        new_kp = {}
        new_sk = {}
        for orig_idx, name in dlg.entries:
            new_classes.append(name)
            if orig_idx is not None:
                old_name = old_classes[orig_idx]
                new_kp[name] = list(old_kp.get(old_name, DEFAULT_KEYPOINTS.copy()))
                new_sk[name] = list(old_sk.get(old_name, []))
            else:
                new_kp[name] = DEFAULT_KEYPOINTS.copy()
                new_sk[name] = []

        self.classes = new_classes
        self.keypoints_by_class = new_kp
        self.skeleton_by_class = new_sk
        new_global_kps = self.global_keypoints
        self.flip_pairs = sanitize_flip_pairs(self.flip_pairs, new_global_kps)

        if self.selected_class in old_to_new_id:
            self.selected_class = old_to_new_id[self.selected_class]
        else:
            self.selected_class = max(0, min(self.selected_class, len(self.classes) - 1))

        if removed_indices or new_global_kps != old_global_kps:
            self._clear_undo()
            self._remap_in_memory_for_classes(old_to_new_id, old_global_kps, new_global_kps)
            if update_disk_labels:
                self._remap_label_files_on_disk(
                    label_files, old_global_kps, new_global_kps, old_to_new_id=old_to_new_id
                )
                self._refresh_all_image_badges()
            else:
                self._sync_current_image_badge()

        self._refresh_classes()
        self.save_configuration(silent=True)
        self._redraw()
        self.update_status()

    def _remap_in_memory_for_classes(self, old_to_new_id, old_global_kps, new_global_kps):
        remapped = []
        for ann in self.annotations:
            cid = ann.get("class_id")
            if cid not in old_to_new_id:
                continue
            new_ann = dict(ann)
            new_ann["class_id"] = old_to_new_id[cid]
            new_ann["keypoints"] = remap_keypoints_by_name(
                ann.get("keypoints", []), old_global_kps, new_global_kps, lambda: [0.0, 0.0, 0]
            )
            remapped.append(new_ann)
        self.annotations = remapped
        self.selected_annotation_index = None

    def _remap_label_files_on_disk(
        self, label_files, old_global_kps, new_global_kps,
        old_to_new_id=None, kp_entries_by_class_id=None
    ):
        for path in label_files:
            try:
                raw = path.read_text(encoding="utf-8")
            except OSError:
                continue
            updated = remap_label_file_text(
                raw,
                old_global_kps,
                new_global_kps,
                old_to_new_id=old_to_new_id,
                kp_entries_by_class_id=kp_entries_by_class_id,
            )
            try:
                path.write_text(updated, encoding="utf-8")
            except OSError:
                continue

    def edit_keypoints(self):
        if self.mode != "idle":
            QMessageBox.warning(
                self, "Annotation in progress",
                "Finish or cancel the current annotation before editing keypoints."
            )
            return
        dlg = KeypointEditorDialog(
            self.classes, self.keypoints_by_class, self.skeleton_by_class, self.flip_pairs, self
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        old_global_kps = self.global_keypoints
        new_kp_map = dlg.kp_map
        new_global_kps = compute_global_keypoints(self.classes, new_kp_map)
        kp_entries_by_cid = {
            cid: dlg.kp_entries[cls_name]
            for cid, cls_name in enumerate(self.classes)
        }
        any_rename = any(
            orig is not None and orig != curr
            for entries in dlg.kp_entries.values()
            for orig, curr in entries
        )
        schema_changed = (new_global_kps != old_global_kps) or any_rename

        update_disk_labels = False
        label_files = (
            list(self.label_dir.glob("*.txt"))
            if self.label_dir and self.label_dir.exists()
            else []
        )
        if schema_changed and label_files:
            reply = QMessageBox.question(
                self,
                "Update existing label files?",
                f"The dataset keypoint schema changed ({len(old_global_kps)} → {len(new_global_kps)} slots).\n\n"
                f"Automatically remap existing label files in:\n{self.label_dir}\n"
                "so saved keypoint positions stay aligned?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Cancel:
                return
            update_disk_labels = reply == QMessageBox.StandardButton.Yes

        self.keypoints_by_class = new_kp_map
        self.skeleton_by_class = dlg.skeleton_map
        self.flip_pairs = sanitize_flip_pairs(dlg.flip_pairs, new_global_kps)

        if schema_changed:
            self._clear_undo()
            for ann in self.annotations:
                cid = ann.get("class_id")
                entries = kp_entries_by_cid.get(cid, [])
                ann["keypoints"] = remap_keypoints_for_class(
                    ann.get("keypoints", []),
                    old_global_kps,
                    new_global_kps,
                    entries,
                    lambda: [0.0, 0.0, 0],
                )
            if update_disk_labels:
                self._remap_label_files_on_disk(
                    label_files,
                    old_global_kps,
                    new_global_kps,
                    kp_entries_by_class_id=kp_entries_by_cid,
                )

        self.save_configuration(silent=True)
        self.write_yaml()
        self._redraw()
        self.update_status()

    def config_path(self):
        root = self.dataset_root or Path.cwd()
        return root / "pose_config.json"

    def _is_custom_label_dir(self) -> bool:
        if self.label_dir is None or self.default_label_dir is None:
            return False
        try:
            return self.label_dir.resolve() != self.default_label_dir.resolve()
        except OSError:
            return self.label_dir != self.default_label_dir

    def save_configuration(self, silent=False):
        data = {
            "classes": self.classes,
            "keypoints_by_class": self.keypoints_by_class,
            "skeleton_by_class": self.skeleton_by_class,
            "flip_pairs": [list(p) for p in sanitize_flip_pairs(self.flip_pairs, self.global_keypoints)],
        }
        if self._is_custom_label_dir():
            data["custom_label_dir"] = str(self.label_dir)
        try:
            self.config_path().write_text(json.dumps(data, indent=2), encoding="utf-8")
            self.write_yaml()
            if not silent:
                QMessageBox.information(self, "Configuration", f"Saved:\n{self.config_path()}")
        except Exception as exc:
            QMessageBox.critical(self, "Save error", str(exc))

    def load_configuration(self):
        path = self.config_path()
        if not path.exists():
            return
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
            classes = cfg.get("classes", DEFAULT_CLASSES)
            if not isinstance(classes, list) or not classes or len(set(classes)) != len(classes):
                raise ValueError("Invalid class list in pose_config.json")
            if "keypoints_by_class" in cfg:
                kp_map = cfg["keypoints_by_class"]
                sk_map = cfg.get("skeleton_by_class", {})
            else:
                shared = cfg.get("keypoints", DEFAULT_KEYPOINTS)
                shared_sk = cfg.get("skeleton", [])
                kp_map = {n: shared[:] for n in classes}
                sk_map = {n: shared_sk[:] for n in classes}
            for name in classes:
                points = kp_map.get(name, DEFAULT_KEYPOINTS)
                if not isinstance(points, list) or len(points) != len(set(points)):
                    raise ValueError(f"Invalid keypoints for class {name}")
                if any(not isinstance(x, str) or not x.strip() for x in points):
                    raise ValueError(f"Invalid keypoint name in class {name}")
                for a, b in sk_map.get(name, []):
                    if a not in points or b not in points or a == b:
                        raise ValueError(f"Invalid skeleton connection in class {name}")
            self.classes = classes
            self.keypoints_by_class = {n: list(kp_map.get(n, DEFAULT_KEYPOINTS)) for n in classes}
            self.skeleton_by_class = {n: [tuple(c) for c in sk_map.get(n, [])] for n in classes}
            self.flip_pairs = sanitize_flip_pairs(
                cfg.get("flip_pairs", []),
                compute_global_keypoints(self.classes, self.keypoints_by_class),
            )
            raw_custom_dir = cfg.get("custom_label_dir")
            self._config_custom_label_dir = (
                raw_custom_dir if isinstance(raw_custom_dir, str) and raw_custom_dir.strip() else None
            )
            self.selected_class = 0
            self._refresh_classes()
        except Exception as exc:
            QMessageBox.warning(self, "Configuration error", str(exc))

    # ------------------------------------------------------------------
    # Dataset / Image Loading & Status Badges
    # ------------------------------------------------------------------

    def _count_label_objects(self, image_path: Path) -> int:
        if not self.label_dir:
            return 0
        lbl = self.label_dir / f"{image_path.stem}.txt"
        if not lbl.exists():
            return 0
        try:
            return sum(1 for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip())
        except OSError:
            return 0

    def _format_image_list_item(self, item: QListWidgetItem, filename: str, count: int):
        if count > 0:
            item.setText(f"✓ [{count}]  {filename}")
            item.setForeground(QBrush(QColor("#6ee7b7")))
        else:
            item.setText(f"○       {filename}")
            item.setForeground(QBrush(QColor("#9aa5b5")))

    def _refresh_all_image_badges(self):
        self.image_counts = [self._count_label_objects(p) for p in self.image_files]
        self.image_list.blockSignals(True)
        for i, path in enumerate(self.image_files):
            item = self.image_list.item(i)
            if item is not None:
                self._format_image_list_item(item, path.name, self.image_counts[i])
        self.image_list.blockSignals(False)

    def _sync_current_image_badge(self):
        if not self.image_files or not (0 <= self.image_index < len(self.image_counts)):
            return
        count = len(self.annotations)
        self.image_counts[self.image_index] = count
        item = self.image_list.item(self.image_index)
        if item is not None:
            self._format_image_list_item(item, self.image_files[self.image_index].name, count)

    def _update_folder_labels(self):
        if self.image_dir is not None:
            self.folder_label.setText(f"Images: {self.image_dir}")
        else:
            self.folder_label.setText("Images: No folder selected")
        if self.label_dir is not None:
            tag = " (custom)" if self._is_custom_label_dir() else ""
            self.save_folder_label.setText(f"Save to{tag}: {self.label_dir}")
        else:
            self.save_folder_label.setText("Save to: (auto)")
        self.reset_save_btn.setEnabled(self._is_custom_label_dir())

    def select_save_folder(self):
        if self.mode != "idle":
            QMessageBox.warning(
                self, "Annotation in progress",
                "Finish or cancel the current annotation before changing the save folder."
            )
            return
        start_dir = str(self.label_dir or self.image_dir or Path.cwd())
        folder = QFileDialog.getExistingDirectory(self, "Select label save folder", start_dir)
        if not folder:
            return
        self._apply_new_label_dir(Path(folder))

    def reset_save_folder(self):
        if self.mode != "idle":
            QMessageBox.warning(
                self, "Annotation in progress",
                "Finish or cancel the current annotation before changing the save folder."
            )
            return
        if self.default_label_dir is None:
            return
        self._apply_new_label_dir(self.default_label_dir)

    def _apply_new_label_dir(self, new_dir: Path):
        if self.label_dir is not None:
            try:
                if new_dir.resolve() == self.label_dir.resolve():
                    self.statusBar().showMessage("Already saving labels to this folder.", 2000)
                    return
            except OSError:
                if new_dir == self.label_dir:
                    return

        try:
            new_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.critical(self, "Folder error", f"Cannot access or create folder:\n{exc}")
            return

        # If no image folder is open yet, store as pending custom save folder.
        if not self.image_files:
            self._pending_label_dir = new_dir
            self.label_dir = new_dir
            self._update_folder_labels()
            self.statusBar().showMessage(f"Label save folder set to: {new_dir}", 3000)
            return

        old_dir = self.label_dir
        existing_in_old = [
            old_dir / f"{p.stem}.txt"
            for p in self.image_files
            if old_dir is not None and (old_dir / f"{p.stem}.txt").is_file()
        ]
        has_current_in_mem = bool(self.annotations)

        copy_to_new = False
        overwrite_conflicts = True
        if existing_in_old or has_current_in_mem:
            msg = QMessageBox(self)
            msg.setWindowTitle("Switch label save folder")
            if existing_in_old:
                msg.setText(
                    f"Found {len(existing_in_old)} existing label file(s) in the previous save folder.\n\n"
                    f"New folder:\n{new_dir}\n\n"
                    "Would you like to copy existing labels into the new folder, "
                    "or switch and load labels from the new folder as-is?"
                )
                btn_copy = msg.addButton("Copy existing labels", QMessageBox.ButtonRole.AcceptRole)
            else:
                msg.setText(
                    f"The current image has {len(self.annotations)} annotation(s) in memory.\n\n"
                    f"New folder:\n{new_dir}\n\n"
                    "Save them to the new folder, or switch and load labels from the new folder?"
                )
                btn_copy = msg.addButton("Save current to new folder", QMessageBox.ButtonRole.AcceptRole)
            btn_switch = msg.addButton("Switch without copying", QMessageBox.ButtonRole.ActionRole)
            msg.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            msg.exec()
            clicked = msg.clickedButton()
            if clicked == btn_copy:
                copy_to_new = True
            elif clicked == btn_switch:
                copy_to_new = False
            else:
                return

        # Always persist current image to old folder first so nothing is lost.
        if self.image is not None and old_dir is not None:
            self.save_annotations(silent=True)

        if copy_to_new and old_dir is not None:
            conflicts = [
                p for p in self.image_files
                if (old_dir / f"{p.stem}.txt").is_file() and (new_dir / f"{p.stem}.txt").is_file()
            ]
            if conflicts:
                reply = QMessageBox.question(
                    self,
                    "Overwrite existing labels?",
                    f"{len(conflicts)} label file(s) already exist in:\n{new_dir}\n\n"
                    "Overwrite those existing files?",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No
                    | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.No,
                )
                if reply == QMessageBox.StandardButton.Cancel:
                    return
                overwrite_conflicts = reply == QMessageBox.StandardButton.Yes
            copied = copy_matching_label_files(
                self.image_files, old_dir, new_dir, overwrite=overwrite_conflicts
            )
            self.label_dir = new_dir
            if self.image is not None and has_current_in_mem and not (new_dir / f"{self.image_files[self.image_index].stem}.txt").exists():
                self.save_annotations(silent=True)
            self.load_existing_annotations()
            self._clear_undo()
            self.selected_annotation_index = None
            self.statusBar().showMessage(f"Switched save folder ({copied} label file(s) copied).", 3500)
        else:
            self.label_dir = new_dir
            self.load_existing_annotations()
            self._clear_undo()
            self.selected_annotation_index = None
            self.statusBar().showMessage(f"Save folder set to: {new_dir}", 3000)

        self._refresh_all_image_badges()
        self._update_folder_labels()
        self.save_configuration(silent=True)
        self._redraw()
        self.update_status()

    def open_folder(self):
        if self.mode != "idle":
            QMessageBox.warning(
                self, "Annotation in progress",
                "Finish or cancel the current annotation before opening a new folder."
            )
            return
        folder = QFileDialog.getExistingDirectory(self, "Select images folder")
        if not folder:
            return
        image_dir = Path(folder)
        files = sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            QMessageBox.warning(self, "No images", "No supported images were found in this folder.")
            return
        if self.image is not None:
            self.save_annotations(silent=True)

        self.image_dir = image_dir
        self.image_files = files
        self.dataset_root = (
            image_dir.parent.parent if image_dir.parent.name == "images" else image_dir.parent
        )
        self.default_label_dir = self.dataset_root / "labels" / image_dir.name
        self._config_custom_label_dir = None
        self.load_configuration()

        had_pending = self._pending_label_dir is not None
        self.label_dir = resolve_label_dir(
            self.dataset_root, image_dir, self._pending_label_dir, self._config_custom_label_dir
        )
        self._pending_label_dir = None
        self.label_dir.mkdir(parents=True, exist_ok=True)
        self._refresh_classes()

        self.image_counts = [self._count_label_objects(p) for p in files]
        self.image_list.blockSignals(True)
        self.image_list.clear()
        for i, path in enumerate(files):
            item = QListWidgetItem()
            self._format_image_list_item(item, path.name, self.image_counts[i])
            self.image_list.addItem(item)
        self.image_list.blockSignals(False)

        self._update_folder_labels()
        self.image_index = 0
        self.image_list.setCurrentRow(0)
        self.load_current_image()
        if had_pending:
            self.save_configuration(silent=True)
        else:
            self.write_yaml()

    def write_yaml(self):
        if not self.dataset_root or not self.classes:
            return
        train_rel, val_rel = resolve_dynamic_yaml_paths(self.dataset_root, self.image_dir)
        text = build_yaml_text(
            self.dataset_root,
            self.classes,
            self.global_keypoints,
            self.flip_pairs,
            train_rel=train_rel,
            val_rel=val_rel,
        )
        (self.dataset_root / "data.yaml").write_text(text, encoding="utf-8")

    def select_image_row(self, row):
        if row < 0 or row >= len(self.image_files) or row == self.image_index:
            return
        if self.mode != "idle":
            QMessageBox.warning(
                self, "Annotation in progress",
                "Finish or cancel the current annotation before changing images."
            )
            self.image_list.blockSignals(True)
            self.image_list.setCurrentRow(self.image_index)
            self.image_list.blockSignals(False)
            return
        self.save_annotations(silent=True)
        self.image_index = row
        self.load_current_image()

    def load_current_image(self):
        if not self.image_files:
            return
        self.cancel_annotation(redraw=False)
        self._clear_undo()
        self.selected_annotation_index = None
        path = self.image_files[self.image_index]
        image = read_image_unicode(path)
        if image is None:
            QMessageBox.critical(self, "Image error", f"Cannot read:\n{path}")
            return
        self.image = image
        self.image_height, self.image_width = image.shape[:2]
        self._set_background()
        self.load_existing_annotations()
        self._sync_current_image_badge()
        self._redraw()
        self.fit_image()
        self.update_status()

    def _set_background(self):
        self.scene.clear()
        self.overlay_items.clear()
        self._handle_items.clear()
        self._preview_rect_item = None
        qimg = qimage_from_bgr(self.image)
        pixmap = QPixmap.fromImage(qimg)
        self.image_pixmap_item = self.scene.addPixmap(pixmap)
        self.image_pixmap_item.setZValue(-100)
        self.scene.setSceneRect(QRectF(0, 0, self.image_width, self.image_height))

        # Dedicated live crosshair items (updated cheaply on mouse move).
        ch_pen = QPen(QColor(220, 230, 245, 140), 1, Qt.PenStyle.DashLine)
        ch_pen.setCosmetic(True)
        self._crosshair_h = self.scene.addLine(0, 0, self.image_width, 0, ch_pen)
        self._crosshair_v = self.scene.addLine(0, 0, 0, self.image_height, ch_pen)
        self._crosshair_h.setZValue(50)
        self._crosshair_v.setZValue(50)
        self._crosshair_h.setVisible(False)
        self._crosshair_v.setVisible(False)

    def load_existing_annotations(self):
        self.annotations = []
        path = self.label_dir / (self.image_files[self.image_index].stem + ".txt")
        if not path.exists():
            return
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return
        self.annotations = parse_yolo_pose_text(
            text, len(self.classes), self.max_keypoints, self.image_width, self.image_height
        )

    # ------------------------------------------------------------------
    # Copy from Previous Image & Next Unannotated
    # ------------------------------------------------------------------

    def copy_from_previous(self):
        if self.image is None or self.mode != "idle":
            return
        if self.image_index <= 0:
            self.statusBar().showMessage("No previous image to copy from.", 2000)
            return
        prev_path = self.label_dir / (self.image_files[self.image_index - 1].stem + ".txt")
        if not prev_path.exists():
            self.statusBar().showMessage("Previous image has no annotations.", 2000)
            return
        prev_anns = parse_yolo_pose_text(
            prev_path.read_text(encoding="utf-8"),
            len(self.classes),
            self.max_keypoints,
            self.image_width,
            self.image_height,
        )
        if not prev_anns:
            self.statusBar().showMessage("Previous image has no annotations.", 2000)
            return

        replace = True
        if self.annotations:
            msg = QMessageBox(self)
            msg.setWindowTitle("Copy annotations from previous image")
            msg.setText(
                f"This image already has {len(self.annotations)} object(s). "
                f"Copy {len(prev_anns)} object(s) from previous image?"
            )
            btn_replace = msg.addButton("Replace", QMessageBox.ButtonRole.AcceptRole)
            btn_append = msg.addButton("Append", QMessageBox.ButtonRole.ActionRole)
            msg.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            msg.exec()
            clicked = msg.clickedButton()
            if clicked == btn_replace:
                replace = True
            elif clicked == btn_append:
                replace = False
            else:
                return

        self._push_undo()
        if replace:
            self.annotations = prev_anns
        else:
            self.annotations.extend(prev_anns)
        self.selected_annotation_index = len(self.annotations) - 1 if self.annotations else None
        self._sync_current_image_badge()
        self._redraw()
        self.update_status()
        self.statusBar().showMessage(f"Copied {len(prev_anns)} object(s) from previous image.", 2500)

    def next_unannotated_image(self):
        if not self.image_files:
            return
        if self.mode != "idle":
            QMessageBox.warning(
                self, "Annotation in progress", "Finish or cancel the current annotation first."
            )
            return
        self.save_annotations(silent=True)
        n = len(self.image_files)
        for offset in range(1, n + 1):
            idx = (self.image_index + offset) % n
            if self.image_counts[idx] == 0:
                if idx == self.image_index:
                    self.statusBar().showMessage("Current image is the only unannotated image.", 2000)
                    return
                self.image_index = idx
                self.image_list.blockSignals(True)
                self.image_list.setCurrentRow(self.image_index)
                self.image_list.blockSignals(False)
                self.load_current_image()
                return
        QMessageBox.information(self, "All done", "All images in this folder have annotations!")

    # ------------------------------------------------------------------
    # Annotation Creation, Keypoint Placement & Editing
    # ------------------------------------------------------------------

    def start_annotation(self):
        if self.image is None or self.mode != "idle":
            return
        if not self.classes or self.max_keypoints < 1:
            QMessageBox.warning(self, "Setup required", "Add at least one class and one keypoint.")
            return
        self.selected_annotation_index = None
        self.current_annotation = {"bbox": None, "keypoints": [], "class_id": None}
        self.mode = "bbox"
        self.bbox_start = self.bbox_current = None
        self.view.setCursor(Qt.CursorShape.CrossCursor)
        self._redraw()
        self.update_status()
        self.status_label.setText("Draw a bounding box by dragging on the image.")

    def _clamp_point(self, p: QPointF) -> QPointF:
        return QPointF(
            max(0.0, min(float(p.x()), float(self.image_width))),
            max(0.0, min(float(p.y()), float(self.image_height))),
        )

    def _hit_radius(self) -> float:
        return max(5.0, 9.0 / self.view.current_zoom())

    def _bbox_handles(self, bbox):
        x1, y1, x2, y2 = bbox
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        return {
            "nw": (x1, y1), "n": (mx, y1), "ne": (x2, y1),
            "e": (x2, my), "se": (x2, y2), "s": (mx, y2),
            "sw": (x1, y2), "w": (x1, my),
        }

    def _handle_cursor(self, handle_name: str):
        mapping = {
            "nw": Qt.CursorShape.SizeFDiagCursor,
            "se": Qt.CursorShape.SizeFDiagCursor,
            "ne": Qt.CursorShape.SizeBDiagCursor,
            "sw": Qt.CursorShape.SizeBDiagCursor,
            "n": Qt.CursorShape.SizeVerCursor,
            "s": Qt.CursorShape.SizeVerCursor,
            "e": Qt.CursorShape.SizeHorCursor,
            "w": Qt.CursorShape.SizeHorCursor,
        }
        return mapping.get(handle_name, Qt.CursorShape.ArrowCursor)

    def _hit_test_keypoint(self, pos: QPointF, ann_indices=None):
        r = self._hit_radius()
        r2 = r * r
        g_kps = self.global_keypoints
        if ann_indices is None:
            ann_indices = list(range(len(self.annotations) - 1, -1, -1))
        best = None
        best_d2 = r2
        for idx in ann_indices:
            if not (0 <= idx < len(self.annotations)):
                continue
            ann = self.annotations[idx]
            cid = ann.get("class_id", 0)
            if not (0 <= cid < len(self.classes)):
                continue
            pts = ann.get("keypoints", [])
            for kp_name in self.class_keypoints(cid):
                try:
                    gi = g_kps.index(kp_name)
                except ValueError:
                    continue
                if gi >= len(pts):
                    continue
                x, y, v = pts[gi]
                if v <= 0:
                    continue
                d2 = (pos.x() - x) ** 2 + (pos.y() - y) ** 2
                if d2 <= best_d2:
                    best_d2 = d2
                    best = (idx, gi, kp_name)
        return best

    def _hit_test_handle(self, pos: QPointF, ann_idx: int):
        if ann_idx is None or not (0 <= ann_idx < len(self.annotations)):
            return None
        r = self._hit_radius()
        r2 = r * r
        best_h = None
        best_d2 = r2
        for hname, (hx, hy) in self._bbox_handles(self.annotations[ann_idx]["bbox"]).items():
            d2 = (pos.x() - hx) ** 2 + (pos.y() - hy) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_h = hname
        return best_h

    def _hit_test_bbox(self, pos: QPointF):
        """Return index of smallest bounding box containing pos, or None."""
        candidates = []
        for idx, ann in enumerate(self.annotations):
            x1, y1, x2, y2 = ann["bbox"]
            if x1 <= pos.x() <= x2 and y1 <= pos.y() <= y2:
                area = max(1.0, (x2 - x1) * (y2 - y1))
                candidates.append((area, idx))
        if not candidates:
            return None
        candidates.sort(key=lambda t: t[0])
        return candidates[0][1]

    def _update_crosshairs(self, pos: QPointF):
        if self._crosshair_h is None or self._crosshair_v is None:
            return
        active = self.show_crosshairs and self.mode in ("bbox", "keypoints", "reposition_kp")
        self._crosshair_h.setVisible(active)
        self._crosshair_v.setVisible(active)
        if active:
            p = self._clamp_point(pos)
            self._crosshair_h.setLine(0.0, p.y(), float(self.image_width), p.y())
            self._crosshair_v.setLine(p.x(), 0.0, p.x(), float(self.image_height))

    def hide_crosshairs(self):
        if self._crosshair_h is not None:
            self._crosshair_h.setVisible(False)
        if self._crosshair_v is not None:
            self._crosshair_v.setVisible(False)

    def canvas_press(self, pos: QPointF, modifiers=Qt.KeyboardModifier.NoModifier):
        if self.image is None:
            return
        pos = self._clamp_point(pos)
        is_occluded = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)

        if self.mode == "bbox":
            self.bbox_start = pos
            self.bbox_current = pos
            self._update_bbox_preview()
            return

        if self.mode == "keypoints":
            self._add_keypoint(pos, visibility=1 if is_occluded else 2)
            return

        if self.mode == "reposition_kp" and self.reposition_target is not None:
            self._apply_reposition_keypoint(pos, visibility=1 if is_occluded else 2)
            return

        # Idle mode: interactive selection & dragging
        # 1) Keypoint of currently selected object
        if self.selected_annotation_index is not None:
            hit_kp = self._hit_test_keypoint(pos, [self.selected_annotation_index])
            if hit_kp is not None:
                ann_idx, g_idx, kp_name = hit_kp
                self._drag_state = {
                    "type": "keypoint",
                    "ann_idx": ann_idx,
                    "g_idx": g_idx,
                    "kp_name": kp_name,
                    "start_pos": pos,
                    "snapshot": (copy.deepcopy(self.annotations), self.selected_annotation_index),
                    "moved": False,
                }
                return
            # 2) Resize handle of currently selected object
            hit_h = self._hit_test_handle(pos, self.selected_annotation_index)
            if hit_h is not None:
                ann = self.annotations[self.selected_annotation_index]
                self._drag_state = {
                    "type": "resize",
                    "ann_idx": self.selected_annotation_index,
                    "handle": hit_h,
                    "orig_bbox": list(ann["bbox"]),
                    "start_pos": pos,
                    "snapshot": (copy.deepcopy(self.annotations), self.selected_annotation_index),
                    "moved": False,
                }
                return

        # 3) Keypoint of any other object
        hit_kp = self._hit_test_keypoint(pos)
        if hit_kp is not None:
            ann_idx, g_idx, kp_name = hit_kp
            self.selected_annotation_index = ann_idx
            self._drag_state = {
                "type": "keypoint",
                "ann_idx": ann_idx,
                "g_idx": g_idx,
                "kp_name": kp_name,
                "start_pos": pos,
                "snapshot": (copy.deepcopy(self.annotations), ann_idx),
                "moved": False,
            }
            self._redraw()
            return

        # 4) Inside any bounding box -> select (and allow translating on drag)
        hit_box = self._hit_test_bbox(pos)
        if hit_box is not None:
            self.selected_annotation_index = hit_box
            ann = self.annotations[hit_box]
            self._drag_state = {
                "type": "move",
                "ann_idx": hit_box,
                "start_pos": pos,
                "orig_bbox": list(ann["bbox"]),
                "orig_kps": copy.deepcopy(ann["keypoints"]),
                "snapshot": (copy.deepcopy(self.annotations), hit_box),
                "moved": False,
            }
            self._redraw()
            self.update_status()
            return

        # 5) Clicked empty background -> deselect
        if self.selected_annotation_index is not None:
            self.selected_annotation_index = None
            self._redraw()
            self.update_status()

    def canvas_move(self, pos: QPointF):
        if self.image is None:
            return
        self._update_crosshairs(pos)

        if self.mode == "bbox" and self.bbox_start is not None:
            self.bbox_current = self._clamp_point(pos)
            self._update_bbox_preview()
            return

        if self._drag_state is not None:
            p = self._clamp_point(pos)
            dtype = self._drag_state["type"]
            ann = self.annotations[self._drag_state["ann_idx"]]
            if dtype == "keypoint":
                g_idx = self._drag_state["g_idx"]
                ann["keypoints"][g_idx][0] = p.x()
                ann["keypoints"][g_idx][1] = p.y()
                self._drag_state["moved"] = True
                self._redraw()
            elif dtype == "resize":
                x1, y1, x2, y2 = self._drag_state["orig_bbox"]
                h = self._drag_state["handle"]
                if "w" in h:
                    x1 = p.x()
                if "e" in h:
                    x2 = p.x()
                if "n" in h:
                    y1 = p.y()
                if "s" in h:
                    y2 = p.y()
                nx1, nx2 = sorted((x1, x2))
                ny1, ny2 = sorted((y1, y2))
                if nx2 - nx1 >= 2 and ny2 - ny1 >= 2:
                    ann["bbox"] = [nx1, ny1, nx2, ny2]
                    self._drag_state["moved"] = True
                    self._redraw()
            elif dtype == "move":
                sp = self._drag_state["start_pos"]
                dx = p.x() - sp.x()
                dy = p.y() - sp.y()
                if not self._drag_state["moved"] and (dx * dx + dy * dy) < (4.0 / self.view.current_zoom()) ** 2:
                    return
                ox1, oy1, ox2, oy2 = self._drag_state["orig_bbox"]
                dx = max(-ox1, min(dx, self.image_width - ox2))
                dy = max(-oy1, min(dy, self.image_height - oy2))
                ann["bbox"] = [ox1 + dx, oy1 + dy, ox2 + dx, oy2 + dy]
                new_kps = []
                for kx, ky, kv in self._drag_state["orig_kps"]:
                    if kv > 0:
                        nx = max(0.0, min(kx + dx, float(self.image_width)))
                        ny = max(0.0, min(ky + dy, float(self.image_height)))
                        new_kps.append([nx, ny, kv])
                    else:
                        new_kps.append([0.0, 0.0, 0])
                ann["keypoints"] = new_kps
                self._drag_state["moved"] = True
                self._redraw()
            return

        # Hover cursor feedback in idle mode
        if self.mode == "idle":
            if self.selected_annotation_index is not None:
                if self._hit_test_keypoint(pos, [self.selected_annotation_index]) is not None:
                    self.view.setCursor(Qt.CursorShape.PointingHandCursor)
                    return
                h = self._hit_test_handle(pos, self.selected_annotation_index)
                if h is not None:
                    self.view.setCursor(self._handle_cursor(h))
                    return
            if self._hit_test_keypoint(pos) is not None:
                self.view.setCursor(Qt.CursorShape.PointingHandCursor)
                return
            hit_box = self._hit_test_bbox(pos)
            if hit_box is not None and hit_box == self.selected_annotation_index:
                self.view.setCursor(Qt.CursorShape.SizeAllCursor)
                return
            self.view.setCursor(Qt.CursorShape.ArrowCursor)
        else:
            self.view.setCursor(Qt.CursorShape.CrossCursor)

    def canvas_release(self, pos: QPointF):
        if self._drag_state is not None:
            state = self._drag_state
            self._drag_state = None
            if state["moved"]:
                self._push_undo(state["snapshot"])
                self.update_status()
            return

        if self.mode != "bbox" or self.bbox_start is None:
            return
        end = self._clamp_point(pos)
        x1, x2 = sorted((self.bbox_start.x(), end.x()))
        y1, y2 = sorted((self.bbox_start.y(), end.y()))
        self.bbox_start = self.bbox_current = None
        if self._preview_rect_item is not None:
            self.scene.removeItem(self._preview_rect_item)
            self._preview_rect_item = None
        if x2 - x1 < 2 or y2 - y1 < 2:
            self.cancel_annotation()
            return
        self.current_annotation["bbox"] = [x1, y1, x2, y2]
        dlg = ClassPickerDialog(self.classes, self.selected_class, self)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.class_id is None:
            self.cancel_annotation()
            return
        cid = dlg.class_id
        self.selected_class = cid
        self.active_class_combo.setCurrentIndex(cid)
        self.current_annotation["class_id"] = cid
        self.current_annotation["keypoints"] = []
        self.current_annotation["keypoint_names"] = self.class_keypoints(cid).copy()
        self.mode = "keypoints"
        self._redraw()
        self.next_keypoint()

    def canvas_right_click(self, pos: QPointF, global_pos):
        if self.image is None:
            return
        clamped = self._clamp_point(pos)
        if self.mode == "keypoints":
            # Right-click places an occluded keypoint (v=1).
            self._add_keypoint(clamped, visibility=1)
            return
        if self.mode == "reposition_kp" and self.reposition_target is not None:
            self._apply_reposition_keypoint(clamped, visibility=1)
            return
        if self.mode != "idle":
            return

        # Check keypoint hit first
        hit_kp = self._hit_test_keypoint(clamped)
        if hit_kp is not None:
            ann_idx, g_idx, kp_name = hit_kp
            self.selected_annotation_index = ann_idx
            self._redraw()
            self._show_keypoint_context_menu(ann_idx, g_idx, kp_name, global_pos)
            return

        # Check bbox hit
        hit_box = self._hit_test_bbox(clamped)
        if hit_box is not None:
            self.selected_annotation_index = hit_box
            self._redraw()
            self._show_object_context_menu(hit_box, global_pos)

    def _show_keypoint_context_menu(self, ann_idx, g_idx, kp_name, global_pos):
        ann = self.annotations[ann_idx]
        v = int(ann["keypoints"][g_idx][2])
        menu = QMenu(self)
        title = menu.addAction(f"Keypoint: {kp_name} (v={v})")
        title.setEnabled(False)
        menu.addSeparator()
        if v != 2:
            act_vis = menu.addAction("Mark Visible (v=2)")
            act_vis.triggered.connect(lambda: self._set_keypoint_visibility(ann_idx, g_idx, 2))
        if v != 1:
            act_occ = menu.addAction("Mark Occluded (v=1)")
            act_occ.triggered.connect(lambda: self._set_keypoint_visibility(ann_idx, g_idx, 1))
        act_clear = menu.addAction("Clear / Mark Not Labeled (v=0)")
        act_clear.triggered.connect(lambda: self._set_keypoint_visibility(ann_idx, g_idx, 0))
        menu.addSeparator()
        act_cls = menu.addAction("Change object class…")
        act_cls.triggered.connect(lambda: self.change_object_class(ann_idx))
        act_del = menu.addAction("Delete object")
        act_del.triggered.connect(lambda: self._delete_annotation_index(ann_idx))
        menu.exec(global_pos)

    def _show_object_context_menu(self, ann_idx, global_pos):
        ann = self.annotations[ann_idx]
        cid = ann["class_id"]
        cls_name = self.classes[cid] if 0 <= cid < len(self.classes) else "unknown"
        menu = QMenu(self)
        hdr = menu.addAction(f"Object #{ann_idx + 1}: {cls_name}")
        hdr.setEnabled(False)
        menu.addSeparator()

        act_cls = menu.addAction("Change class…")
        act_cls.triggered.connect(lambda: self.change_object_class(ann_idx))

        kp_menu = menu.addMenu("Place / replace keypoint")
        vis_menu = menu.addMenu("Set keypoint visibility")
        g_kps = self.global_keypoints
        pts = ann.get("keypoints", [])
        for kp_name in self.class_keypoints(cid):
            try:
                gi = g_kps.index(kp_name)
                v = int(pts[gi][2]) if gi < len(pts) else 0
            except ValueError:
                gi, v = -1, 0
            badge = {0: "skipped", 1: "occluded", 2: "visible"}.get(v, str(v))
            act_place = kp_menu.addAction(f"{kp_name}  [{badge}]")
            act_place.triggered.connect(
                lambda checked=False, i=ann_idx, k=kp_name: self.start_reposition_keypoint(i, k)
            )
            if gi >= 0 and v > 0:
                sub = vis_menu.addMenu(f"{kp_name}  [v={v}]")
                a2 = sub.addAction("Visible (v=2)")
                a2.triggered.connect(lambda checked=False, i=ann_idx, g=gi: self._set_keypoint_visibility(i, g, 2))
                a1 = sub.addAction("Occluded (v=1)")
                a1.triggered.connect(lambda checked=False, i=ann_idx, g=gi: self._set_keypoint_visibility(i, g, 1))
                a0 = sub.addAction("Clear (v=0)")
                a0.triggered.connect(lambda checked=False, i=ann_idx, g=gi: self._set_keypoint_visibility(i, g, 0))
        if vis_menu.isEmpty():
            empty = vis_menu.addAction("(no placed keypoints)")
            empty.setEnabled(False)

        menu.addSeparator()
        act_del = menu.addAction("Delete object")
        act_del.triggered.connect(lambda: self._delete_annotation_index(ann_idx))
        menu.exec(global_pos)

    def _set_keypoint_visibility(self, ann_idx: int, g_idx: int, vis: int):
        if not (0 <= ann_idx < len(self.annotations)):
            return
        self._push_undo()
        pts = self.annotations[ann_idx]["keypoints"]
        if g_idx < len(pts):
            if vis == 0:
                pts[g_idx] = [0.0, 0.0, 0]
            else:
                pts[g_idx][2] = vis
        self._redraw()
        self.update_status()

    def start_reposition_keypoint(self, ann_idx: int, kp_name: str):
        if self.mode != "idle" or not (0 <= ann_idx < len(self.annotations)):
            return
        self.selected_annotation_index = ann_idx
        self.reposition_target = (ann_idx, kp_name)
        self.mode = "reposition_kp"
        self.view.setCursor(Qt.CursorShape.CrossCursor)
        self.mode_label.setText(f"Mode: place '{kp_name}'")
        self.status_label.setText(
            f"Click to place '{kp_name}' (Left: visible v=2 • Shift/Right-click: occluded v=1 • Esc: cancel)"
        )
        self._redraw()

    def _apply_reposition_keypoint(self, pos: QPointF, visibility: int):
        ann_idx, kp_name = self.reposition_target
        self.reposition_target = None
        self.mode = "idle"
        self.hide_crosshairs()
        self.view.setCursor(Qt.CursorShape.ArrowCursor)
        if not (0 <= ann_idx < len(self.annotations)):
            self._redraw()
            return
        try:
            g_idx = self.global_keypoints.index(kp_name)
        except ValueError:
            self._redraw()
            return
        self._push_undo()
        ann = self.annotations[ann_idx]
        while len(ann["keypoints"]) < self.max_keypoints:
            ann["keypoints"].append([0.0, 0.0, 0])
        ann["keypoints"][g_idx] = [pos.x(), pos.y(), visibility]
        self._redraw()
        self.update_status()

    def change_selected_class(self):
        if self.mode != "idle" or self.selected_annotation_index is None:
            return
        self.change_object_class(self.selected_annotation_index)

    def change_object_class(self, ann_idx: int):
        if self.mode != "idle" or not (0 <= ann_idx < len(self.annotations)):
            return
        ann = self.annotations[ann_idx]
        dlg = ClassPickerDialog(self.classes, ann["class_id"], self)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.class_id is None:
            return
        new_cid = dlg.class_id
        if new_cid == ann["class_id"]:
            return
        self._push_undo()
        g_kps = self.global_keypoints
        allowed = set(self.class_keypoints(new_cid))
        new_pts = []
        for i, kp_name in enumerate(g_kps):
            if kp_name in allowed and i < len(ann["keypoints"]):
                new_pts.append(list(ann["keypoints"][i]))
            else:
                new_pts.append([0.0, 0.0, 0])
        ann["class_id"] = new_cid
        ann["keypoints"] = new_pts
        self.selected_class = new_cid
        self.active_class_combo.setCurrentIndex(new_cid)
        self._redraw()
        self.update_status()

    def _add_keypoint(self, pos: QPointF, visibility: int = 2):
        cid = self.current_annotation["class_id"]
        points = self.class_keypoints(cid)
        idx = len(self.current_annotation["keypoints"])
        if idx >= len(points):
            return
        p = self._clamp_point(pos)
        self.current_annotation["keypoints"].append([p.x(), p.y(), visibility])
        self.next_keypoint()

    def step_back_keypoint(self):
        if self.mode != "keypoints" or self.current_annotation is None:
            return
        kps = self.current_annotation.get("keypoints", [])
        if kps:
            kps.pop()
            self.next_keypoint()
            self.statusBar().showMessage("Stepped back to previous keypoint.", 1500)

    def next_keypoint(self):
        cid = self.current_annotation["class_id"]
        names = self.class_keypoints(cid)
        idx = len(self.current_annotation["keypoints"])
        if idx >= len(names):
            self._push_undo()
            local = self.current_annotation["keypoints"]
            global_pts = [[0.0, 0.0, 0] for _ in self.global_keypoints]
            for i, name in enumerate(names):
                global_pts[self.global_keypoints.index(name)] = local[i]
            self.current_annotation["keypoints"] = global_pts
            self.current_annotation.pop("keypoint_names", None)
            self.annotations.append(self.current_annotation)
            self.selected_annotation_index = len(self.annotations) - 1
            self.current_annotation = None
            self.mode = "idle"
            self.hide_crosshairs()
            self.view.setCursor(Qt.CursorShape.ArrowCursor)
            self._sync_current_image_badge()
            self._redraw()
            self.update_status()
            return
        self.mode_label.setText(f"Mode: keypoint {idx + 1}/{len(names)} — {names[idx]}")
        self.status_label.setText(
            f"{self.classes[cid]}: click '{names[idx]}' (Left: visible • Shift/Right-click: occluded • N: skip • Backspace: step back)"
        )
        self._redraw()

    def skip_keypoint(self):
        if self.mode != "keypoints" or self.current_annotation is None:
            return
        self.current_annotation["keypoints"].append([0.0, 0.0, 0])
        self.next_keypoint()

    def cancel_annotation(self, redraw=True):
        self.current_annotation = None
        self.reposition_target = None
        self.mode = "idle"
        self.bbox_start = self.bbox_current = None
        self._drag_state = None
        if self._preview_rect_item is not None:
            self.scene.removeItem(self._preview_rect_item)
            self._preview_rect_item = None
        self.hide_crosshairs()
        self.view.setCursor(Qt.CursorShape.ArrowCursor)
        if redraw and self.image is not None:
            self._redraw()
            self.update_status()

    def _delete_annotation_index(self, idx: int):
        if self.mode != "idle" or not (0 <= idx < len(self.annotations)):
            return
        self._push_undo()
        self.annotations.pop(idx)
        if self.annotations:
            self.selected_annotation_index = min(idx, len(self.annotations) - 1)
        else:
            self.selected_annotation_index = None
        self._sync_current_image_badge()
        self._redraw()
        self.update_status()

    def delete_last(self):
        if self.mode != "idle":
            self.cancel_annotation()
        elif self.annotations:
            self._delete_annotation_index(len(self.annotations) - 1)

    def delete_selected(self):
        if self.mode != "idle":
            return
        row = self.selected_annotation_index
        if row is None:
            list_row = self.annotation_list.currentRow()
            if 0 <= list_row < len(self.annotations):
                row = list_row
        if row is not None and 0 <= row < len(self.annotations):
            self._delete_annotation_index(row)
        else:
            self.statusBar().showMessage("No object selected to delete.", 1500)

    def on_annotation_list_selected(self, row: int):
        if self.mode != "idle":
            return
        new_sel = row if 0 <= row < len(self.annotations) else None
        if new_sel != self.selected_annotation_index:
            self.selected_annotation_index = new_sel
            self._redraw()
            self.update_status()

    def on_annotation_list_context_menu(self, pos):
        if self.mode != "idle":
            return
        item = self.annotation_list.itemAt(pos)
        if item is None:
            return
        row = self.annotation_list.row(item)
        if 0 <= row < len(self.annotations):
            self.selected_annotation_index = row
            self._redraw()
            self._show_object_context_menu(row, self.annotation_list.mapToGlobal(pos))

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _update_bbox_preview(self):
        if self.bbox_start is None or self.bbox_current is None:
            return
        x1, x2 = sorted((self.bbox_start.x(), self.bbox_current.x()))
        y1, y2 = sorted((self.bbox_start.y(), self.bbox_current.y()))
        rect = QRectF(x1, y1, x2 - x1, y2 - y1)
        if self._preview_rect_item is None:
            pen = QPen(QColor("#ffc857"), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self._preview_rect_item = self.scene.addRect(rect, pen)
            self._preview_rect_item.setZValue(15)
        else:
            self._preview_rect_item.setRect(rect)

    def _add_text(self, x, y, text, color):
        font = QFont("Segoe UI", self.font_size, QFont.Weight.Bold)
        item = self.scene.addText(text, font)
        item.setDefaultTextColor(QColor(color))
        item.setPos(x + 4, max(0.0, y - self.font_size * 2.1))
        item.setZValue(10)
        self.overlay_items.append(item)

    def _draw_annotation(self, ann, temporary=False, selected=False):
        bbox = ann.get("bbox")
        if not bbox:
            return
        x1, y1, x2, y2 = bbox
        cid = ann.get("class_id", 0)
        name = self.classes[cid] if 0 <= cid < len(self.classes) else "unknown"
        base_color = QColor("#ffc857") if temporary else QColor(class_color_hex(cid))

        if selected:
            # Subtle tinted fill + bold border for selected object
            fill = QColor(base_color)
            fill.setAlpha(32)
            pen = QPen(base_color, 3)
            pen.setCosmetic(True)
            rect = self.scene.addRect(QRectF(x1, y1, x2 - x1, y2 - y1), pen, QBrush(fill))
        else:
            pen = QPen(base_color, 2)
            pen.setCosmetic(True)
            rect = self.scene.addRect(QRectF(x1, y1, x2 - x1, y2 - y1), pen)
        rect.setZValue(3 if selected else 2)
        self.overlay_items.append(rect)

        self._add_text(x1, y1, name, base_color.name())
        if not (0 <= cid < len(self.classes)):
            return

        names = self.class_keypoints(cid)
        pts = ann.get("keypoints", [])
        local_names = ann.get("keypoint_names") or self.global_keypoints

        def get_point(kp_name):
            try:
                idx = local_names.index(kp_name)
                return pts[idx] if idx < len(pts) else [0.0, 0.0, 0]
            except ValueError:
                return [0.0, 0.0, 0]

        if self.show_skeleton:
            sk_pen = QPen(QColor("#ffb454" if not selected else "#fde047"), 2.5 if selected else 2)
            sk_pen.setCosmetic(True)
            for a, b in self.class_skeleton(cid):
                pa, pb = get_point(a), get_point(b)
                if pa[2] > 0 and pb[2] > 0:
                    line = self.scene.addLine(pa[0], pa[1], pb[0], pb[1], sk_pen)
                    line.setZValue(4)
                    self.overlay_items.append(line)

        r = float(self.dot_radius)
        for kp_name in names:
            x, y, v = get_point(kp_name)
            vi = int(v)
            if vi <= 0:
                continue
            if vi == 1:
                # Occluded keypoint: hollow amber ring
                dot_pen = QPen(QColor("#f59e0b"), 2)
                dot_pen.setCosmetic(True)
                dot_brush = QBrush(QColor(23, 26, 33, 190))
            else:
                # Visible keypoint: solid crimson dot with white outline
                dot_pen = QPen(QColor("#ffffff"), 1.5 if selected else 1)
                dot_pen.setCosmetic(True)
                dot_brush = QBrush(QColor("#ff4d6d"))
            dot = self.scene.addEllipse(x - r, y - r, 2 * r, 2 * r, dot_pen, dot_brush)
            dot.setZValue(7 if selected else 6)
            self.overlay_items.append(dot)
            if self.show_labels:
                lbl = f"{kp_name} (occ)" if vi == 1 else kp_name
                self._add_text(x + r + 2, y + self.font_size * 0.6, lbl, "#fde68a" if vi == 1 else "#ffffff")

    def _update_selection_handles(self):
        for item in self._handle_items:
            self.scene.removeItem(item)
        self._handle_items.clear()
        if (
            self.image is None
            or self.mode != "idle"
            or self.selected_annotation_index is None
            or not (0 <= self.selected_annotation_index < len(self.annotations))
        ):
            return
        ann = self.annotations[self.selected_annotation_index]
        hs = max(3.5, 5.0 / self.view.current_zoom())
        pen = QPen(QColor("#11151c"), 1.2)
        pen.setCosmetic(True)
        brush = QBrush(QColor("#ffffff"))
        for _, (hx, hy) in self._bbox_handles(ann["bbox"]).items():
            h_item = self.scene.addRect(QRectF(hx - hs, hy - hs, 2 * hs, 2 * hs), pen, brush)
            h_item.setZValue(12)
            self._handle_items.append(h_item)

    def _redraw(self):
        if self.image is None:
            return
        for item in self.overlay_items:
            self.scene.removeItem(item)
        self.overlay_items.clear()

        for i, ann in enumerate(self.annotations):
            self._draw_annotation(ann, selected=(i == self.selected_annotation_index))
        if self.current_annotation and self.current_annotation.get("bbox"):
            self._draw_annotation(self.current_annotation, temporary=True)
        self._update_selection_handles()

        self.annotation_list.blockSignals(True)
        self.annotation_list.clear()
        for i, ann in enumerate(self.annotations):
            cid = ann["class_id"]
            cls_name = self.classes[cid] if 0 <= cid < len(self.classes) else "unknown"
            placed = sum(1 for _, _, v in ann.get("keypoints", []) if int(v) > 0)
            total_cls_kps = len(self.class_keypoints(cid)) if 0 <= cid < len(self.classes) else 0
            item = QListWidgetItem(f"{i + 1}. {cls_name}  ({placed}/{total_cls_kps} kps)")
            item.setForeground(QBrush(QColor(class_color_hex(cid))))
            self.annotation_list.addItem(item)
        if self.selected_annotation_index is not None and 0 <= self.selected_annotation_index < len(self.annotations):
            self.annotation_list.setCurrentRow(self.selected_annotation_index)
        else:
            self.annotation_list.setCurrentRow(-1)
        self.annotation_list.blockSignals(False)

        if self.mode == "idle":
            self.mode_label.setText("Mode: idle")

    # ------------------------------------------------------------------
    # Zoom / View Controls
    # ------------------------------------------------------------------

    def on_view_zoom_changed(self):
        pct = int(round(self.view.current_zoom() * 100))
        self.zoom_label.setText(f"Zoom: {pct}%")
        self._update_selection_handles()

    def fit_image(self):
        if self.image is not None:
            self.view.resetTransform()
            self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self.on_view_zoom_changed()

    def reset_zoom_100(self):
        if self.image is not None:
            self.view.resetTransform()
            self.on_view_zoom_changed()

    # ------------------------------------------------------------------
    # Save & Navigation
    # ------------------------------------------------------------------

    def save_annotations(self, silent=False):
        if self.image is None or self.label_dir is None:
            return
        if self.mode != "idle":
            if not silent:
                QMessageBox.warning(
                    self, "Incomplete annotation",
                    "Finish or cancel the current annotation before saving."
                )
            return
        lines = format_yolo_pose_lines(
            self.annotations, self.max_keypoints, self.image_width, self.image_height
        )
        self.label_dir.mkdir(parents=True, exist_ok=True)
        path = self.label_dir / (self.image_files[self.image_index].stem + ".txt")
        path.write_text("\n".join(lines), encoding="utf-8")
        self._sync_current_image_badge()
        self.status_label.setText(f"Saved {path.name}")
        if not silent:
            self.statusBar().showMessage(f"Saved {path}", 2500)

    def previous_image(self):
        if not self.image_files or self.image_index <= 0:
            return
        if self.mode != "idle":
            QMessageBox.warning(
                self, "Annotation in progress", "Finish or cancel the current annotation first."
            )
            return
        self.save_annotations(silent=True)
        self.image_index -= 1
        self.image_list.blockSignals(True)
        self.image_list.setCurrentRow(self.image_index)
        self.image_list.blockSignals(False)
        self.load_current_image()

    def next_image(self):
        if not self.image_files or self.image_index >= len(self.image_files) - 1:
            return
        if self.mode != "idle":
            QMessageBox.warning(
                self, "Annotation in progress", "Finish or cancel the current annotation first."
            )
            return
        self.save_annotations(silent=True)
        self.image_index += 1
        self.image_list.blockSignals(True)
        self.image_list.setCurrentRow(self.image_index)
        self.image_list.blockSignals(False)
        self.load_current_image()

    # ------------------------------------------------------------------
    # Model-Assisted Pre-Annotation (Ultralytics YOLO Pose)
    # ------------------------------------------------------------------

    def _predictions_to_annotations(self, result, model_names, kp_conf: float):
        anns = []
        if result.boxes is None or len(result.boxes) == 0:
            return anns
        xyxy = result.boxes.xyxy.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)
        kps_xy = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else None
        kps_conf = (
            result.keypoints.conf.cpu().numpy()
            if (result.keypoints is not None and result.keypoints.conf is not None)
            else None
        )
        lower_classes = {name.casefold(): i for i, name in enumerate(self.classes)}
        g_kps = self.global_keypoints

        for i in range(len(xyxy)):
            pred_cid = int(cls_ids[i])
            mapped_cid = None
            if isinstance(model_names, dict) and pred_cid in model_names:
                pred_name = str(model_names[pred_cid]).casefold()
                if pred_name in lower_classes:
                    mapped_cid = lower_classes[pred_name]
            if mapped_cid is None:
                if 0 <= pred_cid < len(self.classes):
                    mapped_cid = pred_cid
                else:
                    continue

            x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
            global_pts = [[0.0, 0.0, 0] for _ in g_kps]
            if kps_xy is not None and i < len(kps_xy):
                pts_i = kps_xy[i]
                confs_i = kps_conf[i] if kps_conf is not None else None
                cls_kps = self.class_keypoints(mapped_cid)
                cls_kp_set = set(cls_kps)

                if len(pts_i) == len(g_kps) and len(cls_kps) != len(g_kps):
                    # Model trained on dataset-wide global keypoint union
                    for gi, kp_name in enumerate(g_kps):
                        if kp_name not in cls_kp_set:
                            continue
                        px, py = float(pts_i[gi][0]), float(pts_i[gi][1])
                        c = float(confs_i[gi]) if confs_i is not None else 1.0
                        if (px > 0 or py > 0) and c >= kp_conf:
                            global_pts[gi] = [px, py, 2]
                else:
                    # Map predicted keypoints in order to the class's keypoints
                    limit = min(len(pts_i), len(cls_kps))
                    for ki in range(limit):
                        px, py = float(pts_i[ki][0]), float(pts_i[ki][1])
                        c = float(confs_i[ki]) if confs_i is not None else 1.0
                        if (px > 0 or py > 0) and c >= kp_conf:
                            gi = g_kps.index(cls_kps[ki])
                            global_pts[gi] = [px, py, 2]

            anns.append({"bbox": [x1, y1, x2, y2], "keypoints": global_pts, "class_id": mapped_cid})
        return anns

    def auto_annotate(self):
        if not self.image_files or self.image is None:
            QMessageBox.information(self, "No images", "Open an image folder first.")
            return
        if self.mode != "idle":
            QMessageBox.warning(
                self, "Annotation in progress", "Finish or cancel the current annotation first."
            )
            return

        dlg = AutoAnnotateDialog(self._last_model_path, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        model_path = dlg.model_edit.text().strip()
        self._last_model_path = model_path
        conf = dlg.conf_spin.value()
        kp_conf = dlg.kp_conf_spin.value()
        scope_idx = dlg.scope_combo.currentIndex()
        replace = dlg.merge_combo.currentIndex() == 0

        try:
            from ultralytics import YOLO
        except ImportError:
            QMessageBox.critical(
                self,
                "Ultralytics not installed",
                "Model-assisted pre-annotation requires the 'ultralytics' package.\n\n"
                "Install it with:\n    pip install ultralytics",
            )
            return

        try:
            model = YOLO(model_path)
        except Exception as exc:
            QMessageBox.critical(self, "Model load error", f"Failed to load model:\n{exc}")
            return

        if scope_idx == 0:
            target_indices = [self.image_index]
        elif scope_idx == 1:
            self.save_annotations(silent=True)
            target_indices = [i for i, cnt in enumerate(self.image_counts) if cnt == 0]
        else:
            self.save_annotations(silent=True)
            target_indices = list(range(len(self.image_files)))

        if not target_indices:
            QMessageBox.information(self, "Nothing to annotate", "No images matched the selected scope.")
            return

        progress = QProgressDialog("Running YOLO Pose inference…", "Cancel", 0, len(target_indices), self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(200)

        total_added = 0
        processed = 0
        for step, idx in enumerate(target_indices):
            if progress.wasCanceled():
                break
            img_path = self.image_files[idx]
            progress.setLabelText(f"Annotating {img_path.name} ({step + 1}/{len(target_indices)})…")
            progress.setValue(step)
            QApplication.processEvents()

            img = self.image if idx == self.image_index else read_image_unicode(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            try:
                results = model.predict(img, conf=conf, verbose=False)
            except Exception as exc:
                QMessageBox.warning(self, "Inference error", f"{img_path.name}: {exc}")
                continue
            if not results:
                continue
            pred_anns = self._predictions_to_annotations(results[0], model.names, kp_conf)
            total_added += len(pred_anns)
            processed += 1

            if idx == self.image_index:
                self._push_undo()
                if replace:
                    self.annotations = pred_anns
                else:
                    self.annotations.extend(pred_anns)
                self.selected_annotation_index = None
                self.save_annotations(silent=True)
            else:
                lbl_path = self.label_dir / f"{img_path.stem}.txt"
                if replace or not lbl_path.exists():
                    merged = pred_anns
                else:
                    existing = parse_yolo_pose_text(
                        lbl_path.read_text(encoding="utf-8"),
                        len(self.classes), self.max_keypoints, w, h,
                    )
                    merged = existing + pred_anns
                lines = format_yolo_pose_lines(merged, self.max_keypoints, w, h)
                lbl_path.write_text("\n".join(lines), encoding="utf-8")
                self.image_counts[idx] = len(merged)
                item = self.image_list.item(idx)
                if item is not None:
                    self._format_image_list_item(item, img_path.name, len(merged))

        progress.setValue(len(target_indices))
        self._sync_current_image_badge()
        self._redraw()
        self.update_status()
        QMessageBox.information(
            self, "Auto-annotation complete",
            f"Processed {processed} image(s) and generated {total_added} object prediction(s)."
        )

    # ------------------------------------------------------------------
    # Export / Split Dataset
    # ------------------------------------------------------------------

    def export_split_dialog(self):
        if not self.image_files or not self.label_dir:
            QMessageBox.information(self, "No dataset", "Open an image folder before exporting.")
            return
        if self.mode != "idle":
            QMessageBox.warning(
                self, "Annotation in progress", "Finish or cancel the current annotation first."
            )
            return
        self.save_annotations(silent=True)
        default_out = str((self.dataset_root or Path.cwd()) / "yolo_pose_export")
        dlg = ExportSplitDialog(default_out, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        out_dir = Path(dlg.out_edit.text().strip())
        try:
            counts = export_split_dataset(
                self.image_files,
                self.label_dir,
                out_dir,
                self.classes,
                self.keypoints_by_class,
                self.skeleton_by_class,
                self.flip_pairs,
                train_pct=dlg.train_spin.value(),
                val_pct=dlg.val_spin.value(),
                test_pct=dlg.test_spin.value(),
                only_annotated=dlg.only_annotated_cb.isChecked(),
                seed=dlg.seed_spin.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export error", str(exc))
            return

        summary = "\n".join(f"  • {k}: {v} image(s)" for k, v in counts.items())
        QMessageBox.information(
            self,
            "Export complete",
            f"Exported dataset to:\n{out_dir}\n\n{summary}\n\n"
            "Generated data.yaml and pose_config.json.",
        )

    # ------------------------------------------------------------------
    # Status & Close
    # ------------------------------------------------------------------

    def update_status(self):
        if not self.image_files:
            return
        path = self.image_files[self.image_index]
        annotated_imgs = sum(1 for c in self.image_counts if c > 0)
        self.progress_label.setText(
            f"Image {self.image_index + 1}/{len(self.image_files)} "
            f"({annotated_imgs}/{len(self.image_files)} annotated)\n"
            f"{len(self.annotations)} objects in current image\n"
            f"{self.max_keypoints} dataset keypoint slots"
        )
        if self.mode == "idle":
            self.mode_label.setText("Mode: idle")
            self.status_label.setText(
                f"{path.name}  |  {self.image_index + 1}/{len(self.image_files)}  |  "
                f"Objects: {len(self.annotations)}  |  Mode: idle"
            )

    def closeEvent(self, event):
        if self.mode == "idle" and self.image is not None:
            self.save_annotations(silent=True)
        self.save_configuration(silent=True)
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)
    window = YOLOPoseAnnotator()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
