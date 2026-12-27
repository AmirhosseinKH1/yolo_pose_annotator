#!/usr/bin/env python3
"""
YOLO Pose Annotator - PySide6 edition

Features:
- Modern dark desktop interface
- Dataset folder selection (expects images/train or any image folder)
- Per-class keypoint definitions and skeleton connections
- Searchable class selection immediately after drawing each bounding box
- YOLO Pose label read/write
- Dataset-wide stable union of keypoint names; unused class keypoints are 0 0 0
- Zoom with mouse wheel, pan with middle mouse button or Space + drag
- Cached QPixmap background and QGraphicsView scene rendering
- Autosave when navigating between images
- pose_config.json and data.yaml generation

Install:
    pip install pyside6 opencv-python numpy

Run:
    python yolo_pose_annotator_updated.py
"""

import json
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
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QGraphicsEllipseItem, QGraphicsLineItem, QGraphicsPixmapItem,
    QGraphicsRectItem, QGraphicsScene, QGraphicsTextItem, QGraphicsView,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPushButton, QSplitter, QStatusBar, QToolBar, QVBoxLayout,
    QWidget, QInputDialog, QAbstractItemView
)

APP_STYLE = """
QMainWindow, QDialog, QWidget {
    background: #171a21; color: #e6e9ef; font-family: "Segoe UI"; font-size: 10pt;
}
QToolBar { background: #202530; border: 0; spacing: 6px; padding: 7px; }
QPushButton {
    background: #2b3443; color: #edf2f7; border: 1px solid #3b4658;
    border-radius: 6px; padding: 7px 12px;
}
QPushButton:hover { background: #37445a; }
QPushButton:pressed { background: #465773; }
QPushButton:disabled { color: #77808e; background: #222833; }
QLineEdit, QComboBox, QListWidget {
    background: #202631; color: #e6e9ef; border: 1px solid #3b4658;
    border-radius: 5px; padding: 6px;
}
QListWidget::item { padding: 6px; }
QListWidget::item:selected { background: #315d91; }
QLabel#muted { color: #9aa5b5; }
QStatusBar { background: #202530; color: #b8c2d1; }
QToolButton { color: #e6e9ef; }
"""

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_CLASSES = ["object"]
DEFAULT_KEYPOINTS = ["point_1", "point_2", "point_3"]


def qimage_from_bgr(image: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


class AnnotationView(QGraphicsView):
    """Image canvas with zoom, pan and mouse-position signals."""
    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.owner = parent
        self.setRenderHints(QPainter.RenderHint.Antialiasing |
                            QPainter.RenderHint.TextAntialiasing |
                            QPainter.RenderHint.SmoothPixmapTransform)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setBackgroundBrush(QBrush(QColor("#11151c")))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self._panning = False
        self._pan_pos = None
        self._space_down = False

    def wheelEvent(self, event):
        if self.scene().items():
            factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            current = self.transform().m11()
            if 0.04 < current * factor < 20:
                self.scale(factor, factor)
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
            self.owner.canvas_press(self.mapToScene(event.position().toPoint()))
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
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.owner:
            self.owner.canvas_release(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self._space_down = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self._space_down = False
            if not self._panning:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().keyReleaseEvent(event)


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
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                   QDialogButtonBox.StandardButton.Cancel)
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
            self.list.addItem(f"{i}: {name}")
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
    def __init__(self, classes, kp_map, skeleton_map, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Keypoints and skeletons by class")
        self.resize(760, 600)
        self.classes = list(classes)
        self.kp_map = {k: list(v) for k, v in kp_map.items()}
        self.skeleton_map = {k: [tuple(x) for x in v] for k, v in skeleton_map.items()}
        root = QVBoxLayout(self)
        form = QFormLayout()
        self.class_combo = QComboBox()
        self.class_combo.addItems(self.classes)
        form.addRow("Class:", self.class_combo)
        root.addLayout(form)
        split = QSplitter()
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addWidget(QLabel("Keypoints (order is important)"))
        self.kp_list = QListWidget()
        ll.addWidget(self.kp_list, 1)
        self.kp_name = QLineEdit()
        self.kp_name.setPlaceholderText("Keypoint name")
        ll.addWidget(self.kp_name)
        kp_buttons = QHBoxLayout()
        for label, fn in [
            ("Add", self.add_kp), ("Rename", self.rename_kp),
            ("Remove", self.remove_kp), ("↑", lambda: self.move_kp(-1)),
            ("↓", lambda: self.move_kp(1))
        ]:
            b = QPushButton(label); b.clicked.connect(fn); kp_buttons.addWidget(b)
        ll.addLayout(kp_buttons)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addWidget(QLabel("Skeleton connections"))
        self.connection_list = QListWidget()
        rl.addWidget(self.connection_list, 1)
        self.a_combo, self.b_combo = QComboBox(), QComboBox()
        rl.addWidget(QLabel("Connect keypoints"))
        cr = QHBoxLayout(); cr.addWidget(self.a_combo); cr.addWidget(self.b_combo)
        rl.addLayout(cr)
        cb = QHBoxLayout()
        add_conn, del_conn = QPushButton("Add connection"), QPushButton("Remove")
        add_conn.clicked.connect(self.add_connection)
        del_conn.clicked.connect(self.remove_connection)
        cb.addWidget(add_conn); cb.addWidget(del_conn); rl.addLayout(cb)
        split.addWidget(left); split.addWidget(right); split.setSizes([380, 380])
        root.addWidget(split, 1)
        note = QLabel("YOLO Pose uses one fixed keypoint tensor for the dataset. The app maps class-specific names into a dataset-wide union; unused slots are written as 0 0 0.")
        note.setObjectName("muted"); note.setWordWrap(True)
        root.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.class_combo.currentTextChanged.connect(self.refresh)
        self.refresh()

    def current_class(self):
        return self.class_combo.currentText()

    def refresh(self):
        name = self.current_class()
        points = self.kp_map.get(name, [])
        self.kp_list.clear()
        for i, kp in enumerate(points):
            self.kp_list.addItem(f"{i}: {kp}")
        self.a_combo.clear(); self.b_combo.clear()
        self.a_combo.addItems(points); self.b_combo.addItems(points)
        if len(points) > 1:
            self.b_combo.setCurrentIndex(1)
        self.connection_list.clear()
        for a, b in self.skeleton_map.get(name, []):
            self.connection_list.addItem(f"{a}  —  {b}")

    def add_kp(self):
        name, ok = QInputDialog.getText(self, "Add keypoint", "Name:")
        name = name.strip()
        points = self.kp_map[self.current_class()]
        if ok and name:
            if name in points:
                QMessageBox.warning(self, "Duplicate", "Keypoint already exists.")
                return
            points.append(name); self.refresh()

    def rename_kp(self):
        idx = self.kp_list.currentRow()
        if idx < 0: return
        points = self.kp_map[self.current_class()]
        old = points[idx]
        name, ok = QInputDialog.getText(self, "Rename keypoint", "New name:", text=old)
        name = name.strip()
        if not ok or not name: return
        if name in points and name != old:
            QMessageBox.warning(self, "Duplicate", "Keypoint already exists."); return
        points[idx] = name
        self.skeleton_map[self.current_class()] = [
            (name if a == old else a, name if b == old else b)
            for a, b in self.skeleton_map[self.current_class()]
        ]
        self.refresh()

    def remove_kp(self):
        idx = self.kp_list.currentRow()
        if idx < 0: return
        points = self.kp_map[self.current_class()]
        old = points.pop(idx)
        self.skeleton_map[self.current_class()] = [
            (a, b) for a, b in self.skeleton_map[self.current_class()] if old not in (a, b)
        ]
        self.refresh()

    def move_kp(self, delta):
        idx = self.kp_list.currentRow()
        points = self.kp_map[self.current_class()]
        j = idx + delta
        if idx < 0 or not 0 <= j < len(points): return
        points[idx], points[j] = points[j], points[idx]
        self.refresh(); self.kp_list.setCurrentRow(j)

    def add_connection(self):
        a, b = self.a_combo.currentText(), self.b_combo.currentText()
        if not a or not b or a == b: return
        conns = self.skeleton_map[self.current_class()]
        if (a, b) not in conns and (b, a) not in conns:
            conns.append((a, b)); self.refresh()

    def remove_connection(self):
        idx = self.connection_list.currentRow()
        if idx >= 0:
            self.skeleton_map[self.current_class()].pop(idx)
            self.refresh()


class YOLOPoseAnnotator(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Pose Annotator — PySide6")
        self.resize(1600, 950)
        self.setMinimumSize(QSize(1100, 700))

        self.classes = DEFAULT_CLASSES.copy()
        self.keypoints_by_class = {n: DEFAULT_KEYPOINTS.copy() for n in self.classes}
        self.skeleton_by_class = {n: [] for n in self.classes}
        self.selected_class = 0

        self.image_files = []
        self.image_index = 0
        self.image = None
        self.image_width = self.image_height = 0
        self.image_dir = self.dataset_root = self.label_dir = None
        self.annotations = []
        self.current_annotation = None
        self.mode = "idle"  # idle, bbox, keypoints
        self.bbox_start = None
        self.bbox_current = None
        self.image_pixmap_item = None
        self.overlay_items = []
        self._build_ui()
        self._build_shortcuts()
        self._refresh_classes()

    @property
    def global_keypoints(self):
        ordered = []
        for cls in self.classes:
            for kp in self.keypoints_by_class.get(cls, []):
                if kp not in ordered:
                    ordered.append(kp)
        return ordered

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
        actions = [
            ("Open folder", self.open_folder), ("Save", self.save_annotations),
            ("Draw box", self.start_annotation), ("Previous", self.previous_image),
            ("Next", self.next_image), ("Delete last", self.delete_last),
            ("Classes", self.edit_classes), ("Keypoints", self.edit_keypoints),
            ("Fit image", self.fit_image),
        ]
        for label, fn in actions:
            act = QAction(label, self); act.triggered.connect(fn); toolbar.addAction(act)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        left = QWidget(); left.setMinimumWidth(210); left.setMaximumWidth(310)
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("DATASET IMAGES"))
        self.folder_label = QLabel("No folder selected")
        self.folder_label.setObjectName("muted"); self.folder_label.setWordWrap(True)
        left_layout.addWidget(self.folder_label)
        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self.select_image_row)
        left_layout.addWidget(self.image_list, 1)
        nav = QHBoxLayout()
        prev = QPushButton("← Previous"); nxt = QPushButton("Next →")
        prev.clicked.connect(self.previous_image); nxt.clicked.connect(self.next_image)
        nav.addWidget(prev); nav.addWidget(nxt); left_layout.addLayout(nav)

        center = QWidget(); center_layout = QVBoxLayout(center); center_layout.setContentsMargins(2, 2, 2, 2)
        self.scene = QGraphicsScene(self)
        self.view = AnnotationView(self.scene, self)
        center_layout.addWidget(self.view, 1)
        hint = QLabel("W: draw box  •  Wheel: zoom  •  Middle mouse / Space+drag: pan  •  N: skip keypoint  •  Esc: cancel")
        hint.setObjectName("muted")
        center_layout.addWidget(hint)

        right = QWidget(); right.setMinimumWidth(230); right.setMaximumWidth(330)
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("ANNOTATION"))
        right_layout.addWidget(QLabel("Active class"))
        self.active_class_combo = QComboBox()
        self.active_class_combo.currentIndexChanged.connect(self.set_active_class)
        right_layout.addWidget(self.active_class_combo)
        self.mode_label = QLabel("Mode: idle")
        self.mode_label.setObjectName("muted"); right_layout.addWidget(self.mode_label)
        self.annotation_list = QListWidget()
        self.annotation_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        right_layout.addWidget(QLabel("Objects in this image"))
        right_layout.addWidget(self.annotation_list, 1)
        del_btn = QPushButton("Delete selected object")
        del_btn.clicked.connect(self.delete_selected)
        right_layout.addWidget(del_btn)
        self.progress_label = QLabel("No image loaded")
        self.progress_label.setWordWrap(True); self.progress_label.setObjectName("muted")
        right_layout.addWidget(self.progress_label)
        splitter.addWidget(left); splitter.addWidget(center); splitter.addWidget(right)
        splitter.setSizes([250, 1050, 280])
        status = QStatusBar(); self.setStatusBar(status)
        self.status_label = QLabel("Open an image folder to begin")
        status.addWidget(self.status_label, 1)

    def _build_shortcuts(self):
        shortcuts = [
            ("A", self.previous_image), ("D", self.next_image),
            ("W", self.start_annotation), ("S", self.save_annotations),
            ("Ctrl+S", self.save_annotations), ("N", self.skip_keypoint),
            ("Escape", self.cancel_annotation), ("Delete", self.delete_selected),
            ("F", self.fit_image),
        ]
        for key, fn in shortcuts:
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(fn)

    def _refresh_classes(self):
        self.active_class_combo.blockSignals(True)
        self.active_class_combo.clear()
        self.active_class_combo.addItems(self.classes)
        if self.classes:
            self.selected_class = max(0, min(self.selected_class, len(self.classes)-1))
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

        if self.selected_class in old_to_new_id:
            self.selected_class = old_to_new_id[self.selected_class]
        else:
            self.selected_class = max(0, min(self.selected_class, len(self.classes) - 1))

        if removed_indices or new_global_kps != old_global_kps:
            self._remap_in_memory_annotations(old_to_new_id, old_global_kps, new_global_kps)
            if update_disk_labels:
                self._remap_label_files(label_files, old_to_new_id, old_global_kps, new_global_kps)

        self._refresh_classes()
        self.save_configuration(silent=True)
        self._redraw()
        self.update_status()

    def _remap_keypoints_list(self, pts, old_global_kps, new_global_kps, empty_factory):
        by_name = {
            name: pts[i]
            for i, name in enumerate(old_global_kps)
            if i < len(pts)
        }
        return [by_name.get(name, empty_factory()) for name in new_global_kps]

    def _remap_in_memory_annotations(self, old_to_new_id, old_global_kps, new_global_kps):
        remapped = []
        for ann in self.annotations:
            cid = ann.get("class_id")
            if cid not in old_to_new_id:
                continue
            new_ann = dict(ann)
            new_ann["class_id"] = old_to_new_id[cid]
            new_ann["keypoints"] = self._remap_keypoints_list(
                ann.get("keypoints", []), old_global_kps, new_global_kps, lambda: [0, 0, 0]
            )
            remapped.append(new_ann)
        self.annotations = remapped

    def _remap_label_files(self, label_files, old_to_new_id, old_global_kps, new_global_kps):
        old_expected = 5 + len(old_global_kps) * 3
        for path in label_files:
            try:
                raw_lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            new_lines = []
            for line in raw_lines:
                parts = line.split()
                if not parts:
                    continue
                try:
                    vals = list(map(float, parts))
                    cid = int(vals[0])
                except ValueError:
                    continue
                if len(vals) != old_expected or cid not in old_to_new_id:
                    continue
                new_cid = old_to_new_id[cid]
                old_pts = [
                    (vals[5 + i * 3], vals[6 + i * 3], int(vals[7 + i * 3]))
                    for i in range(len(old_global_kps))
                ]
                new_pts = self._remap_keypoints_list(
                    old_pts, old_global_kps, new_global_kps, lambda: (0.0, 0.0, 0)
                )
                out = [new_cid, vals[1], vals[2], vals[3], vals[4]]
                for x, y, v in new_pts:
                    out.extend([0.0, 0.0, 0] if v == 0 else [x, y, v])
                new_lines.append(" ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in out))
            try:
                path.write_text("\n".join(new_lines), encoding="utf-8")
            except OSError:
                continue

    def edit_keypoints(self):
        dlg = KeypointEditorDialog(self.classes, self.keypoints_by_class,
                                   self.skeleton_by_class, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        old_count = self.max_keypoints
        self.keypoints_by_class = dlg.kp_map
        self.skeleton_by_class = dlg.skeleton_map
        if self.max_keypoints != old_count and self.annotations:
            QMessageBox.warning(
                self, "Keypoint schema changed",
                "The dataset-wide keypoint slot count changed. Existing label rows may need conversion. "
                "The annotator will preserve in-memory annotations, but review old labels before training."
            )
        self.save_configuration(silent=True)
        self.write_yaml()
        self._redraw()

    def config_path(self):
        root = self.dataset_root or Path.cwd()
        return root / "pose_config.json"

    def save_configuration(self, silent=False):
        data = {
            "classes": self.classes,
            "keypoints_by_class": self.keypoints_by_class,
            "skeleton_by_class": self.skeleton_by_class,
        }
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
            self.selected_class = 0
            self._refresh_classes()
        except Exception as exc:
            QMessageBox.warning(self, "Configuration error", str(exc))

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select images folder")
        if not folder:
            return
        image_dir = Path(folder)
        files = sorted(p for p in image_dir.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            QMessageBox.warning(self, "No images", "No supported images were found in this folder.")
            return
        self.image_dir = image_dir
        self.image_files = files
        # Supports the common dataset/images/train layout and arbitrary image folders.
        self.dataset_root = image_dir.parent.parent if image_dir.parent.name == "images" else image_dir.parent
        self.label_dir = self.dataset_root / "labels" / image_dir.name
        self.label_dir.mkdir(parents=True, exist_ok=True)
        self.load_configuration()
        self._refresh_classes()
        self.image_list.blockSignals(True)
        self.image_list.clear()
        for path in files:
            self.image_list.addItem(path.name)
        self.image_list.blockSignals(False)
        self.folder_label.setText(str(image_dir))
        self.image_index = 0
        self.image_list.setCurrentRow(0)
        self.load_current_image()
        self.write_yaml()

    def write_yaml(self):
        if not self.dataset_root or not self.classes:
            return
        count = self.max_keypoints
        lines = [
            f"path: {self.dataset_root.as_posix()}",
            "train: images/train",
            "val: images/val",
            "names:",
        ]
        for i, name in enumerate(self.classes):
            safe = str(name).replace("'", "''")
            lines.append(f"  {i}: '{safe}'")
        lines.extend(["", f"kpt_shape: [{count}, 3]", f"flip_idx: {list(range(count))}", ""])
        (self.dataset_root / "data.yaml").write_text("\n".join(lines), encoding="utf-8")

    def select_image_row(self, row):
        if row < 0 or row >= len(self.image_files) or row == self.image_index:
            return
        if self.mode != "idle":
            QMessageBox.warning(self, "Annotation in progress",
                                "Finish or cancel the current annotation before changing images.")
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
        path = self.image_files[self.image_index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            QMessageBox.critical(self, "Image error", f"Cannot read:\n{path}")
            return
        self.image = image
        self.image_height, self.image_width = image.shape[:2]
        self._set_background()
        self.load_existing_annotations()
        self._redraw()
        self.fit_image()
        self.update_status()

    def _set_background(self):
        self.scene.clear()
        qimg = qimage_from_bgr(self.image)
        pixmap = QPixmap.fromImage(qimg)
        self.image_pixmap_item = self.scene.addPixmap(pixmap)
        self.image_pixmap_item.setZValue(-100)
        self.scene.setSceneRect(QRectF(0, 0, self.image_width, self.image_height))

    def load_existing_annotations(self):
        self.annotations = []
        path = self.label_dir / (self.image_files[self.image_index].stem + ".txt")
        if not path.exists():
            return
        expected = 5 + self.max_keypoints * 3
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                vals = list(map(float, line.split()))
                if len(vals) != expected:
                    continue
                cid = int(vals[0])
                if not 0 <= cid < len(self.classes):
                    continue
                x, y, w, h = vals[1:5]
                bbox = [(x-w/2)*self.image_width, (y-h/2)*self.image_height,
                        (x+w/2)*self.image_width, (y+h/2)*self.image_height]
                pts = [
                    [vals[5+i*3]*self.image_width,
                     vals[6+i*3]*self.image_height,
                     int(vals[7+i*3])]
                    for i in range(self.max_keypoints)
                ]
                self.annotations.append({"bbox": bbox, "keypoints": pts, "class_id": cid})
            except (ValueError, IndexError):
                continue

    def start_annotation(self):
        if self.image is None or self.mode != "idle":
            return
        if not self.classes or self.max_keypoints < 1:
            QMessageBox.warning(self, "Setup required", "Add at least one class and one keypoint.")
            return
        self.current_annotation = {"bbox": None, "keypoints": [], "class_id": None}
        self.mode = "bbox"
        self.bbox_start = self.bbox_current = None
        self.update_status()
        self.status_label.setText("Draw a bounding box by dragging on the image.")

    def _clamp_point(self, p):
        return QPointF(max(0.0, min(float(p.x()), self.image_width)),
                       max(0.0, min(float(p.y()), self.image_height)))

    def canvas_press(self, pos):
        if self.image is None:
            return
        pos = self._clamp_point(pos)
        if self.mode == "bbox":
            self.bbox_start = pos
            self.bbox_current = pos
            self._redraw()
        elif self.mode == "keypoints":
            self._add_keypoint(pos)

    def canvas_move(self, pos):
        if self.mode == "bbox" and self.bbox_start is not None:
            self.bbox_current = self._clamp_point(pos)
            self._redraw(preview=True)

    def canvas_release(self, pos):
        if self.mode != "bbox" or self.bbox_start is None:
            return
        end = self._clamp_point(pos)
        x1, x2 = sorted((self.bbox_start.x(), end.x()))
        y1, y2 = sorted((self.bbox_start.y(), end.y()))
        self.bbox_start = self.bbox_current = None
        if x2-x1 < 2 or y2-y1 < 2:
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

    def _add_keypoint(self, pos):
        cid = self.current_annotation["class_id"]
        points = self.class_keypoints(cid)
        idx = len(self.current_annotation["keypoints"])
        if idx >= len(points):
            return
        p = self._clamp_point(pos)
        self.current_annotation["keypoints"].append([p.x(), p.y(), 2])
        self.next_keypoint()

    def next_keypoint(self):
        cid = self.current_annotation["class_id"]
        names = self.class_keypoints(cid)
        idx = len(self.current_annotation["keypoints"])
        if idx >= len(names):
            local = self.current_annotation["keypoints"]
            global_pts = [[0, 0, 0] for _ in self.global_keypoints]
            for i, name in enumerate(names):
                global_pts[self.global_keypoints.index(name)] = local[i]
            self.current_annotation["keypoints"] = global_pts
            self.current_annotation.pop("keypoint_names", None)
            self.annotations.append(self.current_annotation)
            self.current_annotation = None
            self.mode = "idle"
            self._redraw()
            self.update_status()
            return
        self.mode_label.setText(f"Mode: keypoint {idx+1}/{len(names)} — {names[idx]}")
        self.status_label.setText(
            f"{self.classes[cid]}: click keypoint '{names[idx]}' or press N to skip."
        )
        self._redraw()

    def skip_keypoint(self):
        if self.mode != "keypoints" or self.current_annotation is None:
            return
        self.current_annotation["keypoints"].append([0, 0, 0])
        self.next_keypoint()

    def cancel_annotation(self, redraw=True):
        self.current_annotation = None
        self.mode = "idle"
        self.bbox_start = self.bbox_current = None
        if redraw and self.image is not None:
            self._redraw()
            self.update_status()

    def delete_last(self):
        if self.mode != "idle":
            self.cancel_annotation()
        elif self.annotations:
            self.annotations.pop()
            self._redraw()
            self.update_status()

    def delete_selected(self):
        row = self.annotation_list.currentRow()
        if row >= 0 and row < len(self.annotations) and self.mode == "idle":
            self.annotations.pop(row)
            self._redraw()
            self.update_status()
        else:
            self.delete_last()

    def _add_text(self, x, y, text, color):
        item = self.scene.addText(text, QFont("Segoe UI", 10, QFont.Weight.Bold))
        item.setDefaultTextColor(QColor(color))
        item.setPos(x + 4, y - 22)
        item.setZValue(10)
        self.overlay_items.append(item)

    def _draw_annotation(self, ann, temporary=False):
        bbox = ann.get("bbox")
        if not bbox:
            return
        x1, y1, x2, y2 = bbox
        cid = ann.get("class_id", 0)
        name = self.classes[cid] if 0 <= cid < len(self.classes) else "unknown"
        pen = QPen(QColor("#ffc857" if temporary else "#42e88b"), 2)
        rect = self.scene.addRect(QRectF(x1, y1, x2-x1, y2-y1), pen)
        rect.setZValue(2); self.overlay_items.append(rect)
        self._add_text(x1, y1, name, "#ffc857" if temporary else "#42e88b")
        if not 0 <= cid < len(self.classes):
            return
        names = self.class_keypoints(cid)
        pts = ann.get("keypoints", [])
        local_names = ann.get("keypoint_names") or self.global_keypoints

        def get_point(kp_name):
            try:
                idx = local_names.index(kp_name)
                return pts[idx] if idx < len(pts) else [0, 0, 0]
            except ValueError:
                return [0, 0, 0]

        for a, b in self.class_skeleton(cid):
            pa, pb = get_point(a), get_point(b)
            if pa[2] > 0 and pb[2] > 0:
                line = self.scene.addLine(pa[0], pa[1], pb[0], pb[1],
                                          QPen(QColor("#ffb454"), 2))
                line.setZValue(4); self.overlay_items.append(line)
        for kp_name in names:
            x, y, v = get_point(kp_name)
            if v <= 0:
                continue
            dot = self.scene.addEllipse(x-4, y-4, 8, 8,
                                        QPen(QColor("#ffffff"), 1),
                                        QBrush(QColor("#ff4d6d")))
            dot.setZValue(6); self.overlay_items.append(dot)
            self._add_text(x+5, y, kp_name, "#ffffff")

    def _redraw(self, preview=False):
        if self.image is None:
            return
        # Keep the image pixmap; replace only annotation graphics.
        for item in self.overlay_items:
            self.scene.removeItem(item)
        self.overlay_items.clear()
        for ann in self.annotations:
            self._draw_annotation(ann)
        if self.current_annotation and self.current_annotation.get("bbox"):
            self._draw_annotation(self.current_annotation, temporary=True)
        if self.mode == "bbox" and self.bbox_start is not None and self.bbox_current is not None:
            x1, x2 = sorted((self.bbox_start.x(), self.bbox_current.x()))
            y1, y2 = sorted((self.bbox_start.y(), self.bbox_current.y()))
            rect = self.scene.addRect(QRectF(x1, y1, x2-x1, y2-y1),
                                      QPen(QColor("#ffc857"), 2, Qt.PenStyle.DashLine))
            rect.setZValue(5); self.overlay_items.append(rect)
        self.annotation_list.blockSignals(True)
        self.annotation_list.clear()
        for i, ann in enumerate(self.annotations):
            cid = ann["class_id"]
            self.annotation_list.addItem(f"{i+1}. {self.classes[cid]}")
        self.annotation_list.blockSignals(False)
        self.mode_label.setText(f"Mode: {self.mode}")

    def fit_image(self):
        if self.image is not None:
            self.view.resetTransform()
            self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def save_annotations(self, silent=False):
        if self.image is None or self.label_dir is None:
            return
        if self.mode != "idle":
            if not silent:
                QMessageBox.warning(self, "Incomplete annotation",
                                    "Finish or cancel the current annotation before saving.")
            return
        lines = []
        for ann in self.annotations:
            x1, y1, x2, y2 = ann["bbox"]
            cid = ann["class_id"]
            cx = ((x1+x2)/2)/self.image_width
            cy = ((y1+y2)/2)/self.image_height
            w = (x2-x1)/self.image_width
            h = (y2-y1)/self.image_height
            vals = [cid, cx, cy, w, h]
            pts = list(ann.get("keypoints", []))
            if len(pts) < self.max_keypoints:
                pts += [[0, 0, 0] for _ in range(self.max_keypoints-len(pts))]
            for x, y, v in pts[:self.max_keypoints]:
                if int(v) == 0:
                    x, y = 0.0, 0.0
                else:
                    x, y = x/self.image_width, y/self.image_height
                vals.extend([x, y, int(v)])
            lines.append(" ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in vals))
        path = self.label_dir / (self.image_files[self.image_index].stem + ".txt")
        path.write_text("\n".join(lines), encoding="utf-8")
        self.status_label.setText(f"Saved {path.name}")
        if not silent:
            self.statusBar().showMessage(f"Saved {path}", 2500)

    def previous_image(self):
        if not self.image_files or self.image_index <= 0:
            return
        if self.mode != "idle":
            QMessageBox.warning(self, "Annotation in progress", "Finish or cancel the current annotation first.")
            return
        self.save_annotations(silent=True)
        self.image_index -= 1
        self.image_list.setCurrentRow(self.image_index)
        self.load_current_image()

    def next_image(self):
        if not self.image_files or self.image_index >= len(self.image_files)-1:
            return
        if self.mode != "idle":
            QMessageBox.warning(self, "Annotation in progress", "Finish or cancel the current annotation first.")
            return
        self.save_annotations(silent=True)
        self.image_index += 1
        self.image_list.setCurrentRow(self.image_index)
        self.load_current_image()

    def update_status(self):
        if not self.image_files:
            return
        path = self.image_files[self.image_index]
        self.progress_label.setText(
            f"{self.image_index+1}/{len(self.image_files)} images\n"
            f"{len(self.annotations)} objects\n"
            f"{self.max_keypoints} dataset keypoint slots"
        )
        self.mode_label.setText(f"Mode: {self.mode}")
        self.status_label.setText(
            f"{path.name}  |  {self.image_index+1}/{len(self.image_files)}  |  "
            f"Objects: {len(self.annotations)}  |  Mode: {self.mode}"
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
