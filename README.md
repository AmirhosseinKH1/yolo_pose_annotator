# YOLO Pose Annotator

A single-file desktop annotation tool for **YOLO Pose** datasets built with **PySide6**, **OpenCV**, and **NumPy** (v4). It supports per-class keypoint schemas, skeleton overlays, horizontal flip symmetry (`flip_idx`), interactive in-place editing, custom label directories, optional Ultralytics model-assisted pre-annotation, and train/val/test dataset splitting.

## Features

- **Per-class pose schemas** — Define distinct keypoint lists and skeleton connections per class, plus dataset-wide left/right symmetric pairs for `flip_idx`.
- **Safe schema remapping** — Add, rename, reorder, or remove classes and keypoints with automatic in-memory and optional on-disk `.txt` label remapping.
- **Interactive editing** — Draw bounding boxes with a searchable class picker, then translate boxes (with attached keypoints), resize via 8 handles, drag individual keypoints, or edit class/visibility from right-click context menus.
- **Keypoint visibility states** — Label points as visible (`v=2`), occluded (`v=1`), or skipped/not labeled (`v=0`).
- **Productivity tools** — Step-back during keypoint placement, 60-step per-image Undo/Redo stack, copy annotations from the previous image, annotated status badges (`✓ [count]` / `○`), jump to next unannotated image, live crosshairs, and zoom/pan controls.
- **Flexible storage & Unicode safety** — Supports `dataset/images/train` layouts or arbitrary image folders (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, `.tiff`), custom label save directories (with optional label migration and reset-to-default), non-ASCII image paths, and autosave on navigation/close.
- **Display controls** — Dark Fusion UI with a 16-color cycling class palette and toggles for labels, skeletons, crosshairs, dot radius (`2–16`), and font size (`6–24`).
- **Optional auto-annotation** — Pre-annotate the current image, unannotated images, or the full folder with a YOLO Pose model (`.pt`, `.onnx`, or `.engine`) via `ultralytics`.
- **Dataset export & splitting** — Shuffle and split images/labels into `train`/`val`/`test` folders with configurable percentages and random seed, automatically generating `data.yaml` and `pose_config.json`.

---

## Architecture / Overview

The application is intentionally self-contained in `yolo_pose_annotator.py`, organized into three layers: pure schema/I/O helper functions, modal configuration/workflow dialogs, and a Qt graphics canvas coordinated by the main window controller.

### Component Flow

```mermaid
flowchart LR
    subgraph Disk["Filesystem"]
        IMG["Image Folder<br/>(.jpg, .png, .webp, ...)"]
        LBL["Label Folder (.txt)<br/>(default or custom_label_dir)"]
        CFG["pose_config.json &<br/>data.yaml"]
    end

    subgraph UI["PySide6 GUI"]
        VIEW["AnnotationView<br/>(zoom, pan, mouse tracking)"]
        MAIN["YOLOPoseAnnotator<br/>(state, canvas, undo/redo, IO)"]
        DLG["Dialogs<br/>(ClassPicker, ClassEditor,<br/>KeypointEditor, AutoAnnotate,<br/>ExportSplit)"]
    end

    subgraph Opt["Optional Inference"]
        YOLO["ultralytics.YOLO<br/>(.pt / .onnx / .engine)"]
    end

    subgraph Exp["Export Output"]
        OUT["images/{train,val,test}<br/>labels/{train,val,test}<br/>data.yaml & pose_config.json"]
    end

    IMG --> MAIN
    CFG <--> MAIN
    LBL <--> MAIN
    VIEW <--> MAIN
    MAIN <--> DLG
    DLG -.-> YOLO
    YOLO -.-> MAIN
    MAIN --> OUT
```

### Code Structure (`yolo_pose_annotator.py`)

| Layer | Key Symbols | Responsibility |
| :--- | :--- | :--- |
| **Schema & I/O Helpers** | `compute_global_keypoints`, `sanitize_flip_pairs`, `compute_flip_idx`, `parse_yolo_pose_text`, `format_yolo_pose_lines`, `remap_keypoints_by_name`, `remap_keypoints_for_class`, `remap_label_file_text`, `build_yaml_text`, `resolve_dynamic_yaml_paths`, `resolve_label_dir`, `copy_matching_label_files`, `export_split_dataset`, `read_image_unicode`, `qimage_from_bgr` | Pure Python functions for YOLO coordinate normalization, global keypoint union construction, safe label remapping, Unicode-safe OpenCV loading, dynamic YAML path detection, and train/val/test export. |
| **Canvas Widget** | `AnnotationView(QGraphicsView)` | Handles cursor-anchored wheel zoom (`0.04x`–`25.0x`, `1.15x` step), panning (Middle-Click or `Space` + Left-Click drag), mouse tracking, and event forwarding to the main window. |
| **Workflow Dialogs** | `ClassPickerDialog`, `ClassEditorDialog`, `KeypointEditorDialog`, `AutoAnnotateDialog`, `ExportSplitDialog` | Searchable class assignment, index-tracking class management, tabbed keypoint/skeleton & `flip_idx` editor, YOLO Pose inference options, and dataset split settings. |
| **Main Controller** | `YOLOPoseAnnotator(QMainWindow)` | Owns active dataset state, annotation mode machine (`idle`, `bbox`, `keypoints`, `reposition_kp`), per-image Undo/Redo stacks (`MAX_UNDO = 60`), scene overlay rendering, shortcuts, autosave, and batch pre-annotation. |

### Global Keypoint Union & Label Format

Because YOLO Pose trains on a single fixed-length keypoint tensor (`kpt_shape: [N, 3]`) across the whole dataset, `compute_global_keypoints` builds an ordered union of unique keypoint names across all classes (iterating in class order, then each class's keypoint list).

- Each object annotation stores slots for all `N` global keypoints.
- Keypoints unused by a class or explicitly skipped (`v=0`) are serialized as `0.000000 0.000000 0`.
- `ClassEditorDialog` tracks `(original_index_or_None, name)` and `KeypointEditorDialog` tracks `(original_name_or_None, name)` per class so renames, reorders, additions, and deletions can remap existing in-memory annotations and `.txt` files without losing alignment.

Each line in `<image_stem>.txt` follows standard normalized YOLO Pose format (6 decimal places for coordinates/sizes, integers for `class_id` and visibility `v`):

```text
<class_id> <cx> <cy> <w> <h> <kp0_x> <kp0_y> <kp0_v> ... <kpN_x> <kpN_y> <kpN_v>
```

### Dataset Root & Label Directory Resolution

- If you open `dataset/images/train`, `dataset_root` resolves to `dataset/` and labels default to `dataset/labels/train`.
- If you open any other folder (e.g., `dataset/photos`), `dataset_root` resolves to its parent (`dataset/`) and labels default to `dataset/labels/photos`.
- Setting a custom label folder (`Ctrl+L` or **Save folder…**) overrides the default directory, optionally copies matching `.txt` files (prompting on conflicts), and persists `custom_label_dir` in `pose_config.json`.
- `data.yaml` and `pose_config.json` are written under `dataset_root/`. `resolve_dynamic_yaml_paths` pairs sibling `train`/`val` directories when present and falls back to reusing the opened folder's relative path otherwise.

### Model-Assisted Pre-Annotation Mapping

When running **Auto-annotate**, predicted classes are matched to your project classes by case-insensitive name first, falling back to class index if the index fits within your class list. Predicted keypoints support both layouts:
- **Global-union models** (predicted keypoint count matches `global_keypoints` while differing from the target class's count): mapped by global slot index for keypoints belonging to that class.
- **Per-class ordered models**: mapped sequentially into the target class's keypoint list.

Points below the keypoint confidence threshold (or at `(0, 0)`) are left as `v=0`; kept points are added as visible (`v=2`).

---

## Installation & Run

Requires Python 3 with Qt support (`PySide6`), OpenCV, and NumPy:

```bash
pip install pyside6 opencv-python numpy

# Optional: required only for model-assisted pre-annotation (.pt / .onnx / .engine)
pip install ultralytics
```

Launch the application:

```bash
python yolo_pose_annotator.py
```

---

## Quick Workflow

1. **Open images** — Click **Open folder** and select a folder of images (e.g., `dataset/images/train`).
2. **Configure schema** — Open **Classes** and **Keypoints** to define classes, per-class keypoints, skeleton connections, and optional horizontal `flip_idx` pairs.
3. **Annotate** — Press `W`, drag a bounding box, pick the class in the searchable dialog, then place each keypoint in order (`Left-Click` visible, `Shift+Click` or `Right-Click` occluded, `N` skip, `Backspace` step back).
4. **Refine** — In `idle` mode, drag handles to resize boxes, drag inside a box to move it with its keypoints, drag keypoints directly, or right-click boxes/keypoints to change class, reposition a single keypoint, or toggle visibility.
5. **Save or export** — Annotations autosave when switching images, folders, exporting, or closing the app (`S` / `Ctrl+S` saves manually). Click **Export split** to generate a shuffled `train`/`val`/`test` dataset (default `80% / 15% / 5%`, seed `42`, annotated images only).

---

## Controls & Shortcuts

| Shortcut / Input | Action |
| :--- | :--- |
| `W` | Start drawing a new bounding box |
| `A` / `D` | Previous / Next image (autosaves current) |
| `U` | Jump to next unannotated image |
| `S` / `Ctrl+S` | Save current image annotations |
| `Ctrl+L` | Select custom label save folder |
| `N` | Skip current keypoint (`v=0`) during placement |
| `Backspace` | Step back to previous keypoint during placement |
| `C` | Copy annotations from previous image (Replace / Append prompt if non-empty) |
| `Delete` | Delete selected object |
| `Ctrl+Z` | Undo (or step back one keypoint during placement) |
| `Ctrl+Y` / `Ctrl+Shift+Z` | Redo |
| `Escape` | Cancel active drawing, reposition, or drag |
| `F` | Fit image to viewport |
| `1` / `Ctrl+0` | Reset zoom to 100% |
| `Left-Click` (keypoint mode) | Place visible keypoint (`v=2`) |
| `Shift+Click` or `Right-Click` (keypoint mode) | Place occluded keypoint (`v=1`) |
| `Right-Click` (idle mode) | Context menu for keypoint or object |
| `Mouse Wheel` | Zoom in/out under cursor |
| `Middle-Click` or `Space` + `Left-Drag` | Pan canvas |

*(Single-key shortcuts are disabled while a text field or spin box has focus.)*

---

## Configuration Files

### `pose_config.json`

Saved automatically in `dataset_root/` whenever classes, keypoints, or save directories change (and on exit). Older flat configs using `keypoints` / `skeleton` keys are still loaded and expanded across classes.

```json
{
  "classes": ["object"],
  "keypoints_by_class": {
    "object": ["point_1", "point_2", "point_3"]
  },
  "skeleton_by_class": {
    "object": []
  },
  "flip_pairs": [],
  "custom_label_dir": "/optional/custom/labels/path"
}
```

*(The `custom_label_dir` key is omitted when using the default label folder.)*

### `data.yaml`

Generated automatically alongside `pose_config.json` and inside exported dataset folders:

```yaml
path: /path/to/dataset
train: images/train
val: images/val
names:
  0: 'object'

kpt_shape: [3, 3]
flip_idx: [0, 1, 2]
```

When exporting with a non-zero test split (or non-empty test items), `test: images/test` is included as well.