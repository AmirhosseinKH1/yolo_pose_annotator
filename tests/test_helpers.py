import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yolo_pose_annotator as app


class TestSchemaHelpers(unittest.TestCase):
    def test_compute_global_keypoints_preserves_order_and_deduplicates(self):
        classes = ["person", "dog"]
        kp_map = {
            "person": ["nose", "left_eye", "right_eye"],
            "dog": ["nose", "tail", "left_eye"],
        }
        self.assertEqual(
            app.compute_global_keypoints(classes, kp_map),
            ["nose", "left_eye", "right_eye", "tail"],
        )

    def test_sanitize_flip_pairs_filters_invalid_and_duplicate_entries(self):
        valid = ["nose", "l_eye", "r_eye", "l_ear", "r_ear"]
        pairs = [
            ("l_eye", "r_eye"),
            ("r_eye", "l_ear"),  # duplicate r_eye
            ("nose", "nose"),    # self-pair
            ("l_eye", "missing"),  # unknown keypoint
            ["bad"],             # wrong length
            ("l_ear", "r_ear"),
        ]
        self.assertEqual(
            app.sanitize_flip_pairs(pairs, valid),
            [("l_eye", "r_eye"), ("l_ear", "r_ear")],
        )

    def test_compute_flip_idx(self):
        kps = ["nose", "l_eye", "r_eye", "tail"]
        self.assertEqual(
            app.compute_flip_idx(kps, [("l_eye", "r_eye")]),
            [0, 2, 1, 3],
        )


class TestYoloPoseSerialization(unittest.TestCase):
    def test_format_and_parse_round_trip(self):
        anns = [
            {
                "class_id": 1,
                "bbox": [100.0, 50.0, 300.0, 250.0],
                "keypoints": [
                    [150.0, 100.0, 2],
                    [200.0, 150.0, 1],
                    [250.0, 200.0, 0],  # skipped -> serialized as 0, 0, 0
                ],
            }
        ]
        lines = app.format_yolo_pose_lines(anns, max_keypoints=3, image_width=1000, image_height=500)
        self.assertEqual(len(lines), 1)
        parsed = app.parse_yolo_pose_text(
            "\n".join(lines),
            num_classes=2,
            max_keypoints=3,
            image_width=1000,
            image_height=500,
        )
        self.assertEqual(len(parsed), 1)
        out = parsed[0]
        self.assertEqual(out["class_id"], 1)
        for a, b in zip(out["bbox"], anns[0]["bbox"]):
            self.assertAlmostEqual(a, b, places=3)
        self.assertAlmostEqual(out["keypoints"][0][0], 150.0, places=3)
        self.assertAlmostEqual(out["keypoints"][0][1], 100.0, places=3)
        self.assertEqual(out["keypoints"][0][2], 2)
        self.assertEqual(out["keypoints"][1][2], 1)
        self.assertEqual(out["keypoints"][2], [0.0, 0.0, 0])

    def test_parse_ignores_malformed_and_out_of_range_lines(self):
        text = "\n".join([
            "",
            "not a number",
            "0 0.5 0.5 0.2 0.2",  # wrong column count
            "5 0.5 0.5 0.2 0.2 0.5 0.5 2",  # class_id out of range
            "0 0.5 0.5 0.2 0.2 0.4 0.6 2",
        ])
        parsed = app.parse_yolo_pose_text(text, num_classes=2, max_keypoints=1, image_width=100, image_height=100)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["class_id"], 0)


class TestRemapping(unittest.TestCase):
    def test_remap_keypoints_by_name(self):
        old_kps = ["a", "b", "c"]
        new_kps = ["c", "d", "a"]
        pts = [(0.1, 0.2, 2), (0.3, 0.4, 1), (0.5, 0.6, 2)]
        remapped = app.remap_keypoints_by_name(pts, old_kps, new_kps, lambda: (0.0, 0.0, 0))
        self.assertEqual(remapped, [(0.5, 0.6, 2), (0.0, 0.0, 0), (0.1, 0.2, 2)])

    def test_remap_label_file_text_class_and_keypoint_rename(self):
        old_kps = ["nose", "eye"]
        new_kps = ["head", "eye", "tail"]
        line_cls0 = "0 0.500000 0.500000 0.200000 0.200000 0.400000 0.400000 2 0.450000 0.420000 1"
        line_cls1 = "1 0.100000 0.100000 0.100000 0.100000 0.100000 0.100000 2 0.120000 0.120000 2"
        text = f"{line_cls0}\n{line_cls1}"

        # Remove class 1, rename 'nose' -> 'head', add 'tail'
        out = app.remap_label_file_text(
            text,
            old_global_kps=old_kps,
            new_global_kps=new_kps,
            old_to_new_id={0: 0},
            kp_entries_by_class_id={0: [("nose", "head"), ("eye", "eye"), (None, "tail")]},
        )
        lines = out.splitlines()
        self.assertEqual(len(lines), 1)
        parts = lines[0].split()
        self.assertEqual(parts[0], "0")
        # head gets nose coords, eye keeps eye coords, tail is 0 0 0
        self.assertEqual(parts[5:8], ["0.400000", "0.400000", "2"])
        self.assertEqual(parts[8:11], ["0.450000", "0.420000", "1"])
        self.assertEqual(parts[11:14], ["0.000000", "0.000000", "0"])


class TestDatasetHelpers(unittest.TestCase):
    def test_build_yaml_text(self):
        yaml_text = app.build_yaml_text(
            Path("C:/datasets/sample"),
            ["person", "robot"],
            ["nose", "l_hand", "r_hand"],
            [("l_hand", "r_hand")],
            train_rel="images/train",
            val_rel="images/val",
            test_rel="images/test",
        )
        self.assertIn("path: C:/datasets/sample", yaml_text)
        self.assertIn("test: images/test", yaml_text)
        self.assertIn("0: 'person'", yaml_text)
        self.assertIn("1: 'robot'", yaml_text)
        self.assertIn("kpt_shape: [3, 3]", yaml_text)
        self.assertIn("flip_idx: [0, 2, 1]", yaml_text)

    def test_resolve_dynamic_yaml_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir = root / "images" / "train"
            val_dir = root / "images" / "val"
            train_dir.mkdir(parents=True)
            val_dir.mkdir(parents=True)
            self.assertEqual(
                app.resolve_dynamic_yaml_paths(root, train_dir),
                ("images/train", "images/val"),
            )
            self.assertEqual(
                app.resolve_dynamic_yaml_paths(root, val_dir),
                ("images/train", "images/val"),
            )

    def test_resolve_label_dir_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images" / "train"
            custom = root / "my_labels"
            pending = root / "pending_labels"
            img_dir.mkdir(parents=True)
            custom.mkdir()
            pending.mkdir()

            self.assertEqual(
                app.resolve_label_dir(root, img_dir),
                root / "labels" / "train",
            )
            self.assertEqual(
                app.resolve_label_dir(root, img_dir, config_custom_dir=str(custom)),
                custom,
            )
            self.assertEqual(
                app.resolve_label_dir(root, img_dir, pending_custom_dir=pending, config_custom_dir=str(custom)),
                pending,
            )

    def test_copy_matching_label_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            img_a = root / "a.jpg"
            img_b = root / "b.jpg"
            img_a.write_bytes(b"img")
            img_b.write_bytes(b"img")
            (src / "a.txt").write_text("0 0.5 0.5 0.1 0.1", encoding="utf-8")
            (src / "unused.txt").write_text("ignored", encoding="utf-8")

            copied = app.copy_matching_label_files([img_a, img_b], src, dst)
            self.assertEqual(copied, 1)
            self.assertTrue((dst / "a.txt").exists())
            self.assertFalse((dst / "unused.txt").exists())

    def test_export_split_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            lbl_dir = root / "labels"
            out_dir = root / "export"
            img_dir.mkdir()
            lbl_dir.mkdir()

            images = []
            for i in range(10):
                p = img_dir / f"img_{i}.jpg"
                p.write_bytes(b"fake")
                images.append(p)
                if i < 8:
                    (lbl_dir / f"img_{i}.txt").write_text(
                        "0 0.5 0.5 0.2 0.2 0.5 0.5 2", encoding="utf-8"
                    )

            counts = app.export_split_dataset(
                images,
                lbl_dir,
                out_dir,
                classes=["object"],
                keypoints_by_class={"object": ["center"]},
                skeleton_by_class={"object": []},
                flip_pairs=[],
                train_pct=75,
                val_pct=25,
                test_pct=0,
                only_annotated=True,
                seed=42,
            )
            self.assertEqual(sum(counts.values()), 8)
            self.assertEqual(counts["train"], 6)
            self.assertEqual(counts["val"], 2)
            self.assertNotIn("test", counts)
            self.assertTrue((out_dir / "data.yaml").exists())
            cfg = json.loads((out_dir / "pose_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["classes"], ["object"])

    def test_export_split_dataset_rejects_bad_percentages(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                app.export_split_dataset(
                    [],
                    Path(tmp),
                    Path(tmp) / "out",
                    classes=["object"],
                    keypoints_by_class={"object": ["center"]},
                    skeleton_by_class={"object": []},
                    flip_pairs=[],
                    train_pct=50,
                    val_pct=30,
                    test_pct=10,
                )


if __name__ == "__main__":
    unittest.main()
