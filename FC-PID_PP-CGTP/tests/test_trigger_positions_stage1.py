"""Scientific metric and input-integrity checks for the position table exporter."""

import csv
import random
import tempfile
import unittest
from pathlib import Path

from summarize_trigger_positions_stage1 import (
    detection_metrics, evaluate, load_videos, source_map, summarize_dataset,
    table_rows, write_outputs,
)


class TriggerPositionTableTests(unittest.TestCase):
    def test_new_run_never_falls_back_to_old_badnet_and_accepts_explicit_aliases(self):
        root = Path("project")
        positions = Path("new_run")
        sources = source_map(root, positions, overrides={
            ("adaptive_patch", "center"): positions / "adaptive_patch_middle",
            ("adaptive_patch", "bottom_right"): positions / "adaptive_patch",
        })
        self.assertEqual(sources[("badnet", "bottom_right")], root / positions / "badnet_bottom_right")
        self.assertEqual(sources[("adaptive_patch", "center")], root / positions / "adaptive_patch_middle")
        self.assertEqual(sources[("adaptive_patch", "bottom_right")], root / positions / "adaptive_patch")

    def test_metrics_match_pairwise_auc_and_exhaustive_thresholds(self):
        rng = random.Random(42)
        for _ in range(30):
            clean = [rng.choice([-.2, .1, .5, .8]) for _ in range(5)]
            poison = [rng.choice([-.2, .1, .5, .8]) for _ in range(3)]
            videos = [dict(score=s, poisoned=p) for p, scores in ((0, clean), (1, poison)) for s in scores]
            expected_auc = sum((c > p) + .5 * (c == p) for c in clean for p in poison) / 15
            thresholds = [float("inf"), *sorted(set(clean + poison))]
            expected_best = max(sum((v["score"] >= t) == (v["poisoned"] == 0) for v in videos)
                                / len(videos) for t in thresholds)
            result = detection_metrics(videos)
            self.assertAlmostEqual(result["auc"], expected_auc)
            self.assertAlmostEqual(result["best_acc"], expected_best)

    def test_fixed_threshold_matches_printed_threeacc_strict_rule(self):
        result = detection_metrics([dict(score=.5, poisoned=0), dict(score=.1, poisoned=1)])
        self.assertEqual(result["acc"], .5)
        self.assertEqual(result["best_acc"], 1)
        self.assertEqual(result["best_threshold"], .5)

    def test_poison_real_excluded_and_single_class_does_not_fill_metrics(self):
        videos = [dict(dataset="DFDC", video="Clean-Real-a", score=.8, poisoned=0, label=0, frames=["0"]),
                  dict(dataset="DFDC", video="Poisoned-Real-a", score=.1, poisoned=1, label=0, frames=["0"])]
        result = summarize_dataset(videos, "DFDC")
        self.assertEqual(result["status"], "insufficient_classes")
        self.assertEqual(result["poison_real"], 1)
        self.assertEqual(result["selected_videos"], 1)
        for key in ("auc", "acc", "best_acc"):
            self.assertIsNone(result[key])

    def test_raw_frames_averaged_with_equal_video_weight_and_duplicates_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fields = ["dataset", "video", "frame", "label", "poisoned", "ori_cos_sim"]
            clean_rows = [["FF", "Clean-Deepfakes-a", "0", 1, 0, .9],
                          ["FF", "Clean-Deepfakes-a", "1", 1, 0, .1],
                          ["FF", "Clean-Real-b", "0", 0, 0, .7]]
            poison_rows = [["FF", "Poisoned-Deepfakes-a", "0", 1, 1, .4]]
            for name, rows in (("clean", clean_rows), ("poisoned", poison_rows)):
                with (root / f"poisoned_model_{name}_data.csv").open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(fields)
                    writer.writerows(rows)
            videos, manifests = load_videos(root)
            self.assertEqual(len(videos), 3)
            self.assertEqual(next(v["score"] for v in videos if v["video"] == "Clean-Deepfakes-a"), .5)
            self.assertEqual(detection_metrics(videos)["acc"], 2 / 3)
            self.assertEqual(manifests[0]["frames"], 3)
            with (root / "poisoned_model_clean_data.csv").open("a", newline="") as handle:
                csv.writer(handle).writerow(clean_rows[0])
            with self.assertRaisesRegex(ValueError, "duplicate frame"):
                load_videos(root)

    def test_directory_mapping_and_missing_results_render_as_dashes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sources = source_map(root, Path("test_nce/retest_pos_1017"), Path("test_nce/retest/badnet"))
            self.assertEqual(sources[("badnet", "bottom_right")], root / "test_nce/retest/badnet")
            self.assertEqual(sources[("badnet", "center")].name, "badnet_center")
            records, audits = [], []
            for (attack, position), directory in sources.items():
                rows, audit = evaluate(attack, position, directory)
                records.extend(rows)
                audits.append(audit)
            self.assertEqual(len(records), 36)
            self.assertEqual(len(table_rows(records)), 12)
            self.assertTrue(all(c == "--" for row in table_rows(records) for c in row[2:]))
            report = write_outputs(root / "output", records, audits)
            self.assertIn("missing_csv", report)
            self.assertIn(r"\multirow{4}{*}{FF++}", (root / "output/trigger_positions_stage1.tex").read_text())


if __name__ == "__main__":
    unittest.main()
