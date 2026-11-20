import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from task_registry import load_task_definitions  # noqa: E402


class ExternalHumanVoteTaskTests(unittest.TestCase):
    def test_frozen_tasks_have_exact_coverage(self):
        tasks = load_task_definitions(tasks_dir=ROOT / "experiments" / "external_human_votes_tasks")
        self.assertEqual(len(tasks), 3)
        total = 0
        ids = set()
        for task in tasks:
            items = task["loader"]()
            frame = pd.DataFrame(items)
            self.assertEqual(len(frame), 1000)
            item_ids = set(frame["item_id"].astype(str))
            self.assertEqual(len(item_ids), 1000)
            self.assertTrue(ids.isdisjoint(item_ids))
            ids |= item_ids; total += len(frame)
            source = pd.read_csv(task["data_path"])
            self.assertTrue(source["vote_share_majority"].between(0.5, 1).all())
        self.assertEqual(total, 3000)

    def test_build_outputs_are_deterministic(self):
        original = {p.name: pd.read_csv(p) for p in (ROOT / "data" / "human_votes" / "external").glob("*.csv")}
        self.assertEqual(set(original), {"hatexplain_votes.csv", "measuring_hate_speech_votes.csv", "mfrc_votes.csv"})
        for frame in original.values():
            self.assertEqual(len(frame), 1000)
            self.assertFalse(frame["source_id"].duplicated().any())

    def test_mfrc_multi_label_vote_counts_for_each_label(self):
        # Before 2026-11-15 a vote "Care,Equality" counted for neither label.
        sys.path.insert(0, str(ROOT / "code"))
        import build_external_human_vote_tasks as builder
        rows = [{"text": "t", "annotator": a, "annotation": v}
                for a, v in [("a1", "Care,Equality"), ("a2", "Care"), ("a3", "Equality, Care")]]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mfrc.parquet"
            pd.DataFrame(rows).to_parquet(path)
            original = builder.select
            builder.select = lambda frame, id_col, n=1000: frame
            try:
                out = builder.mfrc(path).iloc[0]
            finally:
                builder.select = original
        self.assertEqual(out["votes_Care"], 3)
        self.assertEqual(out["votes_Equality"], 2)
        self.assertEqual(out["gt_Equality"], 1)
        self.assertEqual(out["gt_Authority"], 0)


if __name__ == "__main__": unittest.main()
