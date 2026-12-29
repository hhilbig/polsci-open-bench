import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_decision_models as rdm  # noqa: E402
from local_data import needs_local_outputs  # noqa: E402

DRAW = "output/sidecar/task_ext_20261114_api/draw.json"


@needs_local_outputs(DRAW)
class DecisionModelRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = rdm.tasks()
        cls.rows = rdm.release_rows(cls.tasks)

    def test_release_items_and_pilot(self):
        self.assertEqual(len(self.rows), rdm.EXPECTED_ITEMS)
        self.assertEqual(len({r["task"] for r in self.rows}), 46)
        self.assertEqual(sum(r["pilot"] for r in self.rows), 46 * rdm.PILOT_PER_TASK)
        self.assertFalse(any(self.tasks[r["task"]]["label_kind"] == "score" for r in self.rows))

    def test_question_keys_are_valid_and_map_back(self):
        for row in self.rows:
            keys = list(row["payload"]["questions"])
            self.assertTrue(all(rdm.re.fullmatch(r"[A-Za-z0-9_-]{1,64}", k) for k in keys), row["task"])
            fields = rdm.fields(self.tasks[row["task"]])
            self.assertEqual(keys, [rdm.question_key(f) for f in fields])

    def answer(self, row, choice_index=0):
        task = self.tasks[row["task"]]
        answers = {}
        for key, question in row["payload"]["questions"].items():
            options = list(question["criteria"])
            answers[key] = {"type": "choice", "choice": options[choice_index],
                            "probabilities": {o: 1 / len(options) for o in options}}
        return task, {"status": "completed",
                      "response": {"model": "x", "usage": {"input_tokens": 10, "cost": 1e-6},
                                   "answers": answers}}

    def test_decode_maps_sanitized_keys_back_to_fields(self):
        row = next(r for r in self.rows if r["task"] == "erlich_ati_topics")
        task, record = self.answer(row, 1)
        out = rdm.decode("jev-1.14", row, task, record)
        self.assertEqual(out["parse_error"], "")
        self.assertEqual(out["pred_External Contracts"], 1)
        self.assertEqual(out["cost_usd"], 1e-6)

    def test_rejection_and_unknown_choice_are_malformed(self):
        row = self.rows[0]
        task = self.tasks[row["task"]]
        rejected = rdm.decode("kev-4b", row, task,
                              {"status": "rejected", "response": {"http_status": 422}})
        self.assertTrue(rejected["parse_error"].startswith("provider_rejected"))
        self.assertIsNone(rejected["stop_reason"])
        self.assertEqual(rejected["cost_usd"], 0.0)
        _, record = self.answer(row)
        key = next(iter(record["response"]["answers"]))
        record["response"]["answers"][key]["choice"] = "not-a-label"
        self.assertIn("unknown choice", rdm.decode("kev-4b", row, task, record)["parse_error"])


if __name__ == "__main__":
    unittest.main()
