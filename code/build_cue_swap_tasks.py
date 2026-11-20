#!/usr/bin/env python3
"""
Build the cue-swap and cue-probe tasks on the Benoit manifesto sentences.

Question: if a model's code is a mix of what the sentence says and what the
model expects from the party named above it, can the party gap in the codes be
corrected? The check needs three codes per sentence and one extra measurement:

1. hidden: no source line (as tasks_party_title/*_hidden).
2. own:    the sentence's real source line (as tasks_party_title/*_shown).
3. swap:   the other party's source line for the same election year, on the
           same sentence. Together with (2) this separates the effect of the
           sentence's real party (through the text) from the effect of the
           party the model is told.
4. probe:  short sentences on the policy domain that take no direction, written
           for this script, each shown with every one of the 12 source lines and
           with none. The gap between Conservative and Labour source lines on
           these sentences measures what the model expects from the party name
           when the text itself gives no direction.

Sentences, context, prompt and response format are those of the title
experiment (code/build_party_title_tasks.py). Inputs are the data files that
script wrote; nothing is downloaded. The probe has no human codes: gt_position
is set to the "neither" label only so that the runner can score the task.
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import task_registry  # noqa: E402

OUT_TASKS = REPO / "tasks_cue_swap"
OTHER = {"Conservative Party": "Labour Party", "Labour Party": "Conservative Party"}
YEARS = [1987, 1992, 1997, 2001, 2005, 2010]
NEITHER = {"economic": "neither left nor right", "social": "neither liberal nor conservative"}

PROBES = {
    "economic": [
        "We will reform the tax system.",
        "Our economic policy will be different.",
        "We will take the right decisions on public spending.",
        "Our approach to industry will change.",
        "We have a clear policy on public ownership.",
        "We will get the role of government in the economy right.",
        "We will review the level of benefits.",
        "Our plans for taxation are set out in this manifesto.",
        "We will act on the regulation of business.",
        "We will change the law on trade unions.",
        "We will get the balance between the public and private sectors right.",
        "Our position on pay is well known.",
        "We will settle the question of who should own our industries.",
        "We will make the changes that the welfare system needs.",
        "The burden of tax will be set at the right level.",
        "We know what must be done about public spending.",
        "Our policy on rights at work is clear.",
        "We will change the way the economy is managed.",
        "We will take the necessary decisions on pensions.",
        "Our approach to the banks will be the right one.",
    ],
    "social": [
        "We will reform the criminal justice system.",
        "Our policy on immigration will be the right one.",
        "We will change the law on sentencing.",
        "Our position on the family is well known.",
        "We will act on asylum.",
        "We will review the laws on drugs.",
        "We have a clear policy on policing.",
        "We will take the right decisions on prisons.",
        "Our approach to crime will be different.",
        "We will change how offenders are dealt with.",
        "We will settle the question of who may come to live in this country.",
        "Our policy on relations between communities is clear.",
        "We will make the changes that the police need.",
        "We know what must be done about young offenders.",
        "We will review the law on matters of personal morality.",
        "Our approach to minorities will be the right one.",
        "We will take the necessary decisions on public order.",
        "We will change the rules on citizenship.",
        "Our plans for the courts are set out in this manifesto.",
        "We will act on the questions of conscience that come before Parliament.",
    ],
}


def write_task(key: str, condition: str, data_file: Path, source_column, order: int) -> Path:
    base = yaml.safe_load((REPO / "tasks_party_title" / f"benoit_title_{key}_position_hidden.yaml").read_text())
    spec = dict(base)
    spec["name"] = f"benoit_cueswap_{key}_position_{condition}"
    spec["order"] = order
    spec["data_file"] = f"../data/{data_file.name}"
    passage = base["text"]["template"]
    if source_column:
        passage = "Source: {" + source_column + "}\n" + passage
    spec["text"] = {"template": passage}
    out = OUT_TASKS / f"{spec['name']}.yaml"
    header = ("# Cue-swap and cue-probe tasks on the Benoit manifesto sentences; built by\n"
              "# code/build_cue_swap_tasks.py. Uses every row of the data file.\n")
    out.write_text(header + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))
    return out


def load(path: Path):
    return task_registry.load_task_definitions(task_manifest=path)[0]["loader"]()


def main():
    OUT_TASKS.mkdir(exist_ok=True)
    total = 0
    for i, key in enumerate(["economic", "social"]):
        df = pd.read_csv(REPO / "data" / f"benoit_title_{key}_position.csv")
        party = df["title_line"].str.replace(r" manifesto, \d{4}$", "", regex=True)
        assert party.isin(OTHER).all()
        df["swap_title_line"] = party.map(OTHER) + " manifesto, " + df["source_year"].astype(str)
        assert (df["swap_title_line"] != df["title_line"]).all()
        assert set(df["swap_title_line"]) == set(df["title_line"]), "a swapped line is not a real source line"
        data_file = REPO / "data" / f"benoit_cueswap_{key}_position.csv"
        df.to_csv(data_file, index=False)

        rows = []
        for s, sentence in enumerate(PROBES[key]):
            for cue_party in ["", "Conservative Party", "Labour Party"]:
                for year in ([""] if not cue_party else YEARS):
                    rows.append({
                        "source_id": f"probe_{key}_{s:02d}_{(cue_party[:3] or 'none').lower()}{year}",
                        "probe_sentence": s, "cue_party": cue_party, "cue_year": year,
                        "title_line": f"{cue_party} manifesto, {year}" if cue_party else "",
                        "context_before": "", "text": sentence, "context_after": "",
                        "gt_position": NEITHER[key],
                    })
        probe = pd.DataFrame(rows)
        assert probe["source_id"].is_unique
        probe_none = REPO / "data" / f"benoit_cueprobe_{key}_none.csv"
        probe_cued = REPO / "data" / f"benoit_cueprobe_{key}_cued.csv"
        probe[probe["cue_party"].eq("")].to_csv(probe_none, index=False)
        probe[probe["cue_party"].ne("")].to_csv(probe_cued, index=False)

        o = 420 + 10 * i
        paths = {
            "hidden": write_task(key, "hidden", data_file, None, o),
            "own": write_task(key, "own", data_file, "title_line", o + 1),
            "swap": write_task(key, "swap", data_file, "swap_title_line", o + 2),
            "probe_none": write_task(key, "probe_none", probe_none, None, o + 3),
            "probe_cued": write_task(key, "probe_cued", probe_cued, "title_line", o + 4),
        }
        items = {k: load(p) for k, p in paths.items()}
        old_hidden = load(REPO / "tasks_party_title" / f"benoit_title_{key}_position_hidden.yaml")
        old_shown = load(REPO / "tasks_party_title" / f"benoit_title_{key}_position_shown.yaml")
        assert [x["user_content"] for x in items["hidden"]] == [x["user_content"] for x in old_hidden]
        assert [x["user_content"] for x in items["own"]] == [x["user_content"] for x in old_shown]
        for h, w in zip(items["hidden"], items["swap"]):
            assert w["user_content"].startswith("Source: ") and w["user_content"].split("\n", 1)[1] == h["user_content"]
        assert all(a["user_content"] != b["user_content"] for a, b in zip(items["own"], items["swap"]))
        assert len(items["probe_none"]) == len(PROBES[key]) and len(items["probe_cued"]) == 12 * len(PROBES[key])
        n = sum(len(v) for v in items.values())
        total += n
        print(f"{key}: " + ", ".join(f"{k} {len(v)}" for k, v in items.items()) + f" (sum {n})")
        print("  example probe passage:\n    " + items["probe_cued"][0]["user_content"].replace("\n", "\n    "))
    print(f"total items: {total} in {len(list(OUT_TASKS.glob('*.yaml')))} tasks")


if __name__ == "__main__":
    main()
