"""Score eight variants of each Arabic scenario using only the standard library."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

AXES = ("order", "swap", "subject")
CELLS = set(product((0, 1), repeat=3))
LIMIT = 16


def normalized(text: str) -> str:
    """Apply the original Arabic grader. Extra words still count as errors."""
    text = re.sub(r"[ً-ٟـٰ]", "", unicodedata.normalize("NFC", text))
    return " ".join(text.split()).removesuffix(".").strip()


def read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"Expected an object at {path} line {line_number}")
            if row.get("id") is None:
                raise ValueError(f"Missing ID at {path} line {line_number}")
            if not isinstance(row["id"], str):
                raise TypeError(f"Expected a text ID at {path} line {line_number}")
            rows.append(row)
    return rows


def _index(rows: list[dict]) -> dict[str, dict]:
    keyed = {r["id"]: r for r in rows}
    if len(keyed) != len(rows) or not keyed:
        raise ValueError("Expected nonempty rows with unique IDs")
    return keyed


def summarize(items: list[dict], outputs: list[dict]) -> dict[str, int]:
    """Score one model on complete scenarios, joining predictions to references by ID.

    Each output must contain id, text, stopped, and tokens excluding EOS.
    The protocol allows at most 16 generated tokens including EOS.
    """
    replies = _index(outputs)
    if _index(items).keys() != replies.keys():
        raise ValueError("Response IDs must exactly cover the questions")

    groups = defaultdict(dict)
    for q in items:
        cell = tuple(q[k] for k in AXES)
        if any(type(bit) is not int or bit not in (0, 1) for bit in cell):
            raise ValueError(f"Invalid order, swap or subject in {q['id']}")
        group = q["group"]
        if cell in groups[group]:
            raise ValueError(f"Duplicate combination in {group}")
        groups[group][cell] = q

    counts = Counter(n=len(items), groups=len(groups))
    for group, rows in groups.items():
        if rows.keys() != CELLS:
            raise ValueError(f"Expected all eight combinations for {group}")
        values = [rows[0, 0, i]["answer"] for i in (0, 1)]
        if any(
            not re.fullmatch(r"[ء-غف-يٱ]+", normalized(v)) for v in values
        ) or normalized(values[0]) == normalized(values[1]):
            raise ValueError(f"Expected distinct Arabic words in {group}")
        correct = {}
        for cell, q in rows.items():
            _order, swap, subject = cell
            owner = subject ^ swap
            if (q["answer"], q["other"]) != (values[owner], values[1 - owner]):
                raise ValueError(f"Inconsistent answer in {q['id']}")
            r = replies[q["id"]]
            n = r["tokens"]
            if (
                type(n) is not int
                or not 0 <= n <= LIMIT
                or r["stopped"] is not (n < LIMIT)
                or not isinstance(r["text"], str)
                or (n == 0 and r["text"])
            ):
                raise ValueError(f"Malformed generation in {q['id']}")
            answer = normalized(r["text"])
            correct[cell] = r["stopped"] and answer == normalized(q["answer"])
            counts["exact"] += correct[cell]
            counts["rival"] += r["stopped"] and answer == normalized(q["other"])
            counts["capped"] += not r["stopped"]
        counts["all8"] += all(correct.values())
        # Pair each zero with its one on exactly one axis, counting the pair once.
        for axis, name in enumerate(AXES):
            for cell in CELLS:
                if cell[axis] == 0:
                    changed = cell[:axis] + (1,) + cell[axis + 1 :]
                    counts[name + "_both"] += correct[cell] and correct[changed]
                    counts[name + "_pairs"] += 1
    return dict(counts)


def _show(group: str, items: list[dict], models: dict[str, dict]) -> None:
    selected = [q for q in items if q["group"] == group]
    if not selected:
        raise ValueError(f"Unknown scenario {group}")
    for q in selected:
        print(f"\n{q['id']}\n{q['question']}\nExpected  {q['answer']}")
        for model, rows in models.items():
            r = rows[q["id"]]
            state = "EOS" if r["stopped"] else "limit"
            print(f"{model:>8}  {r['text']!r}  [{state}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
        help="Directory of the two JSONL panels",
    )
    parser.add_argument(
        "--replies",
        type=Path,
        help="JSONL predictions for both panels, grouped by model",
    )
    parser.add_argument(
        "--show", metavar="ID", help="Inspect a scenario, e.g. n03 or n27"
    )
    args = parser.parse_args()
    try:
        panels = {k: read_rows(args.data / f"{k}.jsonl") for k in ("fresh", "matched")}
        items = panels["fresh"] + panels["matched"]
        expected = _index(items).keys()
        if any(len(rows) != 256 for rows in panels.values()):
            raise ValueError("Expected 256 questions in each panel")
        predictions = defaultdict(list)
        for row in read_rows(args.replies or args.data / "replies.jsonl"):
            model = row["model"]
            if not isinstance(model, str) or not re.fullmatch(r"[\w.-]+", model):
                raise ValueError("Invalid model label")
            predictions[model].append(row)
        if not predictions:
            raise ValueError("No predictions found")
        models = {name: _index(rows) for name, rows in predictions.items()}
        if any(rows.keys() != expected for rows in models.values()):
            raise ValueError("Each model must cover the same 512 prompts")
        print("Panel     Model         Exact     All 8    Person    Swap    Order")
        for name, questions in panels.items():
            for model, rows in models.items():
                s = summarize(questions, [rows[q["id"]] for q in questions])
                print(
                    f"{name:<9} {model:<12} {s['exact']:>3}/256   {s['all8']:>2}/32"
                    f"   {s['subject_both']:>3}/128 {s['swap_both']:>3}/128 {s['order_both']:>3}/128"
                )
        print(
            "\nPerson, swap and order require both answers in each pair to be correct."
        )
        if args.show:
            _show(args.show, items, models)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
