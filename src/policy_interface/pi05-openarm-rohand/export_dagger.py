#!/usr/bin/env python3
"""Export uninterrupted, dispatched human correction segments from one pilot trial."""

import argparse
import json
from pathlib import Path


def extract_segments(events, hz):
    segment = []
    for row in events:
        valid = (row.get("event") == "action"
                 and row.get("source") == "human"
                 and row.get("dispatched") is True
                 and bool(row.get("images")))
        if segment and (not valid or not 0 < row["t"] - segment[-1]["t"] <= 2.5 / hz):
            yield segment
            segment = []
        if valid:
            segment.append(row)
    if segment:
        yield segment


def export(trial, output):
    meta = json.loads((trial / "run.json").read_text())
    if meta.get("dry_run"):
        raise ValueError("dry-run targets cannot be exported as expert demonstrations")
    with (trial / "timeline.jsonl").open() as source:
        events = [json.loads(line) for line in source]
    outcome = next((row for row in reversed(events) if row.get("event") == "outcome"), None)
    if outcome is None:
        raise ValueError("trial lacks a terminal outcome event")
    n = 0
    with output.open("x") as stream:
        for n, segment in enumerate(extract_segments(events, meta["action_hz"]), 1):
            stream.write(json.dumps({"segment": n, "trial": str(trial.resolve()),
                                     "prompt": meta["prompt"], "outcome": outcome["outcome"],
                                     "steps": segment}, allow_nan=False) + "\n")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    count = export(args.trial, args.output)
    print(f"Exported {count} human correction segments to {args.output}")


if __name__ == "__main__":
    main()
