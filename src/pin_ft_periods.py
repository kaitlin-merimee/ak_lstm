#!/usr/bin/env python
"""Pin the eval window into every finetune config so fine-tuned results
pair with the zero-shot pickles (eval_alaska.py lines 75-76)."""
from pathlib import Path

REPO = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm")
PIN = "test_start_date: 01/10/2010\ntest_end_date: 30/09/2015\n"

pinned = skipped = 0
for p in sorted((REPO / "configs/finetune").glob("finetune_*.yml")):
    t = p.read_text()
    if "test_start_date" in t:
        skipped += 1
        continue
    p.write_text(t.rstrip("\n") + "\n" + PIN)
    pinned += 1

print(f"pinned {pinned}, already had it {skipped}")