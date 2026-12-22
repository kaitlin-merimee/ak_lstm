#!/usr/bin/env python
"""copper_transects.py -- which river section does each Copper transect (and the reported discharge) belong to?
Read-only. Matches WinRiver's summary rows to PD0 files by ensemble count, and prints GPS and Q for each.
  python src/copper_transects.py [site folder]"""
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_points import G2, nmea_gga  # noqa: E402


def n_ens(p):
    b, i, n = p.read_bytes(), 0, 0
    while i < len(b) - 6:
        if b[i] == 0x7F and b[i + 1] == 0x7F:
            L = struct.unpack_from("<H", b, i + 2)[0]
            if L > 6 and i + L + 2 <= len(b) and (sum(b[i:i + L]) & 0xFFFF) == struct.unpack_from("<H", b, i + L)[0]:
                n += 1; i += L + 2; continue
        i += 1
    return n


d = Path(sys.argv[1] if len(sys.argv) > 1 else f"{G2}/alaska_data/field2026/adcp/AK_SC/AK_08/Copper Ungauged_0")
P = {}
for f in sorted(d.glob("*.PD0")):
    g = np.array(nmea_gga(f)); P[f.name] = (n_ens(f), np.median(g, axis=0).round(4).tolist() if len(g) else "no GPS")
    print(f"{f.name:42s} ensembles {P[f.name][0]:5d}  {P[f.name][1]}")
for m in sorted(d.glob("*.mmt")):
    t = m.read_text(errors="ignore"); s = re.search(r"<Discharge_Summary>(.*?)</Discharge_Summary>", t, re.S)
    print(f"\n{m.name}")
    b = s and re.search(r"<BottomTrack>(.*?)</BottomTrack>", s.group(1), re.S)
    if not b:
        print("  no discharge summary"); continue
    for x in re.findall(r"<Index_\d+>(.*?)</Index_\d+>", b.group(1), re.S):
        v = {k: (re.search(rf"<{k}>(.*?)</{k}>", x) or [None, "?"])[1] for k in ("UseInSummary", "TransectNmb", "TotalNmbEnsembles", "TotalQ", "Width")}
        hit = [f"{f} {p[1]}" for f, p in P.items() if v["TotalNmbEnsembles"].split(".")[0].isdigit() and abs(p[0] - int(float(v["TotalNmbEnsembles"]))) <= 2]
        print("  used " if v["UseInSummary"] == "1" else "  not used", f"transect {v['TransectNmb']}  ens {v['TotalNmbEnsembles']}  Q {v['TotalQ']}  width {v['Width']}  <- {hit or 'no match by ensemble count'}")
