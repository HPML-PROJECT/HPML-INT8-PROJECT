#!/usr/bin/env python3
"""
Task 3 tables: turn the Nsight Compute reports of V0-V3 into the same measures Part 2 reported for V1, so the
answer to "why do V2/V3 avoid V1's problems" is in numbers.

  python parse_ncu_v0_v3.py results/<gpu>_task3/ncu
writes, next to the ncu folder:
  task3_per_kernel.csv      every kernel of every report
  task3_summary.csv / .md   one row per variant x shape x cache (V0's two kernels summed):
      time, instructions (and vs V0), bytes per global load, load sectors per request, block size,
      theoretical / achieved occupancy, L2 hit rate, DRAM MB (and vs the minimum), top stall reasons
Reuses the Part 2 parser (gpu profling - bottleneck/analysis/parse_ncu.py) to read the reports.
"""
import csv
import importlib.util
import os
import statistics
import sys
from collections import defaultdict

from common import WS2, working_set_mb

_spec = importlib.util.spec_from_file_location("ws2_parse_ncu", os.path.join(WS2, "analysis", "parse_ncu.py"))
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def main(d):
    per_kernel, summary = [], []
    for path in sorted(os.listdir(d)):
        m = P.NAME_RE.search(path)
        if not m:
            continue
        meta = m.groupdict()
        T, H = int(meta["tokens"]), int(meta["hidden"])
        byk = defaultdict(list)
        for r in P.load_report(os.path.join(d, path)):
            byk[r["Kernel Name"]].append(r)
        ks = []
        for kname, rs in byk.items():
            med = lambda col: statistics.median([P.num(r.get(col)) for r in rs if P.num(r.get(col)) is not None]
                                                or [float("nan")])
            a = {k: med(c) for k, c in P.M.items()}
            a["time_us"] /= 1e3
            a["kernel"], a["stalls"] = P.short(kname), P.stalls(rs[len(rs) // 2])
            ks.append(a)
            per_kernel.append({**meta, "T": T, "H": H, **{k: a[k] for k in ("kernel", "time_us", "inst", "ld_inst",
                               "ld_sec", "ld_req", "block", "regs", "occ_theo", "occ_ach", "l2_hit", "dram_rd",
                               "dram_wr", "stalls")}})
        if not ks:
            continue
        tot = lambda k: sum(a[k] for a in ks)
        main_k = max(ks, key=lambda a: a["time_us"])          # the kernel that dominates (V0: the norm kernel)
        dram = tot("dram_rd") + tot("dram_wr")
        min_b = P.min_bytes(T, H)
        summary.append({
            "gpu": meta["gpu"], "variant": meta["variant"].upper(), "H": H, "T": T,
            "working_set_MB": round(working_set_mb(T, H), 1), "cache": meta["cache"], "kernels": len(ks),
            "time_us": round(tot("time_us"), 2), "inst": int(tot("inst")),
            "B_per_ld_inst": round(tot("ld_sec") * 32 / tot("ld_inst"), 1) if tot("ld_inst") else "",
            "ld_sectors_per_req": round(tot("ld_sec") / tot("ld_req"), 2) if tot("ld_req") else "",
            "block": int(main_k["block"]) if main_k["block"] == main_k["block"] else "",
            "regs": int(main_k["regs"]) if main_k["regs"] == main_k["regs"] else "",
            "occ_theo_%": round(main_k["occ_theo"], 1), "occ_ach_%": round(main_k["occ_ach"], 1),
            "L2_hit_%": round(statistics.fmean(a["l2_hit"] for a in ks), 1),
            "dram_MB": round(dram / 1e6, 2), "dram/min": round(dram / min_b, 2),
            "top_stalls": main_k["stalls"],
        })
    if not summary:
        sys.exit(f"no reports matching <variant>_<gpu>_H<h>_T<t>_<cold|warm>.ncu-rep in {d}")

    # instructions relative to V0 at the same shape and cache mode
    v0 = {(r["gpu"], r["H"], r["T"], r["cache"]): r["inst"] for r in summary if r["variant"] == "V0"}
    for r in summary:
        b = v0.get((r["gpu"], r["H"], r["T"], r["cache"]))
        r["inst_vs_V0"] = round(r["inst"] / b, 2) if b else ""
    summary.sort(key=lambda r: (r["gpu"], r["H"], r["cache"], r["T"], r["variant"]))
    cols = ["gpu", "cache", "H", "T", "working_set_MB", "variant", "kernels", "time_us", "inst", "inst_vs_V0",
            "B_per_ld_inst", "ld_sectors_per_req", "block", "regs", "occ_theo_%", "occ_ach_%", "L2_hit_%",
            "dram_MB", "dram/min", "top_stalls"]
    outd = os.path.dirname(os.path.abspath(d))
    with open(os.path.join(outd, "task3_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(outd, "task3_summary.md"), "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in summary:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
    with open(os.path.join(outd, "task3_per_kernel.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(per_kernel[0].keys()))
        w.writeheader()
        w.writerows(per_kernel)
    print(f"wrote {outd}/task3_summary.csv/.md ({len(summary)} rows) and task3_per_kernel.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
