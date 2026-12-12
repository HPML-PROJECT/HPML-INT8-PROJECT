#!/usr/bin/env python3
"""
SM clock per task phase, from the nvidia-smi log (every 0.5 s) and the phase markers run_gpu.sh writes.
  python clock_report.py results/<gpu>_gpu_log.csv results/<gpu>_phases.txt
Busy samples only (throttle reason 0x1 = GPU idle is dropped). 0x4 = software power cap, 0x20/0x40 = thermal.
"""
import csv
import statistics
import sys
from datetime import datetime


def ts(s):
    return datetime.strptime(s.strip()[:19], "%Y/%m/%d %H:%M:%S")


def main(log, phases_file):
    rows = []
    for r in list(csv.reader(open(log)))[1:]:
        if len(r) < 5:
            continue
        try:
            rows.append((ts(r[0]), float(r[1].split()[0]), int(r[4].strip(), 16)))
        except ValueError:
            continue
    marks = [(ts(l[:19]), l[20:].strip()) for l in open(phases_file) if l.strip()]
    print(f"{'phase':14s} {'busy samples':>12s} {'median MHz':>10s} {'min MHz':>8s} {'power-capped':>12s}")
    for (t0, name), (t1, _) in zip(marks, marks[1:]):
        busy = [(mhz, fl) for t, mhz, fl in rows if t0 <= t < t1 and fl != 0x1]
        if not busy:
            print(f"{name:14s} {0:12d}")
            continue
        mhz = [m for m, _ in busy]
        cap = sum(1 for _, fl in busy if fl & 0x4) / len(busy)
        thermal = sum(1 for _, fl in busy if fl & 0x60)
        print(f"{name:14s} {len(busy):12d} {statistics.median(mhz):10.0f} {min(mhz):8.0f} {100 * cap:11.0f}%"
              + (f"  thermal in {thermal}" if thermal else ""))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
