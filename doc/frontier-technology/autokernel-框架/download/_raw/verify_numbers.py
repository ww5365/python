# -*- coding: utf-8 -*-
import csv
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "firsthand" / "autokernel-sz_main" / "dt950" / "results" / "online" / "online.csv"
rows = list(csv.DictReader(p.open(encoding="utf-8")))
off = {float(r["qps"]): r for r in rows if r["label"] == "official_baseline"}
dis = {float(r["qps"]): r for r in rows if r["label"] == "disagg_4p4d"}


def drop(a, b):
    a = float(a)
    b = float(b)
    return (a - b) / a * 100 if a else 0.0


print("qps off_ttft90 dis_ttft90 drop% off_short dis_short drop% off_long dis_long drop%")
for q in sorted(set(off) & set(dis)):
    o, d = off[q], dis[q]
    print(
        "{:5} {:8.1f} {:8.1f} {:6.1f}  {:8.1f} {:8.1f} {:6.1f}  {:8.1f} {:8.1f} {:6.1f}".format(
            q,
            float(o["ttft_p90_ms"]),
            float(d["ttft_p90_ms"]),
            drop(o["ttft_p90_ms"], d["ttft_p90_ms"]),
            float(o["sharegpt_ttft_p90_ms"]),
            float(d["sharegpt_ttft_p90_ms"]),
            drop(o["sharegpt_ttft_p90_ms"], d["sharegpt_ttft_p90_ms"]),
            float(o["longbench_ttft_p90_ms"]),
            float(d["longbench_ttft_p90_ms"]),
            drop(o["longbench_ttft_p90_ms"], d["longbench_ttft_p90_ms"]),
        )
    )

print("KV GB estimate from 891 B/token")
print("baseline_GiB", 1204992 * 891 / 1024 ** 3)
print("sharded_GiB", 6326528 * 891 / 1024 ** 3)
print("baseline_GB", 1204992 * 891 / 1e9)
print("sharded_GB", 6326528 * 891 / 1e9)
print("blocks_ratio", 49426 / 9414)
