"""Build planner all-reduce tables for 2x DGX Station over CX8 (measured TP2) and a hypothetical TP4.

TP4 = measured CX8 TP2 x the TP4/TP2 ratio measured on the same Stations over 25 GbE (same message size,
log-interpolated). Usage: mk_tar_cx8.py LAT BW TP4_25G OUT_TP2 OUT_TP4
"""

import math
import sys

lat, bw, t25, out2, out4 = sys.argv[1:6]


def section(path, header):
    """{bytes: (tokens, p50_us)} of the first table whose header line starts with `header`."""
    rows, on = {}, False
    for line in open(path):
        if line.startswith("=="):
            on = line.startswith(header) and not rows
            continue
        f = line.split()
        if on and len(f) >= 4 and f[0].isdigit() and f[3].endswith("us"):
            rows[int(f[1])] = (int(f[0]), float(f[3][:-2]))
    return rows


tp2 = section(lat, "== TP2 all")
tp2.update({b: v for b, v in section(bw, "== TP2 all").items() if b not in tp2})
r4, r2 = section(t25, "== TP4 all"), section(t25, "== TP2 pair 0,1")
ratio = sorted((b, r4[b][1] / r2[b][1]) for b in r4 if b in r2)


def ratio_at(nbytes):
    if nbytes <= ratio[0][0]:
        return ratio[0][1]
    for (b0, q0), (b1, q1) in zip(ratio, ratio[1:]):
        if nbytes <= b1:
            w = (math.log(nbytes) - math.log(b0)) / (math.log(b1) - math.log(b0))
            return q0 + w * (q1 - q0)
    return ratio[-1][1]


def write(path, deg, rows, note):
    with open(path, "w") as f:
        f.write(
            f"# {note}\n\n== TP{deg} all\ntokens    bytes  graph min  graph p50  eager+gap p50      p90\n"
        )
        for b in sorted(rows):
            tok, us = rows[b]
            f.write(f"{tok:6d} {b:8d} {us:9.1f}us {us:9.1f}us      nanus    nanus\n")


write(
    out2,
    2,
    tp2,
    "2x DGX Station GB300 over one CX8 400G rail , NCCL_MIN_NCHANNELS=8 QPS=4, measured",
)
write(
    out4,
    4,
    {b: (t, us * ratio_at(b)) for b, (t, us) in tp2.items()},
    "HYPOTHETICAL 4x DGX Station over CX8: measured CX8 TP2 x (TP4/TP2 ratio measured over 25 GbE)",
)
print("ratios", [(b, round(q, 2)) for b, q in ratio])
