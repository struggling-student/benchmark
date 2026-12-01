"""Writes the golden fixture traces of `tests/test_metrics.py` (run from the repository root:
`.venv/bin/python tests/golden/make_fixtures.py`). The files are committed; this script only
documents how they were made. Every value is chosen by hand to keep the expected results easy to
verify on paper: see the README.md next to each fixture for the hand computation.

Series are written as plain CSV here; the test gzips them into a temporary run directory, as
results-format §7.6/§7.7 store them (`*.csv.gz`).
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
MS = 1_000_000  # ns per millisecond
S = 1_000_000_000  # ns per second
SHA = "0" * 64
RUN = "fake_tiny_fp32_hbm-1s_golden-10x5_20261130T120000Z"


def request(index, kind, group, prompt, submit, first, stamps, tokens, done=None):
    return {
        "schema_version": "1.0",
        "run_id": RUN,
        "request_index": index,
        "kind": kind,
        "perf_group": group,
        "prompt_tokens": prompt,
        "output_tokens_requested": tokens,
        "manifest_sha256": SHA,
        "t_submit_ns": submit,
        "t_first_token_ns": first,
        "t_token_ns": stamps,
        "t_done_ns": done if done is not None else stamps[-1],
        "token_ids": list(range(1, tokens + 1)),
        "clock": "CLOCK_MONOTONIC",
    }


def ms(*values):
    return [None if v is None else v * MS for v in values]


def write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def requests_r5() -> None:
    """W = 1, R = 5, prompt 10 tokens, 5 output tokens, perf cycle mem/compute/none."""
    records = [
        request(0, "warmup", None, 10, 0, 300 * MS, ms(300, 400, 500, 600, 700), 5),
        request(1, "measured", "mem", 10, 1000 * MS, 1100 * MS,
                ms(1100, 1110, 1130, 1160, 1200), 5),
        request(2, "measured", "compute", 10, 2000 * MS, 2100 * MS,
                ms(2100, 2125, 2150, 2175, 2200), 5),
        request(3, "measured", "none", 10, 3000 * MS, 3100 * MS,
                ms(3100, 3140, 3170, 3190, 3200), 5),
        # merged stream items: 3 stamps for 5 tokens
        request(4, "measured", "mem", 10, 4000 * MS, 4100 * MS, ms(4100, 4150, 4200), 5),
        # a null stamp (token 2)
        request(5, "measured", "compute", 10, 5000 * MS, 5200 * MS,
                ms(5200, 5210, None, 5260, 5300), 5),
    ]
    write_jsonl(HERE / "requests_r5" / "requests.jsonl", records)


def special() -> None:
    records = [
        # output_tokens = 1
        request(0, "measured", "none", 10, 0, 50 * MS, ms(50), 1),
        # depth buckets crossing the prompt boundary with the default 256-position buckets
        request(1, "measured", "none", 254, 0, 1000 * MS, ms(1000, 1010, 1020, 1040, 1060, 1080),
                6),
    ]
    write_jsonl(HERE / "special" / "requests.jsonl", records)


T0 = 100 * S  # every stamp of phases_2s is 100 s + the time in the README


def t(seconds: float) -> int:
    return T0 + round(seconds * S)


MEM_RATES = {  # counts per 1 s interval: socket 0, socket 1
    "ddr_cas_rd": (1000, 500),
    "ddr_cas_wr": (100, 50),
    "hbm_cas_rd": (2000, 1000),
    "hbm_cas_wr": (200, 100),
    "upi_rx_flits": (90, 45),
    "upi_tx_flits": (180, 90),
    "energy_pkg": (999, 999),  # perf RAPL: a cross-check only, must not reach phases
    "energy_ram": (99, 99),
}
COMPUTE_RATES = {
    "cycles": (1.8e9, 0.9e9),
    "ref_cycles": (2.0e9, 2.0e9),
    "instructions": (3.6e9, 0.9e9),
    "amx_busy": (0.9e9, 0.0),
    "llc_misses": (1e6, 2e6),
    "energy_pkg": (999, 999),
    "energy_ram": (99, 99),
}
#: Request 1, socket 0, ddr_cas_rd per interval (start time → count): the prorating test.
DDR_S0_REQUEST_1 = {19.5: 1000, 20.5: 1000, 21.5: 3000, 22.5: 4000, 23.5: 4000, 24.5: 4000,
                    25.5: 2000, 26.5: 2000}
HEADER = "t_start_ns,t_end_ns,request_index,socket,event,raw_event,value,unit,running_pct\n"


def perf_rows(rates, starts, request_index, override=None):
    lines = []
    for start in starts:
        for socket in (0, 1):
            for event, values in rates.items():
                value = values[socket]
                if override and (socket, event) == override[0]:
                    value = override[1][start]
                index = "" if request_index is None else str(request_index)
                unit = "Joules" if event.startswith("energy_") else ""  # perf's unit for RAPL
                lines.append(
                    f"{t(start)},{t(start + 1)},{index},{socket},{event},{event},{value!r},"
                    f"{unit},100.0\n"
                )
    return lines


def phases_2s() -> None:
    root = HERE / "phases_2s"
    markers = [
        ("load_start", 0, None), ("load_end", 10, None),
        ("prewarm_start", 10, None), ("prewarm_end", 12, None),
    ]
    requests = []
    for index, (group, base) in enumerate(((None, 12), ("mem", 20), ("compute", 30),
                                           ("none", 40))):
        submit, first = base + 1, base + 2
        stamps = [t(first + (0.5 if group is None else 1) * i) for i in range(5)]
        markers += [("request_start", base, index), ("prefill_start", submit, index),
                    ("first_token", first, index)]
        markers.append(("decode_end", (stamps[-1] - T0) / S, index))
        requests.append(request(index, "warmup" if group is None else "measured", group, 1000,
                                t(submit), t(first), stamps, 5))
    write_jsonl(root / "requests.jsonl", requests)
    write_jsonl(root / "markers.jsonl",
                [{"name": n, "t_ns": t(s), "request_index": i} for n, s, i in markers])
    clock = {"schema_version": "1.0", "clock": "CLOCK_MONOTONIC",
             "start": {"realtime_ns": 1_764_504_000 * S, "monotonic_ns": t(0)},
             "end": {"realtime_ns": 1_764_504_050 * S, "monotonic_ns": t(50)}}
    (root / "clock.json").write_text(json.dumps(clock, indent=2) + "\n", encoding="utf-8")

    perf = root / "perf"
    perf.mkdir(parents=True, exist_ok=True)
    load = perf_rows(MEM_RATES, range(0, 12), None)
    req1 = perf_rows(MEM_RATES, [19.5 + i for i in range(8)], 1,
                     override=((0, "ddr_cas_rd"), DDR_S0_REQUEST_1))
    (perf / "mem.csv").write_text(HEADER + "".join(load + req1), encoding="utf-8")
    req2 = perf_rows(COMPUTE_RATES, [29.5 + i for i in range(8)], 2)
    (perf / "compute.csv").write_text(HEADER + "".join(req2), encoding="utf-8")

    lines = ["t_start_ns,t_end_ns,socket,domain,energy_j\n"]
    for k in range(48):
        start = k - 0.5
        for socket, (pkg, dram) in ((0, (200.0, 20.0)), (1, (100.0, 10.0))):
            if socket == 0 and start == 21.5:
                pkg = 300.0
            lines.append(f"{t(start)},{t(start + 1)},{socket},package,{pkg!r}\n")
            lines.append(f"{t(start)},{t(start + 1)},{socket},dram,{dram!r}\n")
    (root / "power.csv").write_text("".join(lines), encoding="utf-8")

    idle = ["t_start_ns,t_end_ns,socket,domain,energy_j\n"]
    for k in range(10):
        for socket, (pkg, dram) in ((0, (50.0, 5.0)), (1, (40.0, 4.0))):
            idle.append(f"{k * S},{(k + 1) * S},{socket},package,{pkg!r}\n")
            idle.append(f"{k * S},{(k + 1) * S},{socket},dram,{dram!r}\n")
    (root / "idle").mkdir(exist_ok=True)
    (root / "idle" / "power.csv").write_text("".join(idle), encoding="utf-8")


def amx_prefill_only() -> None:
    """Review F6: all AMX activity is in prefill, inside a 200 ms perf interval that decode
    shares. One socket, one measured compute request; times in ms after T0 (README.md)."""
    root = HERE / "amx_prefill_only"

    def at(ms_: float) -> int:
        return T0 + round(ms_ * MS)

    markers = [("load_start", 0, None), ("load_end", 500, None), ("prewarm_start", 500, None),
               ("prewarm_end", 900, None), ("request_start", 1050, 0), ("prefill_start", 1100, 0),
               ("first_token", 1160, 0), ("decode_end", 1950, 0)]
    write_jsonl(root / "markers.jsonl",
                [{"name": n, "t_ns": at(x), "request_index": i} for n, x, i in markers])
    stamps = [at(x) for x in (1160, 1360, 1560, 1760, 1950)]
    write_jsonl(root / "requests.jsonl",
                [request(0, "measured", "compute", 100, at(1100), at(1160), stamps, 5)])
    clock = {"schema_version": "1.0", "clock": "CLOCK_MONOTONIC",
             "start": {"realtime_ns": 1_764_504_000 * S, "monotonic_ns": at(0)},
             "end": {"realtime_ns": 1_764_504_002 * S, "monotonic_ns": at(2000)}}
    (root / "clock.json").write_text(json.dumps(clock, indent=2) + "\n", encoding="utf-8")

    rates = {"cycles": 2e8, "ref_cycles": 2e8, "instructions": 4e8, "amx_busy": 0.0,
             "llc_misses": 1000.0, "energy_pkg": 40.0, "energy_ram": 4.0}
    lines = [HEADER]
    for start in range(1000, 2000, 200):
        for event, value in rates.items():
            if event == "amx_busy" and start == 1000:
                value = 300_000.0  # every AMX cycle of the run, spent in [1120, 1150) ms
            unit = "Joules" if event.startswith("energy_") else ""
            lines.append(f"{at(start)},{at(start + 200)},0,0,{event},{event},{value!r},{unit},"
                         "100.0\n")
    (root / "perf").mkdir(parents=True, exist_ok=True)
    (root / "perf" / "compute.csv").write_text("".join(lines), encoding="utf-8")

    power = ["t_start_ns,t_end_ns,socket,domain,energy_j\n"]
    for start in range(0, 2000, 200):
        power.append(f"{at(start)},{at(start + 200)},0,package,40.0\n")
        power.append(f"{at(start)},{at(start + 200)},0,dram,4.0\n")
    (root / "power.csv").write_text("".join(power), encoding="utf-8")


if __name__ == "__main__":
    requests_r5()
    special()
    phases_2s()
    amx_prefill_only()
