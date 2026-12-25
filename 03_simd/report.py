"""Join the MSVC vectoriser report (/Qvec-report:2) with the timings.

For every DEFINE(name, ...) line in vec_cases.cpp, the report lists the
loops of name_v and name_s on that line. name_s always says 1400
(no_vector pragma); name_v's verdict is the interesting one.

Usage:  python report.py precise|fast
"""
import csv
import re
import sys
from pathlib import Path

REASONS = {  # learn.microsoft.com/cpp/error-messages/tool-errors/vectorizer-and-parallelizer-messages
    "500": "induction variable / non-vectorizable flow (break, if...)",
    "501": "induction var not local / bound not invariant",
    "506": "loop structural or canonical form failure",
    "1100": "control flow (if / ?:)",
    "1102": "non-vectorizable operation (e.g. call)",
    "1105": "unrecognised reduction (float sums need /fp:fast)",
    "1200": "loop-carried data dependence",
    "1203": "non-contiguous array access",
    "1300": "little or no computation",
    "1301": "stride isn't +1",
    "1303": "too few iterations",
    "1304": "assignments of different sizes",
    "1400": "#pragma loop(no_vector)",
    "1501": "possible aliasing on arrays-of-structs",
    "1502": "possible aliasing, index other than n+K",
}

here = Path(__file__).parent
tag = sys.argv[1] if len(sys.argv) > 1 else "precise"

line_to_case = {}
for no, line in enumerate((here / "vec_cases.cpp").read_text().splitlines(), 1):
    m = re.match(r"DEFINE\((\w+),", line)
    if m:
        line_to_case[no] = m.group(1)

verdicts = {}
report = (here / "build" / f"vec_report_{tag}.txt").read_text(errors="replace")
for m in re.finditer(r"vec_cases\.cpp\((\d+)\) : info C(500[12]): loop (?:not vectorized due to reason '(\d+)'|vectorized)", report):
    line, code, reason = int(m.group(1)), m.group(2), m.group(3)
    case = line_to_case.get(line)
    if not case:
        continue
    verdict = "vectorized" if code == "5001" else reason
    if verdict == "1400":
        continue  # the forced-scalar twin
    verdicts.setdefault(case, []).append(verdict)

timings = {r["case"]: r for r in csv.DictReader(open(here.parent / "results" / f"vec_cases_{tag}.csv"))}

print(f"[{tag}]")
print(f"{'case':<16} {'speedup':>8}  compiler verdict for the _v loop")
for case in line_to_case.values():
    v = verdicts.get(case, ["(no loop reported)"])
    text = ", ".join(x if x == "vectorized" else f"{x}: {REASONS.get(x, '?')}" for x in v)
    sp = float(timings[case]["speedup"]) if case in timings else float("nan")
    print(f"{case:<16} {sp:8.2f}  {text}")
