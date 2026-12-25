"""Build learn.pdf (and docs/learn.html) from LEARNING_LOG.md + figures + web images.

LEARNING_LOG.md stays the source of truth (plain text, one entry per
experiment). This script turns it into a readable document:
  - title page, how-to-read, method flowchart, roadmap, table of contents
  - each experiment section with its charts / diagrams / decision trees
    (figures.py, drawn from results/*.csv) inserted after its Results
  - freely licensed web images (Wikimedia Commons, see fetch_web_images.py)
    with author + licence + link under each one
  - appendix: every image source and every data file
Then headless Microsoft Edge prints the HTML to ../learn.pdf.

Usage:  python docs/build_learn.py        (after new experiments: rerun)
"""
import datetime
import html
import json
import re
import subprocess
from pathlib import Path

import markdown

import figures

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

MODULE_TITLES = {
    "1": "Module 1: Measurement and the roofline",
    "2": "Module 2: Threads with OpenMP",
    "3": "Module 3: SIMD and vectorisation",
    "4": "Module 4: CPU memory hierarchy and GEMM",
    "5": "Module 5: GPU execution model",
}

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: 'Segoe UI', system-ui, sans-serif; font-size: 10.2pt; line-height: 1.45; color: #1f1f1f; }
h1 { font-size: 21pt; margin: 0 0 6pt; color: #1f1f1f; break-before: page; }
h1.first { break-before: auto; }
h2 { font-size: 14pt; margin: 20pt 0 6pt; padding-bottom: 3pt; border-bottom: 2px solid #257de0; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 4pt 0 6pt; }
strong { color: #111; }
ul, ol { margin: 3pt 0 6pt 16pt; padding-left: 8pt; }
li { margin: 2pt 0; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f3f3f3; padding: 0 2pt; border-radius: 2px; }
pre { background: #f6f6f6; padding: 6pt; border-radius: 4px; overflow-x: auto; font-size: 8.5pt; }
table { border-collapse: collapse; margin: 6pt 0 10pt; font-size: 8.8pt; width: 100%; break-inside: avoid; }
th, td { border-bottom: 1px solid #e3e3e3; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #f4f7fc; font-weight: 600; }
figure { margin: 10pt 0 12pt; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 120mm; }
figure.web img { max-height: 70mm; }
figcaption { font-size: 8.6pt; color: #5c5c5c; text-align: left; margin-top: 4pt; }
figcaption .src { display: block; margin-top: 2pt; font-size: 8pt; color: #707070; }
.title { text-align: center; padding-top: 55mm; }
.title h1 { font-size: 30pt; break-before: auto; }
.title .sub { font-size: 13pt; color: #5c5c5c; margin-top: 8pt; }
.title .meta { font-size: 10pt; color: #707070; margin-top: 30mm; line-height: 1.7; }
.toc { columns: 2; column-gap: 12mm; font-size: 9.6pt; }
.toc div { break-inside: avoid; margin: 2pt 0; }
.toc .mod { font-weight: 700; margin-top: 8pt; color: #257de0; }
.toc a { color: #1f1f1f; text-decoration: none; }
.callout { background: #f4f7fc; border-left: 3px solid #257de0; padding: 6pt 9pt; margin: 8pt 0; font-size: 9.6pt; }
.modintro { color: #5c5c5c; font-size: 10.5pt; margin-bottom: 8pt; }
a { color: #1757ac; }
"""


def normalise_md(text):
    """LEARNING_LOG puts lists and tables right under a bold line (no blank line).
    Python-Markdown needs a blank line before a list or table block, so add one."""
    out, prev = [], ""
    for line in text.splitlines():
        starts_block = bool(re.match(r"\s{0,1}([-*] |\d+\. |\|)", line))
        prev_block = bool(re.match(r"\s*([-*] |\d+\. |\|)", prev))
        if starts_block and prev.strip() and not prev_block:
            out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


def fig_html(figs, counter, web=False):
    out = []
    for f in figs:
        counter[0] += 1
        if web:
            src = (f'<span class="src">Source: Wikimedia Commons, "{html.escape(f["title"])}", by '
                   f'{html.escape(f["author"] or "unknown")}, {html.escape(f["license"])}, '
                   f'<a href="{f["page"]}">{html.escape(f["page"])}</a></span>')
            out.append(f'<figure class="web"><img src="{f["file"]}" alt="">'
                       f'<figcaption><b>Figure {counter[0]}.</b> {html.escape(f["caption"])}{src}</figcaption></figure>')
        else:
            path, cap = f
            out.append(f'<figure><img src="{path}" alt="">'
                       f'<figcaption><b>Figure {counter[0]}.</b> {html.escape(cap)}</figcaption></figure>')
    return "\n".join(out)


def main():
    figs = figures.make_all(DOCS / "learn_assets")
    web = json.loads((DOCS / "web_sources.json").read_text())
    web_by_sec = {}
    for w in web:
        web_by_sec.setdefault(w["section"], []).append(w)

    text = (ROOT / "LEARNING_LOG.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## ", text)
    sections = []
    for p in parts[1:]:
        heading, _, body = p.partition("\n")
        m = re.match(r"(\d+)\.(\d+b?)\s+(.*)", heading)
        sid = f"{m.group(1)}.{m.group(2)}"
        body = re.sub(r"(?m)^---\s*$", "", body)
        sections.append((m.group(1), sid, m.group(3).strip(), body))

    md = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists"])
    counter = [0]
    out = []

    # ---- title page ----
    today = datetime.date.today().isoformat()
    out.append(f"""<div class="title"><h1>Parallel computing, from zero</h1>
<div class="sub">A learning record: CPU threads, SIMD and (next) the GPU, measured on this laptop</div>
<div class="meta">Intel i7-11370H (4 cores / 8 threads, AVX-512) · NVIDIA RTX 3050 Laptop (sm_86, 4 GB)<br>
Companion to UCSD ECE 226 (page numbers [pNNN] refer to ECE226_merged.pdf)<br>
Generated {today} from LEARNING_LOG.md by docs/build_learn.py</div></div>""")

    # ---- how to read + method + roadmap ----
    out.append('<h1>How to read this document</h1>')
    out.append('<div class="callout">Every experiment section has the same parts: <b>Concept</b> (what it is), '
               '<b>Why it matters</b> (where it shows up, including GPUs and deep learning), <b>What we built</b> '
               '(file paths in the repository), <b>Results</b> (measured numbers), then figures, then <b>What to '
               'understand</b>, <b>Problems</b> and <b>Resolution / next</b>. Charts are drawn from the raw CSV '
               'files in <code>results/</code>; diagrams and decision trees summarise the lessons. Images from the '
               'web carry their source and licence under the figure.</div>')
    out.append(fig_html(figs.get("front", [])[:1], counter))
    out.append("<p>Failed predictions are kept on purpose: each one taught something (the hidden read in 1.2, "
               "the clock assumption in 1.3, the OS-noise bug in 2.2b, false sharing hiding in 2.4, the compiler's "
               "AoSoA code in 3.4).</p>")
    out.append(fig_html(figs.get("front", [])[1:], counter))

    # ---- table of contents ----
    out.append('<h1>Contents</h1><div class="toc">')
    last_mod = None
    for mod, sid, title, _ in sections:
        if mod != last_mod:
            out.append(f'<div class="mod">{html.escape(MODULE_TITLES.get(mod, "Module " + mod))}</div>')
            last_mod = mod
        clean = re.sub(r"\s*\(Module.*?\)\s*$", "", title)
        out.append(f'<div><a href="#s{sid}">{sid}&nbsp; {html.escape(clean)}</a></div>')
    out.append('<div class="mod">Appendix</div><div><a href="#sources">Image and data sources</a></div></div>')

    # ---- sections ----
    last_mod = None
    for mod, sid, title, body in sections:
        if mod != last_mod:
            out.append(f'<h1 id="m{mod}">{html.escape(MODULE_TITLES.get(mod, "Module " + mod))}</h1>')
            last_mod = mod
        token = "FIGSPLACEHOLDER"
        if "**What to understand.**" in body:
            body = body.replace("**What to understand.**", f"{token}\n\n**What to understand.**", 1)
        else:
            body += f"\n\n{token}\n"
        md.reset()
        h = md.convert(normalise_md(body))
        f_html = fig_html(figs.get(sid, []), counter) + fig_html(web_by_sec.get(sid, []), counter, web=True)
        h = h.replace(f"<p>{token}</p>", f_html)
        clean = re.sub(r"\s*\(Module.*?\)\s*$", "", title)
        date = re.search(r"(\d{4}-\d{2}-\d{2})", title)
        out.append(f'<h2 id="s{sid}">{sid}&nbsp; {html.escape(clean)}</h2>')
        if date:
            out.append(f'<p class="modintro">Recorded {date.group(1)}</p>')
        out.append(h)

    # ---- appendix ----
    out.append('<h1 id="sources">Appendix: image and data sources</h1>')
    out.append("<h3>Images from the web</h3><p>All from Wikimedia Commons, used under the licence shown. "
               "Downloaded by <code>docs/fetch_web_images.py</code>.</p><table><tr><th>Image</th><th>Author</th>"
               "<th>Licence</th><th>Used in</th><th>Link</th></tr>")
    for w in web:
        out.append(f'<tr><td>{html.escape(w["title"])}</td><td>{html.escape(w["author"])}</td>'
                   f'<td>{html.escape(w["license"])}</td><td>{w["section"]}</td>'
                   f'<td><a href="{w["page"]}">commons</a></td></tr>')
    out.append("</table><h3>Charts and diagrams</h3><p>Drawn by <code>docs/figures.py</code> with matplotlib from "
               "the measured data in <code>results/</code> (file named in each caption). A few numbers that exist "
               "only in a module's NOTES.md are marked as such in figures.py. Colour palette: validated categorical "
               "palette (dataviz skill).</p><h3>Data files</h3><ul>")
    for f in sorted((ROOT / "results").glob("*.csv")):
        out.append(f"<li><code>results/{f.name}</code></li>")
    out.append("</ul><h3>Course</h3><p>UCSD ECE 226, Optimization and Acceleration of Deep Learning on Various "
               "Hardware Platforms (Fall 2026); [pNNN] = page of ECE226_merged.pdf.</p>")

    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Parallel computing, from zero'
            f'</title><style>{CSS}</style></head><body>' + "\n".join(out) + "</body></html>")
    page = page.replace('<h1 id="m1">', '<h1 id="m1">', 1)
    html_path = DOCS / "learn.html"
    html_path.write_text(page, encoding="utf-8")

    pdf = ROOT / "learn.pdf"
    subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=10000",
                    f"--print-to-pdf={pdf}", html_path.as_uri()], check=True, timeout=180,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"{counter[0]} figures -> {html_path.relative_to(ROOT)} and {pdf.relative_to(ROOT)} "
          f"({pdf.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
