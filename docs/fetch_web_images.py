"""Download the freely-licensed web images used in learn.pdf, with attribution.

All images come from Wikimedia Commons. For each file the Commons API gives
the direct URL, the author and the licence; these are saved next to the
images in web_sources.json and printed under every image in learn.pdf.

Images are referenced with <img> (never inlined), so any script inside a
downloaded SVG cannot run.

Usage:  python fetch_web_images.py      (re-downloads only missing files)
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "learn_assets" / "web"
UA = "ParallelLearningNotes/1.0 (personal study notes)"   # generic client name

# Commons file -> (section of LEARNING_LOG it illustrates, caption)
WANTED = {
    "ComputerMemoryHierarchy.svg": ("1.2", "The memory hierarchy: each level is larger but slower than the one above."),
    "Pipeline, 4 stage.svg": ("1.3", "An instruction pipeline: several instructions are in flight at once, "
                                     "each in a different stage. Independent instructions keep it full (ILP)."),
    "Hyper-threaded CPU.png": ("1.3", "Simultaneous multithreading (Intel Hyper-Threading): two hardware threads "
                                      "share one core's execution units."),
    "Example of a naive Roofline model.svg": ("1.3", "The roofline model: attainable performance is the lower of "
                                                     "peak compute and bandwidth x arithmetic intensity."),
    "Fork join.svg": ("2.1", "The fork-join model used by OpenMP: a master thread forks a team for each "
                             "parallel region and joins it at the end."),
    "AmdahlsLaw.svg": ("2.2", "Amdahl's law: speedup vs number of processors for different parallel fractions."),
    "MESI State Transaction Diagram.svg": ("2.4", "The MESI cache-coherence protocol: the four states (Modified, Exclusive, Shared, Invalid) a cache line moves "
                                                  "between when cores read and write it. False sharing is this "
                                                  "machinery working hard on a line nobody logically shares."),
    "SIMD2.svg": ("3.1", "SIMD: one instruction operates on several data elements at once."),
    "Branch prediction 2bit saturating counter-dia.svg": ("3.3", "A 2-bit saturating counter, a basic building "
                                                                 "block of branch predictors."),
    "Matrix multiplication diagram 2.svg": ("4", "Matrix multiplication: each output element is a dot product of "
                                                 "a row and a column (used in Module 4)."),
}


def api(titles):
    q = urllib.parse.urlencode({
        "action": "query", "format": "json", "prop": "imageinfo",
        "iiprop": "url|extmetadata", "titles": "|".join("File:" + t for t in titles),
    })
    req = urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + q, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def download(url, dest, tries=5):
    """GET with back-off: honour Retry-After on HTTP 429 (rate limiting)."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                dest.write_bytes(r.read())
            return
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After", "0") or 0) or 10 * (attempt + 1)
            print(f"  429 rate-limited, waiting {wait}s ...")
            time.sleep(wait)


def clean(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html or "")).strip()


def safe_name(title):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", title)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = api(list(WANTED))
    sources = []
    for page in data["query"]["pages"].values():
        title = page["title"].removeprefix("File:")
        key = next(k for k in WANTED if k.replace("_", " ") == title)
        ii = page["imageinfo"][0]
        meta = ii.get("extmetadata", {})
        local = OUT / safe_name(key)
        if not local.exists():
            download(ii["url"], local)
            time.sleep(3)   # be polite: Commons answered 429 when files were fetched back to back
        section, caption = WANTED[key]
        sources.append({
            "file": f"learn_assets/web/{local.name}",
            "title": title,
            "section": section,
            "caption": caption,
            "author": clean(meta.get("Artist", {}).get("value")),
            "license": clean(meta.get("LicenseShortName", {}).get("value")),
            "license_url": clean(meta.get("LicenseUrl", {}).get("value")),
            "page": ii["descriptionurl"],
        })
        print(f"{local.name:55s} {sources[-1]['license']:14s} {sources[-1]['author'][:40]}")
    (HERE / "web_sources.json").write_text(json.dumps(sorted(sources, key=lambda s: s["section"]), indent=2))


if __name__ == "__main__":
    main()
