"""
Builds README.md and docs/BENCHMARKS.md from docs/templates/, so that no result is typed by hand.

  python scripts/make_readme.py            write both files
  python scripts/make_readme.py --check    fail if a file is out of date or a number has no source (run in CI)

A template takes results from reports/*.json: {{tone_model/final_test/live/auroc|.2f}} is the file, then the keys.
{{count/python_tests}} and similar are counted from the source tree. Any other number in a template must have a row in
docs/NUMBERS.csv that says where it comes from.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PAGES = {"docs/templates/README.md": "README.md", "docs/templates/BENCHMARKS.md": "docs/BENCHMARKS.md"}
CLASSES = {"measured", "sourced", "derived", "value decision", "structural"}


def path(p):
    return os.path.join(ROOT, p)


def read(p):
    with open(path(p), encoding="utf-8") as f:
        return f.read()


def lines(*patterns):
    skip = ("node_modules", "vendor", "/public/ort", "/public/transformers")  # libraries, some of them downloaded by the build
    files = {f for p in patterns for f in glob.glob(path(p), recursive=True) if not any(k in f.replace(os.sep, "/") for k in skip)}
    return sum(sum(1 for _ in open(f, encoding="utf-8")) for f in files if ".test." not in f and "/tests/" not in f)


def counts():
    js = sum(len(re.findall(r"^\s*test\(", read(os.path.relpath(f, ROOT)), re.M)) for d in ("src/studio/*.test.js", "edge/*.test.mjs")
             for f in glob.glob(path("frontend/" + d)))
    py = 0
    for f in glob.glob(path("backend/tests/test_*.py")) + glob.glob(path("training/external/test_*.py")):
        t = open(f, encoding="utf-8").read()
        for m in re.finditer(r"((?:^@.*\n(?:^[ )\]].*\n)*)*)^def test_", t, re.M):
            cases = re.search(r"parametrize\(\s*(?:\"[^\"]*\"|'[^']*')\s*,\s*(\[.*\])\s*\)", m.group(1), re.S)
            py += len(eval(cases.group(1), {})) if cases else 1  # noqa: S307 - our own test files
    return {"python_tests": py, "javascript_tests": js, "lines_backend": lines("backend/**/*.py"), "lines_app": lines("frontend/src/**/*.js", "frontend/src/**/*.css"),
            "lines_browser_models": lines("frontend/public/*.mjs", "frontend/public/inference.js"), "lines_worker": lines("frontend/edge/*.mjs"),
            "lines_training": lines("training/**/*.py", "training/**/*.mjs", "browser_export/**/*.py", "browser_export/**/*.mjs", "browser_export/**/*.cjs"),
            "coach_notes": len(json.loads(read("frontend/src/studio/coachNotes.json")))}


def show(v, how):
    many = isinstance(v, list)
    v = v if many else [v]
    pct = how.startswith("pct")
    if how == "int":
        out = [f"{q:,}" for q in v]
    elif pct:
        out = [f"{100 * q:.{how[3:] or 0}f}" for q in v]
    else:
        out = [f"{q:{how}}" for q in v] if how else [str(q) for q in v]
    out = [re.sub(r"^-(?=[\d.])", "−", re.sub(r"^-(0(\.0+)?)$", r"\1", q)) for q in out]
    return "[" + ", ".join(out) + "]" if many else out[0] + ("%" if pct else "")


def build(template, data):
    def one(m):
        where, _, how = m.group(1).partition("|")
        v = data
        for k in where.split("/"):
            v = v[int(k)] if isinstance(v, list) else v[k]
        return show(v, how)
    return re.sub(r"\{\{([^}]+)\}\}", one, template)


def loose_numbers(text):
    """Numbers typed into a template: not results, code, links, years, section or version numbers or parts of names."""
    text = re.sub(r"```.*?```|`[^`]*`|\{\{[^}]*\}\}|\]\([^)]*\)|https?://\S+|arXiv:\S+|10\.\d{4,}/\S+", " ", text, flags=re.S)
    text = re.sub(r"^#+ \d+\.|\(sections? \d( and \d)?\)|\b(19|20)\d\d\b|[Vv]ersion \d", " ", text, flags=re.M)
    return re.findall(r"(?<![\w.\-/])\d+(?:,\d{3})*(?:\.\d+)?%?(?![\w/]|\.\d)", text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data = {"count": counts()}
    for f in glob.glob(path("reports/*.json")):
        data[os.path.basename(f)[:-5]] = json.load(open(f, encoding="utf-8"))
    for f in glob.glob(path("reports/coach/*.json")):
        data["coach_" + os.path.basename(f)[:-5]] = json.load(open(f, encoding="utf-8"))
    with open(path("docs/NUMBERS.csv"), encoding="utf-8") as f:
        ledger = list(csv.DictReader(f))
    bad = [f"ledger row {r['id']}: needs a class from {sorted(CLASSES)} and evidence" for r in ledger if r["class"] not in CLASSES or not r["evidence"].strip()]
    for src, dst in PAGES.items():
        t = read(src)
        known = {r["value"] for r in ledger if dst in r["used_in"].split("; ")}
        found = loose_numbers(t)
        bad += [f"{src}: {n} has no row in docs/NUMBERS.csv" for n in sorted(set(found) - known)]
        bad += [f"docs/NUMBERS.csv: {n} is not in {src}" for n in sorted(known - set(found))]
        page = build(t, data)
        if not a.check:
            with open(path(dst), "w", encoding="utf-8") as f:
                f.write(page)
        elif not os.path.exists(path(dst)) or read(dst) != page:
            bad.append(f"{dst} is out of date: run python scripts/make_readme.py")
    print("\n".join(bad) if bad else f"{'checked' if a.check else 'wrote'} {', '.join(PAGES.values())}; every number has a source")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
