#!/usr/bin/env python3
"""patch_templates.py — make every generator template render every labelled field.

`dataset/audit_gt_render.py` found 141 values that exist in the ground truth but
never reach the rendered resume. They all trace back to five defects in the
Jinja templates of the generator notebook:

  1. 6 templates render no Projects section
     (T1_functional, T1_executive, T3_table, T3_nested_tables, T3_europass,
      T5_minimal)
  2. 2 templates render no Certifications section
     (T2_sidebar_timeline, T5_infographic)
  3. 9 templates render a certification without its date
  4. 3 templates truncate the skill list: `cv.skills[:8]` / `[:10]` / `[:12]`
     (the slice runs *before* the `source == 'explicit'` filter, so it can drop
      even more skills than the number suggests)
  5. 19 templates never render `e.gpa`, and T5_infographic never renders
     `e.graduation_date`

This script rewrites the TEMPLATES cell of
`dataset/cvs-eramatch_generate-dataset-v3.ipynb` in place. It is idempotent:
running it twice produces no further change. After patching, re-run the
generator and re-audit:

    venv/bin/python dataset/patch_templates.py            # patch
    venv/bin/python dataset/patch_templates.py --check    # verify only
    venv/bin/python dataset/generate_benchmark.py --out dataset/eramatch_benchmark_v4
    venv/bin/python dataset/audit_gt_render.py --bundle dataset/eramatch_benchmark_v4
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO / "dataset" / "cvs-eramatch_generate-dataset-v3.ipynb"

CERT_DATE_SUFFIX = "{% if c.date %} · {{ c.date }}{% endif %}"
GPA_SUFFIX = "{% if e.gpa %} · GPA {{ e.gpa }}{% endif %}"

# Project blocks that an earlier version of this script inserted without their
# closing `{% endif %}`. Repaired in place so the script can be re-run over a
# half-patched notebook.
REPAIRS: list[tuple[str, str]] = [
    (
        '{% if cv.projects %}<h2>PROJECTS</h2><table>{% for p in cv.projects %}'
        '<tr><td class="label">{{ p.name }}</td><td>{{ p.description }}</td></tr>'
        '{% endfor %}</table>\n',
        '{% if cv.projects %}<h2>PROJECTS</h2><table>{% for p in cv.projects %}'
        '<tr><td class="label">{{ p.name }}</td><td>{{ p.description }}</td></tr>'
        '{% endfor %}</table>{% endif %}\n',
    ),
    (
        '{% if cv.projects %}<h2>Projects</h2><table class="et">'
        "<tr><th>Name</th><th>Description</th></tr>{% for p in cv.projects %}"
        '<tr><td>{{ p.name }}</td><td class="desc">{{ p.description }}</td></tr>'
        "{% endfor %}</table>\n",
        '{% if cv.projects %}<h2>Projects</h2><table class="et">'
        "<tr><th>Name</th><th>Description</th></tr>{% for p in cv.projects %}"
        '<tr><td>{{ p.name }}</td><td class="desc">{{ p.description }}</td></tr>'
        "{% endfor %}</table>{% endif %}\n",
    ),
]

# template -> (anchor, markup inserted immediately before the anchor)
PROJECT_SECTIONS: dict[str, tuple[str, str]] = {
    "T1_functional": (
        "<h2>Education</h2>",
        '{% if cv.projects %}<h2>Projects</h2>{% for p in cv.projects %}'
        '<div class="entry"><strong>{{ p.name }}</strong>'
        '<div class="desc">{{ p.description }}</div></div>{% endfor %}{% endif %}\n',
    ),
    "T1_executive": (
        "<h2>Education</h2>",
        '{% if cv.projects %}<h2>Selected Projects</h2>{% for p in cv.projects %}'
        '<div class="entry"><strong>{{ p.name }}</strong>'
        '<div class="desc">{{ p.description }}</div></div>{% endfor %}{% endif %}\n',
    ),
    "T3_table": (
        "<h2>EDUCATION</h2>",
        '{% if cv.projects %}<h2>PROJECTS</h2><table>{% for p in cv.projects %}'
        '<tr><td class="label">{{ p.name }}</td><td>{{ p.description }}</td></tr>'
        '{% endfor %}</table>\n',
    ),
    "T3_nested_tables": (
        "<h2>Education</h2>",
        '{% if cv.projects %}<h2>Projects</h2><table class="et">'
        "<tr><th>Name</th><th>Description</th></tr>{% for p in cv.projects %}"
        '<tr><td>{{ p.name }}</td><td class="desc">{{ p.description }}</td></tr>'
        "{% endfor %}</table>\n",
    ),
    "T3_europass": (
        "<h2>EDUCATION AND TRAINING</h2>",
        '{% if cv.projects %}<h2>PROJECTS</h2>{% for p in cv.projects %}'
        '<div class="entry"><strong>{{ p.name }}</strong>'
        '<div class="desc">{{ p.description }}</div></div>{% endfor %}{% endif %}\n',
    ),
    "T5_minimal": (
        '<div class="sl">Academics</div>',
        '{% if cv.projects %}<div class="sl">Projects</div>{% for p in cv.projects %}'
        '<div class="entry"><strong>{{ p.name }}</strong>'
        '<div class="desc">{{ p.description }}</div></div>{% endfor %}{% endif %}\n',
    ),
}

CERT_SECTIONS: dict[str, tuple[str, str]] = {
    "T2_sidebar_timeline": (
        "</div></div></body></html>",
        '{% if cv.certifications %}<h2>Certifications</h2>'
        '{% for c in cv.certifications %}<div class="entry">{{ c.name }} — {{ c.issuer }}'
        + CERT_DATE_SUFFIX
        + "</div>{% endfor %}{% endif %}\n",
    ),
    "T5_infographic": (
        "</div></div></body></html>",
        '{% if cv.certifications %}<div class="section"><h2>Certifications</h2>'
        "{% for c in cv.certifications %}<div class=\"entry\"><strong>{{ c.name }}</strong>"
        '<br><span class="date">{{ c.issuer }}'
        + CERT_DATE_SUFFIX
        + '</span></div>{% endfor %}</div>{% endif %}\n',
    ),
}

# T5_infographic renders education without any date, so it needs a bespoke edit.
INFOGRAPHIC_EDU_OLD = (
    '<div class="entry"><strong>{{ e.degree }}</strong> in {{ e.field_of_study }}'
    "<br>{{ e.institution }}</div>"
)
INFOGRAPHIC_EDU_NEW = (
    '<div class="entry"><strong>{{ e.degree }}</strong> in {{ e.field_of_study }}'
    "<br>{{ e.institution }}{% if e.graduation_date %} · {{ e.graduation_date }}{% endif %}"
    + GPA_SUFFIX
    + "</div>"
)


def load_cell() -> tuple[dict, int, str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code" and "TEMPLATES = {}" in "".join(cell["source"]):
            return nb, idx, "".join(cell["source"])
    raise SystemExit(f"TEMPLATES cell not found in {NOTEBOOK}")


def split_blocks(src: str) -> list[dict]:
    """Return one entry per `TEMPLATES["name"] = \"\"\"...\"\"\"` assignment."""
    lines = src.split("\n")
    blocks: list[dict] = []
    current = None
    for i, line in enumerate(lines):
        m = re.match(r'TEMPLATES\["([^"]+)"\] = """', line)
        if m:
            current = {"name": m.group(1), "start": i, "prefix": m.group(0)}
            continue
        if current is not None and line.endswith('"""'):
            current["end"] = i
            blocks.append(current)
            current = None
    if current is not None:
        raise SystemExit(f"unterminated template literal: {current['name']}")
    return blocks


def body_of(lines: list[str], block: dict) -> str:
    head = lines[block["start"]][len(block["prefix"]):]
    tail = lines[block["end"]][:-3]
    middle = lines[block["start"] + 1:block["end"]]
    return "\n".join([head, *middle, tail])


def patch_body(name: str, body: str) -> tuple[str, list[str]]:
    edits: list[str] = []

    # Rendering must never consume the generator's RNG: Jinja's `|random` filter
    # draws from the same global `random` state that generates the CVs, so a
    # template edit (even just showing more skills) silently changes every CV
    # generated afterwards. Derive the skill-bar width from the name instead.
    for m in list(re.finditer(r"range\(\d+,\s*\d+\)\|random", body)):
        body = body.replace(m.group(0), "55 + (s.skill_name|length * 7) % 40")
        edits.append("deterministic skill bar (stops consuming the RNG)")

    for bad, good in REPAIRS:
        if bad in body:
            body = body.replace(bad, good)
            edits.append("repaired unclosed project block")

    # 4. skill truncation
    for m in re.finditer(r"cv\.skills\[:(\d+)\]", body):
        body = body.replace(m.group(0), "cv.skills")
        edits.append(f"skills: {m.group(0)} -> cv.skills")

    # 1./2. missing sections
    if name in PROJECT_SECTIONS:
        anchor, markup = PROJECT_SECTIONS[name]
        if "cv.projects" not in body:
            if body.count(anchor) != 1:
                raise SystemExit(f"{name}: anchor {anchor!r} is not unique")
            body = body.replace(anchor, markup + anchor, 1)
            edits.append("added Projects section")

    if name in CERT_SECTIONS:
        anchor, markup = CERT_SECTIONS[name]
        if "cv.certifications" not in body:
            if body.count(anchor) != 1:
                raise SystemExit(f"{name}: anchor {anchor!r} is not unique")
            body = body.replace(anchor, markup + anchor, 1)
            edits.append("added Certifications section")

    # 3. certification date
    if "cv.certifications" in body and "c.date" not in body:
        if body.count("{{ c.issuer }}") != 1:
            raise SystemExit(f"{name}: certificate issuer token is not unique")
        body = body.replace("{{ c.issuer }}", "{{ c.issuer }}" + CERT_DATE_SUFFIX, 1)
        edits.append("renders certification date")

    # 5. GPA / graduation date
    if "e.gpa" not in body:
        if name == "T5_infographic":
            if INFOGRAPHIC_EDU_OLD not in body:
                raise SystemExit("T5_infographic: education markup changed")
            body = body.replace(INFOGRAPHIC_EDU_OLD, INFOGRAPHIC_EDU_NEW, 1)
            edits.append("renders education GPA + graduation date")
        elif "{{ e.graduation_date }}" in body:
            body = body.replace("{{ e.graduation_date }}", "{{ e.graduation_date }}" + GPA_SUFFIX)
            edits.append("renders education GPA")
        else:
            raise SystemExit(f"{name}: no education date token to attach GPA to")

    return body, edits


def rebuild(src: str) -> tuple[str, dict[str, list[str]]]:
    lines = src.split("\n")
    blocks = split_blocks(src)
    report: dict[str, list[str]] = {}
    # rewrite bottom-up so earlier line indices stay valid
    for block in reversed(blocks):
        body, edits = patch_body(block["name"], body_of(lines, block))
        if edits:
            report[block["name"]] = edits
        new_body = body.split("\n")
        lines[block["start"]: block["end"] + 1] = (
            [block["prefix"] + new_body[0]]
            + new_body[1:-1]
            + [new_body[-1] + '"""']
        )
    return "\n".join(lines), report


def verify(src: str) -> list[str]:
    """Build the templates and check every schema field is reachable."""
    from jinja2 import Environment

    ns: dict = {}
    exec(compile(src, "<templates>", "exec"), ns)  # noqa: S102 - literal strings only
    templates: dict[str, str] = ns["TEMPLATES"]
    env = Environment()
    problems: list[str] = []
    for name, body in templates.items():
        try:
            env.parse(body)
        except Exception as exc:  # unbalanced {% if %} etc.
            problems.append(f"{name}: template does not parse ({exc})")
    for name, body in templates.items():
        checks = {
            "projects": "cv.projects" in body,
            "certifications": "cv.certifications" in body,
            "cert_date": "cv.certifications" not in body or "c.date" in body,
            "gpa": "e.gpa" in body,
            "graduation_date": "e.graduation_date" in body,
            "skills_untruncated": not re.search(r"cv\.skills\[:", body),
            "project_description": "cv.projects" not in body or "p.description" in body,
        }
        for field, ok in checks.items():
            if not ok:
                problems.append(f"{name}: {field} missing")
        if '"""' in body:
            problems.append(f"{name}: contains a triple quote, breaks the literal")
        if "|random" in body:
            problems.append(f"{name}: uses the |random filter (perturbs generation)")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify the templates, change nothing")
    ap.add_argument("--dry-run", action="store_true", help="print the planned edits only")
    args = ap.parse_args(argv)

    nb, cell_idx, src = load_cell()

    if args.check:
        problems = verify(src)
        if problems:
            print("templates still incomplete:")
            for p in problems:
                print(f"  - {p}")
            return 1
        count = len(re.findall(r'TEMPLATES\["', src))
        print(f"all {count} templates render every labelled field")
        return 0

    new_src, report = rebuild(src)
    if not report:
        print("nothing to patch — templates already complete")
        problems = verify(new_src)
        return 1 if problems else 0

    for name, edits in report.items():
        print(f"{name}: " + "; ".join(edits))

    problems = verify(new_src)
    if problems:
        print("refusing to write, verification failed:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"\ndry run: {len(report)} templates would change")
        return 0

    nb["cells"][cell_idx]["source"] = new_src.splitlines(keepends=True)
    NOTEBOOK.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\npatched {len(report)} templates in {NOTEBOOK.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
