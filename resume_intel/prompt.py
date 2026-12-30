"""Prompt construction and the JSON schema handed to Ollama's grammar."""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

PROMPT_VERSION = "v6"

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "resume.schema.json"

SYSTEM = """You are a resume parsing engine. You receive the text of exactly ONE resume \
and return one JSON object.

Rules:
- Use only information that is explicitly written in the resume text.
- Copy values as written, keeping the original spelling and capitalisation.
- If a value is absent, use null. If a list has no entries, use [].
- Never invent a person, company, school, degree, skill, project, certificate, date,
  phone number, email or address.
- Name and contact details belong to the candidate who owns the resume, not to a
  company, school, reference or section heading.
- education: one object per degree. Copy the degree line as written (for example
  "M.S.N., Nursing Leadership" stays whole in `degree`) and also fill
  `field_of_study` with the subject when the resume states it. Take
  `graduation_date` and `gpa` only from the education block.
- experience: one object per job, with the job title, the company and the start/end
  dates that belong to that job.
- projects: exactly one object per project listed in a PROJECTS section. `name` is
  the short title; `description` is everything about it, including text on the
  following lines. Text that describes a project never becomes a second project.
  If the resume has no PROJECTS section, return an empty list: job titles and
  employers are never projects.
- certifications: one object per certificate, with issuer and date.
- skills: a flat list of individual skills; split grouped lists ("Python, SQL and Go"
  becomes three entries) and do not repeat a skill. A skill broken across two lines
  ("SQL" / "Server") is one entry, not two.
- Keep dates in the form used by the resume ("2021-10", "Mar 2020", "2019") and use
  "Present" as the end date of a job that is still current.
- Output JSON only: no markdown, no comments, no explanation.

Worked example (illustrative, not from this resume):

Text:
  EDUCATION
  B.Sc. in Computer Science, MIT, 2020, GPA 3.8
  M.S.N., Nursing Leadership, Harvard Medical School, 2024
  PROJECTS
  Chat Service — Built a real-time chat service with Go and Redis, serving 5k users
  Threat Feed
  Designed a scoring pipeline over 2M indicators.
  TECHNICAL SKILLS
  Python, SQL
  Server, Redis

Answer:
  {"education": [
     {"university": "MIT", "degree": "B.Sc. in Computer Science",
      "field_of_study": "Computer Science", "graduation_date": "2020", "gpa": "3.8"},
     {"university": "Harvard Medical School", "degree": "M.S.N., Nursing Leadership",
      "field_of_study": "Nursing Leadership", "graduation_date": "2024", "gpa": null}],
   "projects": [
     {"name": "Chat Service",
      "description": "Built a real-time chat service with Go and Redis, serving 5k users"},
     {"name": "Threat Feed", "description": "Designed a scoring pipeline over 2M indicators."}],
   "skills": ["Python", "SQL Server", "Redis"]}

Note that the degree is copied as it appears and the field of study is filled
as well; that a title followed by "—" or by the next line is ONE project with its
description; and that "SQL" + "Server" on two lines is the single skill
"SQL Server"."""

USER_TEMPLATE = """Extract the resume below. Pages are delimited by [[page N]] markers; \
the markers are not content.

<resume>
{text}
</resume>

Return the JSON object."""

REPAIR_TEMPLATE = """Your previous answer was rejected.

Validation errors:
{errors}

Previous answer:
{previous}

Return a corrected JSON object for the same resume. Use null / [] when a value is
missing, and do not add fields that are not in the schema."""


@lru_cache(maxsize=1)
def output_schema() -> dict:
    """resume.schema.json without documentation keys (smaller decoding grammar)."""
    raw = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    schema = copy.deepcopy(raw)

    def strip(node: object) -> None:
        if isinstance(node, dict):
            for key in ("$schema", "$id", "title", "description", "examples"):
                node.pop(key, None)
            for value in node.values():
                strip(value)
        elif isinstance(node, list):
            for value in node:
                strip(value)

    strip(schema)
    return schema


def build_user(text: str) -> str:
    return USER_TEMPLATE.format(text=text.strip())


def build_repair(errors: list[str], previous: str) -> str:
    return REPAIR_TEMPLATE.format(
        errors="\n".join(f"- {e}" for e in errors),
        previous=previous.strip()[:4000],
    )
