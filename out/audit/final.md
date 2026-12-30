# Ground truth vs rendered resume — audit

- resumes audited: **50**
- resumes with at least one unreachable GT value: **15**
- GT values never visible in the document: **21**
- resumes with entities missing from GT: **14**

> `extra` is a low-confidence heuristic (vocabulary scan of the rendered text):
> a company or skill named in a bullet point counts as a hit. Verified manually:
> 0 emails, 0 universities and 0 certifications appear in a document without being
> in the ground truth, so GT completeness is fine — the problem is GT over-claiming.

## Why values go missing (root cause, derived from the generator templates)

| template | projects | certifications | gpa | location | phone | skills | resumes | missing |
|---|---|---|---|---|---|---|---|---|
| T1_classic | yes | yes | yes | yes | yes | all | 5 | 1 |
| T1_modern | yes | yes | yes | yes | yes | all | 2 | 0 |
| T1_academic | yes | yes | yes | yes | yes | all | 2 | 0 |
| T1_functional | yes | yes | yes | yes | yes | all | 2 | 0 |
| T1_executive | yes | yes | yes | yes | yes | all | 1 | 0 |
| T1_fresher | yes | yes | yes | yes | yes | all | 1 | 3 |
| T2_sidebar_left | yes | yes | yes | yes | yes | all | 5 | 4 |
| T2_sidebar_right | yes | yes | yes | yes | yes | all | 2 | 2 |
| T2_two_col | yes | yes | yes | yes | yes | all | 2 | 2 |
| T2_sidebar_icons | yes | yes | yes | yes | yes | all | 4 | 2 |
| T2_sidebar_photo | yes | yes | yes | yes | yes | all | 1 | 0 |
| T2_sidebar_timeline | yes | yes | yes | yes | yes | all | 1 | 0 |
| T3_table | yes | yes | yes | yes | yes | all | 4 | 1 |
| T3_header_footer | yes | yes | yes | yes | yes | all | 2 | 1 |
| T3_nested_tables | yes | yes | yes | yes | yes | all | 2 | 4 |
| T3_card_layout | yes | yes | yes | yes | yes | all | 2 | 0 |
| T3_europass | yes | yes | yes | yes | yes | all | 2 | 0 |
| T5_creative | yes | yes | yes | yes | yes | all | 2 | 1 |
| T5_minimal | yes | yes | yes | yes | yes | all | 2 | 0 |
| T5_infographic | yes | yes | yes | yes | yes | all | 2 | 0 |
| T5_magazine | yes | yes | yes | yes | yes | all | 2 | 0 |
| T5_dark | yes | yes | yes | yes | yes | all | 2 | 0 |

## Recommended template fixes

- none — every template renders every labelled field

## Missing values per resume

| resume | tier | template | missing | causes |
|---|---|---|---|---|
| cv_00006 | T1 | T1_fresher | 3 | unexplained×3 |
| cv_00007 | T1 | T1_classic | 1 | unexplained×1 |
| cv_00012 | T2 | T2_sidebar_right | 1 | unexplained×1 |
| cv_00013 | T2 | T2_two_col | 2 | unexplained×2 |
| cv_00014 | T2 | T2_sidebar_icons | 1 | unexplained×1 |
| cv_00017 | T2 | T2_sidebar_left | 2 | unexplained×2 |
| cv_00018 | T2 | T2_sidebar_right | 1 | unexplained×1 |
| cv_00021 | T3 | T3_table | 1 | unexplained×1 |
| cv_00022 | T3 | T3_header_footer | 1 | unexplained×1 |
| cv_00023 | T3 | T3_nested_tables | 2 | unexplained×2 |
| cv_00028 | T3 | T3_nested_tables | 2 | unexplained×2 |
| cv_00032 | T4 | T2_sidebar_left | 1 | unexplained×1 |
| cv_00034 | T4 | T2_sidebar_icons | 1 | unexplained×1 |
| cv_00040 | T4 | T2_sidebar_left | 1 | unexplained×1 |
| cv_00041 | T5 | T5_creative | 1 | unexplained×1 |

## Detail

### cv_00002 — T1_modern (T1, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: SQL

### cv_00004 — T1_functional (T1, image)

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: KPI Reporting

**Entry count check:** experience dates in document = 1, GT entries = 2

### cv_00006 — T1_fresher (T1, image)

**Not visible in document:**
- `skill.skill` = `Rails` — unexplained
- `skill.skill` = `PlanetScale` — unexplained
- `skill.skill` = `CI/CD` — unexplained

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Vercel

### cv_00007 — T1_classic (T1, image)

**Not visible in document:**
- `skill.skill` = `LlamaIndex` — unexplained

### cv_00008 — T1_modern (T1, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: Test Planning

### cv_00009 — T1_academic (T1, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Google

### cv_00012 — T2_sidebar_right (T2, image)

**Not visible in document:**
- `skill.skill` = `CI/CD Testing` — unexplained

### cv_00013 — T2_two_col (T2, scanned)

**Not visible in document:**
- `experience.company` = `PipelineIO` — unexplained
- `skill.skill` = `LlamaIndex` — unexplained

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Cloudflare

### cv_00014 — T2_sidebar_icons (T2, scanned)

**Not visible in document:**
- `experience.job_title` = `AI Engineer` — unexplained

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: Pandas

### cv_00016 — T2_sidebar_timeline (T2, image)

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: AWS

**Entry count check:** experience dates in document = 4, GT entries = 2

### cv_00017 — T2_sidebar_left (T2, image)

**Not visible in document:**
- `experience.job_title` = `AI Engineer` — unexplained
- `skill.skill` = `LlamaIndex` — unexplained

### cv_00018 — T2_sidebar_right (T2, image)

**Not visible in document:**
- `skill.skill` = `CI/CD for Mobile` — unexplained

### cv_00020 — T2_sidebar_icons (T2, scanned)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Google

### cv_00021 — T3_table (T3, scanned)

**Not visible in document:**
- `skill.skill` = `OpenCV` — unexplained

### cv_00022 — T3_header_footer (T3, image)

**Not visible in document:**
- `experience.end_date` = `Present` — unexplained

**Entry count check:** experience dates in document = 2, GT entries = 3

### cv_00023 — T3_nested_tables (T3, image)

**Not visible in document:**
- `experience.job_title` = `Infrastructure Engineer` — unexplained
- `project.name` = `Disaster Recovery System` — unexplained

**Entry count check:** experience dates in document = 0, GT entries = 3

### cv_00028 — T3_nested_tables (T3, image)

**Not visible in document:**
- `experience.job_title` = `API Developer` — unexplained
- `skill.skill` = `LlamaIndex` — unexplained

**Entry count check:** experience dates in document = 0, GT entries = 1

### cv_00029 — T3_card_layout (T3, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Figma

### cv_00032 — T2_sidebar_left (T4, scanned)

**Not visible in document:**
- `cert.name` = `Meta Certified Digital Marketing Associate` — unexplained

### cv_00034 — T2_sidebar_icons (T4, scanned)

**Not visible in document:**
- `skill.skill` = `LlamaIndex` — unexplained

### cv_00036 — T2_sidebar_left (T4, scanned)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Google

### cv_00040 — T2_sidebar_left (T4, scanned)

**Not visible in document:**
- `skill.skill` = `CI/CD for Mobile` — unexplained

### cv_00041 — T5_creative (T5, image)

**Not visible in document:**
- `skill.skill` = `LlamaIndex` — unexplained

**In document but absent from GT** (skills/companies may be incidental mentions):
- emails_in_doc: briana.murray@murray.dey

### cv_00042 — T5_minimal (T5, image)

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: TensorFlow

### cv_00049 — T5_magazine (T5, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: OpenAI

