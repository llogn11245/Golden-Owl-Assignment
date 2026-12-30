# Ground truth vs rendered resume — audit

- resumes audited: **50**
- resumes with at least one unreachable GT value: **5**
- GT values never visible in the document: **6**
- resumes with entities missing from GT: **14**

> `extra` is a low-confidence heuristic (vocabulary scan of the rendered text):
> a company or skill named in a bullet point counts as a hit. Verified manually:
> 0 emails, 0 universities and 0 certifications appear in a document without being
> in the ground truth, so GT completeness is fine — the problem is GT over-claiming.

## Why values go missing (root cause, derived from the generator templates)

| template | projects | certifications | gpa | location | phone | skills | resumes | missing |
|---|---|---|---|---|---|---|---|---|
| T1_classic | yes | yes | yes | yes | yes | all | 5 | 0 |
| T1_modern | yes | yes | yes | yes | yes | all | 2 | 0 |
| T1_academic | yes | yes | yes | yes | yes | all | 2 | 0 |
| T1_functional | yes | yes | yes | yes | yes | all | 2 | 0 |
| T1_executive | yes | yes | yes | yes | yes | all | 1 | 0 |
| T1_fresher | yes | yes | yes | yes | yes | all | 1 | 0 |
| T2_sidebar_left | yes | yes | yes | yes | yes | all | 5 | 2 |
| T2_sidebar_right | yes | yes | yes | yes | yes | all | 2 | 0 |
| T2_two_col | yes | yes | yes | yes | yes | all | 2 | 0 |
| T2_sidebar_icons | yes | yes | yes | yes | yes | all | 4 | 1 |
| T2_sidebar_photo | yes | yes | yes | yes | yes | all | 1 | 0 |
| T2_sidebar_timeline | yes | yes | yes | yes | yes | all | 1 | 0 |
| T3_table | yes | yes | yes | yes | yes | all | 4 | 0 |
| T3_header_footer | yes | yes | yes | yes | yes | all | 2 | 0 |
| T3_nested_tables | yes | yes | yes | yes | yes | all | 2 | 3 |
| T3_card_layout | yes | yes | yes | yes | yes | all | 2 | 0 |
| T3_europass | yes | yes | yes | yes | yes | all | 2 | 0 |
| T5_creative | yes | yes | yes | yes | yes | all | 2 | 0 |
| T5_minimal | yes | yes | yes | yes | yes | all | 2 | 0 |
| T5_infographic | yes | yes | yes | yes | yes | all | 2 | 0 |
| T5_magazine | yes | yes | yes | yes | yes | all | 2 | 0 |
| T5_dark | yes | yes | yes | yes | yes | all | 2 | 0 |

## Recommended template fixes

- none — every template renders every labelled field

## Missing values per resume

| resume | tier | template | missing | causes |
|---|---|---|---|---|
| cv_00023 | T3 | T3_nested_tables | 2 | unexplained×2 |
| cv_00028 | T3 | T3_nested_tables | 1 | unexplained×1 |
| cv_00032 | T4 | T2_sidebar_left | 1 | unexplained×1 |
| cv_00034 | T4 | T2_sidebar_icons | 1 | unexplained×1 |
| cv_00040 | T4 | T2_sidebar_left | 1 | unexplained×1 |

## Detail

### cv_00002 — T1_modern (T1, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: SQL

### cv_00004 — T1_functional (T1, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: KPI Reporting
- companies_near_dates: Google

### cv_00006 — T1_fresher (T1, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Vercel

### cv_00008 — T1_modern (T1, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: Test Planning

### cv_00009 — T1_academic (T1, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Google

### cv_00011 — T2_sidebar_left (T2, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Google

### cv_00013 — T2_two_col (T2, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Cloudflare, Supabase

### cv_00014 — T2_sidebar_icons (T2, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: Pandas

### cv_00016 — T2_sidebar_timeline (T2, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: AWS

**Entry count check:** experience dates in document = 4, GT entries = 2

### cv_00020 — T2_sidebar_icons (T2, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Cloudflare

### cv_00023 — T3_nested_tables (T3, text)

**Not visible in document:**
- `experience.job_title` = `Infrastructure Engineer` — unexplained
- `project.name` = `Disaster Recovery System` — unexplained

**Entry count check:** experience dates in document = 0, GT entries = 3

### cv_00028 — T3_nested_tables (T3, text)

**Not visible in document:**
- `experience.job_title` = `API Developer` — unexplained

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

### cv_00042 — T5_minimal (T5, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: TensorFlow

### cv_00049 — T5_magazine (T5, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: OpenAI

