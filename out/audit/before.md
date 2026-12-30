# Ground truth vs rendered resume — audit

- resumes audited: **50**
- resumes with at least one unreachable GT value: **36**
- GT values never visible in the document: **141**
- resumes with entities missing from GT: **15**

> `extra` is a low-confidence heuristic (vocabulary scan of the rendered text):
> a company or skill named in a bullet point counts as a hit. Verified manually:
> 0 emails, 0 universities and 0 certifications appear in a document without being
> in the ground truth, so GT completeness is fine — the problem is GT over-claiming.

## Why values go missing (root cause, derived from the generator templates)

| template | projects | certifications | gpa | location | phone | skills | resumes | missing |
|---|---|---|---|---|---|---|---|---|
| T1_classic | yes | yes | yes | yes | yes | all | 5 | 1 |
| T1_modern | yes | yes | **NO** | yes | yes | all | 2 | 2 |
| T1_academic | yes | yes | yes | yes | yes | all | 2 | 0 |
| T1_functional | **NO** | yes | **NO** | yes | yes | all | 2 | 6 |
| T1_executive | **NO** | yes | **NO** | yes | yes | all | 1 | 1 |
| T1_fresher | yes | yes | yes | yes | yes | all | 1 | 0 |
| T2_sidebar_left | yes | yes | **NO** | yes | yes | all | 5 | 6 |
| T2_sidebar_right | yes | yes | **NO** | yes | yes | all | 2 | 2 |
| T2_two_col | yes | yes | **NO** | yes | yes | all | 2 | 2 |
| T2_sidebar_icons | yes | yes | **NO** | yes | yes | all | 4 | 9 |
| T2_sidebar_photo | yes | yes | **NO** | yes | yes | first 10 | 1 | 8 |
| T2_sidebar_timeline | yes | **NO** | **NO** | yes | yes | all | 1 | 5 |
| T3_table | **NO** | yes | yes | yes | yes | first 12 | 4 | 41 |
| T3_header_footer | yes | yes | **NO** | yes | yes | all | 2 | 6 |
| T3_nested_tables | **NO** | yes | yes | yes | yes | all | 2 | 6 |
| T3_card_layout | yes | yes | **NO** | yes | yes | all | 2 | 1 |
| T3_europass | **NO** | yes | yes | yes | yes | all | 2 | 4 |
| T5_creative | yes | yes | **NO** | yes | yes | all | 2 | 1 |
| T5_minimal | **NO** | yes | **NO** | yes | yes | all | 2 | 2 |
| T5_infographic | yes | **NO** | **NO** | yes | yes | first 8 | 2 | 34 |
| T5_magazine | yes | yes | **NO** | yes | yes | all | 2 | 2 |
| T5_dark | yes | yes | **NO** | yes | yes | all | 2 | 2 |

## Recommended template fixes

- `T1_modern`: render `e.gpa`
- `T1_functional`: add a Projects section; render `e.gpa`
- `T1_executive`: add a Projects section; render `e.gpa`
- `T2_sidebar_left`: render `e.gpa`
- `T2_sidebar_right`: render `e.gpa`
- `T2_two_col`: render `e.gpa`
- `T2_sidebar_icons`: render `e.gpa`
- `T2_sidebar_photo`: render `e.gpa`; drop the `cv.skills[:10]` slice
- `T2_sidebar_timeline`: add a Certifications section; render `e.gpa`
- `T3_table`: add a Projects section; drop the `cv.skills[:12]` slice
- `T3_header_footer`: render `e.gpa`
- `T3_nested_tables`: add a Projects section
- `T3_card_layout`: render `e.gpa`
- `T3_europass`: add a Projects section
- `T5_creative`: render `e.gpa`
- `T5_minimal`: add a Projects section; render `e.gpa`
- `T5_infographic`: add a Certifications section; render `e.gpa`; render `e.graduation_date`; drop the `cv.skills[:8]` slice
- `T5_magazine`: render `e.gpa`
- `T5_dark`: render `e.gpa`

## Missing values per resume

| resume | tier | template | missing | causes |
|---|---|---|---|---|
| cv_00002 | T1 | T1_modern | 1 | template_does_not_render_edu_gpa×1 |
| cv_00004 | T1 | T1_functional | 2 | template_has_no_projects_section×2 |
| cv_00005 | T1 | T1_executive | 1 | template_has_no_projects_section×1 |
| cv_00008 | T1 | T1_modern | 1 | template_does_not_render_edu_gpa×1 |
| cv_00010 | T1 | T1_functional | 4 | template_does_not_render_cert_date×1, template_does_not_render_edu_gpa×1, template_has_no_projects_section×2 |
| cv_00011 | T2 | T2_sidebar_left | 2 | template_does_not_render_edu_gpa×2 |
| cv_00013 | T2 | T2_two_col | 2 | template_does_not_render_cert_date×1, template_does_not_render_edu_gpa×1 |
| cv_00014 | T2 | T2_sidebar_icons | 1 | template_does_not_render_cert_date×1 |
| cv_00015 | T2 | T2_sidebar_photo | 8 | template_does_not_render_cert_date×1, template_renders_only_first_10_skills×7 |
| cv_00016 | T2 | T2_sidebar_timeline | 5 | template_does_not_render_edu_gpa×1, template_has_no_certifications_section×4 |
| cv_00017 | T2 | T2_sidebar_left | 1 | template_does_not_render_edu_gpa×1 |
| cv_00018 | T2 | T2_sidebar_right | 2 | template_does_not_render_edu_gpa×1, unexplained×1 |
| cv_00020 | T2 | T2_sidebar_icons | 4 | template_does_not_render_cert_date×3, template_does_not_render_edu_gpa×1 |
| cv_00021 | T3 | T3_table | 5 | template_renders_only_first_12_skills×5 |
| cv_00022 | T3 | T3_header_footer | 2 | template_does_not_render_cert_date×1, template_does_not_render_edu_gpa×1 |
| cv_00023 | T3 | T3_nested_tables | 3 | template_has_no_projects_section×1, unexplained×2 |
| cv_00024 | T3 | T3_card_layout | 1 | template_does_not_render_edu_gpa×1 |
| cv_00025 | T3 | T3_europass | 2 | template_has_no_projects_section×2 |
| cv_00026 | T3 | T3_table | 12 | template_renders_only_first_12_skills×11, unexplained×1 |
| cv_00027 | T3 | T3_header_footer | 4 | template_does_not_render_cert_date×3, template_does_not_render_edu_gpa×1 |
| cv_00028 | T3 | T3_nested_tables | 3 | template_has_no_projects_section×2, unexplained×1 |
| cv_00030 | T3 | T3_europass | 2 | template_has_no_projects_section×2 |
| cv_00033 | T4 | T3_table | 8 | template_has_no_projects_section×2, template_renders_only_first_12_skills×6 |
| cv_00034 | T4 | T2_sidebar_icons | 2 | template_does_not_render_edu_gpa×1, unexplained×1 |
| cv_00036 | T4 | T2_sidebar_left | 1 | unexplained×1 |
| cv_00037 | T4 | T3_table | 16 | template_has_no_projects_section×2, template_renders_only_first_12_skills×14 |
| cv_00038 | T4 | T2_sidebar_icons | 2 | template_does_not_render_cert_date×1, template_does_not_render_edu_gpa×1 |
| cv_00039 | T4 | T1_classic | 1 | unexplained×1 |
| cv_00040 | T4 | T2_sidebar_left | 2 | template_does_not_render_edu_gpa×2 |
| cv_00041 | T5 | T5_creative | 1 | template_does_not_render_edu_gpa×1 |
| cv_00042 | T5 | T5_minimal | 1 | template_does_not_render_edu_gpa×1 |
| cv_00043 | T5 | T5_infographic | 10 | template_does_not_render_edu_grad×1, template_has_no_certifications_section×3, template_renders_only_first_8_skills×6 |
| cv_00045 | T5 | T5_dark | 2 | template_does_not_render_edu_gpa×2 |
| cv_00047 | T5 | T5_minimal | 1 | template_does_not_render_edu_gpa×1 |
| cv_00048 | T5 | T5_infographic | 24 | template_does_not_render_edu_gpa×1, template_has_no_certifications_section×8, template_renders_only_first_8_skills×15 |
| cv_00049 | T5 | T5_magazine | 2 | template_does_not_render_cert_date×1, template_does_not_render_edu_gpa×1 |

## Detail

### cv_00002 — T1_modern (T1, text)

**Not visible in document:**
- `education.gpa` = `3.56` — template_does_not_render_edu_gpa

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: SQL

### cv_00004 — T1_functional (T1, text)

**Not visible in document:**
- `project.name` = `Course Video Library` — template_has_no_projects_section
- `project.name` = `Competency-Based Program` — template_has_no_projects_section

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: KPI Reporting
- companies_near_dates: Google

### cv_00005 — T1_executive (T1, text)

**Not visible in document:**
- `project.name` = `Data Quality Monitor` — template_has_no_projects_section

### cv_00006 — T1_fresher (T1, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Vercel

### cv_00008 — T1_modern (T1, text)

**Not visible in document:**
- `education.gpa` = `3.28` — template_does_not_render_edu_gpa

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: Test Planning

### cv_00009 — T1_academic (T1, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Google

### cv_00010 — T1_functional (T1, text)

**Not visible in document:**
- `education.gpa` = `3.99` — template_does_not_render_edu_gpa
- `project.name` = `Payment Processing System` — template_has_no_projects_section
- `project.name` = `User Management API` — template_has_no_projects_section
- `cert.date` = `2024` — template_does_not_render_cert_date

### cv_00011 — T2_sidebar_left (T2, text)

**Not visible in document:**
- `education.gpa` = `3.48` — template_does_not_render_edu_gpa
- `education.gpa` = `3.69` — template_does_not_render_edu_gpa

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Google

### cv_00013 — T2_two_col (T2, text)

**Not visible in document:**
- `education.gpa` = `3.70` — template_does_not_render_edu_gpa
- `cert.date` = `2023` — template_does_not_render_cert_date

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Supabase

### cv_00014 — T2_sidebar_icons (T2, text)

**Not visible in document:**
- `cert.date` = `2020` — template_does_not_render_cert_date

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: Pandas

### cv_00015 — T2_sidebar_photo (T2, text)

**Not visible in document:**
- `skill.skill` = `Redshift` — template_renders_only_first_10_skills
- `skill.skill` = `GCP Vertex AI` — template_renders_only_first_10_skills
- `skill.skill` = `Hugging Face Endpoints` — template_renders_only_first_10_skills
- `skill.skill` = `Databricks` — template_renders_only_first_10_skills
- `skill.skill` = `Vector Databases` — template_renders_only_first_10_skills
- `skill.skill` = `MLOps` — template_renders_only_first_10_skills
- `skill.skill` = `LLM Evaluation` — template_renders_only_first_10_skills
- `cert.date` = `2025` — template_does_not_render_cert_date

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: Pandas
- companies_near_dates: Snowflake

### cv_00016 — T2_sidebar_timeline (T2, text)

**Not visible in document:**
- `education.gpa` = `2.89` — template_does_not_render_edu_gpa
- `cert.name` = `Certified Digital Marketing Professional (CDMP)` — template_has_no_certifications_section
- `cert.issuer` = `Digital Marketing Institute` — template_has_no_certifications_section
- `cert.name` = `AWS Certified Developer – Associate` — template_has_no_certifications_section
- `cert.issuer` = `Amazon Web Services` — template_has_no_certifications_section

**Entry count check:** experience dates in document = 6, GT entries = 3

### cv_00017 — T2_sidebar_left (T2, text)

**Not visible in document:**
- `education.gpa` = `2.84` — template_does_not_render_edu_gpa

### cv_00018 — T2_sidebar_right (T2, text)

**Not visible in document:**
- `education.gpa` = `2.94` — template_does_not_render_edu_gpa
- `cert.name` = `HubSpot Content Marketing Certification` — unexplained

### cv_00019 — T2_two_col (T2, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Snowflake

### cv_00020 — T2_sidebar_icons (T2, text)

**Not visible in document:**
- `education.gpa` = `3.79` — template_does_not_render_edu_gpa
- `cert.date` = `2021` — template_does_not_render_cert_date
- `cert.date` = `2021` — template_does_not_render_cert_date
- `cert.date` = `2024` — template_does_not_render_cert_date

### cv_00021 — T3_table (T3, text)

**Not visible in document:**
- `skill.skill` = `AWS` — template_renders_only_first_12_skills
- `skill.skill` = `GCP` — template_renders_only_first_12_skills
- `skill.skill` = `Azure` — template_renders_only_first_12_skills
- `skill.skill` = `Test Planning` — template_renders_only_first_12_skills
- `skill.skill` = `CI/CD Testing` — template_renders_only_first_12_skills

### cv_00022 — T3_header_footer (T3, text)

**Not visible in document:**
- `education.gpa` = `3.83` — template_does_not_render_edu_gpa
- `cert.date` = `2026` — template_does_not_render_cert_date

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: AWS

### cv_00023 — T3_nested_tables (T3, text)

**Not visible in document:**
- `experience.job_title` = `AI Product Engineer` — unexplained
- `experience.job_title` = `AI Product Engineer` — unexplained
- `project.name` = `Predictive Analytics Platform` — template_has_no_projects_section

**Entry count check:** experience dates in document = 0, GT entries = 3

### cv_00024 — T3_card_layout (T3, text)

**Not visible in document:**
- `education.gpa` = `3.16` — template_does_not_render_edu_gpa

### cv_00025 — T3_europass (T3, text)

**Not visible in document:**
- `project.name` = `Database Proxy` — template_has_no_projects_section
- `project.name` = `Cache Layer` — template_has_no_projects_section

### cv_00026 — T3_table (T3, text)

**Not visible in document:**
- `scalar.location` = `South Melissaburgh, Brazil` — unexplained
- `skill.skill` = `Figma` — template_renders_only_first_12_skills
- `skill.skill` = `MySQL` — template_renders_only_first_12_skills
- `skill.skill` = `PostgreSQL` — template_renders_only_first_12_skills
- `skill.skill` = `BigQuery` — template_renders_only_first_12_skills
- `skill.skill` = `AWS` — template_renders_only_first_12_skills
- `skill.skill` = `GCP` — template_renders_only_first_12_skills
- `skill.skill` = `Roadmap Planning` — template_renders_only_first_12_skills
- `skill.skill` = `Agile` — template_renders_only_first_12_skills
- `skill.skill` = `Kanban` — template_renders_only_first_12_skills
- `skill.skill` = `User Research` — template_renders_only_first_12_skills
- `skill.skill` = `Scrum` — template_renders_only_first_12_skills

### cv_00027 — T3_header_footer (T3, text)

**Not visible in document:**
- `education.gpa` = `3.76` — template_does_not_render_edu_gpa
- `cert.date` = `2026` — template_does_not_render_cert_date
- `cert.date` = `2025` — template_does_not_render_cert_date
- `cert.date` = `2025` — template_does_not_render_cert_date

### cv_00028 — T3_nested_tables (T3, text)

**Not visible in document:**
- `experience.job_title` = `Corporate Finance Associate` — unexplained
- `project.name` = `Annual Budget Model` — template_has_no_projects_section
- `project.name` = `Financial Reporting Dashboard` — template_has_no_projects_section

**Entry count check:** experience dates in document = 0, GT entries = 3

### cv_00029 — T3_card_layout (T3, text)

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Vercel

### cv_00030 — T3_europass (T3, text)

**Not visible in document:**
- `project.name` = `NLP Text Analyzer` — template_has_no_projects_section
- `project.name` = `Predictive Analytics Platform` — template_has_no_projects_section

### cv_00033 — T3_table (T4, scanned)

**Not visible in document:**
- `skill.skill` = `Redis` — template_renders_only_first_12_skills
- `skill.skill` = `GCP` — template_renders_only_first_12_skills
- `skill.skill` = `AWS` — template_renders_only_first_12_skills
- `skill.skill` = `Azure` — template_renders_only_first_12_skills
- `skill.skill` = `TDD` — template_renders_only_first_12_skills
- `skill.skill` = `Agile Testing` — template_renders_only_first_12_skills
- `project.name` = `Regression Suite` — template_has_no_projects_section
- `project.name` = `Mobile Testing` — template_has_no_projects_section

### cv_00034 — T2_sidebar_icons (T4, scanned)

**Not visible in document:**
- `education.gpa` = `3.85` — template_does_not_render_edu_gpa
- `cert.issuer` = `AICPA` — unexplained

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Cloudflare

### cv_00036 — T2_sidebar_left (T4, scanned)

**Not visible in document:**
- `scalar.phone` = `887.555.8867x533` — unexplained

### cv_00037 — T3_table (T4, scanned)

**Not visible in document:**
- `skill.skill` = `PostgreSQL` — template_renders_only_first_12_skills
- `skill.skill` = `Jenkins` — template_renders_only_first_12_skills
- `skill.skill` = `GitHub Actions` — template_renders_only_first_12_skills
- `skill.skill` = `RabbitMQ` — template_renders_only_first_12_skills
- `skill.skill` = `Fly.io` — template_renders_only_first_12_skills
- `skill.skill` = `Heroku` — template_renders_only_first_12_skills
- `skill.skill` = `DigitalOcean` — template_renders_only_first_12_skills
- `skill.skill` = `Hugging Face` — template_renders_only_first_12_skills
- `skill.skill` = `AWS Bedrock` — template_renders_only_first_12_skills
- `skill.skill` = `Claude API` — template_renders_only_first_12_skills
- `skill.skill` = `Anthropic` — template_renders_only_first_12_skills
- `skill.skill` = `Replicate` — template_renders_only_first_12_skills
- `skill.skill` = `CI/CD` — template_renders_only_first_12_skills
- `skill.skill` = `Scrum` — template_renders_only_first_12_skills
- `project.name` = `Search Engine` — template_has_no_projects_section
- `project.name` = `Database Proxy` — template_has_no_projects_section

### cv_00038 — T2_sidebar_icons (T4, scanned)

**Not visible in document:**
- `education.gpa` = `3.42` — template_does_not_render_edu_gpa
- `cert.date` = `2020` — template_does_not_render_cert_date

### cv_00039 — T1_classic (T4, scanned)

**Not visible in document:**
- `experience.company` = `PipelineIO` — unexplained

### cv_00040 — T2_sidebar_left (T4, scanned)

**Not visible in document:**
- `education.gpa` = `3.98` — template_does_not_render_edu_gpa
- `education.gpa` = `3.37` — template_does_not_render_edu_gpa

### cv_00041 — T5_creative (T5, text)

**Not visible in document:**
- `education.gpa` = `2.96` — template_does_not_render_edu_gpa

### cv_00042 — T5_minimal (T5, text)

**Not visible in document:**
- `education.gpa` = `3.08` — template_does_not_render_edu_gpa

**In document but absent from GT** (skills/companies may be incidental mentions):
- skills_in_list_block: Hugging Face

### cv_00043 — T5_infographic (T5, text)

**Not visible in document:**
- `education.graduation_date` = `2017` — template_does_not_render_edu_grad
- `skill.skill` = `AWS HealthLake` — template_renders_only_first_8_skills
- `skill.skill` = `Azure Health Data Services` — template_renders_only_first_8_skills
- `skill.skill` = `Infection Control` — template_renders_only_first_8_skills
- `skill.skill` = `Triage` — template_renders_only_first_8_skills
- `skill.skill` = `Clinical Assessment` — template_renders_only_first_8_skills
- `skill.skill` = `Medical Terminology` — template_renders_only_first_8_skills
- `cert.name` = `Basic Life Support (BLS)` — template_has_no_certifications_section
- `cert.issuer` = `American Heart Association` — template_has_no_certifications_section
- `cert.date` = `2023` — template_has_no_certifications_section

### cv_00045 — T5_dark (T5, text)

**Not visible in document:**
- `education.gpa` = `3.88` — template_does_not_render_edu_gpa
- `education.gpa` = `2.98` — template_does_not_render_edu_gpa

### cv_00047 — T5_minimal (T5, text)

**Not visible in document:**
- `education.gpa` = `2.92` — template_does_not_render_edu_gpa

### cv_00048 — T5_infographic (T5, text)

**Not visible in document:**
- `education.gpa` = `3.37` — template_does_not_render_edu_gpa
- `skill.skill` = `Flask` — template_renders_only_first_8_skills
- `skill.skill` = `SQLite` — template_renders_only_first_8_skills
- `skill.skill` = `MongoDB` — template_renders_only_first_8_skills
- `skill.skill` = `Kubernetes` — template_renders_only_first_8_skills
- `skill.skill` = `GitHub Actions` — template_renders_only_first_8_skills
- `skill.skill` = `Azure` — template_renders_only_first_8_skills
- `skill.skill` = `Heroku` — template_renders_only_first_8_skills
- `skill.skill` = `Replicate` — template_renders_only_first_8_skills
- `skill.skill` = `Anthropic` — template_renders_only_first_8_skills
- `skill.skill` = `Hugging Face` — template_renders_only_first_8_skills
- `skill.skill` = `OpenAI API` — template_renders_only_first_8_skills
- `skill.skill` = `Google Gemini` — template_renders_only_first_8_skills
- `skill.skill` = `GraphQL` — template_renders_only_first_8_skills
- `skill.skill` = `LLM Integration` — template_renders_only_first_8_skills
- `skill.skill` = `REST API Design` — template_renders_only_first_8_skills
- `cert.name` = `AWS Certified Machine Learning` — template_has_no_certifications_section
- `cert.issuer` = `Amazon Web Services` — template_has_no_certifications_section
- `cert.name` = `Meta Certified Digital Marketing Associate` — template_has_no_certifications_section
- `cert.issuer` = `Meta` — template_has_no_certifications_section
- `cert.date` = `2021` — template_has_no_certifications_section
- `cert.name` = `Certified Medical Assistant (CMA)` — template_has_no_certifications_section
- `cert.issuer` = `AAMA` — template_has_no_certifications_section
- `cert.date` = `2022` — template_has_no_certifications_section

### cv_00049 — T5_magazine (T5, text)

**Not visible in document:**
- `education.gpa` = `3.59` — template_does_not_render_edu_gpa
- `cert.date` = `2021` — template_does_not_render_cert_date

**In document but absent from GT** (skills/companies may be incidental mentions):
- companies_near_dates: Amazon

