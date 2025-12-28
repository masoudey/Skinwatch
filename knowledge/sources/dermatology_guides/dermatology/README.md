# Dermatology guideline structure

Place condition-specific guidance under this folder so the ingestion pipeline can tag metadata.

Recommended layout:

knowledge/sources/dermatology_guides/dermatology/
  eczema/
    mild.md
    moderate.md
    severe.md
  psoriasis/
    mild.md
    severe.md
  cellulitis/
    urgent.md

Metadata tags are derived from path parts:
- condition = folder after "dermatology" (e.g., eczema, psoriasis)
- severity = next folder or filename (mild/moderate/severe/urgent/emergency)

Avoid putting real guideline content in README files; they are skipped during ingestion.

Examples added:
- eczema/overview.md
- psoriasis/overview.md
- acne/overview.md
- cellulitis/urgent.md
- impetigo/overview.md
- shingles/urgent.md
- scabies/overview.md
- fungal_infections/overview.md
- skin_cancer/warning_signs.md
