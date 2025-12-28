"""Build unified NLU JSONL from MedMentions (NER) + a dermatology intent dataset.

Usage:
  python -m ml.training.nlu.build_intent_ner_jsonl \
    --medmentions-path ml/data/raw/text/ner/medmentions/full/data/corpus_pubtator.txt.gz \
    --intent-dataset Mreeb/Dermatology-Question-Answer-Dataset-For-Fine-Tuning \
    --out ml/data/processed/nlu/intent_ner.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

SYMPTOM_TYPES = {"T184", "T047", "T033", "T048", "T046", "T191"}
MEDICATION_TYPES = {"T121", "T195", "T200", "T110", "T125", "T127"}
BODY_LOCATION_TYPES = {"T023", "T024", "T025", "T026", "T029", "T030"}

SYMPTOM_WORDS = {
    "rash",
    "itch",
    "itching",
    "lesion",
    "mole",
    "blister",
    "pain",
    "swelling",
    "redness",
    "scaly",
    "acne",
    "eczema",
    "psoriasis",
    "scabies",
    "shingles",
    "impetigo",
    "cellulitis",
    "fungal",
    "infection",
}

DERM_KEYWORDS = {
    "skin",
    "dermal",
    "dermatology",
    "rash",
    "itch",
    "itching",
    "pruritus",
    "lesion",
    "mole",
    "nevus",
    "melanoma",
    "basal",
    "squamous",
    "eczema",
    "atopic",
    "dermatitis",
    "psoriasis",
    "acne",
    "rosacea",
    "urticaria",
    "hives",
    "shingles",
    "scabies",
    "impetigo",
    "cellulitis",
    "tinea",
    "fungal",
    "ringworm",
    "alopecia",
    "blister",
    "papule",
    "pustule",
    "plaque",
    "erythema",
    "keratosis",
    "wart",
    "ulcer",
    "wound",
    "dry",
    "scaly",
}


BODY_LOCATION_WORDS = {
    "scalp",
    "face",
    "cheek",
    "cheeks",
    "forehead",
    "eyelid",
    "eye",
    "ears",
    "ear",
    "nose",
    "mouth",
    "lip",
    "lips",
    "neck",
    "chest",
    "breast",
    "back",
    "shoulder",
    "arm",
    "arms",
    "elbow",
    "elbows",
    "hand",
    "hands",
    "finger",
    "fingers",
    "wrist",
    "abdomen",
    "stomach",
    "groin",
    "hip",
    "thigh",
    "leg",
    "legs",
    "knee",
    "knees",
    "ankle",
    "foot",
    "feet",
    "toe",
    "toes",
    "nail",
    "nails",
}

SEVERITY_WORDS = {
    "mild",
    "moderate",
    "severe",
    "worse",
    "worsening",
    "rapid",
    "rapidly",
    "sudden",
    "intense",
    "extreme",
}

MED_CLASS_WORDS = {
    "antibiotic",
    "antifungal",
    "steroid",
    "retinoid",
}

MED_NAME_WORDS = {
    "hydrocortisone",
    "clotrimazole",
    "terbinafine",
    "acyclovir",
    "valacyclovir",
    "valaciclovir",
    "doxycycline",
    "isotretinoin",
    "adapalene",
}

MED_NAME_PHRASES = [
    ["benzoyl", "peroxide"],
    ["salicylic", "acid"],
]

BODY_LOCATION_PHRASES = [
    ["upper", "arm"],
    ["lower", "leg"],
]

ONSET_PHRASES = [
    ["today"],
    ["yesterday"],
    ["tonight"],
    ["last", "night"],
    ["last", "week"],
    ["last", "month"],
    ["last", "year"],
    ["since", "monday"],
    ["since", "tuesday"],
    ["since", "wednesday"],
    ["since", "thursday"],
    ["since", "friday"],
    ["since", "saturday"],
    ["since", "sunday"],
]

DURATION_UNITS = {
    "hour",
    "hours",
    "hr",
    "hrs",
    "day",
    "days",
    "week",
    "weeks",
    "month",
    "months",
    "year",
    "years",
}

INTENT_RULES = [
    ("upload_media", ["photo", "image", "picture", "upload", "send pic", "camera"]),
    ("reminder_update", ["reminder", "remind", "alarm", "notify"]),
    ("medication_update", ["dose", "mg", "tablet", "pill", "medication", "antibiotic", "steroid", "ointment", "cream"]),
    ("contact_caregiver", ["caregiver", "doctor", "nurse", "call", "urgent help", "emergency"]),
    ("symptom_log", ["log", "track", "journal", "record", "note"]),
    ("device_support", ["app", "login", "crash", "microphone", "phone", "device"]),
]


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build intent/NER JSONL from MedMentions + derm intent data")
    parser.add_argument(
        "--medmentions-path",
        type=Path,
        default=Path("ml/data/raw/text/ner/medmentions/full/data/corpus_pubtator.txt.gz"),
        help="Path to MedMentions PubTator file (.txt.gz)",
    )
    parser.add_argument("--medmentions-max", type=int, default=2000, help="Max MedMentions records")
    parser.add_argument("--intent-dataset", type=str, default="Mreeb/Dermatology-Question-Answer-Dataset-For-Fine-Tuning")
    parser.add_argument("--intent-split", type=str, default="train")
    parser.add_argument("--intent-text-field", type=str, default="")
    parser.add_argument("--intent-max", type=int, default=2000, help="Max intent records")
    parser.add_argument("--fallback-seed", type=Path, default=Path("data/seed_qa.json"))
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--no-medmentions", action="store_true", help="Skip MedMentions entirely")
    parser.add_argument("--strict-intent", action="store_true", help="Fail if intent dataset cannot be loaded")
    parser.add_argument("--derma-only", action="store_true", help="Keep only derm-related MedMentions samples")
    parser.add_argument("--derma-terms", type=Path, default=None, help="Optional file of derm keywords (one per line)")
    parser.add_argument(
        "--derma-token-filter",
        action="store_true",
        help="Drop non-derm tokens (keeps tagged spans + derm keywords)",
    )
    parser.add_argument("--out", type=Path, default=Path("ml/data/processed/nlu/intent_ner.jsonl"))
    parser.add_argument("--append", action="store_true")
    parser.add_argument(
        "--order",
        choices=["medmentions-first", "intent-first"],
        default="medmentions-first",
        help="Ordering when writing records (ignored if shuffled).",
    )
    parser.add_argument("--no-shuffle", action="store_true", help="Keep dataset order; do not shuffle")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def map_semantic_type(types: Iterable[str]) -> str | None:
    types_set = set(types)
    if types_set & SYMPTOM_TYPES:
        return "symptom"
    if types_set & MEDICATION_TYPES:
        return "medication_name"
    if types_set & BODY_LOCATION_TYPES:
        return "body_location"
    return None


def _best_text(title: str, abstract: str, mentions: list[tuple[int, int, str]]) -> str:
    candidates = [
        title + "\n" + abstract if abstract else title,
        title + " " + abstract if abstract else title,
        title + abstract if abstract else title,
    ]
    best = candidates[0]
    best_matches = -1
    for text in candidates:
        matches = 0
        for start, end, mention in mentions:
            if 0 <= start < end <= len(text) and text[start:end] == mention:
                matches += 1
        if matches > best_matches:
            best_matches = matches
            best = text
    return best


def iter_pubtator(path: Path) -> Iterator[tuple[str, list[Span]]]:
    pmid = None
    title = ""
    abstract = ""
    raw_mentions: list[tuple[int, int, str, list[str]]] = []

    def flush():
        if not pmid:
            return
        mentions = [(m[0], m[1], m[2]) for m in raw_mentions]
        text = _best_text(title, abstract, mentions)
        spans = []
        for start, end, mention, types in raw_mentions:
            label = map_semantic_type(types)
            if not label:
                continue
            spans.append(Span(start=start, end=end, label=label))
        yield text, spans

    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip()
            if not line:
                if pmid is not None:
                    yield from flush()
                pmid = None
                title = ""
                abstract = ""
                raw_mentions = []
                continue
            if "|t|" in line:
                pmid, title = line.split("|t|", 1)
                continue
            if "|a|" in line:
                pmid, abstract = line.split("|a|", 1)
                continue
            parts = line.split("	")
            if len(parts) < 6:
                continue
            _, start, end, mention, types, _ = parts[:6]
            raw_mentions.append((int(start), int(end), mention, types.split(",")))


def spans_to_tags(tokens_with_offsets: list[tuple[str, int, int]], spans: list[Span]) -> tuple[list[str], dict]:
    tags = ["O"] * len(tokens_with_offsets)
    entities: dict[str, list[str]] = {}
    spans_sorted = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    for span in spans_sorted:
        idxs = [i for i, (_, start, end) in enumerate(tokens_with_offsets) if not (end <= span.start or start >= span.end)]
        if not idxs:
            continue
        if any(tags[i] != "O" for i in idxs):
            continue
        tags[idxs[0]] = f"B-{span.label}"
        for i in idxs[1:]:
            tags[i] = f"I-{span.label}"
        ent_text = " ".join(tokens_with_offsets[i][0] for i in idxs).strip()
        if ent_text:
            entities.setdefault(span.label, []).append(ent_text)
    return tags, entities


def _load_derma_terms(extra_terms: Path | None) -> set[str]:
    terms = set(DERM_KEYWORDS)
    if extra_terms and extra_terms.exists():
        for line in extra_terms.read_text(encoding="utf-8").splitlines():
            value = line.strip().lower()
            if value:
                terms.add(value)
    return terms


def _is_derm_text(text: str, terms: set[str]) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in terms)


def _filter_derm_tokens(tokens: list[str], tags: list[str], terms: set[str]) -> tuple[list[str], list[str], dict]:
    keep = []
    for i, (tok, tag) in enumerate(zip(tokens, tags)):
        if tag != "O" or tok.lower() in terms:
            keep.append(i)
    if not keep:
        return [], [], {}
    filtered_tokens = [tokens[i] for i in keep]
    filtered_tags = [tags[i] for i in keep]
    entities = _entities_from_tags(filtered_tokens, filtered_tags)
    return filtered_tokens, filtered_tags, entities


def sample_medmentions(
    path: Path,
    max_records: int,
    max_tokens: int,
    seed: int,
    derma_only: bool,
    derma_terms: set[str],
    derma_token_filter: bool,
) -> list[dict]:
    rng = random.Random(seed)
    records: list[dict] = []
    seen = 0
    for text, spans in iter_pubtator(path):
        if derma_only and not _is_derm_text(text, derma_terms):
            continue
        tokens_with_offsets = tokenize_with_offsets(text)
        if not tokens_with_offsets:
            continue
        tags, entities = spans_to_tags(tokens_with_offsets, spans)
        if not entities:
            continue
        tokens = [t for t, _, _ in tokens_with_offsets]
        if max_tokens and len(tokens) > max_tokens:
            tokens = tokens[:max_tokens]
            tags = tags[:max_tokens]
            entities = _entities_from_tags(tokens, tags)
            if not entities:
                continue
        if derma_token_filter:
            tokens, tags, entities = _filter_derm_tokens(tokens, tags, derma_terms)
            if not entities:
                continue
        record = {
            "tokens": tokens,
            "tags": tags,
            "intent": "triage",
            "entities": entities,
            "source": "medmentions",
        }
        if len(records) < max_records:
            records.append(record)
        else:
            j = rng.randint(0, seen)
            if j < max_records:
                records[j] = record
        seen += 1
    return records


def _entities_from_tags(tokens: list[str], tags: list[str]) -> dict[str, list[str]]:
    entities: dict[str, list[str]] = {}
    current_label = None
    current_tokens: list[str] = []
    for tok, tag in zip(tokens, tags):
        if tag == "O":
            if current_label and current_tokens:
                entities.setdefault(current_label, []).append(" ".join(current_tokens))
            current_label = None
            current_tokens = []
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "B" or label != current_label:
            if current_label and current_tokens:
                entities.setdefault(current_label, []).append(" ".join(current_tokens))
            current_label = label
            current_tokens = [tok]
        else:
            current_tokens.append(tok)
    if current_label and current_tokens:
        entities.setdefault(current_label, []).append(" ".join(current_tokens))
    return entities


def extract_entities_from_tokens(tokens: list[str]) -> tuple[list[str], dict]:
    tags = ["O"] * len(tokens)
    entities: dict[str, list[str]] = {}
    lowered = [t.lower() for t in tokens]

    def mark_span(start: int, end: int, label: str) -> bool:
        if start < 0 or end > len(tokens) or start >= end:
            return False
        if any(tags[i] != "O" for i in range(start, end)):
            return False
        tags[start] = f"B-{label}"
        for i in range(start + 1, end):
            tags[i] = f"I-{label}"
        entities.setdefault(label, []).append(" ".join(tokens[start:end]))
        return True

    for label, phrases in [("medication_name", MED_NAME_PHRASES), ("body_location", BODY_LOCATION_PHRASES)]:
        for phrase in phrases:
            for i in range(len(tokens) - len(phrase) + 1):
                if lowered[i : i + len(phrase)] == phrase:
                    mark_span(i, i + len(phrase), label)

    for phrase in ONSET_PHRASES:
        for i in range(len(tokens) - len(phrase) + 1):
            if lowered[i : i + len(phrase)] == phrase:
                mark_span(i, i + len(phrase), "onset_date")

    for i in range(len(tokens) - 1):
        if tags[i] != "O" or tags[i + 1] != "O":
            continue
        if lowered[i].isdigit() and lowered[i + 1] in DURATION_UNITS:
            mark_span(i, i + 2, "duration")

    for i, tok in enumerate(lowered):
        if tags[i] != "O":
            continue
        if tok in SEVERITY_WORDS:
            mark_span(i, i + 1, "severity")
            continue
        if tok in BODY_LOCATION_WORDS:
            mark_span(i, i + 1, "body_location")
            continue
        if tok in SYMPTOM_WORDS:
            mark_span(i, i + 1, "symptom")
            continue
        if tok in MED_CLASS_WORDS:
            mark_span(i, i + 1, "med_class")
            continue
        if tok in MED_NAME_WORDS:
            mark_span(i, i + 1, "medication_name")

    return tags, entities


def _tokenize_text(text: str) -> list[str]:
    return [m.group(0) for m in TOKEN_RE.finditer(text or "")]


def _map_intent(text: str) -> str:
    lowered = (text or "").lower()
    for intent, keys in INTENT_RULES:
        if any(k in lowered for k in keys):
            return intent
    if any(k in lowered for k in SYMPTOM_WORDS):
        return "triage"
    if any(k in lowered for k in ["how", "what", "should", "can i", "is it", "treatment", "care"]):
        return "careplan_question"
    return "other"


def _load_intent_texts(dataset_id: str, split: str, text_field: str, max_records: int) -> list[str]:
    try:
        import datasets  # type: ignore
    except Exception:
        return []
    ds = datasets.load_dataset(dataset_id, split=split)
    if text_field and text_field in ds.column_names:
        field = text_field
    else:
        field = ""
        for candidate in ["question", "query", "text", "utterance", "instruction", "prompt"]:
            if candidate in ds.column_names:
                field = candidate
                break
    if not field:
        return []
    texts = [str(row[field]) for row in ds]
    if max_records:
        texts = texts[:max_records]
    return texts


def build_intent_records(texts: list[str], max_tokens: int, source_label: str) -> list[dict]:
    records = []
    for text in texts:
        tokens = _tokenize_text(text)
        if not tokens:
            continue
        if max_tokens and len(tokens) > max_tokens:
            tokens = tokens[:max_tokens]
        tags, entities = extract_entities_from_tokens(tokens)
        intent = _map_intent(text)
        records.append(
            {
                "tokens": tokens,
                "tags": tags,
                "intent": intent,
                "entities": entities,
                "source": source_label,
            }
        )
    return records


def load_intent_records(
    dataset_id: str,
    split: str,
    text_field: str,
    max_records: int,
    max_tokens: int,
    fallback: Path,
    strict: bool,
) -> list[dict]:
    texts = _load_intent_texts(dataset_id, split, text_field, max_records)
    source_label = dataset_id.split("/")[0] if "/" in dataset_id else dataset_id
    if texts:
        return build_intent_records(texts, max_tokens, source_label)
    if strict:
        raise RuntimeError("Intent dataset not available or missing a usable text field.")
    if fallback.exists():
        seed = json.loads(fallback.read_text(encoding="utf-8"))
        texts = [ex.get("question", "") for ex in seed if isinstance(ex, dict)]
        return build_intent_records(texts, max_tokens, "seed_qa")
    return []


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    medmentions_records = []
    if not args.no_medmentions and args.medmentions_max > 0 and args.medmentions_path.exists():
        derma_terms = _load_derma_terms(args.derma_terms)
        medmentions_records = sample_medmentions(
            args.medmentions_path,
            max_records=args.medmentions_max,
            max_tokens=args.max_tokens,
            seed=args.seed,
            derma_only=args.derma_only,
            derma_terms=derma_terms,
            derma_token_filter=args.derma_token_filter,
        )

    intent_records = load_intent_records(
        dataset_id=args.intent_dataset,
        split=args.intent_split,
        text_field=args.intent_text_field,
        max_records=args.intent_max,
        max_tokens=args.max_tokens,
        fallback=args.fallback_seed,
        strict=args.strict_intent,
    )

    if args.order == "intent-first":
        all_records = intent_records + medmentions_records
    else:
        all_records = medmentions_records + intent_records

    if not args.no_shuffle:
        rng.shuffle(all_records)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    with args.out.open(mode, encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    print(f"Wrote {len(all_records)} records to {args.out}")
    print(f"MedMentions records: {len(medmentions_records)}")
    print(f"Intent records: {len(intent_records)}")


if __name__ == "__main__":
    main()
