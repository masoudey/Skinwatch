"""Generate synthetic conversational NLU examples and optionally prepend to a JSONL file."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic NLU JSONL records")
    parser.add_argument("--count", type=int, default=1000, help="Number of synthetic records")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("ml/data/processed/nlu/intent_ner.synthetic.jsonl"))
    parser.add_argument("--prepend-to", type=Path, default=None, help="Prepend to an existing JSONL file")
    parser.add_argument(
        "--min-intent",
        action="append",
        default=[],
        help="Min count per intent, e.g., device_support=80 (repeatable)",
    )
    parser.add_argument("--max-attempts", type=int, default=50000)
    return parser.parse_args()


def make_record(tokens: list[str], intent: str, spans: list[tuple[str, int, int]]) -> dict:
    tags = ["O"] * len(tokens)
    entities: dict[str, list[str]] = {}
    for label, start, end in spans:
        if start < 0 or end > len(tokens) or start >= end:
            continue
        tags[start] = f"B-{label}"
        for i in range(start + 1, end):
            tags[i] = f"I-{label}"
        entities.setdefault(label, []).append(" ".join(tokens[start:end]))
    return {
        "tokens": tokens,
        "tags": tags,
        "intent": intent,
        "entities": entities,
        "source": "synthetic",
    }


def _record_key(record: dict) -> tuple:
    def freeze(value):
        if isinstance(value, dict):
            return tuple(sorted((k, freeze(v)) for k, v in value.items()))
        if isinstance(value, list):
            return tuple(freeze(v) for v in value)
        return value

    return (
        record.get("intent"),
        tuple(record.get("tokens") or []),
        tuple(record.get("tags") or []),
        freeze(record.get("entities") or {}),
    )


def _parse_min_intents(values: list[str], default: dict[str, int]) -> dict[str, int]:
    mins = dict(default)
    for item in values:
        if "=" not in item:
            continue
        name, val = item.split("=", 1)
        name = name.strip()
        try:
            mins[name] = int(val.strip())
        except ValueError:
            continue
    return mins


def generate_records(count: int, seed: int, min_intents: dict[str, int], max_attempts: int) -> Iterable[dict]:
    rng = random.Random(seed)

    symptoms = [
        ["rash"],
        ["itchy", "rash"],
        ["dry", "skin"],
        ["scaly", "patches"],
        ["burning"],
        ["redness"],
        ["blisters"],
        ["hives"],
        ["open", "sore"],
        ["changing", "mole"],
        ["painful", "lesion"],
        ["swelling"],
        ["peeling", "skin"],
        ["itching"],
        ["crusts"],
        ["oozing"],
        ["ring", "rash"],
        ["pustules"],
        ["papules"],
        ["plaque"],
        ["ulcer"],
        ["wart"],
    ]
    symptom_pairs = [
        (["rash"], ["itching"]),
        (["redness"], ["swelling"]),
        (["burning"], ["itching"]),
        (["scaly", "patches"], ["dry", "skin"]),
        (["blisters"], ["oozing"]),
    ]
    bodies = [
        ["arm"],
        ["left", "arm"],
        ["right", "leg"],
        ["face"],
        ["scalp"],
        ["back"],
        ["chest"],
        ["neck"],
        ["hand"],
        ["foot"],
        ["groin"],
        ["elbow"],
        ["knee"],
        ["forearm"],
        ["upper", "arm"],
        ["lower", "leg"],
        ["ankle"],
        ["wrist"],
        ["shoulder"],
        ["cheek"],
        ["nose"],
        ["eyelid"],
        ["lip"],
        ["finger"],
        ["toe"],
        ["palm"],
        ["sole"],
        ["armpit"],
    ]
    severities = [["mild"], ["moderate"], ["severe"], ["worsening"], ["rapidly", "worsening"]]
    durations = [["2", "days"], ["3", "weeks"], ["5", "hours"], ["1", "week"], ["10", "days"]]
    onsets = [["today"], ["yesterday"], ["last", "night"], ["since", "monday"], ["since", "friday"]]

    med_names = [
        ["hydrocortisone"],
        ["clotrimazole"],
        ["terbinafine"],
        ["acyclovir"],
        ["doxycycline"],
        ["adapalene"],
        ["benzoyl", "peroxide"],
        ["salicylic", "acid"],
        ["mupirocin"],
        ["clindamycin"],
        ["tretinoin"],
        ["ketoconazole"],
        ["fluconazole"],
        ["clobetasol"],
        ["triamcinolone"],
        ["betamethasone"],
    ]
    med_classes = [["antibiotic"], ["antifungal"], ["steroid"], ["retinoid"]]
    doses = [["5", "mg"], ["10", "mg"], ["2", "tablets"], ["1", "tablet"], ["pea", "size"], ["thin", "layer"]]
    freqs = [["once", "a", "day"], ["twice", "a", "day"], ["every", "night"], ["every", "morning"]]
    last_intakes = [["this", "morning"], ["last", "night"], ["yesterday"], ["2", "hours", "ago"]]

    reminder_types = [["morning"], ["evening"]]
    time_prefs = [
        ["6", "am"],
        ["7", "am"],
        ["8", "am"],
        ["9", "am"],
        ["6", "pm"],
        ["7", "pm"],
        ["8", "pm"],
        ["9", "pm"],
    ]

    vitals = [["temperature"], ["blood", "pressure"]]
    values = [["38.2"], ["37.8"], ["150/95"], ["120/80"]]

    def triage_example():
        symptom = rng.choice(symptoms)
        body = rng.choice(bodies)
        severity = rng.choice(severities)
        duration = rng.choice(durations)
        tokens = ["i", "have"] + severity + symptom + ["on", "my"] + body + ["for"] + duration
        spans = []
        spans.append(("severity", 2, 2 + len(severity)))
        s_start = 2 + len(severity)
        spans.append(("symptom", s_start, s_start + len(symptom)))
        b_start = s_start + len(symptom) + 2
        spans.append(("body_location", b_start, b_start + len(body)))
        d_start = b_start + len(body) + 1
        spans.append(("duration", d_start, d_start + len(duration)))
        return make_record(tokens, "triage", spans)

    def triage_multi_symptom_example():
        sym1, sym2 = rng.choice(symptom_pairs)
        body = rng.choice(bodies)
        tokens = ["i", "have"] + sym1 + ["and"] + sym2 + ["on", "my"] + body
        spans = []
        s1_start = 2
        spans.append(("symptom", s1_start, s1_start + len(sym1)))
        s2_start = s1_start + len(sym1) + 1
        spans.append(("symptom", s2_start, s2_start + len(sym2)))
        b_start = s2_start + len(sym2) + 2
        spans.append(("body_location", b_start, b_start + len(body)))
        return make_record(tokens, "triage", spans)

    def symptom_log_example():
        symptom = rng.choice(symptoms)
        body = rng.choice(bodies)
        onset = rng.choice(onsets)
        tokens = ["log"] + symptom + ["on"] + body + onset
        spans = []
        spans.append(("symptom", 1, 1 + len(symptom)))
        b_start = 1 + len(symptom) + 1
        spans.append(("body_location", b_start, b_start + len(body)))
        o_start = b_start + len(body)
        spans.append(("onset_date", o_start, o_start + len(onset)))
        return make_record(tokens, "symptom_log", spans)

    def symptom_log_vital_example():
        vital = rng.choice(vitals)
        value = rng.choice(values)
        onset = rng.choice(onsets)
        tokens = ["record"] + vital + value + onset
        spans = []
        spans.append(("vital_type", 1, 1 + len(vital)))
        v_start = 1 + len(vital)
        spans.append(("value", v_start, v_start + len(value)))
        o_start = v_start + len(value)
        spans.append(("onset_date", o_start, o_start + len(onset)))
        return make_record(tokens, "symptom_log", spans)

    def medication_update_example():
        med = rng.choice(med_names)
        dose = rng.choice(doses)
        last_intake = rng.choice(last_intakes)
        tokens = ["took"] + med + dose + last_intake
        spans = []
        spans.append(("medication_name", 1, 1 + len(med)))
        d_start = 1 + len(med)
        spans.append(("dose", d_start, d_start + len(dose)))
        li_start = d_start + len(dose)
        spans.append(("last_intake", li_start, li_start + len(last_intake)))
        return make_record(tokens, "medication_update", spans)

    def medication_update_class_example():
        med_class = rng.choice(med_classes)
        freq = rng.choice(freqs)
        tokens = ["using"] + med_class + freq
        spans = []
        spans.append(("med_class", 1, 1 + len(med_class)))
        f_start = 1 + len(med_class)
        spans.append(("frequency", f_start, f_start + len(freq)))
        return make_record(tokens, "medication_update", spans)

    def reminder_update_example():
        rtype = rng.choice(reminder_types)
        time = rng.choice(time_prefs)
        templates = [
            (["set", "my"], ["reminder", "to"]),
            (["change", "my"], ["reminder", "to"]),
            (["remind", "me", "in", "the"], ["at"]),
        ]
        prefix, suffix = rng.choice(templates)
        tokens = prefix + rtype + suffix + time
        spans = [("reminder_type", len(prefix), len(prefix) + len(rtype))]
        t_start = len(prefix) + len(rtype) + len(suffix)
        spans.append(("time_pref", t_start, t_start + len(time)))
        return make_record(tokens, "reminder_update", spans)

    def reminder_disable_example():
        rtype = rng.choice(reminder_types)
        tokens = rng.choice(
            [
                ["turn", "off", "my"] + rtype + ["reminders"],
                ["disable", "my"] + rtype + ["reminders"],
                ["stop", "my"] + rtype + ["reminders"],
            ]
        )
        r_start = tokens.index(rtype[0])
        spans = [("reminder_type", r_start, r_start + len(rtype))]
        return make_record(tokens, "reminder_update", spans)

    def upload_media_example():
        symptom = rng.choice(symptoms)
        body = rng.choice(bodies)
        tokens = ["upload", "a", "photo", "of"] + symptom + ["on"] + body
        spans = []
        s_start = 4
        spans.append(("symptom", s_start, s_start + len(symptom)))
        b_start = s_start + len(symptom) + 1
        spans.append(("body_location", b_start, b_start + len(body)))
        return make_record(tokens, "upload_media", spans)

    def careplan_question_example():
        med = rng.choice(med_names)
        prefixes = [
            ["can", "i", "keep", "using"],
            ["should", "i", "stop"],
            ["is", "it", "safe", "to", "use"],
            ["can", "i", "start"],
            ["can", "i", "apply"],
            ["do", "i", "need", "to", "stop"],
        ]
        prefix = rng.choice(prefixes)
        tokens = prefix + med
        spans = [("medication_name", len(prefix), len(prefix) + len(med))]
        return make_record(tokens, "careplan_question", spans)

    def contact_caregiver_example():
        verbs = [
            ["call"],
            ["contact"],
            ["reach", "out", "to"],
            ["notify"],
            ["text"],
            ["message"],
            ["email"],
        ]
        targets = [
            ["caregiver"],
            ["nurse"],
            ["doctor"],
            ["daughter"],
            ["son"],
            ["family", "member"],
            ["clinic"],
        ]
        prefixes = [
            ["please"],
            ["can", "you"],
            ["i", "need", "you", "to"],
            ["urgent"],
            [],
        ]
        verb = rng.choice(verbs)
        target = rng.choice(targets)
        prefix = rng.choice(prefixes)
        tokens = prefix + verb + ["my"] + target
        start = len(prefix)
        end = start + len(verb) + 1 + len(target)
        spans = [("escalation_signal", start, end)]
        return make_record(tokens, "contact_caregiver", spans)

    def contact_caregiver_now_example():
        tokens = ["please", "call", "my", "doctor", "now"]
        spans = [("escalation_signal", 1, 4)]
        return make_record(tokens, "contact_caregiver", spans)

    def device_support_example():
        tokens = rng.choice(
            [
                ["app", "keeps", "crashing"],
                ["cannot", "login", "to", "the", "app"],
                ["camera", "does", "not", "open"],
                ["microphone", "is", "not", "working"],
                ["notifications", "are", "not", "working"],
                ["screen", "is", "blank"],
                ["upload", "failed"],
                ["audio", "recording", "is", "not", "working"],
                ["camera", "permission", "denied"],
                ["app", "is", "frozen"],
                ["stuck", "on", "loading"],
                ["cannot", "reset", "password"],
                ["face", "id", "not", "working"],
                ["app", "is", "slow"],
            ]
        )
        return make_record(tokens, "device_support", [])

    def other_example():
        tokens = rng.choice(
            [
                ["hello"],
                ["hi"],
                ["hey", "there"],
                ["good", "morning"],
                ["good", "evening"],
                ["thanks"],
                ["thank", "you"],
                ["ok"],
                ["okay"],
                ["goodbye"],
                ["bye"],
                ["see", "you"],
                ["how", "are", "you"],
                ["i", "need", "help"],
            ]
        )
        return make_record(tokens, "other", [])

    intent_generators = {
        "triage": [triage_example, triage_multi_symptom_example],
        "symptom_log": [symptom_log_example, symptom_log_vital_example],
        "medication_update": [medication_update_example, medication_update_class_example],
        "reminder_update": [reminder_update_example, reminder_disable_example],
        "upload_media": [upload_media_example],
        "careplan_question": [careplan_question_example],
        "contact_caregiver": [contact_caregiver_example, contact_caregiver_now_example],
        "device_support": [device_support_example],
        "other": [other_example],
    }

    records = []
    seen = set()

    def add_record(record: dict) -> bool:
        key = _record_key(record)
        if key in seen:
            return False
        seen.add(key)
        records.append(record)
        return True

    min_total = sum(min_intents.values())
    if min_total > count:
        scale = count / min_total
        min_intents = {k: max(1, int(v * scale)) for k, v in min_intents.items()}

    for intent, target in min_intents.items():
        gens = intent_generators.get(intent, [])
        if not gens:
            continue
        attempts = 0
        added = 0
        while added < target and attempts < max_attempts:
            record = rng.choice(gens)()
            attempts += 1
            if add_record(record):
                added += 1
        if added < target:
            print(f"Warning: only generated {added}/{target} for intent={intent}.", file=sys.stderr)

    all_intents = list(intent_generators.keys())
    attempts = 0
    while len(records) < count and attempts < max_attempts:
        intent = rng.choice(all_intents)
        record = rng.choice(intent_generators[intent])()
        attempts += 1
        add_record(record)

    if len(records) < count:
        print(
            f"Warning: generated {len(records)} unique records out of {count} requested.",
            file=sys.stderr,
        )
    return records


def write_jsonl(records: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")


def prepend_jsonl(records: Iterable[dict], target: Path) -> None:
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for rec in records:
            out.write(json.dumps(rec, ensure_ascii=True) + "\n")
        if target.exists():
            with target.open("r", encoding="utf-8") as src:
                for line in src:
                    if line.strip():
                        out.write(line)
    tmp.replace(target)


def main() -> None:
    args = parse_args()
    default_min = {
        "device_support": max(60, int(args.count * 0.08)),
        "contact_caregiver": max(60, int(args.count * 0.08)),
    }
    min_intents = _parse_min_intents(args.min_intent, default_min)
    records = list(generate_records(args.count, args.seed, min_intents, args.max_attempts))
    write_jsonl(records, args.out)
    if args.prepend_to:
        prepend_jsonl(records, args.prepend_to)


if __name__ == "__main__":
    main()
