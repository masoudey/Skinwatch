"""Generate synthetic triage training data using LLMs.

Creates diverse dermatology triage scenarios with ground-truth labels
for augmenting training datasets. Uses structured prompting to generate
realistic patient descriptions across skin types, conditions, and
severity levels.

Usage::

    python -m ml.labeling.scripts.synthetic_data \
        --n-samples 200 \
        --output ml/labeling/datasets/synthetic_triage.jsonl \
        --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from loguru import logger

DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets"

TRIAGE_LEVELS = ["EMERGENCY", "URGENT_TODAY", "GP_24_72H", "HOME_CARE"]

CONDITIONS = [
    "melanoma", "basal cell carcinoma", "squamous cell carcinoma",
    "eczema", "psoriasis", "contact dermatitis", "atopic dermatitis",
    "acne", "rosacea", "hives", "urticaria",
    "cellulitis", "impetigo", "fungal infection", "ringworm",
    "shingles", "herpes simplex", "warts",
    "burns", "sunburn", "insect bites", "allergic reaction",
    "mole changes", "skin tag", "seborrheic keratosis",
    "wound infection", "abscess", "boil",
    "drug rash", "Stevens-Johnson syndrome", "anaphylaxis",
]

DEMOGRAPHICS = [
    {"age_group": "elderly (65+)", "fitzpatrick": 1},
    {"age_group": "elderly (65+)", "fitzpatrick": 2},
    {"age_group": "elderly (65+)", "fitzpatrick": 3},
    {"age_group": "elderly (65+)", "fitzpatrick": 4},
    {"age_group": "elderly (65+)", "fitzpatrick": 5},
    {"age_group": "elderly (65+)", "fitzpatrick": 6},
    {"age_group": "adult (30-64)", "fitzpatrick": 2},
    {"age_group": "adult (30-64)", "fitzpatrick": 4},
    {"age_group": "adult (30-64)", "fitzpatrick": 6},
    {"age_group": "young adult (18-29)", "fitzpatrick": 1},
    {"age_group": "young adult (18-29)", "fitzpatrick": 3},
    {"age_group": "young adult (18-29)", "fitzpatrick": 5},
]

COMORBIDITIES = [
    "diabetes", "immunosuppressed", "on blood thinners",
    "pregnant", "history of skin cancer", "autoimmune disease",
    "elderly with limited mobility", "taking corticosteroids",
    "none", "none", "none",  # weight toward no comorbidity
]

GENERATION_PROMPT = """\
Generate a realistic dermatology triage scenario for a {age_group} patient \
with Fitzpatrick skin type {fitzpatrick}.

Condition category: {condition}
Triage level: {triage_level}
Comorbidities: {comorbidity}

Write a 2-4 sentence patient description as they would describe their symptoms \
to a triage chatbot. Use simple, non-medical language. Include:
- What the skin issue looks like
- How long they've had it
- Any pain, itching, or other symptoms
- Any relevant history

Then provide:
1. The correct triage level with brief reasoning
2. Key symptoms that justify the triage level

Return JSON only:
{{"text": "<patient description>", "label": "{triage_level}", \
"reasoning": "<why this triage level>", \
"key_symptoms": ["<symptom1>", "<symptom2>", ...], \
"condition_hint": "{condition}", \
"fitzpatrick_type": {fitzpatrick}, \
"age_group": "{age_group}"}}
"""

TRIAGE_DISTRIBUTIONS = {
    "EMERGENCY": 0.10,
    "URGENT_TODAY": 0.25,
    "GP_24_72H": 0.35,
    "HOME_CARE": 0.30,
}


def _sample_scenario(rng: random.Random) -> dict[str, Any]:
    """Sample a random scenario configuration."""
    triage = rng.choices(
        TRIAGE_LEVELS,
        weights=[TRIAGE_DISTRIBUTIONS[t] for t in TRIAGE_LEVELS],
    )[0]
    demo = rng.choice(DEMOGRAPHICS)
    condition = rng.choice(CONDITIONS)
    comorbidity = rng.choice(COMORBIDITIES)
    return {
        "triage_level": triage,
        "condition": condition,
        "comorbidity": comorbidity,
        **demo,
    }


def generate_with_llm(
    scenarios: list[dict[str, Any]],
    model: str = "gpt-4o-mini",
    batch_size: int = 5,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """Generate synthetic samples using OpenAI API."""
    try:
        from openai import OpenAI
        client = OpenAI()
    except Exception as exc:
        logger.error("OpenAI client init failed: {}. Use --fallback-rules instead.", exc)
        return []

    results = []
    for i in range(0, len(scenarios), batch_size):
        batch = scenarios[i:i + batch_size]
        for scenario in batch:
            prompt = GENERATION_PROMPT.format(**scenario)
            for attempt in range(max_retries):
                try:
                    resp = client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.9,
                        max_tokens=400,
                        response_format={"type": "json_object"},
                    )
                    data = json.loads(resp.choices[0].message.content)
                    data["synthetic"] = True
                    data["generation_model"] = model
                    results.append(data)
                    break
                except Exception as exc:
                    if attempt == max_retries - 1:
                        logger.warning("Failed to generate for scenario: {}", exc)
                    else:
                        time.sleep(1.0 * (attempt + 1))

        if (i + batch_size) % 20 == 0:
            logger.info("Generated {}/{} samples", len(results), len(scenarios))

    return results


def generate_with_rules(scenarios: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Rule-based synthetic data generation (no LLM required)."""
    templates = {
        "EMERGENCY": [
            "I have a {condition} and it's spreading very fast. My whole {body_part} is swollen "
            "and I'm having trouble breathing. This started {duration} ago.",
            "There's a dark spot on my {body_part} that's been {condition} and now it's bleeding "
            "and won't stop. I also feel dizzy and nauseous. Started {duration} ago.",
            "I took a new medication and now I have {condition} all over my body with blisters "
            "forming in my mouth. My skin feels like it's burning. This started {duration} ago.",
        ],
        "URGENT_TODAY": [
            "I noticed a {condition} on my {body_part} that's been growing quickly over the past "
            "{duration}. It's painful and there's some redness spreading around it.",
            "My {body_part} has a {condition} that appeared {duration} ago. It's hot to touch, "
            "red, and I have a slight fever. The area is getting bigger.",
            "I have {condition} on my {body_part} and it's very painful. There's yellow discharge "
            "and red streaks going up my arm. Started {duration} ago.",
        ],
        "GP_24_72H": [
            "I've had this {condition} on my {body_part} for {duration}. It's itchy but not "
            "painful. It hasn't changed much but I'd like to get it checked.",
            "There's a new {condition} on my {body_part} that appeared {duration} ago. It's "
            "small and doesn't hurt, but it looks different from my other moles.",
            "My {condition} on my {body_part} has been flaring up for {duration}. The usual "
            "cream isn't helping as much. No fever or spreading.",
        ],
        "HOME_CARE": [
            "I have a mild {condition} on my {body_part}. It's a little itchy but not painful. "
            "Started {duration} ago. I've been using moisturizer.",
            "A small {condition} appeared on my {body_part} {duration} ago. It's not growing "
            "or changing. No pain or itching. Just want to know what it might be.",
            "I got a minor {condition} on my {body_part} from what I think was an insect bite "
            "{duration} ago. It's getting better with over-the-counter cream.",
        ],
    }

    body_parts = ["arm", "leg", "face", "back", "chest", "neck", "hand", "foot", "scalp"]
    durations_by_level = {
        "EMERGENCY": ["a few hours", "today", "30 minutes"],
        "URGENT_TODAY": ["yesterday", "2 days", "since this morning"],
        "GP_24_72H": ["a week", "about 2 weeks", "a few days"],
        "HOME_CARE": ["a couple weeks", "a month", "about a week"],
    }

    results = []
    for scenario in scenarios:
        level = scenario["triage_level"]
        template = rng.choice(templates[level])
        text = template.format(
            condition=scenario["condition"],
            body_part=rng.choice(body_parts),
            duration=rng.choice(durations_by_level[level]),
        )
        results.append({
            "text": text,
            "label": level,
            "reasoning": f"Rule-generated {level} scenario for {scenario['condition']}",
            "condition_hint": scenario["condition"],
            "fitzpatrick_type": scenario["fitzpatrick"],
            "age_group": scenario["age_group"],
            "synthetic": True,
            "generation_model": "rule-based",
        })
    return results


# ── CLI ────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic triage data")
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback-rules", action="store_true",
                        help="Use rule-based generation (no API needed)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DATASETS_DIR / "synthetic_triage.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    scenarios = [_sample_scenario(rng) for _ in range(args.n_samples)]

    if args.fallback_rules:
        samples = generate_with_rules(scenarios, rng)
    else:
        samples = generate_with_llm(scenarios, model=args.model)
        if not samples:
            logger.info("LLM generation failed, falling back to rule-based")
            samples = generate_with_rules(scenarios, rng)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # Summary
    from collections import Counter
    dist = Counter(s.get("label") for s in samples)
    print(f"\nGenerated {len(samples)} synthetic triage samples")
    print(f"Model: {samples[0].get('generation_model', 'unknown') if samples else 'N/A'}")
    for level in TRIAGE_LEVELS:
        print(f"  {level}: {dist.get(level, 0)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
