from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import textstat
import yaml

RULES_DIR = Path(__file__).resolve().parent


@dataclass
class RuleHit:
    rule_id: str
    outcome: str
    message: str
    triage: str | None = None


@dataclass
class GuardrailResult:
    red_flag: bool = False
    triage_override: str | None = None
    image_action: str | None = None
    hits: list[RuleHit] = field(default_factory=list)

    def to_emergency_response(self) -> dict[str, Any]:
        if not self.red_flag:
            raise ValueError("No red flag to convert into emergency response")
        hit = next((h for h in self.hits if h.triage == "EMERGENCY"), None)
        message = hit.message if hit else "Seek immediate emergency care."
        return {
            "triage": self.triage_override or "EMERGENCY",
            "why": [message],
            "what_to_do_now": ["Call local emergency services and stay with the patient."],
            "watch_out": ["Do not delay seeking help if symptoms worsen."],
            "citations": ["rule:red_flag"],
            "careplan": {"status": "proposed", "summary": message},
            "guardrails": [
                {
                    "rule_id": hit.rule_id if hit else "unknown",
                    "outcome": hit.outcome if hit else "triggered",
                    "message": message,
                    "triage": self.triage_override or "EMERGENCY",
                }
            ],
        }


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


SAFETY_RULES = _load_yaml(RULES_DIR / "safety.yaml")
CONTRA_RULES = _load_yaml(RULES_DIR / "contraindications.yaml")
VALID_TRIAGE = {"EMERGENCY", "URGENT_TODAY", "GP_24_72H", "HOME_CARE"}


def _tokenize(*texts: str) -> set[str]:
    tokens: set[str] = set()
    for text in texts:
        if not text:
            continue
        tokens |= {t.strip(".,;:!?").lower() for t in text.split()}
    return tokens


def check(
    symptoms_text: str,
    asr_text: str | None,
    patient_facts: dict[str, Any],
    image_summary: dict[str, Any],
    entities: dict[str, Any] | None = None,
) -> GuardrailResult:
    tokens = _tokenize(symptoms_text, asr_text or "")
    result = GuardrailResult()
    _ = entities  # placeholder for future entity-aware checks

    for rule in SAFETY_RULES.get("red_flags", []):
        if any(condition.get("symptom") in tokens for condition in rule.get("if_any", [])):
            result.red_flag = True
            result.triage_override = rule.get("triage", "EMERGENCY")
            result.hits.append(
                RuleHit(rule_id=rule["id"], outcome="red_flag", message=rule.get("message", ""), triage=rule.get("triage"))
            )

    for quality_rule in SAFETY_RULES.get("image_quality", []):
        expected = quality_rule.get("if", {}).get("image", {})
        image_quality = image_summary.get("quality", {}) if image_summary else {}
        if expected and all(image_quality.get(key) == val for key, val in expected.items()):
            result.image_action = quality_rule.get("action")
            result.hits.append(
                RuleHit(rule_id=quality_rule["id"], outcome="image_quality", message=f"Image quality issue: {quality_rule.get('action')}")
            )

    for rule in CONTRA_RULES.get("contraindications", []):
        if _matches_contra(rule, tokens, patient_facts):
            message = rule.get("replace_with") or rule.get("advice_add", "Contraindication detected")
            result.hits.append(RuleHit(rule_id=rule["id"], outcome="contraindication", message=message))

    return result


def _matches_contra(rule: dict[str, Any], tokens: set[str], patient_facts: dict[str, Any]) -> bool:
    require = rule.get("require", [])
    if not require:
        return False
    meds = {m.get("class", "").lower() for m in patient_facts.get("medications", [])}
    conditions = {c.get("code", "").lower() for c in patient_facts.get("conditions", [])}
    for clause in require:
        if "symptom" in clause and clause["symptom"] not in tokens:
            return False
        if "medication_class" in clause and clause["medication_class"].lower() not in meds:
            return False
        if "condition" in clause and clause["condition"].lower() not in conditions:
            return False
    return True


def enforce_language(candidate_response: dict[str, Any]) -> dict[str, Any]:
    content = json.dumps(candidate_response, ensure_ascii=False)
    grade = textstat.flesch_kincaid_grade(content)
    max_grade = SAFETY_RULES.get("language", {}).get("max_reading_grade", 7)
    if grade > max_grade:
        candidate_response.setdefault("watch_out", []).append("Language simplified pending revision.")
    return candidate_response


def post_validate(response: dict[str, Any], patient_facts: dict[str, Any]) -> dict[str, Any]:
    """Run late-stage guardrails like reading grade enforcement."""
    _ = patient_facts  # Placeholder for future fact-aware checks.
    return enforce_language(response)


def normalize_response(response: dict[str, Any]) -> dict[str, Any]:
    triage = response.get("triage") or "HOME_CARE"
    if triage not in VALID_TRIAGE:
        triage = "HOME_CARE"
    response["triage"] = triage

    for key, fallback in {
        "why": ["No rationale provided."],
        "what_to_do_now": ["Monitor symptoms and contact a clinician if they worsen."],
        "watch_out": ["Seek urgent care if any new severe symptoms appear."],
        "citations": ["system:missing"],
    }.items():
        val = response.get(key)
        if not isinstance(val, list) or not val:
            response[key] = fallback

    if not isinstance(response.get("careplan"), dict):
        response["careplan"] = {"status": "draft", "summary": "Pending clinician review."}
    return response
