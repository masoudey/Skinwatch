INTENTS = {
    "triage": ["pain", "symptom", "fever", "rash", "hurt", "sick", "triage"],
    "medication_update": ["med", "dose", "tablet", "pill", "missed", "refill"],
    "symptom_log": ["log", "track", "journal"],
    "reminder_update": ["reminder", "notify", "alarm"],
    "upload_media": ["photo", "picture", "image", "upload", "send pic"],
    "careplan_question": ["careplan", "plan", "instructions", "advice"],
    "contact_caregiver": ["caregiver", "daughter", "son", "call my", "notify family"],
    "device_support": ["app", "phone", "device", "login", "bug"],
    "other": ["hello", "hi", "thanks", "thank you", "okay", "ok", "goodbye", "bye"],
}

CONTROLLED_VOCABS = {
    "symptom": {"pain", "fever", "cough", "rash", "swelling", "dizzy", "bleeding"},
    "body_location": {"head", "chest", "arm", "leg", "foot", "back", "stomach"},
    "med_class": {"anticoagulant", "nsaid", "ace_inhibitor", "beta_blocker"},
    "reminder_type": {"morning", "evening"},
    "vital_type": {"bp", "blood pressure", "heart rate", "pulse", "temperature", "oxygen"},
}

ENTITY_PATTERNS = {
    "duration": r"(\d+)\s*(day|hour|hr|week|month)s?",
    "last_intake": r"last\s+(night|morning|evening|week)",
    "blood_pressure": r"\b(\d{2,3})\/(\d{2,3})\b",
}
