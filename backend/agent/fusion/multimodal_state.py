def build_state(text: str, image: dict | None, audio: str | None) -> dict:
    return {"text": text, "image": image or {}, "audio": audio or ""}
