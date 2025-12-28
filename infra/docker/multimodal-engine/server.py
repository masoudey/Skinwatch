from fastapi import FastAPI

app = FastAPI()


@app.post("/vision")
async def vision(payload: dict):
    return {
        "findings": "mild erythema, no discharge",
        "quality": {"low_light": False, "blurry": False},
    }


@app.post("/asr")
async def asr(payload: dict):
    return {"text": "voice note transcription"}


@app.post("/generate")
async def generate(payload: dict):
    return {
        "triage": "GP_24_72H",
        "why": ["Symptoms mild with no red flags"],
        "what_to_do_now": ["Elevate limb", "Monitor swelling"],
        "watch_out": ["Seek urgent care if pain increases"],
        "citations": ["guideline:selfcare"],
        "careplan": {"status": "draft", "summary": "Self-care instructions"},
    }
