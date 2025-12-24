from fastapi import APIRouter
from pydantic import BaseModel
from inference.long_speech_inference import explain_long_speech
from inference.explain_prediction import explain_prediction

router = APIRouter()

class SpeechRequest(BaseModel):
    text: str

@router.post("/long-speech")
def long_speech(req: SpeechRequest):
    return {
        "topic_distribution": explain_long_speech(req.text),
        "explanation": explain_prediction(req.text)
    }
    