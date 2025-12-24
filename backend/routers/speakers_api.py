from fastapi import APIRouter
from analysis.speaker_discourse_service import get_speaker_profile
from analysis.compare import compare_two_speakers

router = APIRouter()

@router.get("/profile")
def speaker_profile(name: str):
    return get_speaker_profile(name)

@router.get("/compare")
def compare(a: str, b: str):
    return compare_two_speakers(a, b)
