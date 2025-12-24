# from analysis.speaker_discourse_service import get_speaker_profile

# def compare_two_speakers(speaker_a, speaker_b):
#     profile_a = get_speaker_profile(speaker_a)
#     profile_b = get_speaker_profile(speaker_b)

#     return {
#         "speaker_a": profile_a,
#         "speaker_b": profile_b
#     }



# if __name__ == "__main__":
#     result = compare_two_speakers("Ian Lavery", "Stephen Pound")
#     print(result)
from analysis.speaker_discourse_service import get_speaker_profile

def compare_two_speakers(speaker_a, speaker_b):
    """
    Returns full comparison of two MPs including:
    - Topic distribution
    - Tone distribution
    - Stance distribution
    """
    profile_a = get_speaker_profile(speaker_a)
    profile_b = get_speaker_profile(speaker_b)

    if profile_a is None or profile_b is None:
        missing = []
        if profile_a is None:
            missing.append(speaker_a)
        if profile_b is None:
            missing.append(speaker_b)
        return {"error": f"Speaker(s) not found: {', '.join(missing)}"}

    return {
        "speaker_a": {
            "speaker": profile_a["speaker"],
            "total_speeches": profile_a["total_speeches"],
            "topic_distribution": profile_a["topic_distribution"],
            "tone_distribution": profile_a["tone_distribution"],
            "stance_distribution": profile_a["stance_distribution"]
        },
        "speaker_b": {
            "speaker": profile_b["speaker"],
            "total_speeches": profile_b["total_speeches"],
            "topic_distribution": profile_b["topic_distribution"],
            "tone_distribution": profile_b["tone_distribution"],
            "stance_distribution": profile_b["stance_distribution"]
        }
    }


if __name__ == "__main__":
    result = compare_two_speakers("Ian Lavery", "Stephen Pound")
    print(result)

