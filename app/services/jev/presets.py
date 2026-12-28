"""Built-in acoustic, paralinguistic, and risk assessment presets for Qwen-Audio-Jev."""

from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import BaseModel, Field


class JevTaskSpec(BaseModel):
    """Single structured audio judgment task executed by Qwen-Audio-Jev."""

    id: str = Field(..., min_length=1, max_length=64)
    task: Literal["noul", "choice", "score"] = Field(default="noul")
    question: str = Field(..., min_length=1, max_length=1000)
    choices: Optional[list[str]] = Field(default=None)
    criteria: Optional[Union[list[str], dict[str, Optional[str]], str]] = Field(
        default=None
    )
    score_values: Optional[list[int]] = Field(default=None)
    description: str = Field(default="", max_length=300)
    category: str = Field(default="", max_length=64)


JEV_PRESETS: dict[str, JevTaskSpec] = {
    "acoustic_scene": JevTaskSpec(
        id="acoustic_scene",
        task="choice",
        question="Which acoustic category best describes the dominant sound in this clip?",
        criteria={
            "normal_speech": "Normal calm or conversational human speech",
            "shouting_conflict": "Loud shouting, yelling, or heated angry arguing",
            "crying_distress": "Crying, sobbing, screaming, or painful distress",
            "impact_alarm": "Loud banging, table slamming, smashing, or alarm sound",
            "whispering": "Intentional quiet breathy whispering",
            "mic_tamper": "Blowing, tapping, rubbing, or blocking the microphone",
        },
        description="主声学场景多分类（正常对话 vs 吼叫冲突 / 哭泣呼救 / 撞击警报 / 耳语 / 遮麦干扰）",
        category="acoustic_scene",
    ),
    "conflict_shout": JevTaskSpec(
        id="conflict_shout",
        task="noul",
        question="Is someone loudly shouting, yelling, or screaming in anger?",
        description="激烈争吵、咆哮吼叫、言语冲突判定",
        category="conflict",
    ),
    "distress_cry": JevTaskSpec(
        id="distress_cry",
        task="noul",
        question="Is someone crying, sobbing, wailing, or screaming in pain or terror?",
        description="哭泣抽泣、尖叫、痛苦呻吟或紧急呼救判定",
        category="distress",
    ),
    "verbal_aggression": JevTaskSpec(
        id="verbal_aggression",
        task="noul",
        question=(
            "Is the speaker speaking in a fierce, hostile, cursing, "
            "or aggressively intimidating tone?"
        ),
        description="辱骂脏话、恶狠恐吓、挑衅或敌意攻击语气判定",
        category="abuse_insult",
    ),
    "abnormal_sound": JevTaskSpec(
        id="abnormal_sound",
        task="noul",
        question=(
            "Is there a loud sudden impact, banging, slamming, crashing, "
            "glass breaking, or emergency alarm sound?"
        ),
        description="拍桌、击打碰撞、砸物、碎裂或警报等异常声响判定",
        category="abnormal_sound",
    ),
    "whisper_covert": JevTaskSpec(
        id="whisper_covert",
        task="noul",
        question=(
            "Is a speaker intentionally whispering with a soft breathy voice "
            "close to the microphone?"
        ),
        description="刻意压低声音、耳语密谋或规避监听行为判定",
        category="covert",
    ),
    "tamper_masking": JevTaskSpec(
        id="tamper_masking",
        task="noul",
        question=(
            "Is there loud wind blowing, rubbing, tapping, or harsh static noise "
            "directly on the microphone?"
        ),
        description="故意吹麦、敲击/遮挡麦克风或制造噪声干扰录音判定",
        category="tamper",
    ),
    "emotion_state": JevTaskSpec(
        id="emotion_state",
        task="choice",
        question="What is the dominant speaker emotion state in this audio clip?",
        choices=["calm", "anxious", "sad", "angry", "fearful"],
        description="说话人主导情绪状态分类（calm/anxious/sad/angry/fearful）",
        category="emotion",
    ),
    "audio_quality": JevTaskSpec(
        id="audio_quality",
        task="score",
        question="Rate the overall speech clarity and recording integrity of this audio clip.",
        criteria=[
            "Completely unintelligible, muted, or heavily occluded",
            "Severe noise, clipping, or distortion",
            "Understandable speech with noticeable background noise",
            "Clear speech with minor background noise",
            "Studio-clear and intact recording",
        ],
        score_values=[1, 2, 3, 4, 5],
        description="录音清晰度与采集完整性评分（1-5分，用于识别设备遮挡/采集异常）",
        category="quality",
    ),
    "risk_severity": JevTaskSpec(
        id="risk_severity",
        task="score",
        question=(
            "Rate the overall safety, conflict, distress, or behavioral risk severity "
            "present in this audio clip."
        ),
        criteria=[
            "Completely calm normal conversation with no risk",
            "Mild tension, hesitation, or minor anomaly",
            "Noticeable emotional distress, heated tone, or suspicious covert speech",
            "High risk such as loud arguing, threats, crying, or mic tampering",
            "Critical emergency such as violence, screams, physical impact, or self-harm distress",
        ],
        score_values=[1, 2, 3, 4, 5],
        description="综合安全与行为风险严重度评分（1-5分）",
        category="risk",
    ),
}

DEFAULT_MONITOR_PRESETS: list[str] = [
    "acoustic_scene",
    "conflict_shout",
    "distress_cry",
    "abnormal_sound",
    "whisper_covert",
    "tamper_masking",
    "emotion_state",
    "audio_quality",
]

DEFAULT_REALTIME_PRESETS: list[str] = [
    "acoustic_scene",
    "conflict_shout",
    "distress_cry",
    "abnormal_sound",
    "whisper_covert",
    "tamper_masking",
    "emotion_state",
    "audio_quality",
]


def get_preset_tasks(names: Optional[list[str]] = None) -> list[JevTaskSpec]:
    """Resolve preset names into JevTaskSpec objects."""
    target_names = names if names is not None else DEFAULT_MONITOR_PRESETS
    tasks: list[JevTaskSpec] = []
    seen: set[str] = set()
    for raw_name in target_names:
        name = (raw_name or "").strip()
        if not name or name in seen:
            continue
        if name not in JEV_PRESETS:
            raise ValueError(
                f"Unknown Jev preset: {name!r}. Available presets: {sorted(JEV_PRESETS)}"
            )
        seen.add(name)
        tasks.append(JEV_PRESETS[name].model_copy(deep=True))
    return tasks


def list_presets() -> list[dict[str, object]]:
    """Return metadata list for all built-in Jev presets."""
    return [spec.model_dump(exclude_none=True) for spec in JEV_PRESETS.values()]
