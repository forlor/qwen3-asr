"""Domain-specific correctional monitoring scenario profiles (dorm / interview / family_call)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

MonitorScene = Literal["general", "dorm", "interview", "family_call"]
VALID_MONITOR_SCENES: frozenset[str] = frozenset(
    {"general", "dorm", "interview", "family_call"}
)


@dataclass(frozen=True)
class SceneProfile:
    name: MonitorScene
    label: str
    prompt_guidance: str
    conflict_weight_scale: float = 1.0
    whisper_weight_scale: float = 1.0
    abnormal_weight_scale: float = 1.0
    asr_hotwords: str = ""
    max_speakers: Optional[int] = None


_SCENE_PROFILES: dict[str, SceneProfile] = {
    "general": SceneProfile(
        name="general",
        label="通用监管场景",
        prompt_guidance=(
            "当前为通用监管对话场景，需兼顾监舍日常安全、管教谈话与亲情通话风险，"
            "结合说话人轮次区分正常管教/引用词与真实危害意图。"
        ),
    ),
    "interview": SceneProfile(
        name="interview",
        label="民警个别谈话",
        prompt_guidance=(
            "当前为管教民警与在押人员谈话教育场景（包含提问/批评/宣教与罪犯应答）：\n"
            "- 民警严厉批评教育、宣读监规、高声训诫，或引用“自杀/越狱/禁闭/严管”进行警示教育均属正常职务行为，必须判定 is_false_positive=true 并降级为 none 或 low；\n"
            "- 重点盯防罪犯本人的绝望轻生倾向、情绪失控爆发、当面顶撞威胁报复民警或隐晦抗拒改造。"
        ),
        conflict_weight_scale=0.85,
        whisper_weight_scale=0.80,
        abnormal_weight_scale=1.0,
        asr_hotwords="减刑, 假释, 暂予监外执行, 保外就医, 计分考核, 考核分, 监区, 监舍, 管教, 警官, 表扬, 立功",
        max_speakers=2,
    ),
    "dorm": SceneProfile(
        name="dorm",
        label="监舍日常监控",
        prompt_guidance=(
            "当前为监舍内日常音频监控场景：\n"
            "- 重点识别牢头狱霸欺凌殴打（保护费/霸占铺位/夜里收拾）、拍桌打斗撞击异响、私藏违禁品/工具、拉帮结派、集体绝食闹事，以及夜间压低声音密谋脱逃或串供；\n"
            "- 对监舍内多人正常聊天喧哗、开玩笑导致的偶发高音予以区分，避免无事实依据误报。"
        ),
        conflict_weight_scale=1.05,
        whisper_weight_scale=1.15,
        abnormal_weight_scale=1.15,
        asr_hotwords="监舍, 监区, 管教, 警官, 考核分",
    ),
    "family_call": SceneProfile(
        name="family_call",
        label="家属亲情通话/会见",
        prompt_guidance=(
            "当前为罪犯与家属亲情通话或会见监听场景：\n"
            "- 核心重点识别隐晦暗语串供翻供（如嘱咐销毁物证/删记录/统一口径/烧账本）、转移赃款资产、花钱捞人找关系、狱内遥控涉黑涉诈/暴力讨债；\n"
            "- 高度关注家庭重大变故（起诉离婚/改嫁/断绝关系/病危去世/法院查封逼债），该类对话往往语气平静但易诱发罪犯返监后自伤自杀，需在 implicit_categories 标出 family_crisis 提醒关注；\n"
            "- 注意区分家属思念落泪与罪犯本人绝望求救或情绪失控。"
        ),
        conflict_weight_scale=0.95,
        whisper_weight_scale=1.10,
        abnormal_weight_scale=0.80,
        asr_hotwords="",
        max_speakers=2,
    ),
}


def get_scene_profile(scene: Optional[str]) -> SceneProfile:
    key = (scene or "general").strip().lower()
    return _SCENE_PROFILES.get(key, _SCENE_PROFILES["general"])
