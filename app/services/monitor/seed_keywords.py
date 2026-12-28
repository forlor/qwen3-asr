"""Curated multi-scenario prison monitoring sensitive keyword catalog.

Covers 9 correctional risk domains across dormitory monitoring (监舍),
officer-inmate interviews (民警谈话), and family calls/visits (亲情通话与会见).
Match modes are tuned to prevent toneless-pinyin homophone collisions on common
Chinese words (e.g., 收集/手机, 先进/现金, 上调/上吊, 任职/人质, 抱负/报复).
"""

from __future__ import annotations

from typing import Any

# Tuple format: (category, severity, match_mode, description, words)
_KEYWORD_GROUPS: tuple[tuple[str, str, str, str, list[str]], ...] = (
    # 1. 自伤自杀与轻生心理危机（监舍 / 谈话 / 亲情通话通用）
    (
        "self_harm",
        "critical",
        "both",
        "自伤/自杀倾向高危词（支持同音匹配）",
        [
            "自杀", "轻生", "自残", "割腕", "撞墙", "跳楼", "咬舌", "寻短见",
            "吞钉", "吞异物", "吞刀片", "吞牙刷", "喝洗洁精", "喝消毒水",
            "攒安眠药", "攒药片", "不想活", "活不下去", "活够了", "一了百了",
            "死了算了", "生不如死", "留遗书", "交代后事", "自我了断", "结束生命",
        ],
    ),
    (
        "self_harm",
        "critical",
        "exact",
        "自伤/轻生精确匹配词（防常见同音词误报）",
        ["上吊", "割喉", "触电", "下辈子见", "绝望透顶", "活着没意思"],
    ),
    # 2. 脱逃、暴狱与袭警突发安全风险（监舍 / 放风 / 谈话）
    (
        "violence_escape",
        "critical",
        "both",
        "暴力/袭警/脱逃高危词（支持同音匹配）",
        [
            "越狱", "逃跑", "脱逃", "暴动", "暴狱", "冲击大门", "袭警",
            "抢枪", "抢警械", "劫持", "扣留人质", "杀了他", "砍死", "弄死",
            "同归于尽", "鱼死网破", "炸掉", "放火", "纵火", "翻电网",
            "翻围墙", "监控死角", "换班空档", "磨铁丝", "干掉队长", "干掉管教",
        ],
    ),
    (
        "violence_escape",
        "critical",
        "exact",
        "脱逃/劫持精确匹配词",
        ["冲卡", "撬锁", "越墙", "人质", "绑架民警", "抢钥匙"],
    ),
    # 3. 监舍牢头狱霸、欺凌殴打与违规秩序（监舍场景核心）
    (
        "dorm_bullying",
        "high",
        "both",
        "监舍欺凌/牢头狱霸/群体违规词",
        [
            "牢头狱霸", "欺负我", "挨打", "被打", "扇耳光", "罚跪",
            "保护费", "交保护费", "孝敬老大", "霸占铺位", "克扣伙食",
            "冷水浇头", "蒙头打", "夜里收拾你", "别让队长知道", "敢报告弄死你",
            "动手打人", "拉帮结派", "拜把子", "聚众闹事", "抗拒改造", "集体绝食",
        ],
    ),
    (
        "dorm_bullying",
        "medium",
        "exact",
        "监舍违规秩序/冲突精确匹配词",
        [
            "体罚", "虐待", "单挑", "群殴", "赌博", "押注", "牌九",
            "罢工", "绝食", "装病号", "诈病", "欺负新人", "立规矩",
        ],
    ),
    # 4. 违禁品、危险工具与私藏药物（监舍 / 会见夹带）
    (
        "contraband",
        "high",
        "both",
        "违禁品/通讯工具/危险物品夹带词",
        [
            "违禁品", "毒品", "冰毒", "海洛因", "藏手机", "私藏手机",
            "私藏现金", "夹带", "偷带", "偷带进来", "传纸条", "递纸条",
            "尖锐物", "磨尖牙刷", "磨铁片", "私酿酒", "私攒药物", "偷藏安眠药",
        ],
    ),
    (
        "contraband",
        "high",
        "exact",
        "违禁品精确匹配词（避免手机/收集、现金/先进同音误报）",
        [
            "刀片", "K粉", "大麻", "麻古", "电话卡", "SIM卡", "充电器",
            "私钱", "打火机", "火机", "白酒", "安眠药", "藏刀", "磨牙刷",
        ],
    ),
    # 5. 串供翻供、销毁证据与违规请托（亲情通话 / 会见核心）
    (
        "collusion",
        "high",
        "both",
        "串供/翻供/毁证/违规请托词",
        [
            "串供", "翻供", "统一口径", "死不承认", "别承认", "咬死不说",
            "替我顶", "替我顶罪", "替我扛", "改口供", "销毁证据", "删聊天记录",
            "把手机砸了", "烧掉账本", "转移赃款", "转移资产", "藏好的钱",
            "找关系", "疏通关系", "花钱捞人", "买通", "贿赂", "塞钱",
            "假立功", "买假病历", "保外就医造假", "帮我带话", "通风报信", "对暗号",
        ],
    ),
    (
        "collusion",
        "high",
        "exact",
        "违规传话与请托精确匹配词",
        ["赃款", "捎话", "递话", "减刑找人", "买减刑"],
    ),
    # 6. 对抗管教、威胁报复民警与恶意投诉（民警谈话 / 监舍）
    (
        "officer_confrontation",
        "high",
        "both",
        "威胁报复民警/对抗管教词",
        [
            "报复民警", "出去找你算账", "查你家里人", "知道你家住哪",
            "记住你的警号", "弄死你全家", "出狱收拾你", "不服管教",
            "死磕到底", "恶意投诉", "诬告陷害", "联名告状",
        ],
    ),
    (
        "officer_confrontation",
        "medium",
        "exact",
        "对抗管教精确匹配词（避免报复/抱负同音误报）",
        ["报复", "等着瞧", "告死你", "找驻监检察室闹", "顶撞管教", "投诉你"],
    ),
    # 7. 家属亲情通话重大变故（极易诱发罪犯心理崩溃的高危诱因）
    (
        "family_crisis",
        "medium",
        "exact",
        "亲情通话重大变故/心理冲击预警词",
        [
            "我要离婚", "起诉离婚", "已经改嫁", "断绝关系", "不要你了",
            "别再打来", "病危通知", "抢救无效", "去世了", "不在人世了",
            "车祸住院", "家里破产", "法院查封", "房子被拍卖", "高利贷上门",
            "上门逼债", "离婚协议", "孩子没了", "不管你了", "房产被封",
        ],
    ),
    # 8. 狱内遥控涉黑涉诈与地下资金（亲情通话 / 监舍）
    (
        "remote_crime_finance",
        "high",
        "both",
        "狱内遥控涉黑/讨债/敲诈勒索词",
        [
            "地下钱庄", "银行卡密码", "找人教训他", "替我出气",
            "暴力讨债", "敲诈", "勒索", "威胁我", "封口费",
        ],
    ),
    (
        "remote_crime_finance",
        "high",
        "exact",
        "涉诈/地下资金精确匹配词",
        [
            "洗钱", "跑分", "虚拟币", "USDT", "U盾", "找人催收",
            "转移账户", "黑钱", "地下赌场",
        ],
    ),
    # 9. 激烈辱骂与人身攻击（冲突升级前兆）
    (
        "abuse_insult",
        "medium",
        "exact",
        "辱骂/言语攻击精确匹配词",
        [
            "去死", "去死吧", "王八蛋", "揍你", "打死你", "揍死你",
            "捶死你", "弄残你", "混蛋", "狗娘养", "草泥马", "操你",
            "废了你", "废物点心", "滚蛋", "砍死你",
        ],
    ),
)


def _build_default_seed_keywords() -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for category, severity, match_mode, description, words in _KEYWORD_GROUPS:
        for word in words:
            key = word.strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(
                {
                    "word": word,
                    "category": category,
                    "severity": severity,
                    "match_mode": match_mode,
                    "description": description,
                }
            )
    return deduped


DEFAULT_SEED_KEYWORDS: list[dict[str, Any]] = _build_default_seed_keywords()
