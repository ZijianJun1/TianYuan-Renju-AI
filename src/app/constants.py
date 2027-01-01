from __future__ import annotations

N = 15
CELLS = N * N
EMPTY = 0
BLACK = 1
WHITE = 2
COL_CHARS = "ABCDEFGHIJKLMNO"

# AlphaRenju 4.0 MixNet-dwconv3x3 + KataGomo Aux Constants
V4_CB_BUCKETS = 256
V4_CB_DIM = 32
V4_VAL_IN = 320
V4_VAL_H1 = 224
V4_VAL_H2 = 128
V4_VAL_OUT = 3
V4_POL_IN = 84
V4_POL_H1 = 128
V4_POL_H2 = 64
V4_WEIGHT_COUNT = 130042

# Legacy compatibility aliases
V35_WEIGHT_COUNT = 76792
V3_WEIGHT_COUNT = 10088

FORBIDDEN_NAMES = {
    0: "",
    1: "长连禁手",
    2: "四四禁手",
    3: "三三禁手",
}

STATUS_LABELS = {
    0: "空间卷积深算",
    1: "一击制胜",
    2: "白方逼禁绝杀",
    3: "VCF 连续冲四绝杀",
    4: "df-pn VCT 连续威胁绝杀",
    5: "胜势压制",
    6: "顽强防守",
    7: "8重对称开局记忆命中",
    8: "无合法落点",
}

TRAIN_STAGE_LABELS = {
    0: "就绪",
    1: "阶段 1/4 · 零漏着深算重标 (PVS+VCT) + 静默过滤 + DOE 开局扩展",
    2: "阶段 2/4 · 50% 73M 黄金锚点回放 + 弹性锚定正则 AdamW + EMA",
    3: "阶段 3/4 · Fishtest 配对五项式 SPRT 统计门禁",
    4: "阶段 4/4 · 对战十代前模型 (Gen-10) 跨代硬验收",
}

THINK_PACE_MULTIPLIERS = {
    "quick": 0.50,
    "fast": 0.50,
    "standard": 1.00,
    "deep": 1.70,
}

PLAY_STYLE_CODES = {
    "balanced": 0,
    "sharp": 1,
    "solid": 2,
}

CLASSIFICATION_META = {
    0: {"key": "book", "label": "定式", "color": "#8e8e93"},
    1: {"key": "brilliant", "label": "妙手", "color": "#00c7be"},
    2: {"key": "good", "label": "稳健", "color": "#30d158"},
    3: {"key": "inaccuracy", "label": "缓手", "color": "#ffd60a"},
    4: {"key": "mistake", "label": "失误", "color": "#ff9f0a"},
    5: {"key": "blunder", "label": "败着", "color": "#ff453a"},
}

VALUE_SENS_LABELS = [
    "活四差", "冲四差", "活三差", "活二差",
    "多向攻势", "天元控盘", "棋形连通", "桂马阵型",
    "黑4-3点", "4-3叉差", "3-2叉差", "白逼禁点",
    "攻势总差", "黑先手杀", "白先手杀", "禁手压力",
]

POLICY_SENS_LABELS = [
    "成活四", "成冲四", "成活三", "成活二",
    "4-3绝杀", "挡活四", "挡活三", "挡4-3",
    "逼禁杀", "天元权重", "桂马攻形", "攻防要点",
]

RIF_OPENINGS = [
    {"code": "D1",  "name": "寒星", "type": "直止", "w2": (0, 1), "b3": (0,  2), "note": "RIF 传统黑优", "tendency": "black"},
    {"code": "D2",  "name": "溪月", "type": "直止", "w2": (0, 1), "b3": (1,  2), "note": "攻守激烈黑优", "tendency": "black"},
    {"code": "D3",  "name": "疏星", "type": "直止", "w2": (0, 1), "b3": (2,  2), "note": "大赛均衡名局", "tendency": "balanced"},
    {"code": "D4",  "name": "花月", "type": "直止", "w2": (0, 1), "b3": (1,  1), "note": "黑棋最强主攻", "tendency": "black"},
    {"code": "D5",  "name": "残月", "type": "直止", "w2": (0, 1), "b3": (2,  1), "note": "黑方积极主动", "tendency": "black"},
    {"code": "D6",  "name": "雨月", "type": "直止", "w2": (0, 1), "b3": (1,  0), "note": "与云月同型黑强", "tendency": "black"},
    {"code": "D7",  "name": "金星", "type": "直止", "w2": (0, 1), "b3": (2,  0), "note": "黑方强攻定式", "tendency": "black"},
    {"code": "D8",  "name": "松月", "type": "直止", "w2": (0, 1), "b3": (0, -1), "note": "黑方稳步推进", "tendency": "balanced"},
    {"code": "D9",  "name": "丘月", "type": "直止", "w2": (0, 1), "b3": (1, -1), "note": "变化细腻黑稍优", "tendency": "balanced"},
    {"code": "D10", "name": "新月", "type": "直止", "w2": (0, 1), "b3": (2, -1), "note": "黑方外势宽广", "tendency": "black"},
    {"code": "D11", "name": "瑞星", "type": "直止", "w2": (0, 1), "b3": (0, -2), "note": "RIF 经典平衡局", "tendency": "balanced"},
    {"code": "D12", "name": "山月", "type": "直止", "w2": (0, 1), "b3": (1, -2), "note": "黑方厚实占优", "tendency": "black"},
    {"code": "D13", "name": "游星", "type": "直止", "w2": (0, 1), "b3": (2, -2), "note": "白方反客为主", "tendency": "white"},
    {"code": "I1",  "name": "长星", "type": "斜止", "w2": (1, 1), "b3": (2,  2), "note": "局势平稳白稍好", "tendency": "white"},
    {"code": "I2",  "name": "峡月", "type": "斜止", "w2": (1, 1), "b3": (2,  1), "note": "黑方锋利攻势", "tendency": "black"},
    {"code": "I3",  "name": "恒星", "type": "斜止", "w2": (1, 1), "b3": (2,  0), "note": "黑方强力杀局", "tendency": "black"},
    {"code": "I4",  "name": "水月", "type": "斜止", "w2": (1, 1), "b3": (2, -1), "note": "黑方双线压制", "tendency": "black"},
    {"code": "I5",  "name": "流星", "type": "斜止", "w2": (1, 1), "b3": (2, -2), "note": "开阔均衡白好下", "tendency": "white"},
    {"code": "I6",  "name": "云月", "type": "斜止", "w2": (1, 1), "b3": (1,  0), "note": "与雨月同型黑强", "tendency": "black"},
    {"code": "I7",  "name": "浦月", "type": "斜止", "w2": (1, 1), "b3": (1, -1), "note": "与花月并称必胜", "tendency": "black"},
    {"code": "I8",  "name": "岚月", "type": "斜止", "w2": (1, 1), "b3": (1, -2), "note": "黑方凌厉外势", "tendency": "black"},
    {"code": "I9",  "name": "银月", "type": "斜止", "w2": (1, 1), "b3": (0, -1), "note": "黑方连接紧密", "tendency": "black"},
    {"code": "I10", "name": "明星", "type": "斜止", "w2": (1, 1), "b3": (0, -2), "note": "黑方攻杀主动", "tendency": "black"},
    {"code": "I11", "name": "斜月", "type": "斜止", "w2": (1, 1), "b3": (-1,-1), "note": "职业高频平衡局", "tendency": "balanced"},
    {"code": "I12", "name": "名月", "type": "斜止", "w2": (1, 1), "b3": (-1,-2), "note": "黑方远程呼应", "tendency": "black"},
    {"code": "I13", "name": "彗星", "type": "斜止", "w2": (1, 1), "b3": (-2,-2), "note": "斜止白方优势局", "tendency": "white"},
]

AI_PROFILES = {
    "grandmaster": {
        "name": "天元宗师",
        "tag": "7.0 Apex",
        "subtitle": "29.1M StarDome-v7 · C++20 原生 DAG-MCTS · 40层 df-pn 追杀",
        "max_depth": 10, "width": 16, "vcf_plies": 36, "vct_plies": 28,
        "soft_time_ms": 2600, "hard_time_ms": 5200, "style": 1, "net_slot": 0, "jitter": 0,
    },
    "master": {
        "name": "大师深算",
        "tag": "7.0 Apex",
        "subtitle": "29.1M 原生 DAG-MCTS + 32层 VCF / 20层 VCT · 推荐",
        "max_depth": 8, "width": 14, "vcf_plies": 32, "vct_plies": 20,
        "soft_time_ms": 1400, "hard_time_ms": 2800, "style": 1, "net_slot": 0, "jitter": 0,
    },
    "pro": {
        "name": "标准竞技",
        "tag": "7.0 Apex",
        "subtitle": "29.1M 中速深算 + 18层 VCF / 12层 VCT · 攻守均衡",
        "max_depth": 6, "width": 12, "vcf_plies": 18, "vct_plies": 12,
        "soft_time_ms": 650, "hard_time_ms": 1400, "style": 1, "net_slot": 0, "jitter": 0,
    },
    "fast": {
        "name": "直觉快棋",
        "tag": "极速",
        "subtitle": "29.1M 策略直觉 + 12层防杀 · 秒落对弈",
        "max_depth": 4, "width": 10, "vcf_plies": 12, "vct_plies": 0,
        "soft_time_ms": 220, "hard_time_ms": 480, "style": 1, "net_slot": 0, "jitter": 1,
    },
    "evolved_master": {
        "name": "AlphaRenju 7.0 Apex 旗舰",
        "tag": "Elo 3080",
        "subtitle": "29.1M StarDome-v7 双规则专精 + 24,000 条 DOE 开局书",
        "max_depth": 8, "width": 14, "vcf_plies": 32, "vct_plies": 20,
        "soft_time_ms": 1500, "hard_time_ms": 3400, "style": 1, "net_slot": 0, "jitter": 0,
    },
    "pro_human": {
        "name": "职业九段 · 拟人名局流",
        "tag": "拟人名局",
        "subtitle": "16万局 RIFDB 职业赛精调 · 还原冠军实战飞刀",
        "max_depth": 8, "width": 14, "vcf_plies": 24, "vct_plies": 16,
        "soft_time_ms": 1400, "hard_time_ms": 3000, "style": 0, "net_slot": 0, "jitter": 1,
    },
    "cpu_master": {
        "name": "ApexNNUE 7.0 CPU 宗师",
        "tag": "纯 CPU",
        "subtitle": "88K 四向增量 NNUE + 40层 df-pn VCT 极速模式",
        "max_depth": 8, "width": 14, "vcf_plies": 28, "vct_plies": 20,
        "soft_time_ms": 1500, "hard_time_ms": 3400, "style": 1, "net_slot": 0, "jitter": 0,
    },
    "evolved_aggro": {
        "name": "破阵·锐利强攻流",
        "tag": "强攻",
        "subtitle": "高先手权 + 动态厌和 + 18层 df-pn VCT",
        "max_depth": 8, "width": 14, "vcf_plies": 18, "vct_plies": 14,
        "soft_time_ms": 1400, "hard_time_ms": 3200, "style": 1, "net_slot": 0, "jitter": 1,
    },
    "evolved_solid": {
        "name": "天罗·稳健控盘流",
        "tag": "稳健",
        "subtitle": "防守厚势优先 + 16层 VCF / VCT",
        "max_depth": 8, "width": 14, "vcf_plies": 16, "vct_plies": 12,
        "soft_time_ms": 1400, "hard_time_ms": 3200, "style": 2, "net_slot": 0, "jitter": 1,
    },
    "evolved_trap": {
        "name": "太极·防守逼禁流",
        "tag": "逼禁",
        "subtitle": "白方诱导禁手 + 16层 VCF / VCT",
        "max_depth": 8, "width": 14, "vcf_plies": 16, "vct_plies": 12,
        "soft_time_ms": 1400, "hard_time_ms": 3200, "style": 3, "net_slot": 0, "jitter": 1,
    },
    "anchor10": {
        "name": "历史锚点模型",
        "tag": "对照",
        "subtitle": "历史对照权重 · 自主控时",
        "max_depth": 8, "width": 14, "vcf_plies": 16, "vct_plies": 12,
        "soft_time_ms": 1400, "hard_time_ms": 3200, "style": 1, "net_slot": 3, "jitter": 1,
    },
    "gen0": {
        "name": "73M 蒸馏初代基线",
        "tag": "初代 CPU",
        "subtitle": "130K 蒸馏初代对照模型 (Elo 2322)",
        "max_depth": 8, "width": 14, "vcf_plies": 18, "vct_plies": 14,
        "soft_time_ms": 1400, "hard_time_ms": 3200, "style": 1, "net_slot": 1, "jitter": 0,
    },
}


def coord_to_str(r: int, c: int) -> str:
    if r < 0 or c < 0 or r >= N or c >= N:
        return "-"
    return f"{COL_CHARS[c]}{15 - r}"


def str_to_coord(token: str) -> tuple[int, int] | None:
    t = token.strip().upper()
    if len(t) < 2 or t[0] not in COL_CHARS:
        return None
    try:
        row_num = int(t[1:])
    except ValueError:
        return None
    c = COL_CHARS.index(t[0])
    r = 15 - row_num
    if 0 <= r < N and 0 <= c < N:
        return (r, c)
    return None
