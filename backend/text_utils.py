"""朗读文本清洗与参考音频文本规范化工具。

解决真实使用中的两大音质杀手：
1. 从 ChatGPT / 文档直接粘贴的台词常含 Markdown 符号（**加粗**、### 标题、孤立列表序号、多余空行），
   直接送进 GPT-SoVITS 会导致节奏异常、吞字或产生电音杂音；
2. 参考文本中的换行符 \\r\\n 会破坏音素切分与音频对齐，繁体字在中文模式下也容易产生生僻读音。
"""

from __future__ import annotations

import re

# 常用高频繁体→简体对照表（零外部依赖，覆盖日常口语与字幕高频字）
_TRAD_TO_SIMP = str.maketrans(
    "這為來時個們會說裡樣點進開關還過沒現對經發現實從當點學問覺應讓給請謝幫機體業氣電網視頻聲音畫麵場節點總結單純經驗試聽錄製訓練權重壓縮離線連線啟動關閉失敗異常確認選擇編號標題內容簡體繁體拒絕討論班級假歲萬億與於無後發復處稱號線條組裝準確節奏語氣說話聽見動腦筋錢財愛事業尋找傾嚮態擁體驗歷愛傷樂驚歡歎嘆唉嗎呢吧啊麼什麼怎麼為什麼誰哪裡那裡這裡點兒塊錢買賣換給送進退遠近高低長短大小輕重快慢新舊好壞真假對錯難易強弱冷熱明暗清濁乾濕軟硬鬆緊寬窄厚薄深淺遠近前後左右上下內外間邊旁頂底頭尾首末始終開關啟閉起止來去出入進退升降增減加乘除雙單複雜簡單獨眾全半滿空虛實有無多少長久暫時",
    "这为来时个们会说里样点进开关还过没现对经发现实从当点学问觉应让给请谢帮机体业气电网视频声音画面场节点总结单纯经验试听录制训练权重压缩离线连线启动关闭失败异常确认选择编号标题内容简体繁体拒绝讨论班级假岁万亿与于无后发复处称号线条组装准确节奏语气说话听见动脑筋钱财爱事业寻找倾向态拥体验历爱伤乐惊欢叹叹唉吗呢吧啊么什么怎么为什么谁哪里那里这里点儿块钱买卖换给送进退远近高低长短大小轻重快慢新旧好坏真假对错难易强弱冷热明暗清浊干湿软硬松紧宽窄厚薄深浅远近前后左右上下内外间边旁顶底头尾首末始终开关启闭起止来去出入进退升降增减加乘除双单复杂简单独众全半满空虚实有无多少长久暂时",
)


def trad_to_simp(text: str) -> str:
    """将常见繁体汉字转为简体汉字，提升中文音素前端对齐率。"""
    return text.translate(_TRAD_TO_SIMP)


def clean_tts_text(text: str, *, auto_clean: bool = True) -> str:
    """清洗待合成的朗读文本：去除 Markdown 装饰符号并整理段落停顿。"""
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw or not auto_clean:
        return raw

    # 去除围栏代码块标记
    cleaned = re.sub(r"```[^\n]*\n?", "", raw)
    # 将 Markdown 链接 [文本](url) 还原为纯文本
    cleaned = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    # 去除行首标题井号与引用符号
    cleaned = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*>\s?", "", cleaned)
    # 去除无序列表前缀符号（- / * / •）
    cleaned = re.sub(r"(?m)^\s*[-*•]\s+", "", cleaned)
    # 将孤立数字列表 "1. 内容" 规范为自然停顿 "第一、" 或去除孤立点号防止误读成小数点
    cleaned = re.sub(r"(?m)^\s*(\d{1,2})\.\s+", r"\1，", cleaned)
    # 去除加粗/斜体/删除线/行内代码符号
    cleaned = re.sub(r"(\*\*|__|~~|`)", "", cleaned)
    cleaned = re.sub(r"(?<!\w)\*(?!\s)([^*]+?)(?<!\s)\*(?!\w)", r"\1", cleaned)
    # 去除纯分割线 --- / ===
    cleaned = re.sub(r"(?m)^\s*[-_=*]{3,}\s*$", "", cleaned)

    # 合并多余空行，并确保每个自然段结尾有清晰标点
    paragraphs: list[str] = []
    for line in cleaned.split("\n"):
        s = re.sub(r"[ \t]+", " ", line).strip()
        if not s:
            continue
        if s[-1] not in "。！？…!?；;，,：:":
            # 只有中文字为主且无句尾标点时补中文句号，避免不同段落粘连成超长句
            if re.search(r"[\u4e00-\u9fff]", s):
                s += "。"
        paragraphs.append(s)

    return "\n".join(paragraphs).strip() or raw


def clean_prompt_text(text: str, lang: str = "zh") -> str:
    """规范参考音频对应的文本：消除打乱对齐的换行符并做中文标点/繁简规范。"""
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return ""
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw.split("\n") if ln.strip()]
    is_zh = lang in ("zh", "all_zh", "yue", "all_yue", "auto", "auto_yue")
    sep = "，" if is_zh else ", "
    joined_parts: list[str] = []
    for idx, ln in enumerate(lines):
        if idx > 0 and joined_parts and joined_parts[-1][-1] not in "。！？，、；：!?.,;:":
            joined_parts.append(sep)
        joined_parts.append(ln)
    result = "".join(joined_parts).strip()
    if is_zh:
        result = trad_to_simp(result)
        result = re.sub(r"[，,]{2,}", "，", result)
    return result
