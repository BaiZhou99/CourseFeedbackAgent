# -*- coding: utf-8 -*-
"""
generate_data.py
构造课程评教反馈数据集（因真实评教数据涉及隐私，采用模板化构造的评测样例集）。
包含"清晰样本"与"困难样本"两类，困难样本混合了正负措辞、口语化表达与
标注噪声，使分类任务更接近真实场景，避免模型轻易达到满分。
固定随机种子以确保实验可复现。
"""
import csv
import os
import random

random.seed(42)

# ---- 槽位词表 ----
ASPECTS = ["内容", "节奏", "作业", "考试", "答疑", "课件", "案例", "互动", "讲解", "安排"]

POS_ADJ = ["认真负责", "生动有趣", "讲解细致", "思路清晰", "通俗易懂", "幽默风趣", "备课充分", "很用心"]
POS_VERB = ["耐心解答", "讲解到位", "举例丰富", "经常互动", "很负责任", "按时答疑"]
POS_RESULT = ["收获很大", "学到了很多", "推荐选这门课", "收获颇丰", "希望能继续保持"]

NEU_ADJ = ["一般", "还可以", "中规中矩", "普通", "平淡", "尚可"]
NEU_ADJ2 = ["需要改进", "有待提高", "可以更好", "有些不足", "还算可以"]
NEU_VERB = ["比较认真", "基本清楚", "还算负责", "偶尔互动"]
NEU_RESULT = ["没有特别深的印象", "整体一般", "说不上好也说不上差"]

NEG_ADJ = ["枯燥", "模糊", "混乱", "敷衍", "死板", "照本宣科", "不清晰", "无聊"]
NEG_ADJ2 = ["难以理解", "很混乱", "不充分", "不合理", "太抽象"]
NEG_VERB = ["听不懂", "跟不上", "敷衍了事", "从不解答", "让人困惑"]
NEG_RESULT = ["体验很差", "不推荐", "浪费时间", "学不到东西"]

# 困难样本专用：混合措辞
MILD_POS = ["还算认真", "有点意思", "偶尔讲得好", "例题还行", "态度不错"]
MILD_NEG = ["有点无聊", "偶尔听不懂", "节奏略快", "作业偏多", "课件一般"]
HARD_PREFIX = ["说实话", "整体来看", "个人感觉", "客观讲", "怎么说呢", ""]


def _tpl(lang, hard=False):
    """返回对应类别的模板列表。hard=True 返回混合措辞的困难模板。"""
    if hard:
        if lang == "positive":
            return [
                "虽然{a}{mneg}，但老师{verb}，{res}",
                "{mneg}是{mneg}，不过{pos}的地方更多，{res}",
                "老师{pos}，就是{a}{mneg}，总体{res}",
                "{mpos}，{a}{mneg}，但还是推荐",
            ]
        if lang == "neutral":
            return [
                "{a}{pos}，但{a2}{neg}，说不好是好是坏",
                "老师{pos}，不过{a}{neg}，{res}",
                "{mpos}，同时{a}{mneg}，感觉一般",
                "课程{a}{pos}，{a2}{mneg}，整体{res}",
            ]
        return [
            "虽然老师{mpos}，但{a}{neg}，{res}",
            "{pos}谈不上，{a}{neg}，{res}",
            "老师{neg}，虽然{a}{mpos}，还是不推荐",
            "{mpos}归{mpos}，{a}{neg}，体验差",
        ]
    if lang == "positive":
        return [
            "老师讲课{adj}，{a}讲得特别清楚，{res}",
            "这门课的{a}安排得很{adj}，{res}",
            "{a}很{adj}，老师{verb}，收获很大",
            "很{adj}的老师，{a}{verb}，推荐",
            "课程{a}{adj}，{res}",
            "老师{verb}，{a}解释得很{adj}，学到很多",
            "{adj}的一门课，{a}{verb}，{res}",
        ]
    if lang == "neutral":
        return [
            "课程{a}{adj}，{a2}{adj2}",
            "老师{verb}，{a}{adj}，还有提升空间",
            "{a}{adj}，整体{adj2}",
            "课程{a}{adj}，但{a2}{adj2}",
            "老师讲课{adj}，{a}{adj2}",
            "{a}{adj}，{res}",
        ]
    return [
        "老师讲课太{adj}，{a}完全{verb}",
        "课程{a}安排{adj}，{res}",
        "{a}{adj}，{verb}，体验很差",
        "老师{verb}，{a}{adj}，不推荐",
        "课程{a}{adj}，{res}",
        "{adj}的课，{a}{verb}，浪费时间",
    ]


def _fill(tpl, lang, hard=False):
    a = random.choice(ASPECTS)
    a2 = random.choice([x for x in ASPECTS if x != a])
    prefix = random.choice(HARD_PREFIX)
    if hard:
        kw = dict(a=a, a2=a2, pre=prefix, mpos=random.choice(MILD_POS),
                  mneg=random.choice(MILD_NEG), pos=random.choice(POS_ADJ),
                  neg=random.choice(NEG_ADJ), verb=random.choice(POS_VERB),
                  res=random.choice(POS_RESULT if lang == "positive" else
                                    (NEU_RESULT if lang == "neutral" else NEG_RESULT)))
        return prefix + tpl.format(**kw)
    if lang == "positive":
        return tpl.format(adj=random.choice(POS_ADJ), a=a, verb=random.choice(POS_VERB),
                          res=random.choice(POS_RESULT))
    if lang == "neutral":
        return tpl.format(adj=random.choice(NEU_ADJ), a=a, a2=a2,
                          adj2=random.choice(NEU_ADJ2), verb=random.choice(NEU_VERB),
                          res=random.choice(NEU_RESULT))
    return tpl.format(adj=random.choice(NEG_ADJ), a=a, verb=random.choice(NEG_VERB),
                      res=random.choice(NEG_RESULT))


def generate(n_clean=150, n_hard=55, noise_rate=0.03):
    rows = []
    lang_label = [("positive", "正面"), ("neutral", "中性"), ("negative", "负面")]
    for lang, label in lang_label:
        seen = set()
        count = 0
        # 清晰样本
        while count < n_clean:
            text = _fill(random.choice(_tpl(lang)), lang)
            if text in seen:
                continue
            seen.add(text); rows.append((text, label)); count += 1
        # 困难样本
        count = 0
        while count < n_hard:
            text = _fill(random.choice(_tpl(lang, hard=True)), lang, hard=True)
            if text in seen:
                continue
            seen.add(text); rows.append((text, label)); count += 1
    # 标注噪声：随机翻转少量样本标签，模拟真实标注的不确定性
    n_noise = int(len(rows) * noise_rate)
    for _ in range(n_noise):
        i = random.randrange(len(rows))
        text, label = rows[i]
        other = random.choice([l for _, l in lang_label if l != label])
        rows[i] = (text, other)
    random.shuffle(rows)
    return rows


def split(rows, ratio=(0.7, 0.15, 0.15)):
    n = len(rows)
    a = int(n * ratio[0])
    b = int(n * (ratio[0] + ratio[1]))
    return rows[:a], rows[a:b], rows[b:]


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "data", "feedback.csv")
    rows = generate()
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(rows)
    print(f"生成数据集: {out}  共 {len(rows)} 条")
    from collections import Counter
    print("类别分布:", dict(Counter(r[1] for r in rows)))
