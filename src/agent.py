# -*- coding: utf-8 -*-
"""
agent.py
课程评教反馈智能分诊 Agent：
  任务入口 -> 文本清洗 -> 机器学习分类 -> 置信度门控 -> 规则路由 -> 结构化输出
"""
import re
from collections import Counter


class FeedbackTriageAgent:
    """评教反馈分诊 Agent，将评论分类并路由到不同处理通道。"""

    def __init__(self, vectorizer, model, threshold=0.65):
        self.vectorizer = vectorizer
        self.model = model
        self.threshold = threshold
        self.trace = []  # 记录每一步的中间状态，供报告展示

    def clean(self, text):
        """步骤1：文本清洗（去首尾空白、压缩重复标点）。"""
        t = str(text).strip()
        t = re.sub(r"[。！？]{2,}", lambda m: m.group(0)[0], t)
        return t

    def classify(self, text):
        """步骤2：机器学习分类，输出类别与置信度。"""
        X = self.vectorizer.transform([text])
        proba = self.model.predict_proba(X)[0]
        idx = int(np_argmax(proba))
        return self.model.classes_[idx], float(proba[idx])

    def route(self, label, confidence, text):
        """步骤3：基于置信度与关键词的规则路由（含人工复核门控）。"""
        urgent_words = ["投诉", "退课", "教育局", "举报", "严重", "气愤"]
        has_urgent = any(w in text for w in urgent_words)
        if confidence < self.threshold:
            return "人工复核", "低置信度：模型把握不足，转人工确认"
        if has_urgent:
            return "紧急人工介入", "命中高风险关键词，必须人工处理"
        if label == "负面":
            return "助教跟进", "负面反馈，转助教优先联系学生"
        if label == "中性":
            return "汇总归档", "中性反馈，进入周期性汇总"
        return "自动归档", "正面反馈，直接归档并计入课程口碑"

    def run(self, texts):
        """端到端处理一批反馈，返回结构化结果列表。"""
        results = []
        for raw in texts:
            step = {"input": raw}
            text = self.clean(raw)
            step["cleaned"] = text
            label, conf = self.classify(text)
            step["prediction"] = label
            step["confidence"] = round(conf, 4)
            route, reason = self.route(label, conf, text)
            step["route"] = route
            step["reason"] = reason
            results.append(step)
            self.trace.append(step)
        return results

    def summary(self, results):
        """步骤4：结果汇总统计。"""
        return {
            "总数": len(results),
            "情感分布": dict(Counter(r["prediction"] for r in results)),
            "路由分布": dict(Counter(r["route"] for r in results)),
            "平均置信度": round(sum(r["confidence"] for r in results) / max(len(results), 1), 4),
        }


def np_argmax(arr):
    """不依赖 numpy 的 argmax（兼容纯 Python 列表）。"""
    return max(range(len(arr)), key=lambda i: arr[i])
