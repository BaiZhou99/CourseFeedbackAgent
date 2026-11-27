# -*- coding: utf-8 -*-
"""
evaluate.py
实验评估模块：准确率、宏平均 F1、混淆矩阵，以及消融/对照实验。
"""
import numpy as np
from collections import Counter


def accuracy(y_true, y_pred):
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def classification_report(y_true, y_pred, labels):
    """返回每个类别的 P/R/F1 以及宏平均 F1。"""
    report = {}
    f1s = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        report[lab] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
    report["macro_f1"] = round(sum(f1s) / len(f1s), 4)
    return report


def confusion_matrix(y_true, y_pred, labels):
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[labels.index(t), labels.index(p)] += 1
    return m


def majority_baseline(y_train, y_test):
    """基线：始终预测训练集中最多的类别。"""
    majority = Counter(y_train).most_common(1)[0][0]
    return [majority] * len(y_test)


def run_full_experiment(vectorizer_cls, train, test, labels, threshold=0.65):
    """运行完整实验，返回指标、混淆矩阵、消融结果与 Agent 演示输入。"""
    from vectorizer import TfidfVectorizer
    from model import MultinomialNB, SoftmaxRegression
    from agent import FeedbackTriageAgent

    Xtr = [t for t, _ in train]
    ytr = [l for _, l in train]
    Xte = [t for t, _ in test]
    yte = [l for _, l in test]

    vec = TfidfVectorizer()
    Xtr_v = vec.fit_transform(Xtr)
    Xte_v = vec.transform(Xte)

    # 主模型：Softmax 回归
    model = SoftmaxRegression(epochs=300)
    model.fit(Xtr_v, np.array(ytr))
    preds = list(model.predict(Xte_v))
    metrics = {
        "accuracy": round(accuracy(yte, preds), 4),
        "report": classification_report(yte, preds, labels),
        "cm": confusion_matrix(yte, preds, labels),
    }

    # 基线1：朴素贝叶斯
    nb = MultinomialNB().fit(Xtr_v, np.array(ytr))
    pred_nb = list(nb.predict(Xte_v))
    nb_metrics = {
        "accuracy": round(accuracy(yte, pred_nb), 4),
        "macro_f1": classification_report(yte, pred_nb, labels)["macro_f1"],
    }

    # 基线2：多数类
    pred_maj = majority_baseline(ytr, yte)
    maj_metrics = {
        "accuracy": round(accuracy(yte, pred_maj), 4),
        "macro_f1": classification_report(yte, pred_maj, labels)["macro_f1"],
    }

    # 消融：关闭置信度门控（阈值设为0，全部自动路由）
    agent_full = FeedbackTriageAgent(vec, model, threshold=threshold)
    agent_ablate = FeedbackTriageAgent(vec, model, threshold=0.0)
    res_full = agent_full.run(Xte[:50])
    res_ablate = agent_ablate.run(Xte[:50])
    ablation = {
        "完整Agent人工复核率": round(sum(r["route"] in ("人工复核", "紧急人工介入") for r in res_full) / 50, 4),
        "无门控人工复核率": round(sum(r["route"] in ("人工复核", "紧急人工介入") for r in res_ablate) / 50, 4),
    }

    return {
        "metrics": metrics,
        "nb": nb_metrics,
        "majority": maj_metrics,
        "ablation": ablation,
        "agent": agent_full,
        "vectorizer": vec,
        "model": model,
        "demo_results": res_full[:8],
        "labels": labels,
        "train_size": len(train),
        "test_size": len(test),
    }
