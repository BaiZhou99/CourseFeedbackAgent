# -*- coding: utf-8 -*-
"""
main.py
项目主入口：一键完成数据加载、模型训练、实验评估与 Agent 演示。
运行方式： python src/main.py
"""
import csv
import os
import sys

# 保证从任意目录运行都能 import 同目录模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 设置中文字体，避免图表中文显示为方块
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

from generate_data import generate, split
from evaluate import run_full_experiment

LABELS = ["正面", "中性", "负面"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")


def load_or_generate():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "feedback.csv")
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            rows = [(r["text"], r["label"]) for r in csv.DictReader(f)]
        return rows
    rows = generate(200)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(rows)
    return rows


def plot_confusion(cm, labels, path):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=12)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=12)
    ax.set_xlabel("预测类别", fontsize=12); ax.set_ylabel("真实类别", fontsize=12)
    ax.set_title("混淆矩阵 (Softmax回归)", fontsize=14)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_compare(result, path):
    names = ["多数类基线", "朴素贝叶斯", "Softmax回归"]
    accs = [result["majority"]["accuracy"], result["nb"]["accuracy"], result["metrics"]["accuracy"]]
    f1s = [result["majority"]["macro_f1"], result["nb"]["macro_f1"], result["metrics"]["report"]["macro_f1"]]
    x = np.arange(len(names)); w = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x - w/2, accs, w, label="准确率")
    ax.bar(x + w/2, f1s, w, label="宏平均F1")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1.05); ax.set_ylabel("指标值", fontsize=12)
    ax.set_title("模型对照实验", fontsize=14)
    ax.legend(fontsize=11)
    for i, (a, f) in enumerate(zip(accs, f1s)):
        ax.text(i - w/2, a + 0.02, f"{a:.3f}", ha="center", fontsize=10)
        ax.text(i + w/2, f + 0.02, f"{f:.3f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = load_or_generate()
    train, val, test = split(rows)
    print("=" * 62)
    print("《机器学习》期末项目 - 课程评教反馈智能分诊 Agent")
    print("=" * 62)
    print(f"数据集: 共 {len(rows)} 条 | 训练集 {len(train)} | 验证集 {len(val)} | 测试集 {len(test)}")

    result = run_full_experiment(None, train, test, LABELS)
    m = result["metrics"]
    print("\n[1] 主分类器 Softmax回归 测试结果")
    print(f"  准确率 Accuracy : {m['accuracy']:.4f}")
    print(f"  宏平均 F1       : {m['report']['macro_f1']:.4f}")
    for lab in LABELS:
        r = m["report"][lab]
        print(f"  {lab}: P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")

    print("\n[2] 对照实验")
    print(f"  多数类基线 : Accuracy={result['majority']['accuracy']:.4f} F1={result['majority']['macro_f1']:.4f}")
    print(f"  朴素贝叶斯 : Accuracy={result['nb']['accuracy']:.4f} F1={result['nb']['macro_f1']:.4f}")
    print(f"  Softmax回归: Accuracy={m['accuracy']:.4f} F1={m['report']['macro_f1']:.4f}")

    print("\n[3] 消融实验（置信度门控）")
    ab = result["ablation"]
    print(f"  完整Agent 人工复核率: {ab['完整Agent人工复核率']:.4f}")
    print(f"  无门控    人工复核率: {ab['无门控人工复核率']:.4f}")

    print("\n[4] Agent 端到端演示（前8条测试样本）")
    print("-" * 62)
    for i, r in enumerate(result["demo_results"], 1):
        print(f"  {i}. 输入: {r['input']}")
        print(f"     分类={r['prediction']} 置信度={r['confidence']} -> 路由={r['route']} ({r['reason']})")

    plot_confusion(m["cm"], LABELS, os.path.join(OUT, "confusion_matrix.png"))
    plot_compare(result, os.path.join(OUT, "model_comparison.png"))
    print("\n图表已保存至 outputs/ 目录")


if __name__ == "__main__":
    main()
