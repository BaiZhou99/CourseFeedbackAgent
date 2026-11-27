# 课程评教反馈智能分诊 Agent

《机器学习》课程期末项目：一个围绕"教师快速处理大量评教反馈"真实需求构建的端到端 Agent 原型。

## 功能

- **任务入口**：输入中文评教评论，输出情感类别（正面/中性/负面）、置信度与处理路由。
- **机器学习组件**：基于 NumPy 手写实现的 TF-IDF（字符 n-gram）特征 + Softmax 回归分类器。
- **Agent 工作流**：文本清洗 → 模型分类 → 置信度门控 → 规则路由 → 结构化汇总。
- **安全处理**：低置信度转人工复核；命中"投诉/举报"等关键词时紧急人工介入。
- **实验评估**：带多数类基线、朴素贝叶斯对照、置信度门控消融实验，输出混淆矩阵与指标图表。

## 目录结构

```
CourseFeedbackAgent/
├── data/feedback.csv      # 评测数据集（模板化构造，固定种子可复现）
├── src/
│   ├── generate_data.py   # 数据生成
│   ├── vectorizer.py      # TF-IDF 向量化（手写）
│   ├── model.py           # 朴素贝叶斯 / Softmax 回归（手写）
│   ├── agent.py           # Agent 工作流与路由规则
│   ├── evaluate.py        # 评估与消融实验
│   └── main.py            # 主入口
├── outputs/               # 运行截图与图表
├── requirements.txt
└── README.md
```

## 运行

```bash
pip install -r requirements.txt
cd CourseFeedbackAgent
python src/main.py
```

运行后会在终端打印完整实验流程，并在 `outputs/` 生成 `confusion_matrix.png` 与 `model_comparison.png`。

## 说明

真实评教数据涉及隐私，本项目使用固定随机种子模板化构造的评测样例集，确保完全可复现。所有实验指标均为程序真实运行所得。
