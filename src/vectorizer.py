# -*- coding: utf-8 -*-
"""
vectorizer.py
基于 NumPy 手写的 TF-IDF 向量化器（字符 n-gram 特征），
避免依赖 sklearn，便于在纯 Python 环境中复现课程方法。
"""
import re
import numpy as np
from collections import Counter


def tokenize(text, n=2):
    """中文字符 1~n gram 切分；过滤空白与标点。"""
    text = re.sub(r"[\s，。！？、；：\"'（）()\[\]【】…—\-]+", "", str(text))
    tokens = []
    for i in range(len(text)):
        tokens.append(text[i])
        for k in range(2, n + 1):
            if i + k <= len(text):
                tokens.append(text[i:i + k])
    return tokens


class TfidfVectorizer:
    def __init__(self, ngram=2, min_df=2, max_features=6000):
        self.ngram = ngram
        self.min_df = min_df
        self.max_features = max_features
        self.vocab_ = {}
        self.idf_ = None

    def fit(self, texts):
        df = Counter()
        for t in texts:
            df.update(set(tokenize(t, self.ngram)))
        candidates = [(w, c) for w, c in df.items() if c >= self.min_df]
        candidates.sort(key=lambda x: (-x[1], x[0]))
        candidates = candidates[:self.max_features]
        self.vocab_ = {w: i for i, (w, _) in enumerate(candidates)}
        n = len(texts)
        self.idf_ = np.array([1.0 + np.log(n / (1.0 + df[w])) for w, _ in candidates])
        return self

    def transform(self, texts):
        X = np.zeros((len(texts), len(self.vocab_)), dtype=np.float64)
        for i, t in enumerate(texts):
            tf = Counter(tokenize(t, self.ngram))
            for w, c in tf.items():
                j = self.vocab_.get(w)
                if j is not None:
                    X[i, j] = (1.0 + np.log(c)) * self.idf_[j]
        # L2 归一化
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / np.maximum(norms, 1e-12)
        return X

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)
