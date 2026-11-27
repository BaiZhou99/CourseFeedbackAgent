# -*- coding: utf-8 -*-
"""
model.py
基于 NumPy 手写实现的模型，提供两种基线用于对比：
  1) Multinomial Naive Bayes（多项式朴素贝叶斯）— 课程基础模型
  2) Softmax Regression（多类逻辑回归）— Agent 主分类器
两者均输出类别概率，供 Agent 的置信度门控使用。
"""
import numpy as np


class MultinomialNB:
    """多项式朴素贝叶斯（拉普拉斯平滑）。"""

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes_ = None
        self.feature_log_prob_ = None
        self.class_log_prior_ = None

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes, n_features = len(self.classes_), X.shape[1]
        self.feature_log_prob_ = np.zeros((n_classes, n_features))
        self.class_log_prior_ = np.zeros(n_classes)
        for i, c in enumerate(self.classes_):
            Xc = X[y == c]
            counts = Xc.sum(axis=0) + self.alpha
            self.feature_log_prob_[i] = np.log(counts / counts.sum())
            self.class_log_prior_[i] = np.log(len(Xc) / len(X))
        return self

    def predict_proba(self, X):
        scores = X @ self.feature_log_prob_.T + self.class_log_prior_
        # softmax 归一化为概率
        scores -= scores.max(axis=1, keepdims=True)
        e = np.exp(scores)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class SoftmaxRegression:
    """Softmax 回归（多类逻辑回归），mini-batch 梯度下降 + L2 正则。"""

    def __init__(self, lr=0.05, epochs=300, batch_size=32, l2=1e-4, seed=42):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.seed = seed
        self.classes_ = None
        self.W_ = None
        self.b_ = None
        self.loss_history_ = []

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.classes_ = np.unique(y)
        n, d = X.shape
        k = len(self.classes_)
        y_idx = np.searchsorted(self.classes_, y)
        self.W_ = rng.normal(0, 0.01, (d, k))
        self.b_ = np.zeros(k)
        for epoch in range(self.epochs):
            idx = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                bidx = idx[start:start + self.batch_size]
                Xb, yb = X[bidx], y_idx[bidx]
                scores = Xb @ self.W_ + self.b_
                scores -= scores.max(axis=1, keepdims=True)
                P = np.exp(scores)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yb)), yb] -= 1
                P /= len(yb)
                gradW = Xb.T @ P + self.l2 * self.W_
                gradb = P.sum(axis=0)
                self.W_ -= self.lr * gradW
                self.b_ -= self.lr * gradb
            if epoch % 50 == 0 or epoch == self.epochs - 1:
                self.loss_history_.append((epoch, self._loss(X, y_idx)))
        return self

    def _loss(self, X, y_idx):
        scores = X @ self.W_ + self.b_
        scores -= scores.max(axis=1, keepdims=True)
        logsumexp = np.log(np.exp(scores).sum(axis=1)) + scores.max(axis=1)
        correct = scores[np.arange(len(X)), y_idx]
        ce = np.mean(logsumexp - correct)
        return ce + 0.5 * self.l2 * np.sum(self.W_ ** 2)

    def predict_proba(self, X):
        scores = X @ self.W_ + self.b_
        scores -= scores.max(axis=1, keepdims=True)
        e = np.exp(scores)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
