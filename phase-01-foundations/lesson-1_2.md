_Forward Deployed Engineer · Phase 1 · Step 1_

  # 1.2 Step 1: AI & Machine Learning Essentials (19 Core Lessons)

  > Build rock-solid ML intuition before diving into Transformers: Feature Engineering, One-Hot Encoding, Splits, Bias-Variance, Batches, Precision/Recall, Neural Nets, Softmax, Logits, Gradient Descent & RL.

  

  
  

## 01 Learning Objectives

- Prevent data leakage using strict train/validation/test separation and diagnose overfitting vs underfitting via the Bias-Variance tradeoff.
- Evaluate classifiers using Confusion Matrices and Precision vs Recall aligned with real enterprise asymmetric costs.
- Compute Logits, ReLU/Sigmoid/Tanh activations, Softmax probabilities, Gradient Descent parameter updates, and RL reward loops in pure NumPy.

## 02 Classical ML Plumbing Every AI Engineer Needs

Even in LLM-first projects, customer routing classifiers, churn predictors, and retrieval rerankers depend on crisp classical ML discipline:

| Concept | Engineering Definition | Common Production Bug |
| --- | --- | --- |
| Feature Engineering & One-Hot | Transforming raw timestamps, ratios & categorical enums into sparse binary or numeric features | Fitting scalers/encoders on the entire dataset before splitting leaks test statistics |
| Train / Val / Test Split | Isolating training optimization, hyperparameter tuning (val), and untouched release evaluation (test) | Tuning prompt/LoRA thresholds directly on test set destroys generalization estimates |
| Bias-Variance Tradeoff | Underfitting simple hypotheses (high bias) vs memorizing noisy training quirks (high variance) | Confusing noisy labels for model capacity limits |
| Epoch, Batch Size & Iteration | 1 pass over all rows (Epoch), gradient step slice (Batch), 1 weight update (Iteration) | Oversized batches OOM VRAM; tiny batches yield noisy gradient directions |
| Confusion Matrix, Precision & Recall | FP vs FN tradeoffs: Precision = TP/(TP+FP), Recall = TP/(TP+FN) | Optimizing raw accuracy on 99:1 imbalanced fraud or security datasets |

## 03 Neural Networks, Activations, Logits, Softmax & Gradient Descent

A neural layer computes a linear affinity vector (**Logits** `z = Wx + b`) followed by a non-linear activation (**ReLU** for deep hidden layers, **Sigmoid/Tanh** for gating) and **Softmax** on the output head to produce normalized class probabilities summing to 1.0:

```python
import numpy as np

def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    exps = np.exp(scaled - np.max(scaled))
    return exps / np.sum(exps)

def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

```

**Gradient Descent & Reinforcement Learning:** Supervised learning nudges parameters opposite differentiable loss gradients; **Reinforcement Learning (RL)** optimizes delayed non-differentiable rewards across trajectories—powering both classical control and modern LLM RLHF/GRPO reasoning alignment.

## 04 Hands-On Lab (`phase-01-foundations/step-01-ai-ml-essentials/`)

Write `step01_ml_essentials_lab.py` verifying leakage-free train/val/test feature one-hot encoding, confusion-matrix Precision/Recall alerting for an imbalanced guardrail classifier, numerical stability of `softmax()` on large logits, and 2D gradient descent convergence.

## 05 Key Takeaways

- Always isolate validation and test sets before computing encoders, normalization, or threshold rules.
- Precision vs Recall drives real SLA trade-offs (false blocks frustrate users; missed detections cause security incidents).
- Logits, Softmax, Gradient Descent, and RL form the exact mathematical substrate inside every modern LLM.

## 06 Included GitHub Lesson Pages & Videos (19)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [What is Machine Learning?](https://outcomeschool.com/blog/machine-learning) | Lesson Article |
| 02 | [Supervised vs Unsupervised Learning](https://outcomeschool.com/blog/supervised-vs-unsupervised-learning) | Lesson Article |
| 03 | [What is Feature Engineering in Machine Learning?](https://outcomeschool.com/blog/feature-engineering) | Lesson Article |
| 04 | [Feature Engineering in Machine Learning](https://www.youtube.com/watch?v=QLlywrWuXag) | YouTube Video |
| 05 | [What is One-hot Encoding in Machine Learning?](https://outcomeschool.com/blog/one-hot-encoding) | Lesson Article |
| 06 | [One-hot Encoding in Machine Learning](https://www.youtube.com/watch?v=6AmedU5i9go) | YouTube Video |
| 07 | [Why do we split data into train, validation, and test sets?](https://outcomeschool.com/blog/train-validation-test-split) | Lesson Article |
| 08 | [How does the Bias-Variance Tradeoff work?](https://outcomeschool.com/blog/bias-variance-tradeoff) | Lesson Article |
| 09 | [What are Epoch, Batch, Batch Size, and Iteration in Machine Learning?](https://outcomeschool.com/blog/epoch-batch-and-iteration) | Lesson Article |
| 10 | [Epoch, Batch, Batch Size, Iteration](https://www.youtube.com/watch?v=NFLlXE-6vno) | YouTube Video |
| 11 | [How does a confusion matrix work?](https://outcomeschool.com/blog/confusion-matrix) | Lesson Article |
| 12 | [Precision vs Recall](https://outcomeschool.com/blog/precision-vs-recall) | Lesson Article |
| 13 | [What is a Neural Network and How Does It Work?](https://outcomeschool.com/blog/neural-network) | Lesson Article |
| 14 | [What are Activation Functions in Neural Networks? Sigmoid, Tanh, ReLU, and Softmax Explained](https://outcomeschool.com/blog/activation-functions) | Lesson Article |
| 15 | [What is the Softmax Function and How Does It Work?](https://outcomeschool.com/blog/softmax-function) | Lesson Article |
| 16 | [Softmax Activation Function in Machine Learning](https://www.youtube.com/watch?v=2Zx6x01WwWM) | YouTube Video |
| 17 | [What are Logits in Machine Learning?](https://outcomeschool.com/blog/logits-in-machine-learning) | Lesson Article |
| 18 | [How Does Gradient Descent Work?](https://outcomeschool.com/blog/math-behind-gradient-descent) | Lesson Article |
| 19 | [What is Reinforcement Learning?](https://outcomeschool.com/blog/reinforcement-learning) | Lesson Article |
