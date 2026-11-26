# 🌳 决策树与随机森林综合对比实验 (ML-Tree-Comparison)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Algorithm-ID3%20%7C%20CART-orange?style=flat-square" alt="Algorithm">
  <img src="https://img.shields.io/badge/Dependency-scikit--learn-green?style=flat-square" alt="Dependency">
</p>

## 📖 项目简介
本项目**拒绝直接调用 `sklearn` 的黑盒 API**，而是从零开始独立实现了经典的决策树算法。在 Iris、Digits、Wine、Diabetes 四个基准数据集上，与逻辑回归、感知机进行了全面的性能对比，并深入探讨了回归树的剪枝优化策略。

## ✨ 核心实现
- **手写 ID3 分类树**：基于信息增益（Information Gain），支持连续值特征二分法处理。
- **手写 CART 树**：支持分类树（基尼系数）与回归树（平方误差最小化）。
- **多模型对比**：在多个数据集上，对比本模型与逻辑回归、感知机的 `Precision`, `Recall`, `F1`, `AUC` 指标。
- **剪枝优化**：针对回归任务，实现了代价复杂度剪枝（Cost-Complexity Pruning），对比预剪枝与后剪枝对 MSE 的影响。
- **可视化**：基于 `graphviz` 生成决策树拓扑结构。

## 🚀 快速开始

1. **安装依赖**：
\`\`\`bash
pip install -r requirements.txt
\`\`\`

2. **安装 Graphviz 系统软件**：
*由于可视化依赖 Graphviz 引擎，请先在本地安装系统软件：[Graphviz Download](https://graphviz.org/download/)*

3. **一键运行全部实验**：
\`\`\`bash
python run_all.py
\`\`\`

## 📊 结果展示
- 分类对比表格与回归剪枝前后的 MSE 对比，见终端输出。
- 决策树结构图已自动保存至 `results/figures/` 目录。

## 🛠️ 技术栈
`Python` | `NumPy` | `scikit-learn` | `Matplotlib` | `Graphviz`
