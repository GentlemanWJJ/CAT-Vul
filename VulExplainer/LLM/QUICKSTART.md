# 漏洞代码多分类任务 - 快速开始

## 项目概述

本项目使用大语言模型 (LLM) 对漏洞代码进行**44 种 CWE 类型**的多分类任务，并提供详细的性能评估指标。

## 支持的 CWE 类型

项目支持以下 44 种 CWE 漏洞类型的分类：

| CWE 编号 | 描述 | 类别 |
|---------|------|------|
| CWE-77 | Command Injection | class |
| CWE-20 | Improper Input Validation | pillar |
| CWE-682 | Incorrect Calculation | pillar |
| CWE-78 | OS Command Injection | base |
| CWE-362 | Race Condition | class |
| CWE-754 | Improper Check for Unusual Conditions | class |
| CWE-476 | NULL Pointer Dereference | base |
| CWE-287 | Improper Authentication | class |
| CWE-269 | Improper Privilege Management | class |
| CWE-59 | Link Following | base |
| CWE-18 | Improper Sanitization of Filename | category |
| CWE-264 | Improper Access Control | category |
| CWE-416 | Use After Free | variant |
| CWE-79 | Cross-site Scripting | base |
| CWE-617 | Reachable Assertion | base |
| CWE-399 | Resource Exhaustion | deprecated |
| CWE-125 | Out-of-bounds Read | base |
| CWE-22 | Path Traversal | base |
| CWE-285 | Improper Authorization | class |
| CWE-404 | Improper Resource Shutdown | class |
| CWE-189 | Numeric Errors | category |
| CWE-369 | Divide By Zero | base |
| CWE-674 | Uncontrolled Recursion | class |
| CWE-190 | Integer Overflow | base |
| CWE-415 | Double Free | variant |
| CWE-835 | Infinite Loop | base |
| CWE-17 | Improper Handling of Multiple Inputs | category |
| CWE-134 | Format String Injection | base |
| CWE-19 | Improper Input Handling | category |
| CWE-254 | Security Features Bypass | category |
| CWE-704 | Incorrect Type Conversion | class |
| CWE-732 | Incorrect Permission Assignment | base |
| CWE-400 | Resource Exhaustion | base |
| CWE-311 | Missing Encryption | base |
| CWE-94 | Code Injection | base |
| CWE-200 | Information Exposure | base |
| CWE-388 | Improper Exception Handling | deprecated |
| CWE-772 | Missing Resource Release | variant |
| CWE-834 | Excessive Iteration | variant |
| CWE-119 | Memory Buffer Overflow | class |
| CWE-787 | Out-of-bounds Write | base |
| CWE-284 | Improper Access Control | deprecated |
| CWE-310 | Cryptographic Issues | category |
| CWE-358 | Certificate Validation Issues | variant |

## 安装依赖

```bash
cd /home/wjj/projects/VulExplainer/VulExplainer/LLM
pip install -r requirements.txt
```

## 配置

### 方式 1：环境变量（推荐）

```bash
export OPENAI_API_KEY='your-api-key-here'
export OPENAI_BASE_URL='https://dashscope.aliyuncs.com/compatible-mode/v1'
```

### 方式 2：直接修改 config.py

编辑 `config.py` 文件中的 `LLM_CONFIG` 部分：

```python
LLM_CONFIG = {
    "model_name": "deepseek-v3.2",
    "api_key": "your-api-key-here",
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
}
```

## 运行

### 方式 1：使用运行脚本（推荐）

```bash
python run_classification.py
```

### 方式 2：使用主程序

```bash
python main.py
```

## 输出结果

程序会在 `output/` 目录下生成以下文件：

1. **classification_results_*.json**: 详细分类结果
   - 原始代码
   - 真实标签
   - 预测标签
   - CWE 信息

2. **analysis_stats_*.json**: 详细统计分析
   - 总体统计（总数、正确数、错误数）
   - 各类别性能指标（精确率、召回率、F1 分数）
   - 各类别准确率

## 评估指标

程序会输出以下评估指标：

### 总体指标
- **准确率 (Accuracy)**: 正确预测的样本比例
- **F1 分数 (Micro)**: 微平均 F1 分数
- **F1 分数 (Macro)**: 宏平均 F1 分数
- **F1 分数 (Weighted)**: 加权平均 F1 分数

### 各类别指标
对于每种 CWE 类型，都会输出：
- **精确率 (Precision)**: 预测为该类的样本中有多少是真正的该类
- **召回率 (Recall)**: 真正的该类样本中有多少被正确预测
- **F1 分数**: 精确率和召回率的调和平均
- **样本数**: 该类别的样本数量
- **准确率**: 该类别的预测准确率

## 配置参数

在 `config.py` 中可以调整以下参数：

```python
# 批处理大小（每次处理的样本数）
BATCH_SIZE = 10

# 最大样本数（-1 表示处理全部样本）
MAX_SAMPLES = 100

# 模型参数
LLM_CONFIG = {
    "model_name": "deepseek-v3.2",  # 模型名称
    "temperature": 0.1,              # 温度参数（越低越确定）
    "max_tokens": 500,               # 最大输出 token 数
}
```

## 示例输出

```
================================================================================
                    分类结果统计
================================================================================
总样本数：100
有效预测样本数：98
准确率 (Accuracy): 0.8571
F1 分数 (Micro): 0.8532
F1 分数 (Macro): 0.7845
F1 分数 (Weighted): 0.8421

====================================================================
各类别详细性能指标
====================================================================
CWE 类型      精确率      召回率      F1 分数     样本数   准确率     
------------------------------------------------------------
CWE-119      0.8500     0.8947     0.8718     19       0.8947     
CWE-264      0.9000     0.8182     0.8571     11       0.8182     
...
```

## 注意事项

1. **API 配额**: 确保有足够的 API 调用配额
2. **批处理**: 大批量处理时建议减小 BATCH_SIZE 以避免超时
3. **网络**: 确保网络连接稳定
4. **结果保存**: 所有结果都会自动保存到 output 目录

## 故障排除

### 问题：API Key 错误
- 检查 OPENAI_API_KEY 环境变量是否正确设置
- 确认 API Key 格式正确且未过期

### 问题：网络连接超时
- 检查网络连接
- 尝试减小 BATCH_SIZE
- 检查 API 端点是否正确

### 问题：分类准确率低
- 增加 temperature 参数尝试不同的输出
- 检查代码数据质量
- 考虑使用更强大的模型
