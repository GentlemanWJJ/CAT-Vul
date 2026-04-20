# 漏洞代码多分类项目

本项目使用大语言模型 (LLM) 对漏洞代码进行多分类任务。

## 项目结构

```
LLM/
├── config.py              # 配置文件
├── main.py                # 主程序入口
├── requirements.txt       # 依赖包
├── utils/
│   ├── __init__.py
│   ├── data_loader.py     # 数据加载和预处理
│   ├── llm_client.py      # 大模型调用客户端
│   └── evaluation.py      # 评估和分析模块
└── output/                # 输出结果目录
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 配置

### 1. 设置 API Key

在运行之前，需要设置 OpenAI API Key：

```bash
export OPENAI_API_KEY='your-api-key-here'
```

如果需要自定义 API 端点，还可以设置：

```bash
export OPENAI_BASE_URL='https://your-custom-api.com/v1'
```

### 2. 修改配置

编辑 `config.py` 文件来调整以下参数：

- `LLM_CONFIG`: 模型名称、温度、最大 token 数等
- `CLASSIFICATION_CONFIG`: 分类类别列表
- `BATCH_SIZE`: 批处理大小
- `MAX_SAMPLES`: 最大样本数（-1 表示全部）

## 运行

```bash
python main.py
```

## 输出

程序会在 `output/` 目录下生成以下文件：

1. `classification_results_*.json`: 分类结果，包含原始代码、真实标签、预测标签
2. `analysis_stats_*.json`: 统计分析结果

## 数据格式

输入数据应为 JSON 格式，每个样本包含：

```json
{
  "func": "代码内容",
  "cwe": "CWE 编号",
  "vul": "是否漏洞 (0 或 1)"
}
```

## 支持的 CWE 类别

当前支持的漏洞类别包括：
- CWE-119: 缓冲区溢出
- CWE-264: 权限问题
- CWE-399: 资源管理问题
- CWE-476: 空指针解引用
- CWE-362: 竞态条件
- CWE-200: 信息泄露
- CWE-416: 释放后使用
- CWE-772: 资源释放前丢失引用
- CWE-284: 权限管理不当
- CWE-79: 跨站脚本
- CWE-415: 双重释放
- CWE-20: 不当输入验证

## 注意事项

1. 确保有足够的 API 配额
2. 大批量处理时建议减小 BATCH_SIZE
3. 结果会自动保存到 output 目录
