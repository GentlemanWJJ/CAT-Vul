# CAT-Vul

基于对抗训练和对比学习的混合架构代码漏洞检测与分类方法。

## 环境

```bash
# 方式一：pip（Python 3.10）
pip install -r requirements.txt

# 方式二：conda
conda env create -f environment.yml
```

优先方式一，不行再方式二

## 数据

将数据放在 `data/<数据集>/{train,val,test}.json`，每条记录格式：

```json
{"func": "源码", "cwe": "CWE-119", "vul": "0"}
```

- `--data_type cwe`： CWE 多分类；`--data_type vul`：检测二分类
- vul数据集：devign、reveal、bigvul
- cwe数据集：bigvul、diversevul、megavul
- 原始数据处理：各数据集目录下的 `dataset_process.py` 与 `dataset_split.py`

## 训练

```bash
cd code
bash train.sh
```

## 测试

```bash
cd code
bash test.sh
```

训练按验证集 F1保存为 `saved_models/<F1>.bin`

测试前将 `test.sh` 中的 `--model_name` 改为模型名。
