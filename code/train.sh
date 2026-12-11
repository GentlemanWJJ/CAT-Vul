#!/bin/bash
# ============================================================
# VulExplainer 训练脚本
# 用法：在 code/ 目录下执行  bash train.sh
# 任务：Big-Vul CWE 细粒度分类（44 类）
# 日志：train.log；checkpoint：saved_models/<验证集F1四位小数>.bin（如 0.8032.bin）
# ============================================================

ARGS=(
    # ---------- 输出与预训练模型 ----------
    --output_dir=./saved_models                    # checkpoint 输出目录
    --model_name=model.bin                         # 断点续训时加载的 checkpoint 文件名
    --tokenizer_name=microsoft/graphcodebert-base  # 分词器
    --model_name_or_path=microsoft/graphcodebert-base  # 预训练模型

    # ---------- 数据 ----------
    --train_data_file=../data/devign/train.json      # 训练数据
    --eval_data_file=../data/devign/val.json      # 验证数据（早停与最优 checkpoint 选择）
    --test_data_file=../data/devign/test.json      # 测试数据
    --data_type=vul                                # cwe=多分类；vul=二分类

    # ---------- 运行设备 ----------
    --device cuda:0                                # GPU 编号或 cpu

    # ---------- 模块开关（True/False） ----------
    --use_adversarial False                         # 对抗训练
    --use_contrastive False                         # InfoNCE 对比学习
    --use_hierarchical False                        # CWE 层次分类辅助损失
    --use_pgd False                                 # True=PGD，False=FGSM
    --use_dpcnn True                               # DPCNN 特征 + 门控融合
    --use_logit_adjustment False                    # 长尾 logit adjustment
    --use_focal_loss False                          # Focal Loss（仅细粒度分类）

    # ---------- 训练超参数 ----------
    --learning_rate 5e-5                           # 学习率
    --epochs 20                                    # 最大训练轮数
    --early_stopping_patience 10                   # 早停次数
    --block_size 512                               # 输入最大长度
    --train_batch_size 32                          # 训练批大小
    --eval_batch_size 32                           # 评估批大小
    --do_train                                     # 执行训练
    --seed 123456                                  # 随机种子
)

python main.py "${ARGS[@]}" 2>&1 | tee train.log
