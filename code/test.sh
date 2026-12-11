#!/bin/bash
# ============================================================
# VulExplainer 测试脚本（除 --model_name 指定 checkpoint 外，参数与 train.sh 一致）
# 用法：在 code/ 目录下执行  bash test.sh
# 说明：加载 saved_models/ 下指定的 checkpoint，在测试集上评估
# 日志：test.log
# ============================================================

ARGS=(
    # ---------- 输出与预训练模型 ----------
    --output_dir=./saved_models                    # checkpoint 所在目录
    --model_name=bigvul8035                        # 要加载的 checkpoint 文件名（新训练的形如 0.8032.bin）
    --tokenizer_name=microsoft/graphcodebert-base  # 分词器
    --model_name_or_path=microsoft/graphcodebert-base  # 预训练模型

    # ---------- 数据 ----------
    --train_data_file=../data/bigvul/val.json      # 测试模式下不生效
    --eval_data_file=../data/bigvul/test.json      # 测试模式下不生效
    --test_data_file=../data/bigvul/test.json      # 测试数据
    --data_type=cwe                                # 与 train.sh 一致：cwe=44 类；vul=二分类

    # ---------- 运行设备 ----------
    --device cuda:0                                # GPU 编号或 cpu

    # ---------- 模块开关（测试时仅 use_dpcnn 影响推理结构） ----------
    --use_adversarial True
    --use_contrastive True
    --use_hierarchical True
    --use_pgd True
    --use_dpcnn True
    --use_logit_adjustment True
    --use_focal_loss True

    # ---------- 超参数 ----------
    --learning_rate 5e-5
    --epochs 20
    --early_stopping_patience 10
    --block_size 512
    --train_batch_size 32
    --eval_batch_size 32
    --do_test                                      # 执行测试（不训练）
    --seed 123456
)

python main.py "${ARGS[@]}" 2>&1 | tee test.log
