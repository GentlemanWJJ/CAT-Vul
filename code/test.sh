#!/bin/bash

ARGS=(
    # ---------- 输出与预训练模型 ----------
    --output_dir=./saved_models                    # checkpoint 所在目录
    --model_name=bigvul8035                        # 要加载的 checkpoint 文件名（新训练的形如 0.8032.bin）
    --tokenizer_name=microsoft/graphcodebert-base  # 分词器
    --model_name_or_path=microsoft/graphcodebert-base  # 预训练模型

    # ---------- 数据 ----------
    --train_data_file=../data/devign/train.json      # 测试模式下不生效
    --eval_data_file=../data/devign/val.json      # 测试模式下不生效
    --test_data_file=../data/devign/test.json      # 测试数据
    --data_type=vul                                # 与 train.sh 一致：cwe=44 类；vul=二分类

    # ---------- 运行设备 ----------
    --device cuda:0                                # GPU 编号或 cpu

    # ---------- 模块开关（测试时仅 use_dpcnn 影响推理结构） ----------
    --use_adversarial False
    --use_contrastive False
    --use_hierarchical False
    --use_pgd False
    --use_dpcnn True
    --use_logit_adjustment False
    --use_focal_loss False

    # ---------- 超参数 ----------
    --learning_rate 5e-5
    --epochs 50
    --early_stopping_patience 10
    --block_size 512
    --train_batch_size 32
    --eval_batch_size 32
    --do_test                                      
    --seed 123456
)

python main.py "${ARGS[@]}" 2>&1 | tee test.log
