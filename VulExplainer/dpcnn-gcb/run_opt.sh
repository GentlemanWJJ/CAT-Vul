#!/bin/bash

# 运行参数优化脚本
python hyperparameter_optimization.py \
    --train_data_file="../../data/bigvul/train.json" \
    --eval_data_file="../../data/bigvul/val.json" \
    --test_data_file="../../data/bigvul/test.json" \
    --output_dir="./output" \
    --model_name_or_path="microsoft/codebert-base" \
    --tokenizer_name="microsoft/codebert-base" \
    --do_train \
    --do_eval \
    --epochs=20 \
    --train_batch_size=128 \
    --eval_batch_size=128 \
    --learning_rate=2e-3 \
    --data_type="cwe" \
    --block_size=512 \
    --early_stopping_patience=5 \
    --device="cuda:0"
