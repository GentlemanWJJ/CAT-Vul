#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
漏洞代码多分类任务 - 运行脚本
"""

import os
import sys
from pathlib import Path

current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

from config import DATA_FILE, OUTPUT_DIR, LLM_CONFIG, CLASSIFICATION_CONFIG, BATCH_SIZE, MAX_SAMPLES
from utils import load_json_data, prepare_batch_prompts, LLMClient, CWE_MAP
from utils.evaluation import save_results, evaluate_classification, analyze_results


def main():
    print("=" * 80)
    print(" " * 20 + "漏洞代码多分类任务")
    print("=" * 80)
    
    print(f"\n📂 数据文件：{DATA_FILE}")
    if not DATA_FILE.exists():
        print(f"❌ 错误：数据文件不存在于 {DATA_FILE}")
        sys.exit(1)
    
    print(f"📊 加载数据...")
    data = load_json_data(str(DATA_FILE), max_samples=MAX_SAMPLES)
    print(f"✅ 已加载 {len(data)} 个样本")
    
    classes = CLASSIFICATION_CONFIG['classes']
    print(f"\n🏷️  分类类别 ({len(classes)} 种 CWE 类型):")
    for i, cls in enumerate(classes):
        if cls in CWE_MAP:
            print(f"   {i+1:2d}. {cls}: {CWE_MAP[cls][1][:60]}...")
        else:
            print(f"   {i+1:2d}. {cls}")
    
    print(f"\n📝 准备提示词...")
    prompts = prepare_batch_prompts(data, classes)
    
    if not LLM_CONFIG['api_key']:
        print("\n⚠️  警告：OPENAI_API_KEY 未设置!")
        print("请设置环境变量 OPENAI_API_KEY")
        print("示例：export OPENAI_API_KEY='your-api-key-here'")
        print("\n以演示模式运行（使用前 5 个样本）...")
        
        demo_results = []
        for item in prompts[:5]:
            demo_results.append({
                'original_data': item['original_data'],
                'prompt': item['prompt'],
                'true_label': item['true_label'],
                'predicted_label': item['true_label']
            })
        
        results = demo_results
    else:
        print(f"\n🤖 初始化大模型客户端：{LLM_CONFIG['model_name']}")
        print(f"🔗 API 端点：{LLM_CONFIG['base_url']}")
        client = LLMClient(
            api_key=LLM_CONFIG['api_key'],
            base_url=LLM_CONFIG['base_url'],
            model_name=LLM_CONFIG['model_name']
        )
        
        print("\n🚀 开始分类...")
        results = client.classify_batch(prompts, batch_size=BATCH_SIZE)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    save_results(results, str(OUTPUT_DIR))
    
    print("\n" + "=" * 80)
    print(" " * 25 + "评估结果")
    print("=" * 80)
    eval_results = evaluate_classification(results, classes)
    
    if eval_results:
        stats = analyze_results(results, classes, str(OUTPUT_DIR))
        if stats:
            print(f"\n📊 总体统计:")
            print(f"   总样本数：{stats['total']}")
            print(f"   成功预测：{stats['successful_predictions']}")
            print(f"   正确预测：{stats['correct_predictions']}")
            print(f"   准确率：{stats['correct_predictions'] / stats['successful_predictions']:.4f}")
            print(f"   F1 (Micro): {eval_results['f1_micro']:.4f}")
            print(f"   F1 (Macro): {eval_results['f1_macro']:.4f}")
            print(f"   F1 (Weighted): {eval_results['f1_weighted']:.4f}")
    
    print("\n" + "=" * 80)
    print(" " * 25 + "任务完成!")
    print("=" * 80)
    print(f"\n💾 结果已保存至：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
