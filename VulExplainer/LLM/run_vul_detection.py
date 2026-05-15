#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
漏洞代码二分类任务 - 检测代码是否含有漏洞
"""

import os
import sys
from pathlib import Path

current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

from config import DATA_FILE, OUTPUT_DIR, LLM_CONFIG, BATCH_SIZE, MAX_SAMPLES
from utils import load_json_data, prepare_vul_prompts, LLMClient
from utils.evaluation import evaluate_vul_classification, save_vul_results


def main():
    print("=" * 80)
    print(" " * 20 + "漏洞代码二分类检测任务")
    print("=" * 80)

    print(f"\n📂 数据文件：{DATA_FILE}")
    if not DATA_FILE.exists():
        print(f"❌ 错误：数据文件不存在于 {DATA_FILE}")
        sys.exit(1)

    print(f"📊 加载数据...")
    data = load_json_data(str(DATA_FILE), max_samples=MAX_SAMPLES)
    print(f"✅ 已加载 {len(data)} 个样本")

    vulnerable_count = sum(1 for item in data if str(item.get('vul', 0)) == '1')
    not_vulnerable_count = len(data) - vulnerable_count
    print(f"\n📊 数据集分布：")
    print(f"   含漏洞 (vulnerable)：{vulnerable_count} ({vulnerable_count/len(data)*100:.1f}%)")
    print(f"   无漏洞 (not_vulnerable)：{not_vulnerable_count} ({not_vulnerable_count/len(data)*100:.1f}%)")

    if vulnerable_count == 0 or not_vulnerable_count == 0:
        print("\n⚠️  警告：数据集仅包含单一类别，可能影响模型评估效果")

    print(f"\n📝 准备提示词...")
    prompts = prepare_vul_prompts(data)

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

        print("\n🚀 开始漏洞检测...")
        results = client.classify_batch(prompts, batch_size=BATCH_SIZE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_vul_results(results, str(OUTPUT_DIR))

    print("\n" + "=" * 80)
    print(" " * 25 + "评估结果")
    print("=" * 80)
    eval_results = evaluate_vul_classification(results)

    if eval_results:
        print(f"\n📊 总体统计：")
        print(f"   总样本数：{eval_results['total_samples']}")
        print(f"   有效预测：{eval_results['valid_samples']}")
        print(f"   准确率 (Accuracy):  {eval_results['accuracy']:.4f}")
        print(f"   精确率 (Precision): {eval_results['precision']:.4f}")
        print(f"   召回率 (Recall):    {eval_results['recall']:.4f}")
        print(f"   F1 分数:           {eval_results['f1']:.4f}")

    print("\n" + "=" * 80)
    print(" " * 25 + "任务完成!")
    print("=" * 80)
    print(f"\n💾 结果已保存至：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()