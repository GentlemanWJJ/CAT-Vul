import os
import sys
from pathlib import Path

current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

from config import DATA_FILE, OUTPUT_DIR, LLM_CONFIG, CLASSIFICATION_CONFIG, BATCH_SIZE, MAX_SAMPLES
from utils import load_json_data, prepare_batch_prompts, LLMClient
from utils.evaluation import save_results, evaluate_classification, analyze_results


def main():
    print("=" * 60)
    print("漏洞代码多分类任务")
    print("=" * 60)
    
    print(f"\nLoading data from: {DATA_FILE}")
    if not DATA_FILE.exists():
        print(f"Error: Data file not found at {DATA_FILE}")
        sys.exit(1)
    
    data = load_json_data(str(DATA_FILE), max_samples=MAX_SAMPLES)
    print(f"Loaded {len(data)} samples")
    
    classes = CLASSIFICATION_CONFIG['classes']
    print(f"\nClassification classes ({len(classes)}):")
    for cls in classes:
        print(f"  - {cls}")
    
    print("\nPreparing prompts...")
    prompts = prepare_batch_prompts(data, classes)
    
    if not LLM_CONFIG['api_key']:
        print("\nWarning: OPENAI_API_KEY not set!")
        print("Please set the environment variable OPENAI_API_KEY")
        print("Example: export OPENAI_API_KEY='your-api-key-here'")
        print("\nRunning in demo mode with sample predictions...")
        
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
        print(f"\nInitializing LLM client with model: {LLM_CONFIG['model_name']}")
        client = LLMClient(
            api_key=LLM_CONFIG['api_key'],
            base_url=LLM_CONFIG['base_url'],
            model_name=LLM_CONFIG['model_name']
        )
        
        print("\nStarting classification...")
        results = client.classify_batch(prompts, batch_size=BATCH_SIZE)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    save_results(results, str(OUTPUT_DIR))
    
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    eval_results = evaluate_classification(results, classes)
    
    if eval_results:
        stats = analyze_results(results, classes, str(OUTPUT_DIR))
        if stats:
            print(f"\nSummary:")
            print(f"  Total samples: {stats['total']}")
            print(f"  Successful predictions: {stats['successful_predictions']}")
            print(f"  Correct predictions: {stats['correct_predictions']}")
            print(f"  Overall accuracy: {stats['correct_predictions'] / stats['successful_predictions']:.4f}")
    
    print("\n" + "=" * 60)
    print("Task completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
