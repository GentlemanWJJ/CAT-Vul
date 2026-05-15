import json
import os
from pathlib import Path
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import numpy as np
from .cwe_map import get_cwe_description


def save_results(results: list, output_dir: str, filename: str = None):
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"classification_results_{timestamp}.json"
    
    output_path = Path(output_dir) / filename
    
    output_data = []
    for item in results:
        output_data.append({
            'code': item['original_data']['func'],
            'true_label': item['true_label'],
            'predicted_label': item['predicted_label'],
            'cwe_info': item['original_data'].get('cwe', 'Unknown'),
            'vul_status': item['original_data'].get('vul', 'Unknown')
        })
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"Results saved to: {output_path}")
    return output_path


def evaluate_classification(results: list, classes: list):
    true_labels = [item['true_label'] for item in results]
    predicted_labels = [item['predicted_label'] for item in results]
    
    valid_indices = []
    for i, pred in enumerate(predicted_labels):
        if pred is not None and pred in classes:
            valid_indices.append(i)
    
    if len(valid_indices) == 0:
        print("No valid predictions found!")
        return None
    
    true_labels_valid = [true_labels[i] for i in valid_indices]
    predicted_labels_valid = [predicted_labels[i] for i in valid_indices]
    
    accuracy = accuracy_score(true_labels_valid, predicted_labels_valid)
    f1_micro = f1_score(true_labels_valid, predicted_labels_valid, average='micro', labels=classes, zero_division=0)
    f1_macro = f1_score(true_labels_valid, predicted_labels_valid, average='macro', labels=classes, zero_division=0)
    f1_weighted = f1_score(true_labels_valid, predicted_labels_valid, average='weighted', labels=classes, zero_division=0)
    
    print(f"\n{'='*60}")
    print("分类结果统计")
    print(f"{'='*60}")
    print(f"总样本数：{len(results)}")
    print(f"有效预测样本数：{len(valid_indices)}")
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"F1 分数 (Micro): {f1_micro:.4f}")
    print(f"F1 分数 (Macro): {f1_macro:.4f}")
    print(f"F1 分数 (Weighted): {f1_weighted:.4f}")
    
    print("\nClassification Report:")
    report = classification_report(true_labels_valid, predicted_labels_valid, labels=classes, zero_division=0)
    print(report)
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(true_labels_valid, predicted_labels_valid, labels=classes)
    print(cm)
    
    return {
        'accuracy': accuracy,
        'f1_micro': f1_micro,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'valid_samples': len(valid_indices),
        'total_samples': len(results),
        'classification_report': report,
        'confusion_matrix': cm.tolist()
    }


def evaluate_vul_classification(results: list) -> dict:
    true_labels = [item['true_label'] for item in results]
    predicted_labels = [item['predicted_label'] for item in results]

    valid_indices = []
    for i, pred in enumerate(predicted_labels):
        if pred is not None and pred in ["vulnerable", "not_vulnerable"]:
            valid_indices.append(i)

    if len(valid_indices) == 0:
        print("No valid predictions found!")
        return None

    true_valid = [true_labels[i] for i in valid_indices]
    pred_valid = [predicted_labels[i] for i in valid_indices]

    y_true_binary = [1 if t == "vulnerable" else 0 for t in true_valid]
    y_pred_binary = [1 if p == "vulnerable" else 0 for p in pred_valid]

    accuracy = accuracy_score(y_true_binary, y_pred_binary)
    precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
    recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
    f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1]).ravel()

    print(f"\n{'='*60}")
    print("漏洞检测二分类结果")
    print(f"{'='*60}")
    print(f"总样本数：{len(results)}")
    print(f"有效预测样本数：{len(valid_indices)}")
    print(f"\n混淆矩阵：")
    print(f"  TN(真负例)：{tn}  FP(假正例)：{fp}")
    print(f"  FN(假负例)：{fn}  TP(真正例)：{tp}")
    print(f"\n评估指标：")
    print(f"  准确率 (Accuracy):  {accuracy:.4f}")
    print(f"  精确率 (Precision): {precision:.4f}")
    print(f"  召回率 (Recall):    {recall:.4f}")
    print(f"  F1 分数 (F1-Score): {f1:.4f}")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
        'valid_samples': len(valid_indices),
        'total_samples': len(results)
    }


def save_vul_results(results: list, output_dir: str, filename: str = None):
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"vul_detection_results_{timestamp}.json"

    output_path = Path(output_dir) / filename

    output_data = []
    for item in results:
        output_data.append({
            'code': item['original_data']['func'],
            'true_label': item['true_label'],
            'predicted_label': item['predicted_label'],
            'vul_status': item['original_data'].get('vul', 'Unknown'),
            'cwe_info': item['original_data'].get('cwe', 'Unknown'),
            'is_correct': item['true_label'] == item['predicted_label']
        })

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存至：{output_path}")
    return output_path


def analyze_results(results: list, classes: list, output_dir: str):
    from sklearn.metrics import precision_recall_fscore_support
    
    true_labels = [item['true_label'] for item in results]
    predicted_labels = [item['predicted_label'] for item in results]
    
    valid_indices = []
    for i, pred in enumerate(predicted_labels):
        if pred is not None and pred in classes:
            valid_indices.append(i)
    
    if len(valid_indices) == 0:
        print("No valid predictions for detailed analysis!")
        return None
    
    true_labels_valid = [true_labels[i] for i in valid_indices]
    predicted_labels_valid = [predicted_labels[i] for i in valid_indices]
    
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels_valid, 
        predicted_labels_valid, 
        labels=classes,
        zero_division=0
    )
    f1_weighted = f1_score(true_labels_valid, predicted_labels_valid, average='weighted', zero_division=0)
    correct_count = sum(1 for i in range(len(true_labels_valid)) if true_labels_valid[i] == predicted_labels_valid[i])
    accuracy_value = accuracy_score(true_labels_valid, predicted_labels_valid)

    stats = {
        'total': len(results),
        'successful_predictions': len(valid_indices),
        'correct_predictions': correct_count,
        'failed_predictions': len(valid_indices) - correct_count,
        'accuracy': float(accuracy_value),
        'f1_weighted': float(f1_weighted),
        'by_class': {}
    }

    
    for i, cls in enumerate(classes):
        stats['by_class'][cls] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1_score': float(f1[i]),
            'support': int(support[i]),
            'description': get_cwe_description(cls) if cls in [c for c in classes] else "Unknown"
        }
    
    stats['per_class_accuracy'] = {}
    for cls in classes:
        cls_indices = [i for i in range(len(true_labels_valid)) if true_labels_valid[i] == cls]
        if len(cls_indices) > 0:
            correct = sum(1 for i in cls_indices if predicted_labels_valid[i] == cls)
            stats['per_class_accuracy'][cls] = correct / len(cls_indices)
        else:
            stats['per_class_accuracy'][cls] = 0.0
    
    stats_path = Path(output_dir) / f"analysis_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print("各类别详细性能指标")
    print(f"{'='*60}")
    print(f"{'CWE 类型':<12} {'精确率':<10} {'召回率':<10} {'F1 分数':<10} {'样本数':<8} {'准确率':<10}")
    print(f"{'-'*60}")
    for cls in classes:
        if cls in stats['by_class']:
            class_stats = stats['by_class'][cls]
            if class_stats['support'] > 0:
                acc = stats['per_class_accuracy'][cls]
                print(f"{cls:<12} {class_stats['precision']:<10.4f} {class_stats['recall']:<10.4f} "
                      f"{class_stats['f1_score']:<10.4f} {class_stats['support']:<8} {acc:<10.4f}")
    
    print(f"\nAnalysis statistics saved to: {stats_path}")
    return stats
