import json
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm
from .cwe_map import CWE_MAP, get_cwe_description


def load_json_data(file_path: str, max_samples: int = -1) -> List[Dict[str, Any]]:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if max_samples > 0 and max_samples < len(data):
        data = data[:max_samples]
    
    return data


def preprocess_code(code: str) -> str:
    code = code.strip()
    lines = [line.rstrip() for line in code.split('\n')]
    return '\n'.join(lines)


def create_classification_prompt(code: str, classes: List[str]) -> str:
    classes_with_desc = []
    for cls in classes:
        desc = get_cwe_description(cls)
        classes_with_desc.append(f"- {cls}: {desc}")
    
    classes_text = '\n'.join(classes_with_desc)
    
    prompt = f"""Task: Vulnerability Classification

You are an expert in vulnerability analysis. Analyze the following code and classify it into one of the vulnerability types listed below.

## Code to Analyze:
```c
{code}
```

## Available Vulnerability Types (CWE ID and Description):
{classes_text}

## Instructions:
1. Carefully analyze the code for vulnerabilities
2. Select the most appropriate CWE type from the list above
3. Return ONLY the CWE ID (e.g., "CWE-119") - NO extra text, explanations, or markdown
4. If uncertain, choose the closest matching category

Output format example:
CWE-119

Your answer:"""
    
    return prompt


def prepare_batch_prompts(data: List[Dict[str, Any]], classes: List[str]) -> List[Dict[str, Any]]:
    prompts = []
    for item in tqdm(data, desc="Preparing prompts"):
        code = preprocess_code(item['func'])
        prompt = create_classification_prompt(code, classes)
        prompts.append({
            'original_data': item,
            'prompt': prompt,
            'true_label': item.get('cwe', 'Unknown')
        })
    return prompts


def create_vul_detection_prompt(code: str) -> str:
    prompt = f"""Task: Vulnerability Detection

You are an expert in vulnerability analysis. Analyze the following code and determine whether it contains security vulnerabilities.

## Code to Analyze:
```c
{code}
```

## Instructions:
1. Carefully analyze the code for any security vulnerabilities
2. Determine if the code is vulnerable or not vulnerable
3. Return ONLY one word: "vulnerable" or "not_vulnerable" - NO extra text, explanations, or markdown

Output format example:
vulnerable

Your answer:"""
    return prompt


def prepare_vul_prompts(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    prompts = []
    for item in tqdm(data, desc="Preparing vul detection prompts"):
        code = preprocess_code(item['func'])
        prompt = create_vul_detection_prompt(code)
        vul_value = item.get('vul', 0)
        true_label = "vulnerable" if str(vul_value) == '1' else "not_vulnerable"
        prompts.append({
            'original_data': item,
            'prompt': prompt,
            'true_label': true_label
        })
    return prompts
