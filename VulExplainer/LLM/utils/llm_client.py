import os
import time
from typing import Optional, Dict, Any
from openai import OpenAI
from tqdm import tqdm


class LLMClient:
    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1", model_name: str = "gpt-3.5-turbo"):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name
        self.temperature = 0.1
        self.max_tokens = 1024
    
    def classify_code(self, prompt: str, max_retries: int = 3) -> Optional[str]:
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are an expert in vulnerability code analysis, responsible for identifying vulnerability types in code."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                
                prediction = response.choices[0].message.content.strip()
                return prediction
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Error: {e}. Retrying in 2 seconds...")
                    time.sleep(2)
                else:
                    print(f"Failed after {max_retries} attempts: {e}")
                    return None
        
        return None
    
    def classify_batch(self, prompts: list, batch_size: int = 10) -> list:
        results = []
        
        for i in tqdm(range(0, len(prompts), batch_size), desc="Classifying"):
            batch = prompts[i:i + batch_size]
            for item in batch:
                prediction = self.classify_code(item['prompt'])
                results.append({
                    'original_data': item['original_data'],
                    'prompt': item['prompt'],
                    'true_label': item['true_label'],
                    'predicted_label': prediction
                })
            
            if i + batch_size < len(prompts):
                time.sleep(1)
        
        return results
