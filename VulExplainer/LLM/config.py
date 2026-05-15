import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent.parent / "data" / "devign"
OUTPUT_DIR = BASE_DIR / "output"

DATA_FILE = DATA_DIR / "test.json"

LLM_CONFIG = {
    # "model_name": "qwen3.6-plus",
    "model_name": "deepseek-v4-flash",
    "temperature": 0.1,
    "max_tokens": 1024,
    # "api_key": os.getenv("OPENAI_API_KEY", "sk-392928c974cf406ba90caf3549f66083"),#aliyun
    "api_key": os.getenv("OPENAI_API_KEY", "sk-9974208cc7044235a5f49e94d21c17f8"),#ds
    
    # "api_key": "sk-of-ZseLHkkwOkzmEUeTrKojmRcjtnsEDjVXFqyRaZiDGNGwERdeiKcTMHzwQUuozPOB",
    # "base_url": "https://api.ofox.ai/v1",
    "base_url": os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com"),
    # "base_url": os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
}

CLASSIFICATION_CONFIG = {
    "classes": [
        "CWE-77", "CWE-20", "CWE-682", "CWE-78", "CWE-362", "CWE-754",
        "CWE-476", "CWE-287", "CWE-269", "CWE-59", "CWE-18", "CWE-264",
        "CWE-416", "CWE-79", "CWE-617", "CWE-399", "CWE-125", "CWE-22",
        "CWE-285", "CWE-404", "CWE-189", "CWE-369", "CWE-674", "CWE-190",
        "CWE-415", "CWE-835", "CWE-17", "CWE-134", "CWE-19", "CWE-254",
        "CWE-704", "CWE-732", "CWE-400", "CWE-311", "CWE-94", "CWE-200",
        "CWE-388", "CWE-772", "CWE-834", "CWE-119", "CWE-787", "CWE-284",
        "CWE-310", "CWE-358",
    ],
    "task_description": "漏洞代码多分类任务",
}

VUL_DETECTION_CONFIG = {
    "classes": ["vulnerable", "not_vulnerable"],
    "task_description": "代码漏洞检测二分类任务",
}

BATCH_SIZE = 10
MAX_SAMPLES = 100
