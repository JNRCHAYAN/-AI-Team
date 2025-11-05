
import os
import time
import json
import random
import requests
from pathlib import Path
from typing import List, Dict, Any

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def _segmind_generate(prompt: str) -> str | None:
    key = os.getenv("SEGMIND_API_KEY")
    if not key:
        return None
    try:
        # Example Segmind text-to-image endpoint (update model as needed)
        url = "https://api.segmind.com/v1/sdxl1.0-txt2img"
        payload = {
            "prompt": prompt,
            "width": 1024,
            "height": 1024,
            "steps": 30,
            "num_images": 1
        }
        headers = {"x-api-key": key, "content-type": "application/json"}
        r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=120)
        r.raise_for_status()
        data = r.json()
        # Some Segmind endpoints return base64; others return URLs. Handle both:
        img_path = OUT_DIR / f"segmind_{int(time.time())}_{random.randint(1000,9999)}.png"
        if isinstance(data, dict) and "image" in data:
            import base64
            image_b64 = data["image"]
            with open(img_path, "wb") as f:
                f.write(base64.b64decode(image_b64))
            return str(img_path)
        elif isinstance(data, dict) and "images" in data and data["images"]:
            import base64
            image_b64 = data["images"][0]
            with open(img_path, "wb") as f:
                f.write(base64.b64decode(image_b64))
            return str(img_path)
        elif isinstance(data, dict) and "output" in data:
            # URL
            image_url = data["output"]
            # Try to download
            rr = requests.get(image_url, timeout=120)
            rr.raise_for_status()
            with open(img_path, "wb") as f:
                f.write(rr.content)
            return str(img_path)
        return None
    except Exception:
        return None

def _replicate_generate(prompt: str) -> str | None:
    token = os.getenv("REPLICATE_API_TOKEN")
    if not token:
        return None
    try:
        # Simple Replicate SDXL call
        url = "https://api.replicate.com/v1/predictions"
        headers = {"Authorization": f"Token {token}", "Content-Type": "application/json"}
        body = {
            "version": "9b0b22e0b4f1fc8a8e1e2a6bd6c2b00be8a0b8e9e1a9e3afc7ec5967a509a68b",  # example SDXL version
            "input": {"prompt": prompt}
        }
        r = requests.post(url, headers=headers, json=body, timeout=30)
        r.raise_for_status()
        prediction = r.json()
        # Poll result
        pred_url = prediction["urls"]["get"]
        for _ in range(40):
            pr = requests.get(pred_url, headers=headers, timeout=30)
            pr.raise_for_status()
            data = pr.json()
            if data["status"] == "succeeded":
                outputs = data.get("output", [])
                if outputs:
                    # Download first
                    img_url = outputs[0]
                    img_path = OUT_DIR / f"replicate_{int(time.time())}_{random.randint(1000,9999)}.png"
                    rr = requests.get(img_url, timeout=120)
                    rr.raise_for_status()
                    with open(img_path, "wb") as f:
                        f.write(rr.content)
                    return str(img_path)
                break
            elif data["status"] in ["failed", "canceled"]:
                break
            time.sleep(2)
        return None
    except Exception:
        return None

def generate_images_from_prompts(prompts: List[str], max_images: int = 3) -> List[Dict[str, Any]]:
    images = []
    for p in prompts[:max_images]:
        path = _segmind_generate(p) or _replicate_generate(p)
        if path:
            images.append({"prompt": p, "path": path})
        else:
            images.append({"prompt": p, "path": "", "note": "Image API key missing or request failed"})
    return images
