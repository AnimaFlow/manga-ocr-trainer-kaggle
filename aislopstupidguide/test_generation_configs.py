#!/usr/bin/env python3
"""
Test different generation configurations to find optimal settings
"""
import sys
from pathlib import Path
from ocr import MangaOcr
from PIL import Image

def test_configurations(image_path):
    """Test OCR with different generation configurations"""
    
    if not Path(image_path).exists():
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)
    
    print(f"Testing OCR on: {image_path}\n")
    print("=" * 80)
    
    # Initialize OCR
    print("Loading model...")
    ocr = MangaOcr()
    img = Image.open(image_path)
    
    configs = [
        {
            "name": "Default (max_length=300)",
            "params": {"max_length": 300}
        },
        {
            "name": "Conservative (shorter, less beams)",
            "params": {"max_length": 150, "num_beams": 2}
        },
        {
            "name": "Aggressive anti-repetition",
            "params": {
                "max_length": 300,
                "num_beams": 4,
                "repetition_penalty": 2.0,
                "no_repeat_ngram_size": 4,
            }
        },
        {
            "name": "Greedy (no beam search)",
            "params": {
                "max_length": 300,
                "num_beams": 1,
                "do_sample": False,
            }
        },
        {
            "name": "Sampling with temperature",
            "params": {
                "max_length": 300,
                "num_beams": 1,
                "do_sample": True,
                "temperature": 0.8,
                "top_p": 0.9,
            }
        },
    ]
    
    for i, config in enumerate(configs, 1):
        print(f"\n{i}. {config['name']}")
        print("-" * 80)
        
        try:
            # Prepare image
            img_processed = img.convert("L").convert("RGB")
            pixel_values = ocr._preprocess(img_processed)
            
            # Generate with custom config
            outputs = ocr.model.generate(
                pixel_values[None].to(ocr.model.device),
                decoder_start_token_id=ocr.tokenizer.bos_token_id,
                bos_token_id=ocr.tokenizer.bos_token_id,
                eos_token_id=ocr.tokenizer.eos_token_id,
                pad_token_id=ocr.tokenizer.pad_token_id,
                **config['params']
            )[0].cpu()
            
            # Decode
            text = ocr.tokenizer.decode(outputs, skip_special_tokens=True)
            
            print(f"Raw output: {repr(text)}")
            print(f"Length: {len(text)} characters")
            
            # Check for repetition
            if any(c * 3 in text for c in "あいうえおかきくけこ。、．！？ー"):
                print("⚠️  Contains repetition (3+ same chars)")
            
            # Check for excessive punctuation
            punct_count = sum(text.count(c) for c in "。、．！？ー・")
            if punct_count > len(text) * 0.3:
                print(f"⚠️  High punctuation ratio: {punct_count}/{len(text)} ({punct_count/len(text)*100:.1f}%)")
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\n" + "=" * 80)
    print("\nRECOMMENDATION:")
    print("If all configurations produce garbage, the model needs retraining.")
    print("See MODEL_ISSUES_AND_SOLUTIONS.md for detailed solutions.")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python test_generation_configs.py <image_path>")
        print("\nExample:")
        print("  python test_generation_configs.py ./bounding_box_images/example.png")
        sys.exit(1)
    
    test_configurations(sys.argv[1])
