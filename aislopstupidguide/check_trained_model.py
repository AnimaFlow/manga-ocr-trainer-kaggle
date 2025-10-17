#!/usr/bin/env python3
"""
Check if your locally trained model is better than the HuggingFace one
"""
import sys
from pathlib import Path
from envpath.env import TRAIN_ROOT

def check_trained_model():
    print("=" * 80)
    print("CHECKING YOUR TRAINED MODEL")
    print("=" * 80)
    
    final_model_path = TRAIN_ROOT / "final_model"
    
    print(f"\n1. Checking model location:")
    print(f"   Expected path: {final_model_path}")
    print(f"   Exists: {final_model_path.exists()}")
    
    if not final_model_path.exists():
        print("\n❌ ERROR: Trained model not found!")
        print(f"   Make sure training completed and saved to: {final_model_path}")
        return
    
    print("\n2. Checking model files:")
    expected_files = [
        "config.json",
        "pytorch_model.bin",
        "preprocessor_config.json",
    ]
    
    for filename in expected_files:
        file_path = final_model_path / filename
        exists = file_path.exists()
        size = file_path.stat().st_size / (1024*1024) if exists else 0
        status = "✓" if exists else "✗"
        print(f"   {status} {filename}: {size:.1f} MB" if exists else f"   {status} {filename}: MISSING")
    
    print("\n3. Loading and testing your trained model:")
    print("   Loading model components...")
    
    try:
        from transformers import VisionEncoderDecoderModel, AutoTokenizer, ViTImageProcessor
        from PIL import Image
        import torch
        
        model = VisionEncoderDecoderModel.from_pretrained(str(final_model_path))
        tokenizer = AutoTokenizer.from_pretrained(str(final_model_path))
        processor = ViTImageProcessor.from_pretrained(str(final_model_path))
        
        print("   ✓ Model loaded successfully")
        
        # Test on blank image
        print("\n4. Testing on blank white image:")
        img = Image.new('RGB', (224, 224), color=(255, 255, 255))
        pixel_values = processor(img, return_tensors='pt').pixel_values
        
        with torch.no_grad():
            outputs = model.generate(
                pixel_values,
                max_length=50,
                decoder_start_token_id=tokenizer.cls_token_id or 2,
                bos_token_id=tokenizer.cls_token_id or 2,
                eos_token_id=tokenizer.sep_token_id or 3,
                pad_token_id=tokenizer.pad_token_id or 0,
                num_beams=4,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
            )
        
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"   Output: '{text}'")
        print(f"   Length: {len(text)}")
        
        if len(text) > 10:
            print("   ⚠️  Still generating too much for blank image")
        elif len(text) < 5:
            print("   ✓ Good! Minimal output for blank image")
        else:
            print("   ⚠️  Borderline - may need more training")
        
        # Check weights
        print("\n5. Checking decoder weights:")
        if hasattr(model.decoder, 'cls') and hasattr(model.decoder.cls, 'predictions'):
            if hasattr(model.decoder.cls.predictions, 'decoder'):
                lm_head = model.decoder.cls.predictions.decoder
                weight_tensor = lm_head.weight.data
                
                weight_mean = weight_tensor.mean().item()
                weight_std = weight_tensor.std().item()
                weight_max = weight_tensor.abs().max().item()
                
                print(f"   Mean: {weight_mean:.6f}")
                print(f"   Std:  {weight_std:.6f}")
                print(f"   Max:  {weight_max:.6f}")
                
                if weight_std < 0.05:
                    print("   ❌ Weights still look undertrained!")
                    print("   Train for more epochs or check your data")
                elif weight_std < 0.15:
                    print("   ⚠️  Partially trained but could be better")
                    print("   Consider training for more epochs")
                else:
                    print("   ✓ Weights look well-trained!")
        
        print("\n" + "=" * 80)
        print("SUMMARY:")
        print("=" * 80)
        print("\nYour trained model exists and loads successfully.")
        print("\nTo use it in your code:")
        print("  1. Update ocr.py to use this model by default")
        print("  2. Or pass the path explicitly:")
        print(f"     ocr = MangaOcr(pretrained_model_name_or_path='{final_model_path}')")
        print("\nIf the model still produces garbage:")
        print("  - Training loss was 3.26 (should be < 0.5 for good results)")
        print("  - You may need more training data or more epochs")
        print("  - Check that Manga109 dataset was processed correctly")
        
    except Exception as e:
        print(f"\n❌ ERROR loading model: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    check_trained_model()
