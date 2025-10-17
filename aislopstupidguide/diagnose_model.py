#!/usr/bin/env python3
"""
Diagnostic script to check model training quality and identify issues
"""
import torch
from transformers import AutoTokenizer, VisionEncoderDecoderModel, ViTImageProcessor
from PIL import Image

def diagnose_model(model_name="riqalter/manga-ocr-deit-tiny"):
    print("=" * 80)
    print(f"DIAGNOSING MODEL: {model_name}")
    print("=" * 80)

    # Load components
    print("\n1. Loading model components...")
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    processor = ViTImageProcessor.from_pretrained(model_name)
    
    # Check config
    print("\n2. Model Configuration:")
    print(f"   Encoder: {model.config.encoder.model_type}")
    print(f"   Decoder: {model.config.decoder.model_type}")
    print(f"   Decoder layers: {model.config.decoder.num_hidden_layers}")
    print(f"   Vocab size: {model.config.vocab_size}")
    print(f"   Max length: {model.config.max_length}")
    print(f"   Num beams: {model.config.num_beams}")
    print(f"   decoder_start_token_id: {model.config.decoder_start_token_id}")
    print(f"   bos_token_id: {model.config.bos_token_id}")
    print(f"   eos_token_id: {model.config.eos_token_id}")
    
    # Check tokenizer
    print("\n3. Tokenizer Configuration:")
    print(f"   Vocab size: {len(tokenizer)}")
    print(f"   bos_token: {tokenizer.bos_token} (id: {tokenizer.bos_token_id})")
    print(f"   eos_token: {tokenizer.eos_token} (id: {tokenizer.eos_token_id})")
    print(f"   pad_token: {tokenizer.pad_token} (id: {tokenizer.pad_token_id})")
    print(f"   cls_token: {tokenizer.cls_token} (id: {tokenizer.cls_token_id})")
    print(f"   sep_token: {tokenizer.sep_token} (id: {tokenizer.sep_token_id})")
    
    # Test on blank images
    print("\n4. Testing on blank images (should produce minimal/no output):")
    for color, rgb in [("white", (255, 255, 255)), ("black", (0, 0, 0)), ("gray", (128, 128, 128))]:
        img = Image.new('RGB', (224, 224), color=rgb)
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
            ) # type: ignore
        
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"   {color}: '{text}' (length: {len(text)})")
        
        if len(text) > 10:
            print("      ⚠️  WARNING: Generating too much text for blank image!")
    
    # Check for repetition issues
    print("\n5. Testing repetition control:")
    img = Image.new('RGB', (224, 224), color=(255, 255, 255))
    pixel_values = processor(img, return_tensors='pt').pixel_values
    
    print("   Without repetition penalty:")
    with torch.no_grad():
        outputs = model.generate(
            pixel_values,
            max_length=100,
            decoder_start_token_id=tokenizer.cls_token_id or 2,
            bos_token_id=tokenizer.cls_token_id or 2,
            eos_token_id=tokenizer.sep_token_id or 3,
            pad_token_id=tokenizer.pad_token_id or 0,
            num_beams=1,
            do_sample=False,
        ) # type: ignore
    text_no_penalty = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"      '{text_no_penalty[:100]}'")
    
    print("   With repetition penalty:")
    with torch.no_grad():
        outputs = model.generate(
            pixel_values,
            max_length=100,
            decoder_start_token_id=tokenizer.cls_token_id or 2,
            bos_token_id=tokenizer.cls_token_id or 2,
            eos_token_id=tokenizer.sep_token_id or 3,
            pad_token_id=tokenizer.pad_token_id or 0,
            num_beams=1,
            do_sample=False,
            no_repeat_ngram_size=3,
            repetition_penalty=1.5,
        ) # type: ignore
    text_with_penalty = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"      '{text_with_penalty[:100]}'")
    
    # Check decoder weights
    print("\n6. Checking model weights (decoder output layer):")
    lm_head = None
    
    # Try different paths to find the output layer
    if hasattr(model.decoder, 'cls') and hasattr(model.decoder.cls, 'predictions'):
        # BERT-style: decoder.cls.predictions.decoder (final linear layer)
        if hasattr(model.decoder.cls.predictions, 'decoder'):
            lm_head = model.decoder.cls.predictions.decoder # type: ignore
            print("   Found: decoder.cls.predictions.decoder (BERT-style)")
    elif hasattr(model.decoder, 'lm_head'):
        lm_head = model.decoder.lm_head # type: ignore
        print("   Found: decoder.lm_head")
    
    if lm_head is None:
        print("   ⚠️  Could not find decoder output layer")
    else:
        try:
            # Get the actual weight tensor
            if hasattr(lm_head, 'weight'):
                weight_tensor = lm_head.weight.data # type: ignore
            elif hasattr(lm_head, 'bias'):
                print("   Found bias but no weight - unusual structure")
                weight_tensor = None
            else:
                weight_tensor = None
            
            if weight_tensor is not None:
                weight_mean = weight_tensor.mean().item()
                weight_std = weight_tensor.std().item()
                weight_max = weight_tensor.abs().max().item()
                
                print("   Weight statistics:")
                print(f"      Shape: {list(weight_tensor.shape)}")
                print(f"      Mean: {weight_mean:.6f}")
                print(f"      Std:  {weight_std:.6f}")
                print(f"      Max:  {weight_max:.6f}")
                
                if weight_std < 0.01:
                    print("   ⚠️  WARNING: Very low weight std - model might not be trained!")
                if abs(weight_mean) < 0.001 and weight_std < 0.1:
                    print("   ⚠️  WARNING: Weights look like random initialization!")
            else:
                print("   ⚠️  Could not access weight tensor")
        except Exception as e:
            print(f"   ⚠️  Error checking weights: {e}")

    # Summary
    print("\n" + "=" * 80)
    print("DIAGNOSIS SUMMARY:")
    print("=" * 80)
    
    issues = []
    
    if model.config.max_length is None:
        issues.append("❌ max_length not set in model config")
    
    if model.config.num_beams is None:
        issues.append("❌ num_beams not set in model config")
    
    if model.config.decoder.num_hidden_layers <= 2:
        issues.append(f"⚠️  Only {model.config.decoder.num_hidden_layers} decoder layers (very shallow)")
    
    if lm_head is not None and weight_std < 0.1:
        issues.append("❌ Model weights suggest poor/no training")
    
    if issues:
        print("\nIssues found:")
        for issue in issues:
            print(f"  {issue}")
        print("  RECOMMENDATION: Re-train the model with proper configuration")
        print("   - Ensure you have Manga109 dataset processed")
        print("   - Train for sufficient epochs (8+)")
        print("   - Use synthetic data for better generalization")
    else:
        print("\n✓ Model configuration looks good")
        print("  If you're still getting bad results, the model may need more training data/epochs")
    
    print("=" * 80)

if __name__ == "__main__":
    diagnose_model()
