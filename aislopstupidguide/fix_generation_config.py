#!/usr/bin/env python3
"""
Add generation_config.json to your existing trained model
Run this if you don't want to retrain
"""
from pathlib import Path
from envpath.env import TRAIN_ROOT

def fix_existing_model():
    model_path = TRAIN_ROOT / "final_model"
    
    print("=" * 80)
    print("FIXING EXISTING TRAINED MODEL")
    print("=" * 80)
    
    if not model_path.exists():
        print(f"\n❌ Model not found at: {model_path}")
        print("Nothing to fix!")
        return
    
    print(f"\nModel location: {model_path}")
    
    # Check what files exist
    print("\nChecking existing files:")
    for file in ["config.json", "pytorch_model.bin", "generation_config.json"]:
        exists = (model_path / file).exists()
        print(f"  {'✓' if exists else '✗'} {file}")
    
    gen_config_path = model_path / "generation_config.json"
    
    if gen_config_path.exists():
        print("\n✓ generation_config.json already exists!")
        print("Loading to check contents...")
        
        import json
        with open(gen_config_path) as f:
            config = json.load(f)
        
        print("\nCurrent generation config:")
        for key in ['max_length', 'num_beams', 'length_penalty', 'early_stopping', 'no_repeat_ngram_size']:
            value = config.get(key, 'NOT SET')
            print(f"  {key}: {value}")
        
        if config.get('max_length') and config.get('num_beams'):
            print("\n✓ Config looks good! No fix needed.")
            return
    
    print("\n⚠️  generation_config.json missing or incomplete")
    print("Adding proper generation config...")
    
    try:
        from transformers import VisionEncoderDecoderModel, GenerationConfig
        
        # Load the model
        print("\nLoading model...")
        model = VisionEncoderDecoderModel.from_pretrained(str(model_path))
        
        # Create proper generation config
        generation_config = GenerationConfig(
            max_length=300,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True,
            no_repeat_ngram_size=3,
            decoder_start_token_id=model.config.decoder_start_token_id,
            bos_token_id=model.config.bos_token_id,
            eos_token_id=model.config.eos_token_id,
            pad_token_id=0,  # Assuming standard BERT tokenizer
        )
        
        # Save it
        generation_config.save_pretrained(str(model_path))
        
        print("\n✓ generation_config.json created!")
        print(f"\nSaved to: {gen_config_path}")
        
        # Verify
        import json
        with open(gen_config_path) as f:
            saved_config = json.load(f)
        
        print("\nSaved config:")
        for key in ['max_length', 'num_beams', 'length_penalty', 'early_stopping', 'no_repeat_ngram_size']:
            value = saved_config.get(key)
            print(f"  {key}: {value}")
        
        print("\n" + "=" * 80)
        print("SUCCESS! Your model now has proper generation config")
        print("=" * 80)
        print("\nYou can now:")
        print("1. Upload this model to HuggingFace Hub")
        print("2. Use it for inference with proper beam search")
        print("3. No need to retrain!")
        print("\nNote: This fixes the generation config, but doesn't improve")
        print("      the model weights. If loss was 3.26, consider retraining")
        print("      with more data or epochs for better results.")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    fix_existing_model()
