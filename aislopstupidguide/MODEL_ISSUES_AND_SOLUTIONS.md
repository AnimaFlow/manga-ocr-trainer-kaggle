# OCR Model Issues & Solutions

## 🔴 PROBLEM DIAGNOSIS

Your OCR model `riqalter/manga-ocr-deit-tiny` is producing garbage output like:

```
あっくくっっりたしししいなとろしおにちっのに．．．．！．！？――っ！！！？．。．．ー、。！、っ！
```

This indicates **the model is poorly trained or not trained at all**.

### Symptoms:
1. ✗ Excessive character repetition (`くく`, `ししし`, `．．．．`)
2. ✗ Random punctuation spam
3. ✗ No coherent words or grammar
4. ✗ Hallucinating text on blank images

### Root Causes:
1. **Model architecture**: Only 2 decoder layers (very shallow)
2. **Training data**: Missing Manga109 dataset (not present in this repo)
3. **Training epochs**: Likely insufficient training time
4. **Generation config**: Missing critical parameters (max_length, num_beams)

---

## 🔧 SOLUTIONS

### Option 1: Use a Pre-trained Model (FASTEST)

Use the well-established `manga-ocr` by kha-white:

```bash
pip install manga-ocr
```

```python
from manga_ocr import MangaOcr
mocr = MangaOcr()

text = mocr('/path/to/image.png')
print(text)
```

This model is **properly trained** and will give you good results immediately.

---

### Option 2: Re-train Your Model (RECOMMENDED if you need custom model)

#### Step 1: Get the Manga109 Dataset

1. Register and download from http://www.manga109.org/en/download_s.html
2. Extract to your assets folder
3. Set path in `envpath/env.py`:
   ```python
   MANGA109_ROOT = Path("/path/to/manga109s")
   ```

#### Step 2: Preprocess the Data

```bash
python data/process_manga109s.py
```

This will create `MANGA109_ROOT/data.csv` with training data.

#### Step 3: Generate Synthetic Data (Optional but Recommended)

```bash
# Generate backgrounds
python data/generate_backgrounds.py

# Scan fonts
python synthetic_data_generator/scan_fonts.py

# Generate synthetic images (for package 0, 1, 2, etc.)
python synthetic_data_generator/run_generate.py --package 0
python synthetic_data_generator/run_generate.py --package 1
# ... repeat for more packages
```

#### Step 4: Train the Model

```bash
python -m training.train \
    --run_name "manga_ocr_v2" \
    --encoder_name "facebook/deit-tiny-patch16-224" \
    --decoder_name "cl-tohoku/bert-base-japanese-char-v2" \
    --max_len 300 \
    --num_decoder_layers 4 \
    --batch_size 64 \
    --num_epochs 10 \
    --fp16 True
```

**Key changes:**
- Increased `num_decoder_layers` from 2 to 4 (more capacity)
- Train for at least 10 epochs
- Enable FP16 for faster training

#### Step 5: Use Your Trained Model

After training, the model will be saved to `TRAIN_ROOT` (defined in `envpath/env.py`). Update your `ocr.py`:

```python
model_path = "/path/to/your/trained/checkpoint-XXXXX"
ocr = MangaOcr(pretrained_model_name_or_path=model_path)
```

---

### Option 3: Fix Generation Parameters (TEMPORARY FIX)

If you must use the current model, the updated `ocr.py` now includes:

- `num_beams=4` (beam search for better results)
- `length_penalty=2.0` (prefer longer, complete sequences)
- `no_repeat_ngram_size=3` (prevent repetition)
- `repetition_penalty=1.2` (further discourage repetition)
- `early_stopping=True` (stop at EOS token)

This will help reduce (but not eliminate) the garbage output.

---

## 🔍 DIAGNOSTICS

Run the diagnostic script to check your model:

```bash
python diagnose_model.py
```

This will:
1. Check model configuration
2. Test on blank images (should produce minimal output)
3. Test repetition control
4. Check if model weights are properly trained
5. Provide specific recommendations

---

## 📊 EXPECTED RESULTS

### Bad Model (Current):
```
Input: [manga text image]
Output: あっくくっっりたしししいなとろし．．．．！．！？――
```

### Good Model (After proper training):
```
Input: [manga text image with "こんにちは"]
Output: こんにちは
```

---

## ⚠️ CRITICAL TRAINING REQUIREMENTS

For successful training, you MUST have:

1. **Manga109 dataset** - At least 10,000+ annotated manga text regions
2. **Synthetic data** - 100,000+ generated samples for robustness
3. **Proper fonts** - Japanese font collection (place in `FONTS_ROOT`)
4. **Compute resources** - GPU with 8GB+ VRAM
5. **Training time** - 8-10 hours for 10 epochs on single GPU

Without these, the model will not learn to recognize manga text properly.

---

## 🎯 RECOMMENDATION

**For immediate results**: Use Option 1 (pre-trained manga-ocr)

**For research/custom needs**: Use Option 2 (re-train with proper data)

**As temporary band-aid**: Option 3 is already applied to your code

The fundamental issue is that your model needs proper training with real manga data. The generation parameters alone cannot fix an untrained/poorly trained model.
