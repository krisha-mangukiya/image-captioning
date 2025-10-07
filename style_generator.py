from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

def load_style_model(device="cpu"):
    model_name = "google/flan-t5-large"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    return tokenizer, model

def stylize_caption(base_caption, style, tokenizer, model, device="cpu"):
    style_prompts = {
        "Neutral": f"{base_caption}",
        "Formal": f"Rewrite this image caption in a formal and professional way: {base_caption}",
        "Creative": f"Rewrite this caption with creativity, emotion, and vivid language: {base_caption}",
        "Include details": f"Expand this caption by adding more scene details and descriptive words: {base_caption}",
    }
    prompt = style_prompts.get(style, base_caption)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    output = model.generate(**inputs, max_new_tokens=50, temperature=0.9, num_beams=4)
    styled_caption = tokenizer.decode(output[0], skip_special_tokens=True)
    return styled_caption
