# models.py
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

def load_caption_model(model_name, device):
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)
    model.to(device)
    return {"type": "blip", "model": model, "processor": processor}

def generate_caption(captioner, image, device, max_length=20, num_beams=4, prompt=None):
    """
    Generate caption from PIL image using BLIP.
    
    Args:
        captioner: dict from load_caption_model
        image: PIL.Image
        device: 'cpu' or 'cuda'
        max_length: max token length of caption
        num_beams: beam search width
        prompt: optional text prompt to guide caption generation
    """
    inputs = captioner["processor"](
        images=image,
        text=prompt if prompt else "",  # Pass prompt text here
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        out = captioner["model"].generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams
        )
        caption = captioner["processor"].decode(out[0], skip_special_tokens=True)
    return caption
