from transformers import SegformerFeatureExtractor, SegformerForSemanticSegmentation
from PIL import Image
import torch
import numpy as np
import matplotlib.pyplot as plt

# Load model and processor
def load_segmentation_model(device="cpu"):
    model_name = "nvidia/segformer-b0-finetuned-ade-512-512"
    processor = SegformerFeatureExtractor.from_pretrained(model_name)
    model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(device)
    return processor, model

# Run segmentation and return overlay image
def segment_image(image, processor, model, device="cpu"):
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits  # (batch, classes, height, width)
    seg = torch.argmax(logits, dim=1)[0].cpu().numpy()

    # Create a colored mask
    seg_img = Image.fromarray((seg * 10).astype(np.uint8)).resize(image.size)
    overlay = Image.blend(image.convert("RGBA"), seg_img.convert("RGBA"), alpha=0.4)
    return overlay
