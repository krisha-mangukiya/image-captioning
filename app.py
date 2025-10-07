 # app.py
import streamlit as st
from PIL import Image
import torch
import time
import os
import pandas as pd
import requests
from io import BytesIO
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet101

from models import load_caption_model, generate_caption
from translator import load_translation_model, translate_text
from utils import append_history, load_history

# --- App config
st.set_page_config(page_title="Image Caption Generator", layout="wide")
st.title("🖼 Automatic Image Caption Generator — BLIP + Style Rewriter + Segmentation")
st.markdown(
    "Upload an image or enter an image URL, choose caption style/length, optionally translate, perform segmentation, and save the result."
)

# --- Sidebar controls
with st.sidebar:
    st.header("Settings")

    MODEL_CHOICES = {
        "BLIP (Salesforce/blip-image-captioning-large)": "Salesforce/blip-image-captioning-large",
    }

    model_choice = st.selectbox("Choose caption model", options=list(MODEL_CHOICES.keys()))
    selected_model = MODEL_CHOICES[model_choice]

    # Caption customization
    caption_length = st.selectbox("Caption length", ["Short", "Medium", "Long"], index=1)
    caption_style = st.selectbox(
        "Caption style", ["Neutral", "Formal", "Creative", "Include details"], index=0
    )

    target_lang = st.selectbox(
        "Translate caption to",
        options=["(no translation)", "Hindi (hi)", "Spanish (es)", "French (fr)", "German (de)"],
        index=0,
    )
    save_history = st.checkbox("Save caption to history (CSV)", value=True)

    st.markdown("---")
    st.header("Image Input")
    image_url_input = st.text_input("Or enter image URL (optional) - must be a direct image link (jpg/png/...)")

# --- Device detection
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- Cached loaders
@st.cache_resource
def get_captioner(model_name):
    return load_caption_model(model_name, device)

@st.cache_resource
def get_translator(lang_code):
    if not lang_code:
        return None
    return load_translation_model(lang_code, device)

# --- Style model loader
@st.cache_resource
def get_style_model(model_name: str = "google/flan-t5-small"):
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        model.to(device)
        return tokenizer, model
    except Exception:
        return None, None

# --- Segmentation model loader (CPU to save GPU memory)
@st.cache_resource
def get_segmentation_model():
    model = deeplabv3_resnet101(weights="DEFAULT")
    model.eval()
    return model

# --- Style rewriting function
def stylize_caption(base_caption: str, style: str, tokenizer, model, length_choice: str):
    if tokenizer is None or model is None:
        return base_caption

    style_prompts = {
        "Neutral": f"Rewrite the following caption concisely: {base_caption}",
        "Formal": f"Rewrite the following caption in a formal, professional tone: {base_caption}",
        "Creative": f"Rewrite the following caption in a creative, vivid, and expressive way: {base_caption}",
        "Include details": f"Expand the following caption with more scene details and descriptive words: {base_caption}",
    }
    prompt = style_prompts.get(style, base_caption)

    max_new_tokens_map = {"Short": 8, "Medium": 20, "Long": 45}
    max_new_tokens = max_new_tokens_map.get(length_choice, 20)

    do_sample = True if style == "Creative" else False
    temperature = 0.9 if style == "Creative" else 1.0
    num_beams = 1 if do_sample else 4

    try:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=do_sample,
            temperature=temperature,
            early_stopping=True,
        )
        rewritten = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        if rewritten:
            rewritten = rewritten[0].upper() + rewritten[1:] if len(rewritten) > 1 else rewritten.upper()
        return rewritten
    except Exception:
        return base_caption

# --- Image segmentation function (CPU + resized to reduce memory)
def segment_image(image_pil):
    model = get_segmentation_model()
    # Resize image to max 512x512 to reduce memory
    image_resized = image_pil.copy()
    image_resized.thumbnail((512, 512))
    
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = preprocess(image_resized).unsqueeze(0)  # CPU tensor
    with torch.no_grad():
        output = model(input_tensor)["out"][0]
    output_predictions = output.argmax(0).byte().numpy()

    num_classes = output_predictions.max() + 1
    colors = np.random.randint(0, 255, size=(num_classes, 3), dtype=np.uint8)
    color_mask = colors[output_predictions]

    overlay = np.array(image_resized) * 0.5 + color_mask * 0.5
    overlay = overlay.astype(np.uint8)
    return Image.fromarray(overlay), Image.fromarray(color_mask)

# --- Session counter
if "processed_count" not in st.session_state:
    st.session_state.processed_count = 0

# --- Layout
col1, col2 = st.columns([1, 1])

with col1:
    uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    image = None
    load_error = None

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception as e:
            load_error = f"Unable to load uploaded image: {e}"
    elif image_url_input:
        try:
            response = requests.get(image_url_input, timeout=10, allow_redirects=True)
            content_type = response.headers.get("Content-Type", "")
            if response.status_code == 200 and "image" in content_type:
                image = Image.open(BytesIO(response.content)).convert("RGB")
            else:
                load_error = f"URL does not point to a valid image. Content-Type: {content_type}"
        except requests.exceptions.RequestException as e:
            load_error = f"Error fetching image from URL: {e}"
        except Exception as e:
            load_error = f"Unable to load image from URL: {e}"

    if load_error:
        st.error(load_error)

    if image is not None:
        st.image(image, caption="Input image", use_column_width=True)

        # --- Caption generation
        if st.button("Generate Caption"):
            prog = st.progress(0)
            start_time = time.time()

            max_length_dict = {"Short": 15, "Medium": 30, "Long": 50}
            max_length = max_length_dict.get(caption_length, 30)

            num_beams_dict = {"Neutral": 4, "Formal": 6, "Creative": 8, "Include details": 6}
            num_beams = num_beams_dict.get(caption_style, 4)

            prog.progress(15)
            captioner = get_captioner(selected_model)
            prog.progress(40)

            try:
                base_caption = generate_caption(
                    captioner,
                    image,
                    device=device,
                    max_length=max_length,
                    num_beams=num_beams,
                    prompt=""
                )
            except Exception as e:
                st.error(f"Failed to generate caption: {e}")
                base_caption = ""

            prog.progress(60)

            styled_caption = base_caption
            if caption_style != "Neutral" and base_caption:
                with st.spinner("Applying style rewrite..."):
                    tokenizer, style_model = get_style_model()
                    if tokenizer is None or style_model is None:
                        st.warning("Style model not available (out of memory or missing transformers). Showing base caption.")
                    else:
                        try:
                            styled_caption = stylize_caption(base_caption, caption_style, tokenizer, style_model, caption_length)
                        except Exception:
                            styled_caption = base_caption

            prog.progress(80)

            translated = None
            lang_code = None
            if target_lang != "(no translation)":
                lang_code = target_lang.split("(")[-1].strip(")")
                translator = get_translator(lang_code)
                if translator is not None:
                    try:
                        translated = translate_text(styled_caption, translator, lang_code)
                    except Exception:
                        st.warning("Translation failed; showing original caption.")

            total_time = round(time.time() - start_time, 3)
            prog.progress(100)
            st.success("Caption generation finished")

            st.subheader("Base caption (BLIP)")
            st.write(base_caption or "—")

            if caption_style != "Neutral":
                st.subheader(f"Styled caption — {caption_style}")
                st.write(styled_caption or base_caption)

            if caption_style == "Neutral":
                st.subheader("Generated Caption")
                st.write(base_caption)

            if translated:
                st.subheader(f"Translated ({lang_code})")
                st.write(translated)

            if save_history:
                if uploaded_file:
                    fname = getattr(uploaded_file, "name", "uploaded_image")
                else:
                    fname = os.path.basename(image_url_input) if image_url_input else "image"
                row = {
                    "timestamp": pd.Timestamp.now().isoformat(),
                    "filename": fname,
                    "model": selected_model,
                    "caption_en": styled_caption if styled_caption else base_caption,
                    "caption_translated": translated if translated else "",
                    "lang": lang_code if lang_code else "",
                    "runtime": total_time,
                }
                try:
                    append_history(row)
                except Exception as e:
                    st.warning(f"Could not save history: {e}")

            st.session_state.processed_count += 1

        # --- Image segmentation button
        if st.button("Perform Segmentation"):
            with st.spinner("Running segmentation (CPU)..."):
                overlay, mask = segment_image(image)
                st.image(overlay, caption="Segmented Image (Overlay)", use_column_width=True)
                st.image(mask, caption="Segmentation Mask", use_column_width=True)
                st.success("Segmentation completed!")

with col2:
    st.header("Session & Analytics")
    st.metric("Images processed this session", st.session_state.processed_count)

    history_df = load_history()
    if not history_df.empty:
        st.subheader("History (latest 10)")
        st.dataframe(history_df.tail(10))

        st.subheader("Analytics")
        st.write("Total images in history:", len(history_df))
        try:
            avg_runtime = history_df["runtime"].astype(float).mean()
            st.write("Average runtime (seconds):", round(avg_runtime, 3))

            avg_caption_len = history_df["caption_en"].apply(lambda x: len(str(x).split())).mean()
            st.write("Average caption length (words):", round(avg_caption_len, 1))
        except Exception:
            st.write("Analytics: n/a")

        top_models = history_df["model"].value_counts().head(5)
        st.write("Top models used:")
        st.bar_chart(top_models)

        csv = history_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download history CSV", data=csv, file_name="caption_history.csv", mime="text/csv")
    else:
        st.info("No history yet. Generate a caption and it will be saved here.")

# Custom CSS
if os.path.exists("assets/style.css"):
    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
