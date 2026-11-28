# Streamlit app. From the main project folder run:  streamlit run app/app.py
import sys
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from exits import EarlyExitResNet, EXITS          # noqa: E402
from gradcam import gradcam, transform, CLASSES   # noqa: E402

# "chosen" = level picked on validation data for each model
MODELS = {
    "Original": {"file": "resnet18_exits.pt", "chosen": 0.99},
    "Balanced": {"file": "resnet18_exits_balanced.pt", "chosen": 0.6},
}


@st.cache_resource
def load_model(filename):
    model = EarlyExitResNet(weights=None)
    state = torch.load(ROOT / "models" / filename, map_location="cpu")
    model.load_state_dict(state)
    return model.eval()


def overlay(image, cam):
    colours = matplotlib.colormaps["jet"](cam.numpy())[..., :3] * 255
    mixed = 0.6 * np.asarray(image, dtype=float) + 0.4 * colours
    return Image.fromarray(mixed.astype(np.uint8))


def stopping_exit(results, level):
    for i in range(2):
        if results[i][1] >= level:
            return i
    return 2


def demo_tab():
    name = st.radio("Model", list(MODELS), horizontal=True)
    info = MODELS[name]
    if not (ROOT / "models" / info["file"]).exists():
        st.error(f"Missing file: models/{info['file']}")
        return

    level = st.slider("Confidence needed to stop early", 0.50, 1.00, 0.90, 0.01)
    st.caption(f"Level chosen on validation data for this model: {info['chosen']}. "
               "Moving the slider is for exploring.")
    upload = st.file_uploader("Upload a bird image", type=["jpg", "jpeg", "png"])
    truth = st.selectbox("Actual bird type (if you know it)",
                         ["I don't know"] + CLASSES)
    if upload is None:
        st.info("Upload an image to begin.")
        return

    try:
        image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    except (OSError, ValueError):
        st.error("That file could not be read as an image.")
        return
    image = image.resize((224, 224))   # same resizing as in training

    results = gradcam(load_model(info["file"]), transform(image).unsqueeze(0))
    stop = stopping_exit(results, level)
    pred, conf, _ = results[stop]
    st.subheader(f"Stops at {EXITS[stop]}: {CLASSES[pred]} ({conf:.1%} confident)")

    st.image(image, caption="Model input", width=224)
    st.write("All three exits are run here so that you can compare them.")
    for i, (column, (pred, conf, cam)) in enumerate(zip(st.columns(3), results)):
        with column:
            st.markdown(f"**{EXITS[i]}**" + (" ⬅️ stops here" if i == stop else ""))
            st.write(f"Answer: {CLASSES[pred]}")
            st.write(f"Confidence: {conf:.1%}")
            if truth != "I don't know":
                st.write("✅ Correct" if CLASSES[pred] == truth else "❌ Wrong")
            st.image(overlay(image, cam), width="stretch")
            if cam.max() == 0:
                st.caption("Blank heatmap")
    st.caption("Heatmaps show areas with positive influence on that exit's answer. "
               "Each is scaled separately. They are clues, not proof. "
               "The model only knows 'land bird' and 'waterbird', so it will give "
               "one of these answers even for a picture with no bird.")


def results_tab():
    st.subheader("Worst-group test accuracy (every image answered at each exit)")
    st.table({"Exit": EXITS,
              "Original": ["0.8%", "1.2%", "49.5%"],
              "Balanced": ["42.4%", "30.1%", "59.3%"]})

    st.subheader("Early exiting, original model")
    st.table({"Level": ["0.7", "0.9", "0.95", "0.99"],
              "Reached final exit (validation)": ["24.5%", "68.7%", "92.7%", "100%"],
              "Worst group (validation)": ["6.0%", "27.8%", "40.6%", "43.6%"]})
    st.write("On a Colab GPU, level 0.7 took 1.81 ms per image against 2.68 ms for "
             "the final exit only. The balanced model had no early exits on validation "
             "at the tested levels (0.6 and higher).")

    st.subheader("Quantization, final exit (test, CPU)")
    st.table({"Model": ["Original 32-bit", "Original 8-bit",
                        "Balanced 32-bit", "Balanced 8-bit"],
              "Size (MB)": ["44.7", "11.3", "44.7", "11.3"],
              "Worst group": ["49.5%", "47.0%", "59.3%", "55.6%"],
              "Time, all exits (ms)": ["40.57", "26.20", "35.90", "23.48"]})
    st.caption("One training run of each model. Waterbirds is a benchmark with birds "
               "placed on backgrounds, so results may not carry over to real photos. "
               "This demo runs the 32-bit PyTorch models.")

    for title, file in [("Original", "gradcam_resnet18_exits.png"),
                        ("Balanced", "gradcam_resnet18_exits_balanced.png")]:
        path = ROOT / "results" / file
        if path.exists():
            with st.expander(f"Grad-CAM examples: {title} model"):
                st.image(str(path))


st.set_page_config(page_title="Fast but Fooled?", layout="wide")
st.title("Fast but Fooled?")
st.write("When a model answers early, can we trust it?")
demo, findings = st.tabs(["Live demo", "Test results"])
with demo:
    demo_tab()
with findings:
    results_tab()
