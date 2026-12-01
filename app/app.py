# Streamlit app: shortcut audit for early-exit networks. From the main project folder run:  streamlit run app/app.py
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


def overlay(image, cam, strength):
    """Blend a Grad‑CAM heatmap with the original image.

    * `image` – the original uploaded PIL image (arbitrary size).
    * `cam`   – a torch tensor (C×H×W or H×W) produced by Grad‑CAM at 224×224.
    * `strength` – blending factor (0‑1).

    The heatmap is resized to the image's dimensions before colour mapping
    and blending, preserving the original image size.
    """
    # Convert cam to a NumPy array on CPU and normalise to [0,1]
    cam_np = cam.squeeze().cpu().numpy()
    # Ensure the heatmap is in the range [0,1]
    cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
    # Resize heatmap to the original image size using bilinear interpolation
    cam_img = Image.fromarray((cam_np * 255).astype(np.uint8), mode='L')
    cam_resized = cam_img.resize(image.size, resample=Image.BILINEAR)
    cam_resized = np.array(cam_resized).astype(float) / 255.0
    # Apply jet colormap
    colours = matplotlib.colormaps["jet"](cam_resized)[..., :3] * 255
    # Blend with original image
    mixed = (1 - strength) * np.asarray(image, dtype=float) + strength * colours
    return Image.fromarray(mixed.astype(np.uint8))


def stopping_exit(results, level):
    for i in range(2):
        if results[i][1] >= level:
            return i
    return 2


def level_guide(results):
    """Which exit answers at every possible slider level, for this image."""
    rows, low = [], 0.5
    for i in range(2):
        conf = results[i][1]
        if conf > low:
            rows.append((f"{low:.1%} to {conf:.1%}" if i == 0 or low == 0.5
                         else f"above {low:.1%}, up to {conf:.1%}", i))
            low = conf
    rows.append(("50% to 100%" if low == 0.5 else f"above {low:.1%}", 2))
    return {"If the required confidence is": [r[0] for r in rows],
            "It stops at": [EXITS[i] for _, i in rows],
            "And answers": [CLASSES[results[i][0]] for _, i in rows]}


def verdict(results, stop, truth):
    """Render a coloured verdict card.
    Colours:
    - Plum #7C2D5E for correct predictions
    - Brick red #B23A2B for wrong predictions
    - Amber #B7791F for early‑exit warning (when final exit disagrees)
    - Default text colour for neutral/info.
    """
    pred, conf, _ = results[stop]
    final = results[2][0]
    label = "Final exit" if stop == 2 else EXITS[stop]
    base = f"**{label} answers:** {CLASSES[pred]} ({conf:.1%} confident)"
    if truth is not None:
        if pred == truth:
            colour = "#7C2D5E"  # plum
            icon = "✓"
            message = f"{icon} {base}. True label: {CLASSES[truth]}."
        else:
            colour = "#B23A2B"  # brick red
            icon = "✕"
            message = f"{icon} {base}. Wrong: actual type is {CLASSES[truth]}."
    elif pred != final:
        colour = "#B7791F"  # amber
        icon = "!"
        message = f"{icon} {base}. Final exit disagrees: {CLASSES[final]}."
    else:
        colour = "#2B2523"  # default text colour background
        message = base + "."
    # Card styling
    st.markdown(
        f"<div style='background:{colour};color:#FAF6F0;padding:12px;border-radius:8px;'>"
        f"{message}</div>",
        unsafe_allow_html=True,
    )
    if stop < 2 and pred != final:
        st.caption("Stopping early changes the answer for this image.")


def audit(name, image, level, truth, show_maps, strength):
    info = MODELS[name]
    if not (ROOT / "models" / info["file"]).exists():
        st.error(f"Missing file: models/{info['file']}")
        return
    # Use the shared transform that includes resizing and normalisation
    results = gradcam(load_model(info["file"]), transform(image).unsqueeze(0))
    stop = stopping_exit(results, level)
    verdict(results, stop, truth)

    for i, (column, (pred, conf, cam)) in enumerate(zip(st.columns(3), results)):
        with column, st.container(border=True):
            status = "Stops here" if i == stop else ("Not needed" if i > stop else "Passed on")
            st.markdown(f"**{EXITS[i]}** – {status}")
            picture = overlay(image, cam, strength) if show_maps else image
            st.image(picture, width="stretch")
            st.markdown(f"#### {CLASSES[pred].capitalize()}")
            st.progress(conf, text=f"{conf:.1%} confident")
            if truth is not None:
                label = "Correct" if pred == truth else "Wrong"
                colour = "#7C2D5E" if pred == truth else "#B23A2B"
                st.markdown(f"<div style='color:{colour};font-weight:bold;'>{label}</div>", unsafe_allow_html=True)
            if show_maps and cam.max() == 0:
                st.caption("Blank heatmap")

    with st.expander("What happens at other confidence levels?"):
        st.table(level_guide(results))


def demo_tab():
    # Sidebar holds all controls *except* the upload widget
    with st.sidebar:
        answer = st.selectbox("Actual bird type", ["Not given"] + CLASSES)
        view = st.radio("Model", list(MODELS) + ["Compare both"])
        level = st.slider("Confidence needed to stop early", 0.50, 1.00, 0.90, 0.01)
        st.caption(
            "Chosen on validation data: Original 0.99, Balanced 0.60. Use the slider to explore."
        )
        show_maps = st.toggle("Show Grad‑CAM", value=True)
        strength = st.slider(
            "Heatmap strength",
            0.1,
            0.7,
            0.4,
            0.05,
            disabled=not show_maps,
        )

    # Upload widget placed in the main pane (center of the screen)
    upload = st.file_uploader("Upload bird image", type=["jpg", "jpeg", "png"])
    if upload is None:
        st.info("Upload a bird image to start the audit.")
        return

    try:
        image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    except (OSError, ValueError):
        st.error("That file could not be read as an image.")
        return
    # No explicit Pillow resize here; the transform applied in `audit` handles resizing.
    truth = CLASSES.index(answer) if answer in CLASSES else None

    # Main display – keep everything on one screen
    if view == "Compare both":
        cols = st.columns(2)
        for col, name in zip(cols, list(MODELS)):
            with col:
                st.subheader(f"{name} model")
                audit(name, image, level, truth, show_maps, strength)
    else:
        st.subheader(f"{view} model")
        audit(view, image, level, truth, show_maps, strength)

    st.caption(
        "All three exits run here for comparison, so this screen does not measure speed. "
        "Heatmaps are scaled separately and are clues, not proof. The model only knows "
        "'land bird' and 'waterbird', even for a picture with no bird."
    )


def results_tab():
    st.subheader("What balanced training changed at the final exit")
    a, b, c = st.columns(3)
    a.metric("Worst-group test accuracy", "59.3%", "+9.8 points vs original", border=True)
    b.metric("8-bit model size", "11.3 MB", "-33.4 MB from 32-bit", delta_color="inverse",
              border=True)
    c.metric("Balanced worst group at 8-bit", "55.6%", "-3.7 points vs 32-bit",
              border=True)

    st.subheader("Worst-group test accuracy (%) at each exit")
    st.caption("Every test image is answered at every exit.")
    st.bar_chart({"Exit": EXITS, "Original": [0.8, 1.2, 49.5],
                  "Balanced": [42.4, 30.1, 59.3]},
                 x="Exit", y=["Original", "Balanced"], stack=False,
                 y_label="Accuracy (%)")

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

    st.subheader("Grad-CAM examples")
    for title, file in [("Original", "gradcam_resnet18_exits.png"),
                        ("Balanced", "gradcam_resnet18_exits_balanced.png")]:
        path = ROOT / "results" / file
        if path.exists():
            with st.expander(f"{title} model"):
                st.image(str(path))


def method_tab():
    st.subheader("The question")
    st.write("Early-exit networks can answer before using all their layers. Do those "
              "early answers rely on shortcuts such as the background?")
    st.subheader("How we test it")
    st.markdown(
        "- **Model:** ResNet-18 with exits after layer2, layer3 and layer4\n"
        "- **Data:** Waterbirds, where bird type and background are often linked\n"
        "- **Training:** the three exit losses are added; one version samples the "
        "four groups equally on average\n"
        "- **Checks:** accuracy for each group, confident mistakes, exit levels, "
        "speed, Grad-CAM and 8-bit quantization")
    st.subheader("Limits")
    st.markdown(
        "- One training run of each model\n"
        "- A benchmark with birds placed on backgrounds, so results may not carry "
        "over to real photos\n"
        "- Group gaps and heatmaps do not prove why a single answer was given\n"
        "- This demo runs the 32-bit PyTorch models")


st.set_page_config(page_title="Fast but Fooled?", page_icon="🔎", layout="wide")
st.title("Fast but Fooled?")
st.markdown("**A shortcut audit for early-exit neural networks.** "
            "When a model answers early, can we trust it?")

demo, findings, method = st.tabs(["Audit an image", "Findings", "Method and limits"])
with demo:
    demo_tab()
with findings:
    results_tab()
with method:
    method_tab()
