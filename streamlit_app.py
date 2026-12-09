import io
import os
import time

import streamlit as st

# Show the page header and a loading message first: the heavy imports below take a while on a cold start.
st.set_page_config(page_title="Steel defect segmentation", layout="wide")
st.title("Steel surface defect segmentation")
st.markdown(
    "Upload a 128 × 800 steel image and the model outlines four defect types: "
    ":red[**■ defect a**] &nbsp; :orange[**■ defect b**] &nbsp; :blue[**■ defect c**] &nbsp; :green[**■ defect d**]"
)
st.caption(
    "Model: ConvNeXt-V2-Tiny encoder + FPN decoder (run v27b, validation score 0.7642), with per-type "
    "thresholds and minimum areas tuned on the official score. Project by 22f3000320; "
    "the full 10-model ensemble scored 0.73523 on Kaggle."
)
loading = st.empty()
loading.info("Loading PyTorch and the model… The first start can take up to a minute; later images are fast.")

import numpy as np                                   # noqa: E402  (imported after the message on purpose)
import pandas as pd                                  # noqa: E402
import segmentation_models_pytorch as smp            # noqa: E402
import torch                                         # noqa: E402
from PIL import Image                                # noqa: E402

# ---- settings (same as the final notebook) ----
WEIGHTS = "v27b_fp16.pth"                              # v27b weights stored in half precision
ENCODER = "tu-convnextv2_tiny.fcmae_ft_in22k_in1k"
DEFECT_TYPES = ["defect_a", "defect_b", "defect_c", "defect_d"]
SETTINGS = {                                           # (threshold, min_area), tuned on validation
    "defect_a": (0.2, 0),
    "defect_b": (0.02, 300),
    "defect_c": (0.2, 0),
    "defect_d": (0.3, 300),
}
COLOURS = {"defect_a": (255, 75, 75), "defect_b": (255, 164, 33),      # match the legend colours
           "defect_c": (28, 131, 225), "defect_d": (33, 195, 84)}
COLOUR_NAMES = {"defect_a": "red", "defect_b": "orange", "defect_c": "blue", "defect_d": "green"}
IMG_MEAN, IMG_STD = 0.449, 0.226
H, W = 128, 800



@st.cache_resource
def load_model():
    """Build ConvNeXt-V2-Tiny + FPN (1 grey channel in, 4 maps out) and load the weights once."""
    model = smp.FPN(encoder_name=ENCODER, encoder_weights=None, in_channels=1, classes=4)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    model.eval()
    return model


def preprocess(img):
    grey = np.array(img.convert("L"), dtype=np.float32)          # channels are identical, so L = channel 0
    resized = grey.shape != (H, W)
    if resized:
        grey = np.array(Image.fromarray(grey).resize((W, H), Image.BILINEAR), dtype=np.float32)
    x = (grey / 255.0 - IMG_MEAN) / IMG_STD
    return torch.from_numpy(x.astype(np.float32))[None, None], grey, resized   # (1, 1, 128, 800)


@torch.no_grad()
def predict(model, x, tta):
    probs = torch.sigmoid(model(x))
    if tta:                                                       # flip, predict, flip back, average
        for dims in ([3], [2], [2, 3]):
            probs += torch.sigmoid(model(torch.flip(x, dims=dims))).flip(dims=dims)
        probs /= 4
    return probs[0].numpy()                                       # (4, 128, 800)


def mask_to_rle(mask):
    pixels = np.concatenate([[0], mask.flatten(order="F"), [0]])
    changes = np.where(pixels[1:] != pixels[:-1])[0] + 1
    starts, ends = changes[0::2], changes[1::2]
    return " ".join(f"{s} {l}" for s, l in zip(starts, ends - starts))


def overlay(grey, masks):
    rgb = np.stack([grey] * 3, axis=-1)
    for d, m in masks.items():
        on = m == 1
        rgb[on] = 0.45 * rgb[on] + 0.55 * np.array(COLOURS[d], dtype=np.float32)
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8))


@st.cache_data(show_spinner=False, max_entries=20)
def analyse(image_bytes, tta):
    """Run the whole pipeline on one image; cached so re-runs of the page are instant."""
    img = Image.open(io.BytesIO(image_bytes))
    t0 = time.time()
    x, grey, resized = preprocess(img)
    probs = predict(load_model(), x, tta)
    masks, rows, rles = {}, [], []
    for c, d in enumerate(DEFECT_TYPES):
        threshold, min_area = SETTINGS[d]
        m = (probs[c] > threshold).astype(np.uint8)
        if m.sum() < min_area:                                    # small blobs = likely false alarms
            m[:] = 0
        masks[d] = m
        rows.append({"Type": d, "Colour": COLOUR_NAMES[d], "Found": "yes" if m.any() else "no",
                     "Pixels": int(m.sum()), "Max probability": f"{float(probs[c].max()):.3f}"})
        rle = mask_to_rle(m)
        rles.append(f"{d}: {rle if rle else '(empty)'}")
    original = Image.fromarray(grey.clip(0, 255).astype(np.uint8))
    return overlay(grey, masks), original, rows, "\n".join(rles), time.time() - t0, resized


# ---- page ----
load_model()                                          # cached: slow only the first time
loading.empty()                                       # model ready: remove the loading message

uploaded = st.file_uploader("Steel image", type=["jpg", "jpeg", "png"])
image_bytes = uploaded.getvalue() if uploaded else None

examples = sorted(f for f in os.listdir("examples") if f.lower().endswith((".jpg", ".jpeg", ".png"))) \
    if os.path.isdir("examples") else []
if examples and image_bytes is None:
    choice = st.selectbox("…or try an example", ["(none)"] + examples)
    if choice != "(none)":
        with open(os.path.join("examples", choice), "rb") as f:
            image_bytes = f.read()

tta = st.checkbox("4-view flip TTA (about 4× slower, slightly more accurate)", value=True)

if image_bytes is None:
    st.info("Upload an image to see the predicted defects.")
else:
    try:
        with st.spinner("Finding defects…"):
            result, original, rows, rle_text, seconds, resized = analyse(image_bytes, tta)
    except Exception as e:
        st.error(f"Could not process this image: {e}")
    else:
        found = [r for r in rows if r["Found"] == "yes"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Defect types found", f"{len(found)} of 4")
        m2.metric("Defect pixels", f"{sum(r['Pixels'] for r in rows):,}")
        m3.metric("Time on CPU", f"{seconds:.1f} s")

        tab_pred, tab_orig = st.tabs(["Predicted defects", "Original image"])
        with tab_pred:
            st.image(result, width="stretch")
        with tab_orig:
            st.image(original, width="stretch")

        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.write("Masks as RLE (submission format)")
        st.code(rle_text, language=None)
        note = "4-view TTA" if tta else "single view"
        note += " · image resized to 128 × 800" if resized else ""
        st.caption(note)
