# Steel surface defect segmentation

**Live app:** https://steel-defect-22f3000320.streamlit.app/

A Streamlit app that finds four types of surface defects (a, b, c, d) on 128 × 800 greyscale steel images.
It is the deployment of my project for the Kaggle competition *Industrial Surface Defect Detection*
(course BSDA2001P, roll no. 22f3000320).

## How to use

1. Open the live app. If it says the app has gone to sleep, click **"Yes, get this app back up!"** and wait about a minute.
2. Upload a steel image (JPG or PNG). Images of another size are resized to 128 × 800.
3. Keep **4-view flip TTA** ticked for the best result (about 4× slower, slightly more accurate).
4. The app shows:
   - the image with each defect type coloured: **a** red, **b** orange, **c** blue, **d** green
     (a second tab shows the original image),
   - a table with, for each type: found or not, number of pixels and the highest confidence,
   - the RLE strings in the competition's submission format.

## Model

- **v27b:** ConvNeXt-V2-Tiny encoder (timm `convnextv2_tiny.fcmae_ft_in22k_in1k`) with an FPN decoder
  (segmentation_models_pytorch), 1 input channel, 4 output maps (one per defect type).
- Best single model of the project: official validation score **0.7642**.
- The app repeats the training-time steps: grey channel, ÷ 255, normalise (mean 0.449, std 0.226),
  4-view flip TTA, then per-type thresholds and minimum areas (threshold / minimum area in pixels):
  a 0.2 / 0, b 0.02 / 300, c 0.2 / 0, d 0.3 / 300.
- The weights are stored in half precision (60 MB) to fit GitHub and are turned back into float32 when loaded.
  On a test image the predicted area changed by 2 pixels out of 8,800.
- My final Kaggle submission was a 10-model ensemble (public score 0.73523). The app uses one model
  because the ensemble needs 40 model runs per image, too slow for a free CPU.

## Run it on your own computer

```bash
python -m venv venv
# Windows: venv\Scripts\activate      Mac/Linux: source venv/bin/activate
pip install -r requirements.txt streamlit
streamlit run streamlit_app.py
```

Then open http://localhost:8501 in your browser.

## Files

| File | What it is |
|---|---|
| `streamlit_app.py` | the app |
| `v27b_fp16.pth` | model weights (half precision) |
| `requirements.txt` | Python packages (CPU-only PyTorch) |
| `.streamlit/config.toml` | dark theme |
| `.github/workflows/keep-awake.yml`, `.github/keep_awake.py` | open the app every 8 hours so it does not go to sleep |

No competition images or data are included in this repository.

Author: Rama Notani (22f3000320)
