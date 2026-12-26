# Search and Rescue Person Detection

Finds people in large drone photos of hills and forests, using YOLOv8s with tiled inference.

**Live app:** https://dronerescue-pgy9zcgml2oipfk2cuy9f3.streamlit.app  
**Demo video:** ADD_VIDEO_LINK

## Results (test set, IoU 0.5)

| Method | mAP@50 |
|---|---|
| Without tiling (photo shrunk to 640) | 0.009 |
| With tiling | **0.890** |

| Threshold | Recall | Precision |
|---|---|---|
| 0.05 | 0.946 | 0.311 |
| **0.10 (used)** | **0.944** | **0.414** |
| 0.25 | 0.917 | 0.599 |
| 0.50 | 0.869 | 0.829 |

**Why 0.10:** in a rescue, a missed person costs more than a false alarm. Raising the threshold to 0.25 removes many false alarms but lowers recall from 94.4% to 91.7%. Each detection is shown zoomed, so false alarms are quick to check.

## Small-object method

Shrinking a 4000 px wide photo to 640 px makes a 30 px person about 5 px wide. Instead:

1. The photo is cut into 640 x 640 tiles that overlap by 128 px.
2. The model runs on each tile.
3. Boxes are moved back to full-photo coordinates and duplicates are removed with non-maximum suppression (IoU 0.45).

The "without tiling" row uses the same weights, which were trained on tiles. It shows what happens when a full photo is shrunk, not how a model trained on shrunk photos would do.

## Dataset

HERIDAL, Pascal VOC version by Pasi Pyrro (https://zenodo.org/records/5662351), licence CC BY 3.0.
It was chosen because it was made for search and rescue and has very small people in large photos. No other dataset was combined with it.

- 1647 annotated photos, 3229 people
- Split by full photo, before tiling (random seed 42): 1152 train, 330 validation, 165 test
- Tiles: 5472 train, 1539 validation

**Limitation:** the split is random per photo, so similar shots from the same flight may appear in both train and test. This could make the scores optimistic.

## Setup

Web app:

    pip install -r requirements.txt
    streamlit run streamlit_app.py

API and Gradio page:

    pip install -r requirements.txt gradio fastapi "uvicorn[standard]" python-multipart
    uvicorn app:app --port 7860
    curl -F "file=@photo.jpg" "http://localhost:7860/predict?conf=0.1"

The API is not hosted yet; only the web app is deployed.

To retrain, open the training notebook in Google Colab with a T4 GPU.

## Error analysis

At threshold 0.10, 21 people were missed and there were 498 false alarms across 165 test photos.

- Most common reasons for missed people: ADD
- Most common causes of false alarms: ADD
- Results on 5 new photos: ADD

Full examples are in [training_report.md](training_report.md).
