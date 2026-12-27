# Pothole Detector for Indian Roads

Detects potholes in road photos with YOLOv8n, estimates rough severity, shows the location on a map and exports a CSV report.

## Data

[RDD2022 India Pothole D40](https://www.kaggle.com/datasets/vidishbijalwan/rdd2022-india-pothole-d40), a user-made subset of the RDD2022 road damage dataset (Arya et al.). Only the pothole class (D40) is used. The data is split 80/20 into training and validation and is not included here.

## Results (validation set)

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.53 | 0.48 | 0.47 | 0.19 |

This is an early baseline: about half of the detections are correct and about half of the labelled potholes are found.

## Limitations

- Trained only on potholes, so cracks and road collapse are not handled.
- Small or distant potholes can be missed, and some detections have low confidence.
- Severity is a rough rule based on box size, which depends on camera distance.
- Latitude and longitude are typed in by the user, not read from the photo.

## Run

```
pip install -r requirements.txt
# unzip the dataset into dataset/
python prepare.py
python train.py        # a GPU is recommended
# copy best.pt into the project folder
streamlit run app.py
```
