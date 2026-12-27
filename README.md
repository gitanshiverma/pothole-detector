# Pothole Detector for Indian Roads

Detects potholes in road photos with YOLOv8n, estimates rough severity, shows the location on a map and exports a CSV report.

## Data

[RDD2022 India Pothole D40](https://www.kaggle.com/datasets/vidishbijalwan/rdd2022-india-pothole-d40), a user-made subset of the RDD2022 road damage dataset (Arya et al.). Only the pothole class (D40) is used. The data is split 80/20 into training and validation and is not included here.

## Results (validation set, 30 epochs)

| Model | Image size | Batch | mAP50 |
|---|---|---|---|
| YOLOv8n | 640 | 16 | 0.47 |
| YOLOv8s | 640 | 16 | 0.48 |
| YOLOv8n | 960 | 8 | 0.46 |

Neither a larger model nor a larger image size gave a meaningful improvement in these single runs, so YOLOv8n at 640 is used. For that model, precision is 0.53 and recall 0.48: about half of the detections are correct and about half of the labelled potholes are found.

## Failure analysis

From a visual check of a few road photos in the app (not compared against the ground-truth labels):

- Shallow, dusty potholes with the same colour as the road can be missed, even close to the camera.
- On a road with several damaged spots, only some are detected.
- A dark wet area at the roadside was detected as a pothole.
- A repaired or worn patch was detected as a pothole.
- Many detections have low confidence (about 0.25 to 0.35).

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
