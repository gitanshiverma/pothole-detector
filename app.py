import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.title("Road Damage Detector")
model = YOLO("best.pt")

file = st.file_uploader("Road photo", type=["jpg", "jpeg", "png"])
lat = st.number_input("Latitude", value=28.6139, format="%.6f")
lon = st.number_input("Longitude", value=77.2090, format="%.6f")

if file:
    result = model(Image.open(file).convert("RGB"))[0]
    st.image(result.plot()[:, :, ::-1])
    rows = []
    for box in result.boxes:
        _, _, w, h = box.xywhn[0].tolist()
        area = w * h  # rough rule: depends on camera distance
        rows.append({
            "damage": result.names[int(box.cls)],
            "confidence": round(float(box.conf), 2),
            "severity": "High" if area > 0.10 else "Medium" if area > 0.03 else "Low",
            "lat": lat, "lon": lon,
        })
    if rows:
        report = pd.DataFrame(rows)
        st.dataframe(report)
        st.map(report)
        st.download_button("Download report", report.to_csv(index=False), "report.csv")
    else:
        st.info("No damage detected.")