import cv2
import numpy as np
import streamlit as st
from PIL import Image

st.title("Object Detection System")

thres = st.slider("Confidence Threshold", 0.2, 0.9, 0.5, 0.05)

with open("coco.names", "rt") as f:
    classNames = f.read().rstrip("\n").split("\n")

configPath = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
weightPath = "frozen_inference_graph.pb"

@st.cache_resource
def load_model():
    net = cv2.dnn_DetectionModel(weightPath, configPath)
    net.setInputSize(320, 320)
    net.setInputScale(1.0 / 127.5)
    net.setInputMean((127.5, 127.5, 127.5))
    net.setInputSwapRB(True)
    return net

net = load_model()

mode = st.radio("Input चुनें:", ["Photo Upload", "Camera"])
if mode == "Photo Upload":
    file = st.file_uploader("फोटो चुनें", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("फोटो खींचें")

if file is not None:
    img_rgb = np.array(Image.open(file).convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    classIds, confs, bbox = net.detect(img_bgr, confThreshold=thres)
    if len(classIds) != 0:
        for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
            label = classNames[classId - 1]
            cv2.rectangle(img_rgb, box, color=(0, 255, 0), thickness=2)
            cv2.putText(
                img_rgb,
                f"{label.upper()} {round(confidence * 100, 1)}%",
                (box[0] + 10, max(box[1] + 25, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
    st.image(img_rgb, caption="Detected Objects", use_container_width=True)
