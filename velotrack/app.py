import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
import math
from dataclasses import dataclass, field
from typing import List, Tuple
from ultralytics import YOLO

st.set_page_config(page_title="VeloTrack AI", layout="wide")

VEHICLE_CLASSES = [2, 3, 5, 7]

# -------------------------------
# TRACK CLASS
# -------------------------------
@dataclass
class Track:
    id: int
    class_id: int
    cx: float
    cy: float
    box: Tuple[int,int,int,int]
    speeds: List[float] = field(default_factory=list)
    last_time: float = 0.0

    @property
    def avg_speed(self):
        return np.mean(self.speeds) if self.speeds else 0


# -------------------------------
# DETECTOR
# -------------------------------
class Detector:
    def __init__(self, road_width=15):
        self.tracks = {}
        self.next_id = 1
        self.road_width = road_width

    def update(self, detections, frame_width, current_time):
        new_tracks = {}

        for d in detections:
            cx, cy = d["cx"], d["cy"]
            matched = False

            for tid, trk in self.tracks.items():
                if trk.class_id != d["class_id"]:
                    continue

                dist = math.hypot(cx - trk.cx, cy - trk.cy)

                if dist < 80:
                    if trk.last_time != 0:
                        dt = current_time - trk.last_time
                        if dt > 0:
                            mpp = self.road_width / frame_width
                            dx = (cx - trk.cx) * mpp
                            dy = (cy - trk.cy) * mpp
                            speed = math.hypot(dx, dy) / dt * 3.6

                            if 1 < speed < 200:
                                trk.speeds.append(speed)
                                if len(trk.speeds) > 10:
                                    trk.speeds.pop(0)

                    trk.cx, trk.cy = cx, cy
                    trk.box = d["box"]
                    trk.last_time = current_time

                    new_tracks[tid] = trk
                    matched = True
                    break

            if not matched:
                new_tracks[self.next_id] = Track(
                    id=self.next_id,
                    class_id=d["class_id"],
                    cx=cx,
                    cy=cy,
                    box=d["box"],
                    last_time=current_time
                )
                self.next_id += 1

        self.tracks = new_tracks

    def draw(self, frame):
        for trk in self.tracks.values():
            x,y,w,h = trk.box
            speed = trk.avg_speed
            color = (0,255,0) if speed < 60 else (0,0,255)

            cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
            cv2.putText(frame, f"{int(speed)} km/h",
                        (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2)
        return frame


# -------------------------------
# UI
# -------------------------------
st.title("🚦 VeloTrack AI (Smooth + Accurate)")

uploaded = st.file_uploader("Upload Video", type=["mp4","avi","mov"])

if uploaded:
    if st.button("▶ Process Video"):

        model = YOLO("yolov8m.pt")

        # Save input video
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
            tfile.write(uploaded.read())
            input_path = tfile.name

        cap = cv2.VideoCapture(input_path)

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(3))
        height = int(cap.get(4))

        # Output video path
        output_path = input_path.replace(".mp4", "_output.mp4")

        # ✅ Codec fix (mp4 compatible)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        detector = Detector()

        progress = st.progress(0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            results = model(
                frame,
                conf=0.25,
                imgsz=640,
                classes=VEHICLE_CLASSES
            )[0]

            detections = []
            if results.boxes is not None:
                for box in results.boxes:
                    x1,y1,x2,y2 = map(int, box.xyxy[0])
                    detections.append({
                        "cx": (x1+x2)//2,
                        "cy": (y1+y2)//2,
                        "box": (x1,y1,x2-x1,y2-y1),
                        "class_id": int(box.cls[0])
                    })

            detector.update(detections, frame.shape[1], current_time)
            frame = detector.draw(frame)

            out.write(frame)

            count += 1
            progress.progress(count / max(total_frames,1))

        cap.release()
        out.release()

        # ⏳ Ensure file is written
        time.sleep(1)

        # Cleanup input
        try:
            os.unlink(input_path)
        except:
            pass

        st.success("✅ Processing Done!")

        # ✅ FIXED VIDEO DISPLAY
        if os.path.exists(output_path):
            st.video(output_path)

            # 🔥 BONUS: Download button
            with open(output_path, "rb") as f:
                st.download_button(
                    "⬇ Download Processed Video",
                    f,
                    file_name="output.mp4"
                )
        else:
            st.error("❌ Video not generated properly")