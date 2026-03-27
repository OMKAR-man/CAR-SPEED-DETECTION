# 🚦 VeloTrack AI — YOLO Vehicle Speed Detection

A professional Streamlit app using **YOLOv8** for vehicle detection and centroid+IoU tracking to measure vehicle speeds from any traffic video.

---

## 🚀 Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch
streamlit run app.py
```

App opens at **http://localhost:8501**

> **First run:** YOLOv8 weights (~6MB for nano) auto-download from Ultralytics.

---

## ⚙️ How It Works

| Step | Technology |
|------|-----------|
| **Vehicle detection** | YOLOv8 (nano/small/medium) — COCO-trained |
| **Multi-object tracking** | Centroid + IoU nearest-match tracker |
| **Speed estimation** | Pixel displacement × pixel-to-metre calibration × FPS |
| **Violation flagging** | Avg speed > configured speed limit |

**Speed formula:**
```
speed (km/h) = pixel_displacement × (road_width_m / road_width_px) × fps × 3.6
```

---

## 📐 Calibration Tips

Set **Road Width (m)** in the sidebar to the real-world width of the road visible in frame:

| Scene | Width |
|-------|-------|
| Single lane | ~3.5 m |
| Two lanes | ~7 m |
| Four-lane highway | ~14 m |

---

## 🎨 Detection Visuals

- **Colour-coded boxes** per vehicle class (car/truck/bus/motorcycle/bicycle)
- **Gradient motion trail** showing trajectory
- **Speed pill label** above each vehicle
- **Red pulsing outline** for speed violations
- **Corner tick marks** on bounding boxes
- **HUD panel** showing live tracked/detected counts
- **Class + confidence chip** inside each box

---

## 🎛️ Settings

| Setting | Description |
|---------|-------------|
| Road Width (m) | Calibrates pixel→metre conversion |
| Speed Limit | Threshold for violation flagging |
| YOLO Confidence | Detection sensitivity (0.35 default) |
| YOLO Model | nano (fast) / small (balanced) / medium (accurate) |
| Processing Width | Resolution for inference (480px default) |
| Frame Skip | Process every Nth frame for speed |

---

## 📦 Dependencies

- `ultralytics` — YOLOv8 models
- `streamlit` — web UI
- `opencv-python-headless` — video I/O + drawing
- `torch` / `torchvision` — YOLO backend
- `numpy`, `pandas` — data processing
