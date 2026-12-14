import os
import json
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk
from ultralytics import YOLO
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- 1. Load Models & Class Names ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "efficientnet_vcor_best.pth")
CLASSES_PATH = os.path.join(BASE_DIR, "class_names.json")

DEFAULT_CLASSES = [
    "beige", "black", "blue", "brown", "gold", "green", "grey",
    "orange", "pink", "purple", "red", "silver", "tan", "white", "yellow"
]

if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)
else:
    class_names = DEFAULT_CLASSES

device = torch.device("cpu")

# Load EfficientNet-B0 color classifier
color_model = models.efficientnet_b0(weights=None)
color_model.classifier[1] = nn.Linear(color_model.classifier[1].in_features, len(class_names))
if os.path.exists(MODEL_PATH):
    color_model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
color_model.eval()

# Load YOLOv8n object detector
yolo_model = YOLO("yolov8n.pt")

img_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_car_color(crop_bgr):
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)
    tensor_img = img_transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = color_model(tensor_img)
        _, pred_idx = torch.max(outputs, 1)
    return class_names[pred_idx.item()]

# --- 2. Main Detection & Visualization Function ---
def process_image():
    if not os.path.exists(MODEL_PATH):
        messagebox.showerror("Missing Model", "Please place 'efficientnet_vcor_best.pth' in D:\\car-color-detector\\!")
        return

    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")])
    if not file_path:
        return

    orig_bgr = cv2.imread(file_path)
    out_bgr = orig_bgr.copy()

    results = yolo_model(orig_bgr, verbose=False)[0]

    blue_cars = 0
    other_cars = 0
    people_count = 0

    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = yolo_model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if label == "car":
            car_crop = orig_bgr[max(0, y1):y2, max(0, x1):x2]
            if car_crop.size == 0:
                continue

            pred_color = predict_car_color(car_crop)

            if pred_color.lower() == "blue":
                blue_cars += 1
                # Red rectangle for blue cars (BGR: 0, 0, 255)
                cv2.rectangle(out_bgr, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(out_bgr, "Blue Car", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                other_cars += 1
                # Blue rectangle for other cars (BGR: 255, 0, 0)
                cv2.rectangle(out_bgr, (x1, y1), (x2, y2), (255, 0, 0), 3)
                cv2.putText(out_bgr, f"{pred_color.capitalize()} Car", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        elif label == "person":
            people_count += 1
            cv2.rectangle(out_bgr, (x1, y1), (x2, y2), (0, 200, 0), 2)

    total_cars = blue_cars + other_cars

    # Update Side-by-Side Previews
    show_preview(orig_bgr, orig_img_label)
    show_preview(out_bgr, out_img_label)

    # Update Summary Text
    stats_label.config(
        text=f"Total Cars: {total_cars}  (Blue: {blue_cars} | Other: {other_cars})    |    People at Signal: {people_count}"
    )

    # Update Bar Chart Visualization
    update_chart(blue_cars, other_cars, people_count)

def show_preview(bgr_img, widget):
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)
    pil_img.thumbnail((460, 340))
    tk_img = ImageTk.PhotoImage(pil_img)
    widget.config(image=tk_img)
    widget.image = tk_img

def update_chart(blue_c, other_c, people_c):
    ax.clear()
    categories = ["Blue Cars\n(Red Box)", "Other Cars\n(Blue Box)", "People\n(Green Box)"]
    counts = [blue_c, other_c, people_c]
    colors = ["#e63946", "#1d3557", "#2a9d8f"]

    bars = ax.bar(categories, counts, color=colors, width=0.5)
    ax.set_title("Traffic Signal Detection Breakdown", fontsize=11, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(counts) + 1)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + 0.1, int(yval), ha="center", fontweight="bold")

    canvas.draw()

# --- 3. Build Tkinter GUI Window ---
root = tk.Tk()
root.title("Car Colour Detection & Traffic Signal Counter")
root.geometry("1020x760")
root.configure(bg="#f4f6f9")

header = tk.Label(root, text="Traffic Signal Car Colour & Pedestrian Detector",
                  font=("Arial", 16, "bold"), bg="#f4f6f9", fg="#1d3557")
header.pack(pady=10)

upload_btn = tk.Button(root, text="Select Traffic Image", command=process_image,
                       font=("Arial", 12, "bold"), bg="#1d3557", fg="white", padx=16, pady=6)
upload_btn.pack(pady=5)

# Side-by-Side Preview Frame
preview_frame = tk.Frame(root, bg="#f4f6f9")
preview_frame.pack(pady=10)

left_box = tk.LabelFrame(preview_frame, text="Input Image Preview", font=("Arial", 10, "bold"), bg="white", width=470, height=360)
left_box.grid(row=0, column=0, padx=10)
left_box.pack_propagate(False)
orig_img_label = tk.Label(left_box, bg="white")
orig_img_label.pack(expand=True)

right_box = tk.LabelFrame(preview_frame, text="Detected Output (Red Box = Blue Car | Blue Box = Other)",
                          font=("Arial", 10, "bold"), bg="white", width=470, height=360)
right_box.grid(row=0, column=1, padx=10)
right_box.pack_propagate(False)
out_img_label = tk.Label(right_box, bg="white")
out_img_label.pack(expand=True)

stats_label = tk.Label(root, text="Upload an image to see car and people counts",
                       font=("Arial", 13, "bold"), bg="#f4f6f9", fg="#2b2d42")
stats_label.pack(pady=8)

# Embedded Matplotlib Chart
fig, ax = plt.subplots(figsize=(6.5, 2.3), dpi=100)
fig.patch.set_facecolor("#f4f6f9")
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(pady=5)
update_chart(0, 0, 0)

root.mainloop()
