# Car Colour Detection & Traffic Signal Counter

A two-stage computer vision desktop application built with **PyTorch**, **YOLOv8n**, **EfficientNet-B0**, and **OpenCV** (without TensorFlow) to detect vehicles and pedestrians at traffic signals, classify car paint colors, and visualize detection metrics in real time.

## Features
* **Two-Stage Detection & Classification Pipeline:**
  * **Stage 1 (`YOLOv8n`):** Detects and counts pedestrians (`person`) and locates individual vehicles (`car`) in traffic scenes.
  * **Stage 2 (`EfficientNet-B0`):** Fine-tuned on the **VCoR (Vehicle Color Recognition)** dataset to classify each cropped vehicle across 15 paint colors.
* **Color-Coded Bounding Boxes:**
  * **Red Rectangle:** Highlighted around **Blue Cars**.
  * **Blue Rectangle:** Highlighted around **Other Colored Cars** (with predicted color label).
  * **Green Rectangle:** Highlighted around **Pedestrians**.
* **Interactive Desktop GUI (`Tkinter` + `Matplotlib`):**
  * Side-by-side preview of the original input image and annotated output image.
  * Live count summary of total cars (Blue vs. Other) and pedestrians.
  * Embedded bar chart showing the real-time detection breakdown.

## Project Structure
```text
car-color-detector/
├── app.py                        # Main Tkinter GUI and two-stage inference pipeline
├── efficientnet_vcor_best.pth    # Fine-tuned EfficientNet-B0 model weights (VCoR)
├── class_names.json              # Ordered list of 15 VCoR car color labels
├── yolov8n.pt                    # Pre-trained YOLOv8n object detection weights
└── README.md                     # Project documentation
```

## Datasets & Pre-Training
* **[VCoR (Vehicle Color Recognition) Dataset](https://kaggle.com):** ~10,500 vehicle images across 15 colors (`train` / `val` / `test` split) used to fine-tune EfficientNet-B0 on Kaggle GPU.
* **ImageNet:** Pre-trained backbone weights (`EfficientNet_B0_Weights.DEFAULT`) used for transfer learning.
* **COCO:** Pre-trained weights for `YOLOv8n` vehicle and pedestrian detection.

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/divya-11-05/car-color-detector.git
   cd car-color-detector
   ```

2. **Install required dependencies:**
   ```bash
   pip install torch torchvision ultralytics opencv-python pillow matplotlib
   ```

3. **Run the GUI application:**
   ```bash
   python app.py
   ```

4. Click **Select Traffic Image** and choose any `.jpg`, `.jpeg`, `.png`, or `.bmp` traffic photo to run detection and view counts.
