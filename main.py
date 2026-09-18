
from pathlib import Path

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "content" / "runs" / "detect" / "train" / "weights" / "best.pt"
IMAGE_PATH = BASE_DIR / "datasets" / "DO-XE-39" / "test" / "images" / (
    "bai15_jpg.rf.8beebbd6bac2541cfe2a63c1968f84bc.jpg"
)

# Load a model
model = YOLO(str(MODEL_PATH))
# Run batched inference on a list of images

results = model.predict(str(IMAGE_PATH), conf=0.25, save=True)  # predict on an image
# Process results list
for result in results:
    ##boxes = result.boxes  # Boxes object for bounding box outputs
    ##masks = result.masks  # Masks object for segmentation masks outputs
    ##keypoints = result.keypoints  # Keypoints object for pose outputs
   ##probs = result.probs  # Probs object for classification outputs
    ##obb = result.obb  # Oriented boxes object for OBB outputs
    result.show()  # display to screen
    result.save(filename="result_4.jpg")  # save to disk

