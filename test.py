# test.py
from ultralytics import YOLO
import os

def validate_model(model_path="C:/Users/priya/PycharmProjects/MRIData/runs/segment/train/weights/best.pt"):
    # Load your trained model
    model = YOLO(model_path)

    # Validate on the dataset (uses the dataset from when you trained)
    metrics = model.val()
    print("Validation results:", metrics)

def inference_on_image(img_path, model_path="C:/Users/priya/PycharmProjects/MRIData/runs/segment/train/weights/best.pt", save_dir="output"):
    model = YOLO(model_path)


    # Run inference
    results = model(img_path)

    # Save or show results
    os.makedirs(save_dir, exist_ok=True)
    results.save(save_dir)
    print(f"Results saved to {save_dir}")

if __name__ == "__main__":
    # Example usage:
    validate_model()
    # or inference
    # inference_on_image("path/to/your/image.jpg")