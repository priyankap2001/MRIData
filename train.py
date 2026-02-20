from ultralytics import YOLO

def main():
    model = YOLO("yolov8n-seg.pt")

    model.train(
        data="C:/Users/priya/PycharmProjects/MRIData/coco8-pose.yaml",
        epochs=20,
        imgsz=640,
        batch=4,
    )

if __name__ == "__main__":
    main()