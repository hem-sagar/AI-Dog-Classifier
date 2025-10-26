import time
import cv2
import numpy as np
from ultralytics import YOLO
from picamera2 import Picamera2, Preview
import os

print("Loading YOLOv8 Nano model...")
model = YOLO("yolov8n.pt") 
print("Model loaded successfully!")

print("Initializing Picamera2...")
picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(main={"size": (640, 480)}))
picam2.start()
print("Camera started successfully!")


frame_count = 0
last_log = time.time()
DOG_CLASS_ID = 16  


try:
    while True:
        frame = picam2.capture_array()
        if frame is None or frame.size == 0:
            print("Empty frame captured, skipping...")
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        results = model(frame, verbose=False)
        annotated = results[0].plot()

        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            if cls == DOG_CLASS_ID and conf > 0.5:
                print(f"Dog detected (conf {conf:.2f})")

        if os.environ.get("DISPLAY"):
            cv2.imshow("YOLOv8 Dog Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Stopped by user.")
                break
        else:
            if frame_count % 50 == 0:
                cv2.imwrite("yolo_output.jpg", annotated)
                print("Saved frame to yolo_output.jpg")

        frame_count += 1
        now = time.time()
        if now - last_log >= 1:
            fps = frame_count / (now - last_log)
            print(f"{fps:.2f} FPS")
            frame_count = 0
            last_log = now

except KeyboardInterrupt:
    print("\nStopped by user (Ctrl+C).")
finally:
    picam2.stop()
    cv2.destroyAllWindows()
    print("Camera stopped and cleaned up.")
