import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from picamera2 import Picamera2, Preview
import cv2
import numpy as np
from collections import deque, Counter
from pathlib import Path


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.mobilenet_v2(weights=None)
num_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_features, 2)

model_path = Path("dog_classifier_mobilenet_best.pt")
if model_path.exists():
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    print("Loaded dog_classifier_mobilenet_best.pt")
else:
    raise FileNotFoundError("Model not found!")

model.to(device)
model.eval()
classes = ["dog", "not_dog"]


preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(main={"size": (224, 224)}))
picam2.start_preview(Preview.NULL)
picam2.start()
print("PiCamera2 started. Press Ctrl+C to stop.")

CONF_THRESHOLD = 0.70
recent_preds = deque(maxlen=5)
frame_count = 0
last_logged = time.time()

try:
    with torch.no_grad():
        while True:
            frame = picam2.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=10)

            input_tensor = preprocess(frame).unsqueeze(0).to(device)
            outputs = model(input_tensor)
            probs = F.softmax(outputs[0], dim=0)
            conf, pred = torch.max(probs, dim=0)
            confidence = conf.item()
            label = classes[pred.item()]

            if confidence < CONF_THRESHOLD:
                label = "uncertain"

            recent_preds.append(label)
            smoothed_label = Counter(recent_preds).most_common(1)[0][0]

            color = (0, 255, 0) if smoothed_label == "dog" else (0, 0, 255)
            if smoothed_label == "uncertain":
                color = (255, 255, 0)
            text = f"{smoothed_label.upper()} ({confidence*100:.1f}%)"
            cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2)

            cv2.imshow("Dog Classifier", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            frame_count += 1
            now = time.time()
            if now - last_logged >= 1:
                fps = frame_count / (now - last_logged)
                print(f"{fps:.2f} FPS | {text}")
                frame_count = 0
                last_logged = now

except KeyboardInterrupt:
    print("Stopped by user.")
finally:
    cv2.destroyAllWindows()
    picam2.stop()
    print("Camera released.")
