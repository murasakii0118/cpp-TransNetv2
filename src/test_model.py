import torch
import cv2
import numpy as np

model = torch.jit.load("inference/transnetv2_scripted_dynamic.pt")
model.eval()

cap = cv2.VideoCapture("example/test.mp4")
frames = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.resize(frame, (48, 27))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frames.append(frame)
cap.release()

print(f"Loaded {len(frames)} frames")

frames = np.array(frames, dtype=np.uint8)
input_tensor = torch.tensor(frames).unsqueeze(0)

print(f"Input shape: {input_tensor.shape}")

with torch.no_grad():
    one_hot, many_hot = model(input_tensor)

print(f"Output[0] (one_hot) shape: {one_hot.shape}")
print(f"Output[1] (many_hot) shape: {many_hot.shape}")