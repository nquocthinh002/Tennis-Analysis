from ultralytics import YOLO

model = YOLO('./yolo26n.pt')

results = model.track('./input_videos/input_video.mp4', conf=0.02, save=True, show=True)

for r in results:
    boxes = r.boxes  # Boxes object for bbox outputs
    masks = r.masks  # Masks object for segment masks outputs
    probs = r.probs  # Class probabilities for classification outputs
    print(boxes)
    print(masks)
    print(probs)
    break