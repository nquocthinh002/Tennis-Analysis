from ultralytics import YOLO

model = YOLO('./yolo26n.pt')
model.train(data='../../datasets/tennis/data.yaml', epochs=100, imgsz=640)
metrics = model.val()
print(metrics.box.map)