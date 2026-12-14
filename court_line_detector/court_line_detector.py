import torch
import cv2 
from torchvision.transforms import Compose, Resize, Normalize, ToPILImage, ToTensor
import timm
import numpy as np
from utils import get_mid2points

class CourtLineDetector:
    def __init__(self, model_path):
        self.model = timm.create_model('mobilenetv3_small_050', pretrained=False, num_classes=14*2)
        self.model.load_state_dict(torch.load(model_path, map_location='cpu')['model'])
        self.model.eval()
        self.transform = Compose([
            ToPILImage(),
            Resize((224, 224)),
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])   

    def get_zones(self, keypoints):
        points = np.array(keypoints).reshape(-1, 2)
        
        zones = [
            points[[0, 4, 5, 2]],     # left_outer_zone
            points[[6, 1, 3, 7]],     # right_outer_zone
            points[[4, 6, 9, 8]],       # top_middle_zone
            points[[10, 5, 7, 11]],     # bottom_middle_zone
            points[[8, 12, 13, 10]],   # left_service_box
            points[[9, 12, 13, 11]],   # right_service_box
        ]
        return zones

    def get_keypoints_on_video(self, frames, max_frames=50):
        num_frames = min(max_frames, len(frames))
        all_keypoints = []
        for iter in range(num_frames):
            keypoints = self.predict(frames[iter])
            all_keypoints.append(keypoints)
        all_keypoints = np.array(all_keypoints)

        keypoints = np.mean(all_keypoints, axis=0).astype(np.int32)
        return keypoints     

    def predict(self, image):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = self.transform(image_rgb).unsqueeze(0)
        with torch.no_grad():
            outputs = self.model(image_tensor)
        keypoints = outputs.squeeze().cpu().numpy()
        original_h, original_w, _ = image.shape
        keypoints[::2] *= original_w / 224.0
        keypoints[1::2] *= original_h / 224.0

        return keypoints

    def draw_keypoints_on_video(self, video_frames, keypoints, radius=8, color=(0, 0, 255), thickness=-1):
        output_video_frames = []
        for frame in video_frames:
            frame = self.draw_keypoints(frame, keypoints, radius, color, thickness)
            output_video_frames.append(frame)
        return output_video_frames

    def draw_keypoints(self, image, keypoints, radius=8, color=(0, 0, 255), thickness=-1):
        for iter in range(0, len(keypoints), 2):
            x = int(keypoints[iter])
            y = int(keypoints[iter+1])
            # cv2.putText(image, str(iter//2), (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.circle(image, (x, y), radius, color, thickness)
        return image

    def draw_zones_on_video(self, video_frames, zones, color=(255, 255, 255), thickness=8):
        output_video_frames = []
        for frame in video_frames:
            frame = self.draw_zones(frame, zones, color, thickness)
            output_video_frames.append(frame)
        return output_video_frames

    def draw_zones(self, frame, zones, color=(255, 255, 255), thickness=8):
        for zone in zones:
            cv2.polylines(frame, [np.array(zone, dtype=np.int32)], True, color, thickness)
        return frame