import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import Compose, ToPILImage, Resize, ToTensor, Normalize
import timm
from torchsummary import summary
import json
from pprintpp import pprint

import random
import cv2
import numpy as np
import matplotlib.pyplot as plt

class KeypointsDataset(Dataset):
    def __init__(self, image_dir, data_file, transforms=None):
        self.image_dir = image_dir
        self.transforms = transforms
        with open(data_file, 'r') as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image = cv2.imread(f'{self.image_dir}/{item["id"]}.png')
        old_h, old_w = image.shape[:2]

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        keypoints = np.array(item['kps']).flatten().astype(np.float32)
        
        if (self.transforms):
            image = self.transforms(image)
            # print(image.shape)
            _, new_h, new_w = image.shape
            keypoints[::2] *= new_w / old_w #Adjust x coordinates
            keypoints[1::2] *= new_h / old_h #Adjust y coordinates
        
        return image, keypoints


if __name__ == '__main__':
    # model = timm.create_model('mobilenetv3_small_050', pretrained=True)
    # print(model)
    # summary(model)
    transforms = Compose([
        ToPILImage(),
        Resize((224, 224)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_dataset = KeypointsDataset('D:/AI/datasets/tennis_court_det/images', 'D:/AI/datasets/tennis_court_det/data_val.json', transforms=transforms)

    idx = random.randrange(len(val_dataset))
    image, keypoints = val_dataset[idx]
    # print(keypoints)
    # print(type(image))
    # print(image.shape)
    # print(image)
    keypoints = keypoints.reshape(-1, 2).astype(np.int32)
    image = image.permute(1, 2, 0).cpu().numpy()
    image = (image * 255).astype(np.uint8).copy()
    for iter, keypoint in enumerate(keypoints):
        cv2.putText(image, str(iter), (keypoint[0], keypoint[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.circle(image, tuple(keypoint), 2, (0,0,255), -1)
    

    plt.imshow(image)
    plt.show()
    # cv2.imshow('image', image)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()