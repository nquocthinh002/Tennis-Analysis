from tennis_court_keypoints_dataset import KeypointsDataset

import timm
import torch 
import argparse
import os
import numpy as np
from torchvision.transforms import Compose, ToPILImage, ToTensor, Resize, Normalize
from torch.utils.data import DataLoader
from tqdm.autonotebook import tqdm
from torch.utils.tensorboard import SummaryWriter
from torchsummary import summary
from datetime import datetime

def parse_arguments():
    parser = argparse.ArgumentParser(description='Tennis Keypoints Training Script')
    parser.add_argument('--batch_size', '-b', type=int, default=16, help='Batch size')
    parser.add_argument('--epochs', '-e', type=int, default=60, help='Total number of epochs')
    parser.add_argument('--learning-rate', '-l', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--image-size', '-s', type=int, default=224, help='Image size')
    parser.add_argument('--resume', '-r', action='store_true', help='Resume training')
    parser.add_argument('--image-dir', '-d', type=str, default='D:/AI/datasets/tennis_court_det/images', help='Dataset path')
    parser.add_argument('--data-file-train', type=str, default='D:/AI/datasets/tennis_court_det/data_train.json', help='Dataset path')
    parser.add_argument('--data-file-val', type=str, default='D:/AI/datasets/tennis_court_det/data_val.json', help='Dataset path')
    parser.add_argument('--tensorboard-dir', '-t', type=str, default='./logs_tennis_keypoints', help='Tensorboad directory')
    parser.add_argument('--checkpoint-dir', '-c', type=str, default='./checkpoints_tennis_keypoints', help='Checkpoint directory')
    parser.add_argument('--num-workers', '-n', type=int, default=4, help='num worker')
    # parser.add_argument('--es-min-delta', type=float, default=0.0, help="Early stopping's parameter: minimum change loss to qualify as an improvement")
    # parser.add_argument('--es_patience', type=int, default=0, help="Early stopping's parameter: number of epochs with no improvement after which training will be stopped.")
    return parser.parse_args()

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_transforms = Compose([
        ToPILImage(),
        Resize((args.image_size, args.image_size)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = Compose([
        ToPILImage(),
        Resize((args.image_size, args.image_size)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_params = {
        'batch_size': args.batch_size,
        'shuffle': True,
        'drop_last': True,
        'num_workers': args.num_workers,
    }

    val_params = {
        'batch_size': args.batch_size,
        'shuffle': False,
        'drop_last': False,
        'num_workers': args.num_workers,
    }

    train_set = KeypointsDataset(args.image_dir, args.data_file_train, transforms=train_transforms)
    val_set = KeypointsDataset(args.image_dir, args.data_file_val, transforms=val_transforms)

    train_loader = DataLoader(train_set, **train_params)
    val_loader = DataLoader(val_set, **val_params)

    model = timm.create_model('mobilenetv3_small_050', pretrained=True, num_classes=14*2)
    model = model.to(device)
    # print(model)
    # summary(model)

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.tensorboard_dir, exist_ok=True)

    writer = SummaryWriter(os.path.join(args.tensorboard_dir, datetime.now().strftime('%Y%M%D_%H%M%S')))
    best_val_loss = np.inf
    start_epoch = 0

    if args.resume:
        checkpoint = torch.load(os.path.join(args.checkpoint_dir, 'last_model.pt'), map_location=device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch']
        best_val_loss = checkpoint['best_val_loss']

    print(f'Train from epoch {start_epoch}')

    for epoch in range(start_epoch, args.epochs):
        #Train
        model.train()
        train_loss = 0
        train_progress_bar = tqdm(train_loader, colour='magenta')
        for iter, (images, keypoints) in enumerate(train_progress_bar):
            images = images.to(device)
            keypoints = keypoints.to(device)

            #Forward pass
            outputs = model(images)
            loss = criterion(outputs, keypoints)
            train_loss += loss.item()

            #Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            #Update progress bar
            train_progress_bar.set_description(f'Epoch:{epoch+1}/{args.epochs}, Loss:{loss.item():.4f}')

        #Write tensorboard
        train_loss /= len(train_loader)
        writer.add_scalar(tag='Train/Loss', scalar_value=train_loss, global_step=epoch)

        #Validation
        model.eval()
        val_loss = 0
        val_progress_bar = tqdm(val_loader, colour='green', desc='Validation')

        with torch.no_grad():
            for images, keypoints in val_progress_bar:
                images = images.to(device)
                keypoints = keypoints.to(device)

                outputs = model(images)
                val_loss += criterion(outputs, keypoints).item()

        val_loss /= len(val_loader)
        writer.add_scalar(tag='Val/loss', scalar_value=val_loss, global_step=epoch)

        #Save checkpoint
        checkpoint = {
            'epoch': epoch + 1,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'best_val_loss': best_val_loss
        }

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint['best_val_loss'] = best_val_loss
            torch.save(checkpoint, os.path.join(args.checkpoint_dir, 'best_model.pt'))
            print(f'::Model saved with validation loss:{val_loss:.4f}\n')
        else:
            print(f'Val_loss:{val_loss:.4f}\n')
        torch.save(checkpoint, os.path.join(args.checkpoint_dir, 'last_model.pt'))
    writer.close

            

if  __name__ == '__main__':
    args = parse_arguments()
    train(args)