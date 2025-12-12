import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from dataset import HandwriteDataset
from model import UNet
import torchvision

class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        loss = torch.sqrt(diff * diff + self.eps * self.eps)
        return loss.mean()

def train_model(args):
    # 1. Setup Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 2. Prepare Data
    full_dataset = HandwriteDataset(
        img_dir=args.train_img_dir,
        label_dir=args.train_label_dir,
        size=(args.img_size, args.img_size),
        is_train=True
    )

    # Split into train and validation (90% train, 10% val)
    n_val = int(len(full_dataset) * 0.1)
    n_train = len(full_dataset) - n_val
    train_set, val_set = random_split(full_dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    print(f'Training images: {n_train}, Validation images: {n_val}')

    # 3. Initialize Model
    model = UNet(n_channels=3, n_classes=3, bilinear=True)
    model.to(device)
    
    # Use DataParallel for multi-GPU training
    if torch.cuda.device_count() > 1:
        print(f'Using {torch.cuda.device_count()} GPUs')
        model = nn.DataParallel(model)
    else:
        print('Using single GPU or CPU')

    # 4. Optimizer and Loss
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    criterion = CharbonnierLoss()
    # criterion = nn.MSELoss() # Or L1Loss, or Perceptual Loss 

    # 5. Logging
    writer = SummaryWriter(log_dir=args.log_dir)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # 6. Training Loop
    global_step = 0
    best_val_loss = float('inf')
    scaler = torch.amp.GradScaler('cuda')

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        with tqdm(total=n_train, desc=f'Epoch {epoch + 1}/{args.epochs}', unit='img') as pbar:
            for batch in train_loader:
                images, true_masks = batch
                images = images.to(device)
                true_masks = true_masks.to(device)

                # Forward pass
                with torch.amp.autocast('cuda'):
                    masks_pred = model(images)
                    loss = criterion(masks_pred, true_masks)

                # Backward and optimize
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                pbar.set_postfix(**{'loss (batch)': loss.item()})
                pbar.update(images.shape[0])
                
                global_step += 1
                epoch_loss += loss.item()
                writer.add_scalar('Loss/train', loss.item(), global_step)

        # Validation
        val_loss = evaluate(model, val_loader, criterion, device)
        writer.add_scalar('Loss/val', val_loss, global_step)
        print(f'Validation Loss: {val_loss:.4f}')

        # Update Scheduler
        scheduler.step(val_loss)

        # Save sample images to TensorBoard
        writer.add_images('images', images[:4], global_step)
        writer.add_images('masks/true', true_masks[:4], global_step)
        writer.add_images('masks/pred', masks_pred[:4], global_step)

        # Save Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Save model (handle DataParallel wrapper)
            model_to_save = model.module if hasattr(model, 'module') else model
            torch.save(model_to_save.state_dict(), os.path.join(args.checkpoint_dir, 'best_model.pth'))
            print(f'Saved best model with val loss: {val_loss:.4f}')
        
        # Save latest
        model_to_save = model.module if hasattr(model, 'module') else model
        torch.save(model_to_save.state_dict(), os.path.join(args.checkpoint_dir, 'latest_model.pth'))

    writer.close()

def evaluate(model, dataloader, criterion, device):
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in dataloader:
            images, true_masks = batch
            images = images.to(device)
            true_masks = true_masks.to(device)

            masks_pred = model(images)
            loss = criterion(masks_pred, true_masks)
            val_loss += loss.item()
    
    return val_loss / len(dataloader)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train U-Net for Handwriting Removal')
    parser.add_argument('--train_img_dir', type=str, default='data/train', help='Path to training images')
    parser.add_argument('--train_label_dir', type=str, default='data/train_label', help='Path to training labels')
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--img_size', type=int, default=1024, help='Image size (must be divisible by 16)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='runs', help='Directory for TensorBoard logs')
    
    args = parser.parse_args()
    train_model(args)
