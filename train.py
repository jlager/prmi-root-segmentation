import os
import torch
import torchvision
from torchvision.transforms import v2
import glob
from PIL import Image
import math
import random
import numpy as np
from tqdm import tqdm

import models
import config

random.seed(config.SEED)
np.random.seed(config.SEED)
torch.manual_seed(config.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(config.SEED)

#
# utils
#

def get_mask_paths(split='train'):
    search_str = os.path.join("data", "PRMI_official", split, "masks_pixel_gt", "**", f"*{config.MASK_EXT}")
    mask_paths = sorted(glob.glob(search_str, recursive=True))
    return mask_paths

def msk_to_img(mask_path):
    img_path = mask_path.replace(config.MASK_EXT, config.IMAGE_EXT)
    img_path = img_path.replace('masks_pixel_gt', 'images')
    img_path = img_path.replace('GT_', '')
    return img_path

def exists(img_path, msk_path):
    return os.path.exists(img_path) and os.path.exists(msk_path)

def get_paths(split='train'):
    mask_paths = get_mask_paths(split=split)
    image_paths = [msk_to_img(p) for p in mask_paths]
    keep = [exists(i, m) for i, m in zip(image_paths, mask_paths)]
    image_paths = [p for k, p in zip(keep, image_paths) if k]
    mask_paths = [p for k, p in zip(keep, mask_paths) if k]
    return image_paths, mask_paths

def resize(tensor):
    tensor = torchvision.transforms.functional.resize(tensor, (config.RESIZE, config.RESIZE))
    return tensor

def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = torchvision.transforms.functional.pil_to_tensor(image)
    image = image.to(torch.float32) / 255.0
    image = resize(image)
    return image # [C, H, W]

def load_mask(mask_path):
    mask = Image.open(mask_path).convert("L")
    mask = torchvision.transforms.functional.pil_to_tensor(mask)
    mask = resize(mask)
    mask = (mask > 0.5).to(torch.float32)
    return mask # [1, H, W]

def image_to_pil(tensor):
    tensor = tensor.clone().detach().cpu()
    imagenet_mean = torch.tensor(config.IMAGENET_MEAN).view(-1, 1, 1)
    imagenet_std  = torch.tensor(config.IMAGENET_STD).view(-1, 1, 1)
    image = tensor * imagenet_std + imagenet_mean
    image = (image * 255).to(torch.uint8)
    image = torchvision.transforms.functional.to_pil_image(image)
    return image

def mask_to_pil(tensor):
    tensor = tensor.clone().detach().cpu()
    mask = (tensor * 255).to(torch.uint8)
    mask = torchvision.transforms.functional.to_pil_image(mask)
    return mask

#
# data
#

spatial_transform = v2.Compose([
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomVerticalFlip(p=0.5),
])

color_transform = v2.Compose([
    v2.RandomApply([v2.ColorJitter(brightness=0.5, contrast=0.5)], p=0.5),
    v2.RandomApply([v2.GaussianBlur(kernel_size=5)], p=0.5),
])

image_normalize = v2.Compose([
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
])

class ImageDataset(torch.utils.data.Dataset):
        
        def __init__(self, images, masks, split='train'):

            self.images = images
            self.masks = masks
            self.split = split

        def __len__(self):

            return len(self.images)

        def __getitem__(self, idx):

            image_path, mask_path = self.images[idx], self.masks[idx]
            image = load_image(image_path)
            mask = load_mask(mask_path)

            if self.split == 'train':

                # spatial transform
                img_mask = torch.cat([image, mask], dim=0)  # [4, H, W]
                img_mask = spatial_transform(img_mask)
                image = img_mask[:3]  # [3, H, W]
                mask = img_mask[3:4]  # [1, H, W]

                # color transform
                image = color_transform(image)
                
            # normalize
            image = image_normalize(image)

            return image, mask.squeeze(0).to(torch.long)
        
#
# loss
# 

class CELoss(torch.nn.Module):
    def __init__(self):
        super(CELoss, self).__init__()
        self.ce = torch.nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        # logits: [B, C, H, W]; targets: [B, H, W]
        return self.ce(logits, targets)
    
class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce = torch.nn.CrossEntropyLoss(reduction='none')

    def forward(self, logits, targets):
        # logits: [B, C, H, W]; targets: [B, H, W]
        ce_loss = self.ce(logits, targets)  # [B, H, W]
        probas = torch.softmax(logits, dim=1)
        targets_one_hot = torch.nn.functional.one_hot(targets, num_classes=logits.shape[1])
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()  # [B, C, H, W]
        pt = (probas * targets_one_hot).sum(dim=1)  # [B, H, W]
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

class DiceLoss(torch.nn.Module):
    
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # logits: [B, C, H, W]; targets: [B, H, W]
        num_classes = logits.shape[1]
        probas = torch.softmax(logits, dim=1)
        targets_one_hot = torch.nn.functional.one_hot(targets, num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()
        intersection = torch.sum(probas * targets_one_hot, dim=(2, 3))
        union = torch.sum(probas + targets_one_hot, dim=(2, 3))
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

class CombinedLoss(torch.nn.Module):
    
    def __init__(self, weight_entropy=0.5, weight_dice=0.5):
        super(CombinedLoss, self).__init__()
        # self.entropy = CELoss()
        self.entropy = FocalLoss()
        self.dice = DiceLoss()
        self.weight_entropy = weight_entropy
        self.weight_dice = weight_dice

    def forward(self, logits, targets):
        loss_entropy = self.entropy(logits, targets)
        loss_dice = self.dice(logits, targets)
        loss = self.weight_entropy * loss_entropy + self.weight_dice * loss_dice
        return loss_entropy, loss_dice, loss

def compute_batch_dice(logits, targets):
    # logits: [B, C, H, W]; targets: [B, H, W]
    preds = logits.argmax(dim=1).float()
    targets = targets.float()
    intersection = (preds * targets).sum(dim=(1,2))
    union = preds.sum(dim=(1,2)) + targets.sum(dim=(1,2))
    dice = (2 * intersection + 1e-6) / (union + 1e-6)
    return dice.mean().item()

def compute_image_dice(logits, targets):
    # logits: [C, H, W]; targets: [H, W]
    preds = logits.argmax(dim=0).float()
    targets = targets.float()
    intersection = (preds * targets).sum(dim=(0,1))
    union = preds.sum(dim=(0,1)) + targets.sum(dim=(0,1))
    dice = (2 * intersection + 1e-6) / (union + 1e-6)
    return dice.mean().item()

#
# training
#

# cosine lr decay scheduler with warmup -- Thanks Andrej Karpathy
def get_lr(epoch, max_lr, min_lr):
    
    # linear warmup
    if epoch < config.LR_WARMUP_EPOCHS:
        return max_lr * epoch / config.LR_WARMUP_EPOCHS

    # min learning rate
    if epoch > config.LR_DECAY_EPOCHS + config.LR_WARMUP_EPOCHS:
        return min_lr
    
    # intermediate cosine decay
    decay_ratio = (epoch - config.LR_WARMUP_EPOCHS) / (config.LR_DECAY_EPOCHS)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))

    return min_lr + coeff*(max_lr - min_lr)

#
# main
#
    
def main():
    
    # set global variables based on args
    tile_size = config.RESIZE
    backbone = config.BACKBONE
    model_type = 'vit' if 'vit' in backbone else 'unet'
    device = torch.device('mps')
    criterion = CombinedLoss(
        weight_entropy=config.ENTROPY_LOSS_WEIGHT,
        weight_dice=config.DICE_LOSS_WEIGHT)

    # create output directories
    log_path = config.LOG_PATH.format(backbone, tile_size)
    checkpoint_path = config.CHECKPOINT_PATH.format(backbone, tile_size)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    # load paths
    train_image_paths, train_mask_paths = get_paths(split='train')
    val_image_paths, val_mask_paths = get_paths(split='val')
    test_image_paths, test_mask_paths = get_paths(split='test')

    # make dataloaders
    train_dataset = ImageDataset(train_image_paths, train_mask_paths, split='train')
    val_dataset = ImageDataset(val_image_paths, val_mask_paths, split='val')
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=config.EVAL_BATCH_SIZE, shuffle=False)

    # report
    print(f"Loaded {len(train_mask_paths) + len(val_mask_paths) + len(test_mask_paths)} masks and "
          f"{len(train_image_paths) + len(val_image_paths) + len(test_image_paths)} images.")
    print(f"Training: {len(train_mask_paths)}, Validation: {len(val_mask_paths)}.")

    # build model
    model = models.build_model(
        model_type=model_type,
        backbone=backbone,
        tile_size=tile_size,
        device=device,
        pretrained=config.PRETRAINED,
    )
    params = model.parameters() # model.decoder.parameters()
    param_groups = [{'params': params, 'lr': config.MAX_LR}]
    
    # build optimizer
    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.WEIGHT_DECAY)

    # book keeping
    best_val_dice = 0.0
    columns = ['epoch', 'lr', 'train_loss', 'train_dice', 'val_loss', 'val_dice']
    with open(log_path, 'w') as log_file:
        log_file.write(','.join(columns) + '\n')

    # training loop
    for epoch in range(1, config.EPOCHS + 1):

        #
        # train
        #
        
        model.train()
        train_loss, train_dice = 0.0, 0.0

        # update learning rate
        lr = get_lr(epoch, config.MAX_LR, config.MIN_LR)
        for pg in optimizer.param_groups:
            pg['lr'] = lr
        
        # loop over training iterations
        iter_count = 0
        for images_batch, masks_batch in tqdm(
            train_loader, 
            desc=f"Epoch {epoch}/{config.EPOCHS} [Train]",
            leave=False):
            
            images_batch = images_batch.to(device)
            masks_batch  = masks_batch.to(device)

            # forward pass
            logits = model(images_batch)
            loss = criterion(logits, masks_batch)[2]
            
            # backward pass
            loss.backward()

            # optimizer step
            optimizer.step()
            optimizer.zero_grad()
            
            # accumulate metrics
            train_loss += loss.item()
            train_dice += compute_batch_dice(logits, masks_batch)

            iter_count += 1
            if iter_count >= config.MAX_TRAIN_STEPS:
                break

        train_loss = train_loss / iter_count
        train_dice = train_dice / iter_count

        #
        # validation
        #

        model.eval()
        val_loss, val_dice = 0.0, 0.0

        # loop over validation images
        with torch.no_grad():
            for images_batch, masks_batch in tqdm(
                val_loader, 
                desc=f"Epoch {epoch}/{config.EPOCHS} [Val]  ",
                leave=False):
                
                images_batch = images_batch.to(device)
                masks_batch  = masks_batch.to(device)

                # forward pass
                logits = model(images_batch)
                loss = criterion(logits, masks_batch)[2]
                
                # accumulate metrics
                val_loss += loss.item()
                val_dice += compute_batch_dice(logits, masks_batch)

        val_loss = val_loss / len(val_loader)
        val_dice = val_dice / len(val_loader)
        current_lr = optimizer.param_groups[0]['lr']

        # log metrics
        with open(log_path, 'a') as log_file:
            line = '{},{},{},{},{},{}'.format(
                epoch,
                current_lr,
                train_loss,
                train_dice,
                val_loss,
                val_dice,
            )
            log_file.write(line + '\n')

        # report
        print(f"Epoch {epoch} -- Train Loss: {train_loss:.4e}, Train Dice: {train_dice:.4f} | "
              f"Val Loss: {val_loss:.4e}, Val Dice: {val_dice:.4f}")

        # checkpoint
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_dice': best_val_dice,
            }, checkpoint_path)
            print(f"*** New best model saved with Val Dice: {best_val_dice:.4f} ***")

if __name__ == '__main__':  
    main()
