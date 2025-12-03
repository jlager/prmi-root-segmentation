import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

import config
import models
import train

#
# convergence
#

# options
backbone = config.BACKBONE
tile_size = config.RESIZE
log_file = config.LOG_PATH.format(backbone, tile_size)
window = 5  # smoothing window size

# read log file
df = pd.read_csv(log_file)
columns = df.columns

# unpack values
best_epoch = np.argmax(df['val_dice'].astype(float)) + 1
x = df['epoch']

# initialize plot
plt.figure(figsize=(7.5, 9))

# learning rate(s)
plt.subplot(3, 1, 1)
plt.plot(x, df['lr'], label='LR', linewidth=2)
plt.axvline(best_epoch, color='gray', linestyle='--', label='Best Epoch')
plt.ylabel('Learning Rate')
plt.title('Learning Rate')
plt.legend(loc='upper right')
plt.grid()

# train/val losses
plt.subplot(3, 1, 2)
plt.semilogy(x, df['train_loss'], color='tab:blue', alpha=0.3)
plt.semilogy(x, pd.Series(df['train_loss']).rolling(window=window, min_periods=1).mean(), label='Train Loss', color='tab:blue', linewidth=2)
plt.semilogy(x, df['val_loss'], color='tab:orange', alpha=0.3)
plt.semilogy(x, pd.Series(df['val_loss']).rolling(window=window, min_periods=1).mean(), label='Val Loss', color='tab:orange', linewidth=2)
plt.axvline(best_epoch, color='gray', linestyle='--', label='Best Epoch')
plt.ylabel('Loss')
plt.title('Loss')
plt.legend(loc='upper right')
plt.grid()

# train/val dice scores
plt.subplot(3, 1, 3)
plt.plot(x, df['train_dice'], linestyle='-', color='tab:blue', alpha=0.3)
plt.plot(x, pd.Series(df['train_dice']).rolling(window=window, min_periods=1).mean(), label='Train Dice', linestyle='-', color='tab:blue', linewidth=2)
plt.plot(x, df['val_dice'], linestyle='-', color='tab:orange', alpha=0.3)
plt.plot(x, pd.Series(df['val_dice']).rolling(window=window, min_periods=1).mean(), label='Val Dice', linestyle='-', color='tab:orange', linewidth=2)
plt.axvline(best_epoch, color='gray', linestyle='--', label='Best Epoch')
plt.xlabel('Epoch')
plt.ylabel('Dice Score')
plt.title(f'Dice Score (Best: {df["val_dice"][best_epoch-1]:.4f} at epoch {best_epoch})')
plt.ylim(0.0, 1.0)
plt.legend(loc='upper left')
plt.grid()

plt.tight_layout()
plt.savefig(f'results/convergence_{backbone}_ts{tile_size}.png', dpi=300)
plt.close()

#
# examples
#

# get paths
test_image_paths, test_mask_paths = train.get_paths(split='test')

# load model
if 'model' not in locals():
    model = models.build_model(
        model_type='vit' if 'vit' in config.BACKBONE else 'unet',
        backbone=config.BACKBONE,
        tile_size=config.RESIZE,
        device=torch.device('mps'),
        pretrained=False)
checkpoint_path = config.CHECKPOINT_PATH.format(config.BACKBONE, config.RESIZE)
checkpoint = torch.load(checkpoint_path, map_location=torch.device('mps'), weights_only=True)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# plot image mask grid (n_rows, n_cols * 3)
figsize = 3
n_rows = 6
n_cols = 2
fig, axs = plt.subplots(n_rows, n_cols*3, figsize=(n_cols*3*figsize, n_rows*figsize))

for i in range(n_rows * n_cols):

    # load random image/mask pair
    while True:
        idx = np.random.randint(len(test_image_paths))
        image = train.load_image(test_image_paths[idx])
        mask = train.load_mask(test_mask_paths[idx])
        if mask.sum() > 0:
            break
    with torch.no_grad():
        image_pt = train.image_normalize(image).unsqueeze(0).to(torch.device('mps'))
        logits = model(image_pt)
    preds = logits.argmax(dim=1).squeeze(0)  # [H, W]

    row = i // n_cols
    col = (i % n_cols) * 3

    image = train.image_to_pil(image)
    axs[row, col].imshow(image)
    axs[row, col].axis('off')
    if row == 0: axs[row, col].set_title('Image', fontsize=25)

    mask = train.mask_to_pil(mask)
    axs[row, col + 1].imshow(mask, cmap='gray')
    axs[row, col + 1].axis('off')
    if row == 0: axs[row, col + 1].set_title('True', fontsize=25)

    pred = train.mask_to_pil(preds)
    axs[row, col + 2].imshow(pred, cmap='gray')
    axs[row, col + 2].axis('off')
    if row == 0: axs[row, col + 2].set_title('Pred', fontsize=25)

plt.tight_layout()
plt.savefig(f'results/examples_{config.BACKBONE}_ts{config.RESIZE}.png')
plt.close()

#
# test error
#

dataset = train.ImageDataset(test_image_paths, test_mask_paths, split='test')
dataloader = torch.utils.data.DataLoader(
    dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=False)

print(f"Loaded {len(test_mask_paths)} masks and {len(test_image_paths)} images.")

if 'model' not in locals():
    model = models.build_model(
        model_type='vit' if 'vit' in config.BACKBONE else 'unet',
        backbone=config.BACKBONE,
        tile_size=config.RESIZE,
        device=torch.device('mps'),
        pretrained=False)
checkpoint_path = config.CHECKPOINT_PATH.format(config.BACKBONE, config.RESIZE)
checkpoint = torch.load(checkpoint_path, map_location=torch.device('mps'), weights_only=True)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

dice_scores, iou_scores = [], []

for images, masks in tqdm(dataloader, desc='Evaluating'):
    images = images.to(torch.device('mps'))
    masks = masks.to(torch.device('mps'))

    with torch.no_grad():
        logits = model(images)

    dices = [train.compute_image_dice(logit, mask) for logit, mask in zip(logits, masks)]
    dice_scores.extend(dices)

    def compute_image_iou(logit, mask):
        preds = logit.argmax(dim=0)
        intersection = (preds * mask).sum()
        union = preds.sum() + mask.sum() - intersection
        iou = (intersection + 1e-6) / (union + 1e-6)
        return iou.item()
    
    ious = [compute_image_iou(logit, mask) for logit, mask in zip(logits, masks)]
    iou_scores.extend(ious)

species = sorted(set([path.split('/')[-2].split('_')[0] for path in test_image_paths]))

species_dice = {sp: [] for sp in species}
for path, dice in zip(test_image_paths, dice_scores):
    sp = path.split('/')[-2].split('_')[0]
    species_dice[sp].append(dice)

species_iou = {sp: [] for sp in species}
for path, iou in zip(test_image_paths, iou_scores):
    sp = path.split('/')[-2].split('_')[0]
    species_iou[sp].append(iou)

overall_dice = np.mean(dice_scores)
overall_iou = np.mean(iou_scores)

# readout
print('Species    | Dice   | IoU')
print('----------------------------')
for sp in species:
    mean_dice = np.mean(species_dice[sp])
    mean_iou = np.mean(species_iou[sp])
    print(f"{sp:10s} | {mean_dice:.4f} | {mean_iou:.4f}")
print('----------------------------')
print(f"Overall    | {overall_dice:.4f} | {overall_iou:.4f}")