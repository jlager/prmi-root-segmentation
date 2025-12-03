import torch
import segmentation_models_pytorch as smp

class UNet(torch.nn.Module):

    def __init__(
        self, 
        backbone="resnet18",
        num_classes=2,
        pretrained=False,
    ) -> None:
        
        super().__init__()
        self.model = smp.Unet(
            encoder_name=backbone,
            encoder_weights='imagenet' if pretrained else None,
            in_channels=3,
            classes=num_classes,
            activation=None,
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

def build_model(
    model_type: str,
    backbone: str,
    tile_size: int,
    device: torch.device,
    pretrained: bool = True,
) -> torch.nn.Module:

    if model_type == 'vit':
        pass
    
    if model_type == 'unet':
        return UNet(
            backbone=backbone,
            num_classes=2,
            pretrained=pretrained,
        ).to(device)