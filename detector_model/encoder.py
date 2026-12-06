"""Existing MobileNet-v2 encoder layout, using installed torchvision."""
import torch
from torch import nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class image_encoder(nn.Module):
    def __init__(self, backbone="mobilenet2", pretrained=True):
        super().__init__()
        if backbone != "mobilenet2":
            raise ValueError("This pipeline uses the existing mobilenet2 detector")
        self.base_net = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained else None)
        self.base_net.classifier = nn.Sequential(*list(self.base_net.classifier.children())[:-1])
        self.img_feature_size = 1280

    def forward(self, x):
        return torch.flatten(self.base_net(x), start_dim=1)
