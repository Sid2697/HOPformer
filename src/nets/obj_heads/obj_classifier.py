import torch
import torch.nn as nn


class ObjClassifier(nn.Module):
    def __init__(self, feature_dim=1536, num_classes=11):
        super(ObjClassifier, self).__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.feature_dim, self.num_classes)

    def forward(self, x):
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
