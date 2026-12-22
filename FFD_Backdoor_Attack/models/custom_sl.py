import torch
import timm
import torch.nn as nn

class ResNet(nn.Module):  # Supervised
    def __init__(self,
        num_class=2,
        **kwargs):
        super(ResNet,self).__init__()
        self.backbone_model = timm.create_model(kwargs['network'], pretrained=False)
        feature_dim = self.backbone_model.fc.in_features
        checkpoint = torch.load(kwargs['pretrained_path'], map_location="cpu")
        self.backbone_model.load_state_dict(checkpoint, strict=True)
        self.backbone_model.fc = nn.Identity()
        self.normal = nn.LayerNorm(feature_dim)
        self.header = nn.Sequential(nn.Linear(feature_dim, num_class))
    def forward(self, x):
        B, T, _, _, _ = x.size()
        x = x.flatten(0,1)
        output = self.backbone_model(x)
        output = self.normal(output)
        output = self.header(output)
        output = output.view(B,T,-1)
        return output

class EfficientNet(nn.Module):
    def __init__(self,
        num_class=2,
        **kwargs):
        super(EfficientNet,self).__init__()
        self.backbone_model = timm.create_model(kwargs['network'], pretrained=False)
        feature_dim = self.backbone_model.classifier.in_features
        checkpoint = torch.load(kwargs['pretrained_path'], map_location="cpu")
        self.backbone_model.load_state_dict(checkpoint, strict=True)
        self.backbone_model.classifier = nn.Identity()
        self.normal = nn.LayerNorm(feature_dim)
        self.header = nn.Sequential(nn.Linear(feature_dim, num_class))
    def forward(self, x):
        B, T, _, _, _ = x.size()
        x = x.flatten(0,1)
        output = self.backbone_model(x)
        output = self.normal(output)
        output = self.header(output)
        output = output.view(B,T,-1)
        return output

class Xception(nn.Module):
    def __init__(self,
        num_class=2,
        **kwargs):
        super(Xception,self).__init__()
        self.backbone_model = timm.create_model(kwargs['network'], pretrained=False)
        feature_dim = self.backbone_model.fc.in_features
        checkpoint = torch.load(kwargs['pretrained_path'], map_location="cpu")
        self.backbone_model.load_state_dict(checkpoint, strict=True)
        self.backbone_model.fc = nn.Identity()
        self.normal = nn.LayerNorm(feature_dim)
        self.header = nn.Sequential(nn.Linear(feature_dim, num_class))
    def forward(self, x):
        B, T, _, _, _ = x.size()
        x = x.flatten(0,1)
        output = self.backbone_model(x)
        output = self.normal(output)
        output = self.header(output)
        output = output.view(B,T,-1)
        return output

class ViT(nn.Module):
    def __init__(self,
        num_class=2,
        **kwargs):
        super(ViT,self).__init__()
        self.backbone_model = timm.create_model(kwargs['network'], pretrained=False)
        timm.models.vision_transformer._load_weights(self.backbone_model, checkpoint_path=kwargs['pretrained_path'])
        self.backbone_model.head_drop == nn.Identity()
        self.backbone_model.head = nn.Identity()
        feature_dim = self.backbone_model.num_features
        self.normal = nn.LayerNorm(feature_dim*1)
        self.header = nn.Sequential(nn.Linear(feature_dim*1, num_class))
    def forward(self, x):
        B, T, _, _, _ = x.size()
        x = x.flatten(0,1)
        output = self.backbone_model.forward_features(x)
        clstoken = self.normal(output[:, 0])
        output = self.header(clstoken)
        output = output.view(B,T,-1)
        return output
