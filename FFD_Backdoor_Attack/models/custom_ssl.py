import torch
import torch.nn as nn
from models.lib.BEiT_v2 import modeling_finetune

class BEiT_v2(nn.Module):
    def __init__(self,
        pretrained=True,
        **kwargs):
        super(BEiT_v2,self).__init__()
        feature_dim = 768
        self.backbone_model = modeling_finetune.beit_base_patch16_224(**BEiT_Config)
        self.backbone_model.head = nn.Identity()
        if pretrained:
            checkpoint = torch.load(kwargs.get('pretrained_path', 'pretrained_weight/BEiT-1k-Face-55w.tar'), map_location='cpu')
            msg = self.backbone_model.load_state_dict(checkpoint['model'], strict=False)
            print(msg)
        self.norm_for_cls = nn.LayerNorm(feature_dim*1)
        self.header = nn.Sequential(nn.Linear(feature_dim*1, 2))
    def forward(self, x):
        B, T, _, _, _ = x.size()
        x = x.flatten(0,1)
        clstoken = self.backbone_model(x)
        output = self.norm_for_cls(clstoken)
        output = self.header(output)
        output = output.view(B,T,-1)
        return output

BEiT_Config = {
    'drop_path_rate': 0.1,
    'use_mean_pooling': False,
    'init_values': 0.1,
    'qkv_bias': True,
    'use_abs_pos_emb': False,
    'use_rel_pos_bias': True,
    'use_shared_rel_pos_bias': False
}
