import os
import time
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import ToPILImage
from utils import *

from mamba_ssm import Mamba

import timm
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


class GaussianFeatureRefinementModule(nn.Module):
    def __init__(self, in_channels, num_gaussians=16, feature_size=(32,32)):
	    "The core code will be made available in full upon paper acceptance."



class PVMLayer(nn.Module):
    def __init__(self, input_dim, output_dim, d_state = 16, d_conv = 4, expand = 2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.norm = nn.LayerNorm(input_dim)
        self.mamba = Mamba(
                d_model=input_dim, 
                d_state=d_state,  
                d_conv=d_conv,   
                expand=expand,   
        )
        self.proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.Dropout1d()  
        )
        
        self.skip_scale= nn.Parameter(torch.ones(1))
    
    def forward(self, x):
        if x.dtype == torch.float16:
            x = x.type(torch.float32)
        B, C = x.shape[:2]
        assert C == self.input_dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)

        x_mamba = self.mamba(x_norm) + self.skip_scale * x_norm
        x_mamba = self.norm(x_mamba)
        x_mamba = self.proj(x_mamba)
        out = x_mamba.transpose(-1, -2).reshape(B, self.output_dim, *img_dims)
        
        return out


class HybridMemoryFusion(nn.Module):
    def __init__(self, in_channels, memory_slots=64, hidden_dim=256, num_heads=4):
        "The core code will be made available in full upon paper acceptance."


class GFRBMF(nn.Module):

    ## Conv 3 + MLP 2 + shifted MLP
    
    def __init__(self,  num_classes, input_channels=3, deep_supervision=False,img_size=224, patch_size=16, in_chans=3,  embed_dims=[ 128, 160, 256],
                 num_heads=[1, 2, 4, 8], mlp_ratios=[4, 4, 4, 4], qkv_bias=False, qk_scale=None, drop_rate=0.,
                 attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 depths=[1, 1, 1], sr_ratios=[8, 4, 2, 1], **kwargs):
        super().__init__()
        
        self.encoder1 = nn.Conv2d(3, 8, 3, stride=1, padding=1)  
        self.encoder2 = nn.Conv2d(8, 16, 3, stride=1, padding=1)  
        self.encoder3 = nn.Conv2d(16, 32, 3, stride=1, padding=1)
        self.encoder4 = nn.Conv2d(32, 64, 3, stride=1, padding=1)  
        self.encoder5 = nn.Conv2d(64, 128, 3, stride=1, padding=1)
        
        

        self.ebn1 = nn.BatchNorm2d(8)
        self.ebn2 = nn.BatchNorm2d(16)
        self.ebn3 = nn.BatchNorm2d(32)
        self.ebn4 = nn.BatchNorm2d(64)
        self.ebn5 = nn.BatchNorm2d(128)
        
        
        self.gfrm1 = GaussianFeatureRefinementModule(in_channels=128, num_gaussians=16, feature_size=(8,8))
        self.hmf1 = HybridMemoryFusion(in_channels=128, memory_slots=64, hidden_dim=256, num_heads=4)




        self.decoder1 = nn.Conv2d(128, 64, 3, stride=1,padding=1)  
        self.decoder2 =   nn.Conv2d(64, 32, 3, stride=1, padding=1)  
        self.decoder3 =   nn.Conv2d(32, 16, 3, stride=1, padding=1) 
        self.decoder4 =   nn.Conv2d(16, 8, 3, stride=1, padding=1)
        self.decoder5 =   nn.Conv2d(8, 8, 3, stride=1, padding=1)
        
        self.Decoder1 = nn.Sequential(
            PVMLayer(input_dim=128, output_dim=64)
        ) 
        self.Decoder2 = nn.Sequential(
            PVMLayer(input_dim=64, output_dim=32)
        )
        self.Decoder3 = nn.Sequential(
            PVMLayer(input_dim=32, output_dim=16)
        ) 
        self.Decoder4 = nn.Sequential(
            PVMLayer(input_dim=16, output_dim=8)
        ) 
        
        
        

        self.dbn1 = nn.BatchNorm2d(64)
        self.dbn2 = nn.BatchNorm2d(32)
        self.dbn3 = nn.BatchNorm2d(16)
        self.dbn4 = nn.BatchNorm2d(8)
        
        self.final = nn.Conv2d(8, num_classes, kernel_size=1)

        self.soft = nn.Softmax(dim =1)
        

    def forward(self, x):
        
        B = x.shape[0]

        ### Conv Encoder
        out = F.relu(F.max_pool2d(self.ebn1(self.encoder1(x)),2,2))
        t1 = out
        out = F.relu(F.max_pool2d(self.ebn2(self.encoder2(out)),2,2))
        t2 = out
        out = F.relu(F.max_pool2d(self.ebn3(self.encoder3(out)),2,2))
        t3 = out
        out = F.relu(F.max_pool2d(self.ebn4(self.encoder4(out)) ,2,2))
        t4 = out 
        out = F.relu(F.max_pool2d(self.ebn5(self.encoder5(out)),2,2))

        ### Bottleneck
        out = self.gfrm1(out)
        out = self.hmf1(out)


        ### Conv+Mamba Decoder
        out = F.relu(F.interpolate(self.dbn1(self.decoder1(out)) + self.Decoder1(out) ,scale_factor=(2,2),mode ='bilinear'))
        out = torch.add(out,t4)
        
        out = F.relu(F.interpolate(self.dbn2(self.decoder2(out)) + self.Decoder2(out) ,scale_factor=(2,2),mode ='bilinear'))
        out = torch.add(out,t3)
        
        out = F.relu(F.interpolate(self.dbn3(self.decoder3(out)) + self.Decoder3(out) ,scale_factor=(2,2),mode ='bilinear'))
        out = torch.add(out,t2)
        
        out = F.relu(F.interpolate(self.dbn4(self.decoder4(out)) + self.Decoder4(out) ,scale_factor=(2,2),mode ='bilinear'))
        out = torch.add(out,t1)
        
        out = F.relu(F.interpolate(self.decoder5(out),scale_factor=(2,2),mode ='bilinear'))

        return self.final(out)
        
        



    
    


