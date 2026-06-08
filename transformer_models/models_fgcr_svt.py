import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

from einops import rearrange
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg
import math
import numpy as np
from pytorch_wavelets import DTCWTForward, DTCWTInverse

from util.hog_tensor import hog_torch
from util.instance_whitening import InstanceWhitening
from util.mask_transform import MultiRandomMaskingGenerator
from util.pos_embed import get_2d_sincos_pos_embed
from util.utils import off_diagonal


class SVT_channel_mixing(nn.Module):
    def __init__(self, dim):
        super().__init__()
        if dim == 64:  # [b, 64,56,56]
            self.hidden_size = dim
            self.num_blocks = 4
            self.block_size = self.hidden_size // self.num_blocks
            assert self.hidden_size % self.num_blocks == 0
            # self.complex_weight_ll = nn.Parameter(torch.randn(dim, 56, 56, dtype=torch.float32) * 0.02)
            self.complex_weight_ll = nn.Parameter(torch.randn(dim, 64, 64, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_1 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_2 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_b1 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_b2 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, dtype=torch.float32) * 0.02)

        if dim == 128:  # [b, 128,28,28]
            self.hidden_size = dim
            self.num_blocks = 4
            self.block_size = self.hidden_size // self.num_blocks
            assert self.hidden_size % self.num_blocks == 0
            # self.complex_weight_ll = nn.Parameter(torch.randn(dim, 28, 28, dtype=torch.float32) * 0.02)
            self.complex_weight_ll = nn.Parameter(torch.randn(dim, 32, 32, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_1 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_2 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_b1 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_b2 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, dtype=torch.float32) * 0.02)

        if dim == 96:  # 96 for large model, 64 for small and base model
            self.hidden_size = dim
            self.num_blocks = 4
            self.block_size = self.hidden_size // self.num_blocks
            assert self.hidden_size % self.num_blocks == 0
            # self.complex_weight_ll = nn.Parameter(torch.randn(dim, 56, 56, dtype=torch.float32) * 0.02)
            self.complex_weight_ll = nn.Parameter(torch.randn(dim, 64, 64, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_1 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_2 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_b1 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_b2 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, dtype=torch.float32) * 0.02)
        if dim == 192:
            self.hidden_size = dim
            self.num_blocks = 4
            self.block_size = self.hidden_size // self.num_blocks
            assert self.hidden_size % self.num_blocks == 0
            # self.complex_weight_ll = nn.Parameter(torch.randn(dim, 28, 28, dtype=torch.float32) * 0.02)
            self.complex_weight_ll = nn.Parameter(torch.randn(dim, 32, 32, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_1 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_2 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_b1 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, dtype=torch.float32) * 0.02)
            self.complex_weight_lh_b2 = nn.Parameter(
                torch.randn(2, self.num_blocks, self.block_size, dtype=torch.float32) * 0.02)

        self.xfm = DTCWTForward(J=1, biort='near_sym_b', qshift='qshift_b').to(dtype=torch.float16)
        self.ifm = DTCWTInverse(biort='near_sym_b', qshift='qshift_b').to(dtype=torch.float16)
        self.softshrink = 0.0

    def multiply(self, input, weights):
        return torch.einsum('...bd,bdk->...bk', input, weights)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.view(B, H, W, C)
        x = torch.permute(x, (0, 3, 1, 2))
        B, C, H, W = x.shape
        x = x.to(torch.float32)

        xl, xh = self.xfm(x)
        if x.shape[-1] == self.complex_weight_ll.shape[-1]:
            xl = xl * self.complex_weight_ll
        else:
            xl = xl * F.interpolate(self.complex_weight_ll.unsqueeze(0), scale_factor=0.5)

        xh[0] = torch.permute(xh[0], (5, 0, 2, 3, 4, 1))
        xh[0] = xh[0].reshape(xh[0].shape[0], xh[0].shape[1], xh[0].shape[2], xh[0].shape[3], xh[0].shape[4],
                              self.num_blocks, self.block_size)

        x_real = xh[0][0]
        x_imag = xh[0][1]

        x_real_1 = F.relu(
            self.multiply(x_real, self.complex_weight_lh_1[0]) - self.multiply(x_imag, self.complex_weight_lh_1[1]) +
            self.complex_weight_lh_b1[0])
        x_imag_1 = F.relu(
            self.multiply(x_real, self.complex_weight_lh_1[1]) + self.multiply(x_imag, self.complex_weight_lh_1[0]) +
            self.complex_weight_lh_b1[1])

        x_real_2 = self.multiply(x_real_1, self.complex_weight_lh_2[0]) - self.multiply(x_imag_1,
                                                                                        self.complex_weight_lh_2[1]) + \
                   self.complex_weight_lh_b2[0]
        x_imag_2 = self.multiply(x_real_1, self.complex_weight_lh_2[1]) + self.multiply(x_imag_1,
                                                                                        self.complex_weight_lh_2[0]) + \
                   self.complex_weight_lh_b2[1]

        xh[0] = torch.stack([x_real_2, x_imag_2], dim=-1).float()
        xh[0] = F.softshrink(xh[0], lambd=self.softshrink) if self.softshrink else xh[0]
        xh[0] = xh[0].reshape(B, xh[0].shape[1], xh[0].shape[2], xh[0].shape[3], self.hidden_size, xh[0].shape[6])
        xh[0] = torch.permute(xh[0], (0, 4, 1, 2, 3, 5))

        x = self.ifm((xl, xh))
        x = torch.permute(x, (0, 2, 3, 1))
        x = x.reshape(B, N, C)  # permute is not same as reshape or view
        return x


class ClassAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.kv = nn.Linear(dim, dim * 2)
        self.q = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        B, N, C = x.shape
        kv = self.kv(x).reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        q = self.q(x[:, :1, :]).reshape(B, self.num_heads, 1, self.head_dim)
        attn = ((q * self.scale) @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)
        cls_embed = (attn @ v).transpose(1, 2).reshape(B, 1, self.head_dim * self.num_heads)
        cls_embed = self.proj(cls_embed)
        return cls_embed


class FFN(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class ClassBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.attn = ClassAttention(dim, num_heads)
        self.mlp = FFN(dim, int(dim * mlp_ratio))
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        cls_embed = x[:, :1]
        cls_embed = cls_embed + self.attn(self.norm1(x))
        cls_embed = cls_embed + self.mlp(self.norm2(cls_embed))
        return torch.cat([cls_embed, x[:, 1:]], dim=1)


class PVT2FFN(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.fc2(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class Block(nn.Module):
    def __init__(self,
                 dim,
                 num_heads,
                 mlp_ratio,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 sr_ratio=1,
                 block_type='scatter'
                 ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

        if block_type == 'std_att':
            self.attn = Attention(dim, num_heads)
        else:
            self.attn = SVT_channel_mixing(dim)
            # self.attn = SVT_token_mixing (dim)
            # self.attn = SVT_channel_token_mixing(dim)
        self.mlp = PVT2FFN(in_features=dim, hidden_features=int(dim * mlp_ratio))
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        return x


class DownSamples(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.norm = nn.LayerNorm(out_channels)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class Stem(nn.Module):
    def __init__(self, in_channels, stem_hidden_dim, out_channels):
        super().__init__()
        hidden_dim = stem_hidden_dim
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=7, stride=2,
                      padding=3, bias=False),  # 112x112
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1,
                      padding=1, bias=False),  # 112x112
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1,
                      padding=1, bias=False),  # 112x112
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Conv2d(hidden_dim,
                              out_channels,
                              kernel_size=3,
                              stride=2,
                              padding=1)
        self.norm = nn.LayerNorm(out_channels)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.conv(x)
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class SVT(nn.Module):
    def __init__(self,
                 in_chans=3,
                 num_classes=1000,
                 stem_hidden_dim=32,
                 embed_dims=[64, 128, 320, 448],
                 num_heads=[2, 4, 10, 14],
                 mlp_ratios=[8, 8, 4, 4],
                 drop_path_rate=0.,
                 norm_layer=nn.LayerNorm,
                 depths=[3, 4, 6, 3],
                 sr_ratios=[4, 2, 1, 1],
                 num_stages=4,
                 decoder_embed_dim=128, decoder_depth=2, decoder_num_heads=16,
                 views=3, pixels_per_cell=16, FGCRv2=False, vis_mask_ratio=0.25,
                 **kwargs
                 ):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths
        self.num_stages = num_stages

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
        cur = 0
        alpha = 1

        for i in range(num_stages):
            if i == 0:
                patch_embed = Stem(in_chans, stem_hidden_dim, embed_dims[i])
            else:
                patch_embed = DownSamples(embed_dims[i - 1], embed_dims[i])

            block = nn.ModuleList([Block(
                dim=embed_dims[i],
                num_heads=num_heads[i],
                mlp_ratio=mlp_ratios[i],
                drop_path=dpr[cur + j],
                norm_layer=norm_layer,
                sr_ratio=sr_ratios[i],
                block_type='scatter' if i < alpha else 'std_att')
                for j in range(depths[i])])

            norm = norm_layer(embed_dims[i])
            cur += depths[i]

            setattr(self, f"patch_embed{i + 1}", patch_embed)
            setattr(self, f"block{i + 1}", block)
            setattr(self, f"norm{i + 1}", norm)

        post_layers = ['ca']
        self.post_network = nn.ModuleList([
            ClassBlock(
                dim=embed_dims[-1],
                num_heads=num_heads[-1],
                mlp_ratio=mlp_ratios[-1],
                norm_layer=norm_layer)
            for _ in range(len(post_layers))
        ])

        # classification head
        self.head = nn.Linear(embed_dims[-1], num_classes) if num_classes > 0 else nn.Identity()
        # --------------------------------------------------------------------------
        # FGCR
        self.img_size = 256
        self.stride = pixels_per_cell
        self.kernel_stride = pixels_per_cell // 4

        self.vis_mask_ratio = vis_mask_ratio
        if vis_mask_ratio > 0:
            self.vis_mask_token = nn.Parameter(torch.zeros(1, 1, embed_dims[0]))
            print('vis_mask_token is learnable')
        self.views = views
        self.FGCRv2 = FGCRv2
        # --------------------------------------------------------------------------
        # UMMAE encoder specifics
        self.embed_h = self.embed_w = int(self.img_size // 4)

        pos_h = torch.arange(0, self.embed_h)[None, None, :, None].repeat(1, 1, 1, self.embed_w).float()
        pos_w = torch.arange(0, self.embed_w)[None, None, None, :].repeat(1, 1, self.embed_h, 1).float()
        self.pos_hw = torch.cat((pos_h, pos_w), dim=1)  # (1, 2, H, W)

        self.kernel = torch.ones(embed_dims[0], 1, 2, 2)
        self.embed_dim = embed_dims[0]
        # --------------------------------------------------------------------------
        # decoder to hog
        expand_channel = 2
        self.pixels_per_cell = pixels_per_cell
        self.hog_channel = 9 * in_chans
        self.whitening = InstanceWhitening(9)
        if FGCRv2:
            embed_dim = embed_dims[-1] // 4
            self.predictor = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                norm_layer(embed_dim // 2),
                nn.GELU(),
                nn.Linear(embed_dim // 2, self.hog_channel),
            )
        self.expand_pixel = nn.PixelShuffle(expand_channel)
        # --------------------------------------------------------------------------
        # --------------------------------------------------------------------------
        # MAE decoder specifics
        encoder_out_dim = embed_dims[-1]
        self.decoder_embed_dim = decoder_embed_dim
        self.decoder_embed = nn.Linear(encoder_out_dim, 4 * decoder_embed_dim, bias=True)
        self.decoder_expand = nn.PixelShuffle(expand_channel)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        self.decoder_num_patches = (self.img_size // self.stride) ** 2
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.decoder_num_patches, decoder_embed_dim),
                                              requires_grad=False)

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, 4, block_type='std_att', norm_layer=norm_layer)
            for i in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.hog_channel if FGCRv2 else self.stride ** 2 * in_chans,
                                      bias=True)  # decoder to patch
        # --------------------------------------------------------------------------

        self.initialize_weights()

    def initialize_weights(self):
        # initialize (and freeze) pos_embed by sin-cos embedding
        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1],
                                                    int(self.decoder_num_patches ** .5), cls_token=False)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        torch.nn.init.normal_(self.mask_token, std=.02)
        if hasattr(self, 'vis_mask_token'):
            torch.nn.init.normal_(self.vis_mask_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def patchify(self, imgs, stride=16):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = stride
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * 3))
        return x

    def get_hog(self, img):
        p = self.img_size // self.stride
        hog = hog_torch(img, pixels_per_cell=(self.pixels_per_cell, self.pixels_per_cell))  # 256,3,4,4,9
        hog = self.whitening(hog)
        hog = rearrange(hog, 'b M (ph dh) (pw dw) d -> b (ph pw) (dh dw d M)', ph=p, pw=p)
        return hog

    def forward_loss(self, imgs, pred, mask):
        """
        imgs: [N, 3, H, W]
        pred: [N, mask, p*p*3]
        mask: [N, L], 0 is keep, 1 is remove,
        """
        imgs = self.patchify(imgs, self.stride)
        N, _, D = imgs.shape
        target = imgs[mask].reshape(N, -1, D)

        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6) ** .5  # (N, L, p*p*3)

        loss = (pred - target) ** 2
        loss = loss.mean()
        return loss

    def forward_hog_loss(self, hog, pred, mask=None, loss_type='mse', beta=2.0):
        if loss_type == 'smooth_l1':
            loss = F.smooth_l1_loss(pred, hog, reduction='none', beta=beta)
        elif loss_type == 'l1':
            loss = F.l1_loss(pred, hog, reduction='none')
        else:
            loss = (pred - hog) ** 2
        loss = loss.mean(dim=-1)
        # [N, L], mean loss per patch
        if mask is not None:
            loss = (loss * mask).sum() / mask.sum()
        else:
            loss = loss.mean()
        return loss

    def forward_cls(self, x):
        B, N, C = x.shape
        cls_tokens = x.mean(dim=1, keepdim=True)
        x = torch.cat((cls_tokens, x), dim=1)
        for block in self.post_network:
            x = block(x)
        return x

    def forward_encoder(self, x, mask):
        N = x.size(0)
        L = mask.size(1)
        vis_cnt = L - len(mask[0].nonzero())
        vis_final_cnt = int(vis_cnt * (1. - self.vis_mask_ratio))  # final visible
        noise = torch.rand(N, L, device=x.device)

        mask_noise = mask.float() + noise
        ids_shuffle = torch.argsort(mask_noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        new_mask = torch.ones([N, L], device=x.device)
        new_mask[..., :vis_final_cnt].zero_()
        new_mask = torch.gather(new_mask, dim=1, index=ids_restore).to(torch.bool)
        # and amplify mask (N, L) and new_mask (N, L), new_mask has more 1 (mask)
        M = int(L ** 0.5)
        scale = self.embed_h // M
        mask = mask.reshape(N, M, M)
        mask = mask.repeat_interleave(scale, 1).repeat_interleave(scale, 2).unsqueeze(
            1).contiguous().bool()  # (N, 1, H, W)
        new_mask = new_mask.reshape(N, M, M)
        new_mask = new_mask.repeat_interleave(scale, 1).repeat_interleave(scale, 2).unsqueeze(1).contiguous()
        # add vis_mask_token
        if hasattr(self, 'vis_mask_token'):
            token_mask = (~mask).int() - (~new_mask).int()
            vis_mask_token = self.patch_embed1.norm(self.vis_mask_token)
            vis_mask_token = vis_mask_token.expand(N, (self.img_size // 4) ** 2, -1)
            vis_mask_token = vis_mask_token.reshape(N, self.embed_h, self.embed_w, self.embed_dim).permute(0, 3, 1,
                                                                                                           2)  # N C H W
            vis_mask_token = vis_mask_token * token_mask
        else:
            vis_mask_token = 0

        # prepare variables
        K = self.kernel_stride
        H, W = self.embed_h, self.embed_w
        self.kernel = self.kernel.to(x.device)

        # x to image shape (N, L, D) -> (N, C, H//2, W//2)
        x = x.reshape(N, self.embed_h, self.embed_w, self.embed_dim).permute(0, 3, 1, 2)  # N C H W
        # x = x.repeat(r, 1, 1, 1)
        x = x * (~new_mask) + vis_mask_token
        x = rearrange(x, 'b c (h p1) (w p2) -> (b h w) c p1 p2', p1=K * 2, p2=K * 2)
        x = F.conv2d(x, self.kernel, dilation=K, groups=self.embed_dim)
        x = rearrange(x, '(b h w) c p1 p2 -> b c (h p1) (w p2)', h=H // (K * 2), w=W // (K * 2))

        # we have pos_hw (N, H, W, 2) table to go through the network
        # pos_hw = self.pos_hw.repeat(N, 1, 1, 1).to(x.device)
        # pos_hw = pos_hw * (~mask)
        # pos_hw = rearrange(pos_hw, 'b c (h p1) (w p2) -> (b h w) c p1 p2', p1=K * 2, p2=K * 2)
        # pos_hw = F.conv2d(pos_hw, self.kernel[:2], dilation=K, groups=2)
        # pos_hw = rearrange(pos_hw, '(b h w) c p1 p2 -> b c (h p1) (w p2)', h=H // (K * 2), w=W // (K * 2))
        # pos_hw = pos_hw.permute(0, 2, 3, 1)  # (N, H//2, W//2, 2)

        x = x.permute(0, 2, 3, 1).reshape(N, -1, self.embed_dim)
        # apply Transformer blocks
        # for blk in self.blocks:
        #     x, pos_hw = blk(x, pos_hw)
        # x = self.norm(x)
        for i in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{i + 1}")
            block = getattr(self, f"block{i + 1}")
            if i == 0:
                H, W = H // 2, W // 2
            else:
                x, H, W = patch_embed(x)
            for blk in block:
                x = blk(x, H, W)

            if i != self.num_stages - 1:
                norm = getattr(self, f"norm{i + 1}")
                x = norm(x)
                x = x.reshape(N, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return x

    def forward_decoder(self, x, mask):
        # embed tokens
        x = self.decoder_embed(x)
        x_vis = x
        N, L, nD = x_vis.shape
        M = int(L ** 0.5)
        x_vis = self.decoder_expand(x_vis.permute(0, 2, 1).reshape(-1, nD, M, M)).flatten(2)
        x_vis = x_vis.permute(0, 2, 1)
        _, _, D = x_vis.shape

        # append mask tokens to sequence
        expand_pos_embed = self.decoder_pos_embed.expand(N, -1, -1)
        pos_vis = expand_pos_embed[~mask].reshape(N, -1, D)
        pos_mask = expand_pos_embed[mask].reshape(N, -1, D)

        x = torch.cat([x_vis + pos_vis, self.mask_token + pos_mask], dim=1)
        H = W = int(self.decoder_num_patches ** 0.5)
        # apply Transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x, H, W)
        max_info = self.decoder_norm(x)

        # predictor projection
        x = self.decoder_pred(max_info)

        return x, pos_mask.shape[1], max_info.mean(dim=1)

    def forward_vallina_svt(self, x):
        B = x.shape[0]
        for i in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{i + 1}")
            block = getattr(self, f"block{i + 1}")
            x, H, W = patch_embed(x)
            for index, blk in enumerate(block):
                x = blk(x, H, W)

            if i != self.num_stages - 1:
                norm = getattr(self, f"norm{i + 1}")
                x = norm(x)
                x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        latent_vanilla = x.clone()
        x = self.forward_cls(x)[:, 0]
        norm = getattr(self, f"norm{self.num_stages}")
        x = norm(x)
        x = self.head(x)
        return x, latent_vanilla

    def FGCR_v2(self, rec_imgs, imgs, mask, args):
        # embed patches
        predicted_class, latent_vanilla = self.forward_vallina_svt(imgs)

        # =========================Joint Training=========================
        hog = self.get_hog(rec_imgs)
        if args.cls_lambda < 1:
            if len(mask.shape) == 2:
                mask = mask.reshape(-1, self.views, mask.shape[-1])
            # max_info_list = []
            bs, L, D = latent_vanilla.shape
            # loss_rec = 0
            patch_embed = getattr(self, f"patch_embed{0 + 1}")
            x_patches, H, W = patch_embed(rec_imgs)

            # for i in range(self.views):
            #     latent = self.forward_encoder(x_patches, mask[:, i])  # returned mask may change
            #     pred, mask_num, max_info = self.forward_decoder(latent, mask[:, i])  # [N, L, p*p*3]
            #     loss_rec += self.forward_hog_loss(hog, pred, mask[:, i])
            #     max_info_list.append(max_info)
            # loss_rec /= self.views
            latent = self.forward_encoder(x_patches.repeat(self.views, 1, 1),
                                          mask.reshape(-1, mask.shape[-1]))  # returned mask may change
            pred, mask_num, max_info = self.forward_decoder(latent, mask.reshape(-1, mask.shape[-1]))  # [N, L, p*p*3]
            loss_rec = self.forward_hog_loss(hog.repeat(self.views, 1, 1), pred,
                                             mask.reshape(-1, mask.shape[-1]))
            max_info_list = max_info.reshape(self.views, bs, -1)
            loss_fgc = 0
            if args.fgc_lambda > 0:
                # consistency_loss
                # max_info_list = torch.stack(max_info_list)
                cls_rec_avg = max_info_list.clone().detach().mean(dim=0)
                cls_rec_avg = (cls_rec_avg - cls_rec_avg.mean(dim=0)) / cls_rec_avg.std(dim=0)
                for z_1 in max_info_list:
                    z_1 = (z_1 - z_1.mean(dim=0)) / z_1.std(dim=0)
                    c = z_1.T @ cls_rec_avg
                    c.div_(bs)
                    on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
                    off_diag = off_diagonal(c).add_(1).pow_(2).sum()
                    loss_fgc += (on_diag + 0.005 * off_diag)
                loss_fgc = loss_fgc / self.views
        else:
            loss_rec = 0
            loss_fgc = 0
        # hog loss
        if args.hog_lambda > 0:
            x_hog = rearrange(latent_vanilla, 'b (ph pw) d -> b d ph pw', ph=int(math.sqrt(L)), pw=int(math.sqrt(L)))
            x_hog = self.expand_pixel(x_hog)
            x_hog = rearrange(x_hog, 'b d ph pw -> b (ph pw) d', ph=int(math.sqrt(L) * 2), pw=int(math.sqrt(L) * 2))
            x_vis = self.predictor(x_hog)
            loss_hog = self.forward_hog_loss(hog, x_vis)
        else:
            loss_hog = 0

        return loss_rec, loss_hog, loss_fgc, predicted_class

    def forward(self, rec_img, aug_img, mask, args):
        if args.current_ep >= args.joint_epochs:
            predicted_class, _ = self.forward_vallina_svt(rec_img)
            return 0, 0, 0, predicted_class
        if self.FGCRv2:
            return self.FGCR_v2(rec_img, aug_img, mask, args)
        else:
            return self.FGCR_v1(rec_img, aug_img, mask, args)

    def forward_embeddings(self, x):
        patch_embed = getattr(self, f"patch_embed{0 + 1}")
        x, H, W = patch_embed(x)
        x = x.view(x.size(0), H, W, -1)
        return x, H, W

    def forward_test(self, img, args):
        # embed patches
        predicted_class, _ = self.forward_vallina_svt(img)
        return predicted_class


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        return x


def fgcr_svt_s_dec128d2b(**kwargs):
    model = SVT(
        stem_hidden_dim=32,
        embed_dims=[64, 128, 320, 448],
        num_heads=[2, 4, 10, 14],
        mlp_ratios=[8, 8, 4, 4],
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        depths=[3, 4, 6, 3],
        sr_ratios=[4, 2, 1, 1],
        **kwargs)
    return model


svt_s = fgcr_svt_s_dec128d2b

if __name__ == '__main__':
    bs = 2
    image_size = 256
    img = torch.ones([bs, 3, image_size, image_size]).to("cuda")


    class ARGS:
        def __init__(self):
            self.views = 3
            self.mask_ratio = 0.75
            self.cls_lambda = 0.1
            self.hog_lambda = 0.1
            self.fgc_lambda = 0.001
            self.FGCRv2 = True
            self.mtl = False
            self.current_ep = 1
            self.joint_epochs = 100


    args = ARGS()
    masked_position_generator = MultiRandomMaskingGenerator(
        16, 0.75, True, args.views
    )
    mask = torch.tensor(masked_position_generator(), dtype=torch.bool)
    # mask = torch.cat([mask, mask], dim=0).reshape(2, args.r_views, -1).to("cuda")
    mask = torch.cat([mask, mask], dim=0).to("cuda")

    model = svt_s(views=args.views, num_classes=1000, FGCRv2=True).to("cuda")
    parameters = filter(lambda p: p.requires_grad, model.parameters())
    parameters = sum([np.prod(p.size()) for p in parameters]) / 1_000_000
    print('Trainable Parameters: %.3fM' % parameters)

    loss_rec, loss_hog, loss_fgc, _ = model(img, img, mask, args)
    predicted_class = model.forward_test(img, args)

    print("loss_rec {}, loss_hog {}, sim_loss {} :".format(loss_rec, loss_hog, loss_fgc))  # [B, num_classes]
    print(f"predicted_class shape {predicted_class.shape}")
