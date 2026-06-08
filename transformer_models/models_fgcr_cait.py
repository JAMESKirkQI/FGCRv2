# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

from einops import rearrange
from timm.models.vision_transformer import Mlp, PatchEmbed, _cfg
from timm.models.layers import trunc_normal_, DropPath

from util.hog_tensor import hog_torch
from util.instance_whitening import InstanceWhitening
from util.pos_embed import get_2d_sincos_pos_embed
from util.utils import off_diagonal


class Class_Attention(nn.Module):
    # taken from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
    # with slight modifications to do CA 
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        q = self.q(x[:, 0]).unsqueeze(1).reshape(B, 1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.k(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        q = q * self.scale
        v = self.v(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x_cls = (attn @ v).transpose(1, 2).reshape(B, 1, C)
        x_cls = self.proj(x_cls)
        x_cls = self.proj_drop(x_cls)

        return x_cls


class LayerScale_Block_CA(nn.Module):
    # taken from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
    # with slight modifications to add CA and LayerScale
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, Attention_block=Class_Attention,
                 Mlp_block=Mlp, init_values=1e-4):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention_block(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp_block(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.gamma_1 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)
        self.gamma_2 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)

    def forward(self, x, x_cls):
        u = torch.cat((x_cls, x), dim=1)

        x_cls = x_cls + self.drop_path(self.gamma_1 * self.attn(self.norm1(u)))

        x_cls = x_cls + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x_cls)))

        return x_cls


class Attention_talking_head(nn.Module):
    # taken from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
    # with slight modifications to add Talking Heads Attention (https://arxiv.org/pdf/2003.02436v1.pdf)
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()

        self.num_heads = num_heads

        head_dim = dim // num_heads

        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim)

        self.proj_l = nn.Linear(num_heads, num_heads)
        self.proj_w = nn.Linear(num_heads, num_heads)

        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1))

        attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        attn = attn.softmax(dim=-1)

        attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class LayerScale_Block(nn.Module):
    # taken from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
    # with slight modifications to add layerScale
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, Attention_block=Attention_talking_head,
                 Mlp_block=Mlp, init_values=1e-4):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention_block(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp_block(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.gamma_1 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)
        self.gamma_2 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)

    def forward(self, x):
        x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class cait_models(nn.Module):
    # taken from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
    # with slight modifications to adapt to our cait models
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, global_pool=None,
                 decoder_embed_dim=128, decoder_depth=2, decoder_num_heads=16, views=3, pixels_per_cell=16,
                 FGCRv2=False,
                 block_layers=LayerScale_Block,
                 block_layers_token=LayerScale_Block_CA,
                 Patch_layer=PatchEmbed, act_layer=nn.GELU,
                 Attention_block=Attention_talking_head, Mlp_block=Mlp,
                 init_scale=1e-4,
                 Attention_block_token_only=Class_Attention,
                 Mlp_block_token_only=Mlp,
                 depth_token_only=2,
                 mlp_ratio_clstk=4.0):
        super().__init__()

        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim

        self.patch_embed = Patch_layer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)

        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=False)
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [drop_path_rate for i in range(depth)]
        self.blocks = nn.ModuleList([
            block_layers(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,
                act_layer=act_layer, Attention_block=Attention_block, Mlp_block=Mlp_block, init_values=init_scale)
            for i in range(depth)])

        self.blocks_token_only = nn.ModuleList([
            block_layers_token(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio_clstk, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=0.0, attn_drop=0.0, drop_path=0.0, norm_layer=norm_layer,
                act_layer=act_layer, Attention_block=Attention_block_token_only,
                Mlp_block=Mlp_block_token_only, init_values=init_scale)
            for i in range(depth_token_only)])

        self.norm = norm_layer(embed_dim)

        self.feature_info = [dict(num_chs=embed_dim, reduction=0, module='head')]
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        # FGCR
        self.FGCRv2 = FGCRv2
        self.views = views
        self.pixels_per_cell = pixels_per_cell
        # --------------------------------------------------------------------------
        # predictor to hog
        self.img_size = img_size
        self.patch_size = patch_size
        self.pixels_per_cell = pixels_per_cell
        assert patch_size >= self.pixels_per_cell
        self.hog_channel = 9 * in_chans * (patch_size // self.pixels_per_cell) ** 2
        self.whitening = InstanceWhitening(9)
        if FGCRv2:
            self.predictor = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                norm_layer(embed_dim // 2),
                nn.GELU(),
                nn.Linear(embed_dim // 2, self.hog_channel),
            )
        # --------------------------------------------------------------------------
        # FGCR decoder specifics
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        self.mask_token_rec = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, decoder_embed_dim),
            requires_grad=False)  # fixed sin-cos embedding

        self.decoder_rec = nn.ModuleList([
            block_layers(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer,
                         drop=drop_rate)
            for i in range(decoder_depth)])
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.hog_channel if FGCRv2 else patch_size ** 2 * in_chans,
                                      bias=True)  # decoder to patch
        # --------------------------------------------------------------------------

        self.initialize_weights()

    def initialize_weights(self):
        # initialization
        # initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.patch_embed.num_patches ** .5),
                                            cls_token=False)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1],
                                                    int(self.patch_embed.num_patches ** .5),
                                                    cls_token=False)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token_rec, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'decoder_pos_embed', 'cls_token' 'mask_token_rec'}

    def patchify(self, imgs):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = self.patch_embed.patch_size[0]
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * 3))
        return x

    def random_views_masking(self, x, mask_ratio, views):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        x_masked_list = []
        mask_list = []
        # keep the first subset
        for i in range(views):
            ids_keep = ids_shuffle[:, i * len_keep:(i + 1) * len_keep]
            x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
            x_masked_list.append(x_masked)

            # generate the binary mask: 0 is keep, 1 is remove
            mask = torch.ones([N, L], device=x.device)
            mask[:, i * len_keep:(i + 1) * len_keep] = 0
            # unshuffle to get the binary mask
            mask = torch.gather(mask, dim=1, index=ids_restore)
            mask_list.append(mask)
        x_masked = torch.cat(x_masked_list, dim=0)
        mask = torch.stack(mask_list, dim=0)

        return x_masked, mask, ids_restore

    def forward_encoder(self, x, mask_ratio, views):
        # embed patches
        x = self.patch_embed(x)

        # add pos embed w/o cls token
        x = x + self.pos_embed
        x = self.pos_drop(x)
        # masking: length -> length * mask_ratio
        x, mask, ids_restore = self.random_views_masking(x, mask_ratio, views)

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x, mask, ids_restore

    def forward_decoder(self, x, ids_restore, views):
        # embed tokens
        x = self.decoder_embed(x)

        bs, N, L = x.shape
        x = x.reshape(views, bs // views, N, L)
        x_list = []
        # append mask tokens to sequence
        for i in range(views):
            mask_tokens_head = self.mask_token_rec.repeat(x.shape[1], ids_restore.shape[1] - (N - 1) * (views - i), 1)
            mask_tokens_tail = self.mask_token_rec.repeat(x.shape[1], ids_restore.shape[1] - (N - 1) * (i + 1), 1)
            x_ = torch.cat([mask_tokens_head, x[i], mask_tokens_tail], dim=1)  # no cls token
            x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, L))  # unshuffle
            x_list.append(x_)
        x_views = torch.cat(x_list, dim=0)
        # add pos embed
        x_views = x_views + self.decoder_pos_embed

        # apply Transformer blocks
        for blk in self.decoder_rec:
            x_views = blk(x_views)
        x_views = self.decoder_norm(x_views)

        decode_cls = x_views.mean(dim=1).reshape(views, bs // views, -1)
        x_views = self.decoder_pred(x_views)
        # remove cls token
        decode_rec = x_views.reshape(views, bs // views, ids_restore.shape[1], self.decoder_pred.out_features)
        return decode_cls, decode_rec

    def forward_pixel_loss(self, imgs, pred, mask=None):
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6) ** .5
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # [N, L], mean loss per patch
        if mask is not None:
            loss = (loss * mask).sum() / mask.sum()
        else:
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

    def FGCR_v1(self, rec_img, aug_img, args):
        # ==========================From scratch======================#
        # This also has the class token
        cls_vanilla, latent_vanilla = self.forward_vanilla(aug_img)
        predicted_class = self.head(cls_vanilla[:, 0])  # Class predictions by the network
        # ==========================Joint training====================#
        views = args.views
        mask_ratio = args.mask_ratio
        loss_rec = 0
        # =================FGCRv1=================
        # This has the class token appended to it
        latent, mask, ids_restore = self.forward_encoder(rec_img, mask_ratio, views)
        # decoder has class token to align
        decode_cls, decode_rec = self.forward_decoder(latent, ids_restore, views)
        for i, pred_rec in enumerate(decode_rec):
            loss_rec += self.forward_pixel_loss(rec_img, pred_rec, mask[i])
        loss_rec /= views
        # =================cmsr=================
        bs, _, _ = latent.shape
        cls_rec_avg = decode_cls.clone().detach().mean(dim=0)
        cls_rec_avg = (cls_rec_avg - cls_rec_avg.mean(dim=0)) / cls_rec_avg.std(dim=0)
        ct_loss = 0
        for z_1 in decode_cls:
            z_1 = (z_1 - z_1.mean(dim=0)) / z_1.std(dim=0)
            c = z_1.T @ cls_rec_avg
            c.div_((bs // views))
            on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
            off_diag = off_diagonal(c).add_(1).pow_(2).sum()
            ct_loss += (on_diag + 0.005 * off_diag)
        loss_cmsr = ct_loss / views

        return loss_rec, 0, loss_cmsr, predicted_class

    def FGCR_v2(self, rec_img, aug_img, args):
        # ==========================From scratch======================#
        # This also has the class token
        cls_vanilla, latent_vanilla = self.forward_vanilla(aug_img)

        if args.hog_lambda > 0:
            # =================LGF=================
            pred_vis = self.predictor(latent_vanilla)
            aug_hog = self.get_hog(aug_img)
            loss_hog = self.forward_hog_loss(aug_hog, pred_vis)
        else:
            loss_hog = 0
        if args.cls_lambda < 1:
            # ==========================Joint training====================#
            views = args.views
            mask_ratio = args.mask_ratio
            loss_rec = 0
            # =================REC=================
            latent, mask, ids_restore = self.forward_encoder(rec_img, mask_ratio, views)
            # decoder has class token to align
            decode_cls, decode_rec = self.forward_decoder(latent, ids_restore, views)
            hog = self.get_hog(rec_img)
            for i, pred_rec in enumerate(decode_rec):
                loss_rec += self.forward_hog_loss(hog, pred_rec, mask[i])
            loss_rec /= views

            # =================CMSR=================
            bs, _, _ = latent.shape
            loss_fgc = 0
            if args.fgc_lambda > 0:
                cls_rec_avg = decode_cls.clone().detach().mean(dim=0)
                cls_rec_avg = (cls_rec_avg - cls_rec_avg.mean(dim=0)) / cls_rec_avg.std(dim=0)
                for z_1 in decode_cls:
                    z_1 = (z_1 - z_1.mean(dim=0)) / z_1.std(dim=0)
                    c = z_1.T @ cls_rec_avg
                    c.div_((bs // views))
                    on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
                    off_diag = off_diagonal(c).add_(1).pow_(2).sum()
                    loss_fgc += (on_diag + 0.005 * off_diag)
                loss_fgc = loss_fgc / views
            # =================fusion prediction=================
            predicted_class = self.head(cls_vanilla[:, 0])  # Class predictions by the network
            if args.mtl:
                return loss_rec, loss_hog, loss_fgc, [predicted_class, latent_vanilla, latent]
        else:
            loss_rec, loss_fgc, loss_coll = 0, 0, 0
            predicted_class = self.head(cls_vanilla[:, 0])  # Class predictions by the network
        return loss_rec, loss_hog, loss_fgc, predicted_class

    def forward_vanilla(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)

        x = x + self.pos_embed
        x = self.pos_drop(x)

        for i, blk in enumerate(self.blocks):
            x = blk(x)
        latent = x.clone()
        latent = self.norm(latent)

        for i, blk in enumerate(self.blocks_token_only):
            cls_tokens = blk(x, cls_tokens)

        x = torch.cat((cls_tokens, x), dim=1)

        x = self.norm(x)
        return x, latent

    # def forward(self, rec_img, aug_img, args):
    #     if args.current_ep >= args.joint_epochs:
    #         cls_vanilla, _ = self.forward_vanilla(aug_img)
    #         predicted_class = self.head(cls_vanilla[:, 0])  # Class predictions by the network
    #         return 0, 0, 0, predicted_class
    #     if args.FGCRv2:
    #         return self.FGCR_v2(rec_img, aug_img, args)
    #     else:
    #         return self.FGCR_v1(rec_img, aug_img, args)

    def forward(self, img):
        return self.FGCR_v2_calc_flops(img)

    def FGCR_v2_calc_flops(self, img, views=3, mask_ratio=0.75):
        # ==========================From scratch======================#
        # This also has the class token
        cls_vanilla, latent_vanilla = self.forward_vanilla(img)
        # =================LGF=================
        pred_vis = self.predictor(latent_vanilla)
        aug_hog = self.get_hog(img)
        loss_hog = self.forward_hog_loss(aug_hog, pred_vis)
        # ==========================Joint training====================#
        views = views
        mask_ratio = mask_ratio
        loss_rec = 0
        # =================REC=================
        latent, mask, ids_restore = self.forward_encoder(img, mask_ratio, views)
        # decoder has class token to align
        decode_cls, decode_rec = self.forward_decoder(latent, ids_restore, views)
        hog = self.get_hog(img)
        for i, pred_rec in enumerate(decode_rec):
            loss_rec += self.forward_hog_loss(hog, pred_rec, mask[i])
        loss_rec /= views

        # =================CMSR=================
        bs, _, _ = latent.shape
        loss_fgc = 0

        cls_rec_avg = decode_cls.clone().detach().mean(dim=0)
        cls_rec_avg = (cls_rec_avg - cls_rec_avg.mean(dim=0)) / cls_rec_avg.std(dim=0)
        for z_1 in decode_cls:
            z_1 = (z_1 - z_1.mean(dim=0)) / z_1.std(dim=0)
            c = z_1.T @ cls_rec_avg
            c.div_((bs // views))
            on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
            off_diag = off_diagonal(c).add_(1).pow_(2).sum()
            loss_fgc += (on_diag + 0.005 * off_diag)
        loss_fgc = loss_fgc / views
        # =================fusion prediction=================
        predicted_class = self.head(cls_vanilla[:, 0])  # Class predictions by the network

        return loss_rec, loss_hog, loss_fgc, predicted_class


    def get_hog(self, img, norm=True):
        p = int(math.sqrt(self.patch_embed.num_patches))
        hog = hog_torch(img, pixels_per_cell=(self.pixels_per_cell, self.pixels_per_cell))
        if norm:
            hog = self.whitening(hog)
        hog = rearrange(hog, 'b c (ph dh) (pw dw) d -> b (ph pw) (dh dw d c)', ph=p, pw=p)
        return hog

    def forward_test(self, img, args=None):
        output, _ = self.forward_vanilla(img)
        predicted_class = self.head(output[:, 0])
        return predicted_class


def fgcr_cait_XXS24_dec128d2b(num_classes=1000, **kwargs):
    model = cait_models(
        img_size=224, patch_size=16, embed_dim=192, depth=24, num_heads=4, mlp_ratio=4, qkv_bias=True,
        pixels_per_cell=16, decoder_embed_dim=128, decoder_depth=2, decoder_num_heads=16,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        init_scale=1e-5, num_classes=num_classes, depth_token_only=2, **kwargs)
    return model


# patch_size = args.patch_size,
# img_size = args.input_size,
# num_classes = args.nb_classes,
# norm_pix_loss = args.norm_pix_loss,
# frozen_emb = args.frozen_emb,
# drop_rate = args.drop_path,
# pixels_per_cell = args.pixels_per_cell,
# FGCRv2 = args.FGCRv2

cait_XXS24 = fgcr_cait_XXS24_dec128d2b

# if __name__ == '__main__':
#     bs = 2
#     image_size = 224
#     img = torch.ones([bs, 3, image_size, image_size])
#
#
#     class ARGS:
#         def __init__(self):
#             self.views = 3
#             self.mask_ratio = 0.75
#             self.cls_lambda = 0.1
#             self.hog_lambda = 0.1
#             self.fgc_lambda = 0.001
#             self.FGCRv2 = True
#             self.mtl = False
#             self.current_ep = 1
#             self.joint_epochs = 100
#
#
#     args = ARGS()
#     model = cait_XXS24(views=args.views, num_classes=1000, FGCRv2=True)
#     parameters = filter(lambda p: p.requires_grad, model.parameters())
#     parameters = sum([np.prod(p.size()) for p in parameters]) / 1e6
#     print('Trainable Parameters: %.3fM' % parameters)
#     loss_rec, loss_hog, sim_loss, predicted_class = model(img, img, args)
#     out = model.forward_test(img, args)
#     print("loss_rec {}, loss_hog {}, sim_loss {} :".format(loss_rec, loss_hog, sim_loss))  # [B, num_classes]
#     print(f"out class {out.shape}")

if __name__ == '__main__':
    from calflops import calculate_flops

    model = cait_XXS24(views=3, num_classes=1000, FGCRv2=True)

    image_size = 224
    batch_size = 1
    input_shape = (batch_size, 3, image_size, image_size)
    input = torch.randn(1, 3, 224, 224)  # 模型输入为单通道图像
    flops, macs, params = calculate_flops(model=model,
                                          input_shape=input_shape,
                                          output_as_string=True,
                                          output_precision=4)
# Total Training Params:                                                  12.37 M
# fwd MACs:                                                               4.1234 GMACs
# fwd FLOPs:                                                              8.2731 GFLOPS
# fwd+bwd MACs:                                                           12.3701 GMACs
# fwd+bwd FLOPs:                                                          24.8193 GFLOPS