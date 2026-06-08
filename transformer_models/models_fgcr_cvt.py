from torch import einsum
import math
from functools import partial

import torch
from torch import nn
from einops import repeat
from einops.layers.torch import Rearrange
from einops import rearrange
import torch.nn.functional as F
from model_fgcr import Block
import numpy as np

from util.mask_transform import MultiRandomMaskingGenerator
from util.utils import off_diagonal
from util.hog_tensor import hog_torch
from util.instance_whitening import InstanceWhitening
from util.pos_embed import get_2d_sincos_pos_embed


class SepConv2d(torch.nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 dilation=1, ):
        super(SepConv2d, self).__init__()
        self.depthwise = torch.nn.Conv2d(in_channels,
                                         in_channels,
                                         kernel_size=kernel_size,
                                         stride=stride,
                                         padding=padding,
                                         dilation=dilation,
                                         groups=in_channels)
        self.bn = torch.nn.BatchNorm2d(in_channels)
        self.pointwise = torch.nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn(x)
        x = self.pointwise(x)
        return x


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class ConvAttention(nn.Module):
    def __init__(self, dim, img_size, heads=8, dim_head=64, kernel_size=3, q_stride=1, k_stride=1, v_stride=1,
                 dropout=0.,
                 last_stage=False):

        super().__init__()
        self.last_stage = last_stage
        self.img_size = img_size
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5
        pad = (kernel_size - q_stride) // 2
        self.to_q = SepConv2d(dim, inner_dim, kernel_size, q_stride, pad)
        self.to_k = SepConv2d(dim, inner_dim, kernel_size, k_stride, pad)
        self.to_v = SepConv2d(dim, inner_dim, kernel_size, v_stride, pad)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads

        l = self.img_size if n == self.img_size ** 2 else int(math.sqrt(n))
        if self.last_stage:
            cls_token = x[:, 0]
            x = x[:, 1:]
            cls_token = rearrange(cls_token.unsqueeze(1), 'b n (h d) -> b h n d', h=h)
        x = rearrange(x, 'b (l w) n -> b n l w', l=l, w=l)
        q = self.to_q(x)
        q = rearrange(q, 'b (h d) l w -> b h (l w) d', h=h)

        v = self.to_v(x)
        v = rearrange(v, 'b (h d) l w -> b h (l w) d', h=h)

        k = self.to_k(x)
        k = rearrange(k, 'b (h d) l w -> b h (l w) d', h=h)

        if self.last_stage:
            q = torch.cat((cls_token, q), dim=2)
            v = torch.cat((cls_token, v), dim=2)
            k = torch.cat((cls_token, k), dim=2)

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        attn = dots.softmax(dim=-1)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


class Transformer(nn.Module):
    def __init__(self, dim, img_size, depth, heads, dim_head, mlp_dim, dropout=0., emb_dropout=0., last_stage=False):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, ConvAttention(dim, img_size, heads=heads, dim_head=dim_head, dropout=dropout,
                                           last_stage=last_stage)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=emb_dropout))
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class CvT(nn.Module):
    def __init__(self, image_size, in_channels=3, dim=64, kernels=[7, 3, 3], strides=[4, 2, 2],
                 heads=[1, 3, 6], depth=[1, 2, 10], pool='cls', dropout=0., emb_dropout=[0., 0., 0.1], scale_dim=4,
                 decoder_embed_dim=128, decoder_depth=2, decoder_num_heads=16, num_classes=1000, views=4,
                 norm_layer=nn.LayerNorm, norm_pix_loss=False, pixels_per_cell=16, FGCRv2=False
                 ):
        super().__init__()

        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'
        self.pool = pool
        self.views = views
        self.norm_pix_loss = norm_pix_loss
        self.dim = dim
        self.in_channels = in_channels
        self.FGCRv2 = FGCRv2
        self.pixels_per_cell = pixels_per_cell
        # --------------------------------------------------------------------------
        # CVT encoder
        ##### Stage 1 #######
        self.stage1_conv_embed = nn.Sequential(
            nn.Conv2d(in_channels, dim, kernels[0], strides[0], 2),
            Rearrange('b c h w -> b (h w) c', h=image_size // 4, w=image_size // 4),
            nn.LayerNorm(dim)
        )
        self.stage1_transformer = nn.Sequential(
            Transformer(dim=dim, img_size=image_size // 4, depth=depth[0], heads=heads[0], dim_head=self.dim,
                        mlp_dim=dim * scale_dim, dropout=dropout, emb_dropout=emb_dropout[0]),
            Rearrange('b (h w) c -> b c h w', h=image_size // 4, w=image_size // 4)
        )

        ##### Stage 2 #######
        in_channels = dim
        scale = heads[1] // heads[0]
        dim = scale * dim
        self.stage2_conv_embed = nn.Sequential(
            nn.Conv2d(in_channels, dim, kernels[1], strides[1], 1),
            Rearrange('b c h w -> b (h w) c', h=image_size // 8, w=image_size // 8),
            nn.LayerNorm(dim)
        )
        self.stage2_transformer = nn.Sequential(
            Transformer(dim=dim, img_size=image_size // 8, depth=depth[1], heads=heads[1], dim_head=self.dim,
                        mlp_dim=dim * scale_dim, dropout=dropout, emb_dropout=emb_dropout[1]),
            Rearrange('b (h w) c -> b c h w', h=image_size // 8, w=image_size // 8)
        )

        ##### Stage 3 #######
        in_channels = dim
        scale = heads[2] // heads[1]
        dim = scale * dim
        self.stage3_conv_embed = nn.Sequential(
            nn.Conv2d(in_channels, dim, kernels[2], strides[2], 1),
            Rearrange('b c h w -> b (h w) c', h=image_size // 16, w=image_size // 16),
            nn.LayerNorm(dim)
        )
        self.stage3_transformer = nn.Sequential(
            Transformer(dim=dim, img_size=image_size // 16, depth=depth[2], heads=heads[2], dim_head=self.dim,
                        mlp_dim=dim * scale_dim, dropout=dropout, emb_dropout=emb_dropout[2], last_stage=True),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

        # --------------------------------------------------------------------------
        # decoder to hog
        self.image_size = image_size
        self.hog_channel = 9 * self.in_channels
        self.whitening = InstanceWhitening(9)
        if FGCRv2:
            self.predictor = nn.Sequential(
                nn.Linear(dim, dim // 2),
                norm_layer(dim // 2),
                nn.GELU(),
                nn.Linear(dim // 2, self.hog_channel),
            )
        # --------------------------------------------------------------------------

        # --------------------------------------------------------------------------
        # MAE decoder specifics
        self.decoder_embed_dim = decoder_embed_dim
        self.decoder_embed = nn.Linear(dim, decoder_embed_dim, bias=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.stride = 2 if image_size == 32 else 16
        self.decoder_num_patches = (image_size // self.stride) ** 2
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.decoder_num_patches, decoder_embed_dim),
                                              requires_grad=False)

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, scale_dim, qkv_bias=True,
                  norm_layer=norm_layer)
            for i in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.stride ** 2 * self.in_channels,
                                      bias=True)  # decoder to patch

        self.decoder_pred = nn.Linear(decoder_embed_dim,
                                      self.hog_channel if FGCRv2 else self.stride ** 2 * self.in_channels,
                                      bias=True)  # decoder to patch
        self.initialize_weights()

    def initialize_weights(self):
        # initialization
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
            # we use xavier_uniform following official JAX ViT:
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
        p = self.image_size // self.stride
        hog = hog_torch(img, pixels_per_cell=(self.pixels_per_cell, self.pixels_per_cell))  # 256,3,4,4,9
        hog = self.whitening(hog)
        hog = rearrange(hog, 'b M (ph dh) (pw dw) d -> b (ph pw) (dh dw d M)', ph=p, pw=p)
        return hog

    def forward_loss(self, imgs, pred, mask, views):
        """
        imgs: [N, 3, H, W]
        pred: [N, mask, p*p*3]
        mask: [N, L], 0 is keep, 1 is remove,
        """
        target = self.patchify(imgs).repeat(views, 1, 1)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6) ** .5  # (N, L, p*p*3)

        loss = (pred - target) ** 2
        if mask is not None:
            loss = (loss * mask.unsqueeze(-1)).sum() / mask.sum()
        else:
            loss = loss.mean()
        return loss

    def forward_vallina_cvt(self, img):
        xs = self.stage1_conv_embed(img)
        xs = self.stage1_transformer(xs)

        xs = self.stage2_conv_embed(xs)
        xs = self.stage2_transformer(xs)

        xs = self.stage3_conv_embed(xs)
        b, n, _ = xs.shape
        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=b)
        xs = torch.cat((cls_tokens, xs), dim=1)
        xs = self.stage3_transformer(xs)
        latent_vanilla = xs[:, 1:]
        xs = xs.mean(dim=1) if self.pool == 'mean' else xs[:, 0]

        xs = self.mlp_head(xs)
        return xs, latent_vanilla

    def mask_latent(self, x, mask):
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
            vis_mask_token = self.norm(self.vis_mask_token)
            vis_mask_token = vis_mask_token.expand(N, self.num_patches, -1)
            vis_mask_token = vis_mask_token.reshape(N, self.embed_h, self.embed_w, self.dim).permute(0, 3, 1,
                                                                                                     2)  # N M H W
            vis_mask_token = vis_mask_token * token_mask
        else:
            vis_mask_token = 0

        # prepare variables
        K = self.kernel_stride
        H, W = self.embed_h, self.embed_w
        self.kernel = self.kernel.to(x.device)

        # x to image shape (N, L, D) -> (N, M, H//2, W//2)
        x = x.reshape(N, self.embed_h, self.embed_w, self.dim).permute(0, 3, 1, 2)  # N M H W
        # x = x.repeat(r, 1, 1, 1)
        if vis_final_cnt > 0:
            x = x * (~new_mask) + vis_mask_token
        else:
            x = x * (~mask) + vis_mask_token
        x = rearrange(x, 'b M (h p1) (w p2) -> (b h w) M p1 p2', p1=K * 2, p2=K * 2)
        x = F.conv2d(x, self.kernel, dilation=K, groups=self.dim)
        x = rearrange(x, '(b h w) M p1 p2 -> b M (h p1) (w p2)', h=H // (K * 2), w=W // (K * 2))

        x = x.permute(0, 2, 3, 1).reshape(N, -1, self.dim)
        return x

    def latent_mask(self, x, mask_ratio, views):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        x = self.stage1_conv_embed(x)
        N, L, D = x.shape  # batch, length, dim
        noise = torch.rand(N, self.decoder_num_patches, device=x.device)

        len_keep = int(self.decoder_num_patches * (1 - mask_ratio))
        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        mask_list = []
        # keep the first subset
        for i in range(views):
            # generate the binary mask: 0 is keep, 1 is remove
            mask = torch.ones([N, self.decoder_num_patches], device=x.device)
            mask[:, i * len_keep:(i + 1) * len_keep] = 0
            mask = torch.gather(mask, dim=1, index=ids_restore)
            mask_list.append(mask)
        mask = torch.stack(mask_list, dim=0)
        masks = mask.reshape(views, N, int(self.decoder_num_patches ** 0.5), int(self.decoder_num_patches ** 0.5))
        masks = F.interpolate(masks, scale_factor=(L // self.decoder_num_patches) ** 0.5, mode="nearest").reshape(views,
                                                                                                                  N, -1)
        xs = x * (1. - masks.unsqueeze(-1))
        return xs.reshape(-1, L, D), mask.reshape(-1, self.decoder_num_patches)

    def forward_encoder(self, xs):
        xs = self.stage1_transformer(xs)

        xs = self.stage2_conv_embed(xs)
        xs = self.stage2_transformer(xs)

        xs = self.stage3_conv_embed(xs)
        b, n, _ = xs.shape
        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=b)
        xs = torch.cat((cls_tokens, xs), dim=1)
        xs = self.stage3_transformer(xs)
        return xs

    def forward_decoder(self, x):
        # embed tokens
        x = self.decoder_embed(x)
        N, _, D = x.shape

        # apply Transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        decode_cls = x[:, 0, :]
        # predictor projection
        decode_rec = self.decoder_pred(x[:, 1:, :])

        return decode_cls, decode_rec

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
        predicted_class, latent_vanilla = self.forward_vallina_cvt(aug_img)
        if args.cls_lambda < 1:
            latent, masks = self.latent_mask(rec_img, args.mask_ratio, self.views)
            latent = self.forward_encoder(latent)
            decode_cls, decode_rec = self.forward_decoder(latent)
            # FGCRv1
            loss_rec = self.forward_loss(rec_img, decode_rec, masks, self.views)

            # =================CMSR=================
            bs, _, _ = latent.shape
            loss_fgc = 0
            if args.fgc_lambda > 0:
                decode_cls = decode_cls.reshape(self.views, bs // self.views, -1)
                cls_rec_avg = decode_cls.clone().detach().mean(dim=0)
                cls_rec_avg = (cls_rec_avg - cls_rec_avg.mean(dim=0)) / cls_rec_avg.std(dim=0)
                for z_1 in decode_cls:
                    z_1 = (z_1 - z_1.mean(dim=0)) / z_1.std(dim=0)
                    c = z_1.T @ cls_rec_avg
                    c.div_((bs // self.views))
                    on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
                    off_diag = off_diagonal(c).add_(1).pow_(2).sum()
                    loss_fgc += (on_diag + 0.005 * off_diag)
                loss_fgc = loss_fgc / self.views
        else:
            loss_rec = 0
        return loss_rec, 0, loss_fgc, predicted_class

    def FGCR_v2(self, rec_img, aug_img, args):
        predicted_class, latent_vanilla = self.forward_vallina_cvt(aug_img)
        if args.hog_lambda > 0:
            # =================LGF=================
            pred_vis = self.predictor(latent_vanilla)
            aug_hog = self.get_hog(aug_img)
            loss_hog = self.forward_hog_loss(aug_hog, pred_vis)
        else:
            loss_hog = 0

        if args.cls_lambda < 1:
            latent, masks = self.latent_mask(rec_img, args.mask_ratio, self.views)
            latent = self.forward_encoder(latent)
            decode_cls, decode_rec = self.forward_decoder(latent)
            # FGCRv2
            hog = self.get_hog(rec_img)
            loss_rec = self.forward_hog_loss(hog.repeat(self.views, 1, 1), decode_rec, masks)

            # =================CMSR=================
            bs, _, _ = latent.shape
            loss_fgc = 0
            if args.fgc_lambda > 0:
                decode_cls = decode_cls.reshape(self.views, bs // self.views, -1)
                cls_rec_avg = decode_cls.clone().detach().mean(dim=0)
                cls_rec_avg = (cls_rec_avg - cls_rec_avg.mean(dim=0)) / cls_rec_avg.std(dim=0)
                for z_1 in decode_cls:
                    z_1 = (z_1 - z_1.mean(dim=0)) / z_1.std(dim=0)
                    c = z_1.T @ cls_rec_avg
                    c.div_((bs // self.views))
                    on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
                    off_diag = off_diagonal(c).add_(1).pow_(2).sum()
                    loss_fgc += (on_diag + 0.005 * off_diag)
                loss_fgc = loss_fgc / self.views
        else:
            loss_rec = 0
        return loss_rec, loss_hog, loss_fgc, predicted_class

    def forward(self, rec_img, aug_img, args):
        if args.current_ep >= args.joint_epochs:
            predicted_class, latent_vanilla = self.forward_vallina_cvt(rec_img)
            return 0, 0, 0, predicted_class
        if self.FGCRv2:
            return self.FGCR_v2(rec_img, aug_img, args)
        else:
            return self.FGCR_v1(rec_img, aug_img, args)
    # def forward(self,img):
    #     return self.SIM_MIM_calc_FLOPs(img)

    def SIM_MIM_calc_FLOPs(self, img):
        latent, masks = self.latent_mask(img, 0.75, self.views)
        latent = self.forward_encoder(latent)
        decode_cls, decode_rec = self.forward_decoder(latent)
        loss_rec = self.forward_loss(img, decode_rec, masks, self.views)
        return loss_rec, 0, 0, 0

    def FGCR_v1_calc_FLOPs(self, img):
        predicted_class, latent_vanilla = self.forward_vallina_cvt(img)
        latent, masks = self.latent_mask(img, 0.75, self.views)
        latent = self.forward_encoder(latent)
        decode_cls, decode_rec = self.forward_decoder(latent)
        # FGCRv1
        loss_rec = self.forward_loss(img, decode_rec, masks, self.views)
        # =================CMSR=================
        bs, _, _ = latent.shape
        loss_fgc = 0
        decode_cls = decode_cls.reshape(self.views, bs // self.views, -1)
        cls_rec_avg = decode_cls.clone().detach().mean(dim=0)
        cls_rec_avg = (cls_rec_avg - cls_rec_avg.mean(dim=0)) / cls_rec_avg.std(dim=0)
        for z_1 in decode_cls:
            z_1 = (z_1 - z_1.mean(dim=0)) / z_1.std(dim=0)
            c = z_1.T @ cls_rec_avg
            c.div_((bs // self.views))
            on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
            off_diag = off_diagonal(c).add_(1).pow_(2).sum()
            loss_fgc += (on_diag + 0.005 * off_diag)
        loss_fgc = loss_fgc / self.views

        return loss_rec, 0, loss_fgc, predicted_class

    def FGCR_v2_calc_FLOPs(self, img):
        predicted_class, latent_vanilla = self.forward_vallina_cvt(img)
        # =================AE=================
        pred_vis = self.predictor(latent_vanilla)
        aug_hog = self.get_hog(img)
        loss_hog = self.forward_hog_loss(aug_hog, pred_vis)

        # =================REC=================
        latent, masks = self.latent_mask(img, 0.75, self.views)
        latent = self.forward_encoder(latent)
        decode_cls, decode_rec = self.forward_decoder(latent)
        # FGCRv2
        hog = self.get_hog(img)
        loss_rec = self.forward_hog_loss(hog.repeat(self.views, 1, 1), decode_rec, masks)

        # =================CMSR=================
        bs, _, _ = latent.shape
        loss_fgc = 0
        decode_cls = decode_cls.reshape(self.views, bs // self.views, -1)
        cls_rec_avg = decode_cls.clone().detach().mean(dim=0)
        cls_rec_avg = (cls_rec_avg - cls_rec_avg.mean(dim=0)) / cls_rec_avg.std(dim=0)
        for z_1 in decode_cls:
            z_1 = (z_1 - z_1.mean(dim=0)) / z_1.std(dim=0)
            c = z_1.T @ cls_rec_avg
            c.div_((bs // self.views))
            on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
            off_diag = off_diagonal(c).add_(1).pow_(2).sum()
            loss_fgc += (on_diag + 0.005 * off_diag)
        loss_fgc = loss_fgc / self.views
        return loss_rec, loss_hog, loss_fgc, predicted_class

    def forward_test(self, img, args):
        # embed patches
        predicted_class, _ = self.forward_vallina_cvt(img)
        return predicted_class


def fgcr_cvt_13_dec128d2b(**kwargs):
    model = CvT(
        in_channels=3, dim=64, kernels=[7, 3, 3], strides=[4, 2, 2],
        heads=[1, 3, 6], depth=[1, 2, 10], pool='cls', emb_dropout=[0., 0., 0.1], scale_dim=4,
        decoder_embed_dim=128, decoder_depth=1, decoder_num_heads=16,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), norm_pix_loss=False, **kwargs)
    return model


fgcr_cvt13 = fgcr_cvt_13_dec128d2b

if __name__ == "__main__":
    bs = 2
    image_size = 224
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
    model = fgcr_cvt13(image_size=image_size, views=args.views, num_classes=1000, FGCRv2=True).to("cuda")
    parameters = filter(lambda p: p.requires_grad, model.parameters())
    parameters = sum([np.prod(p.size()) for p in parameters]) / 1_000_000
    print('Trainable Parameters: %.3fM' % parameters)

    out = model(img, img, args)
    predicted_class = model.forward_test(img, args)

    print("Shape of predicted_class :", predicted_class.shape)  # [B, num_classes]
