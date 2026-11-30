"""DOFA masked autoencoder for continued pretraining on EarthNet2021 (encoder adaptation for the DOFA world model).

Reproduces DOFA's own MIM objective (github.com/zhu-xlab/DOFA pretraining/models_base_ofa_mae.py): mask 75% of the
patches, encode the visible ones with the DOFA ViT-B, decode with an 8-block ViT decoder whose output projection is
generated from the band wavelengths (Dynamic_MLP_Decoder), and regress per-patch normalised pixels (norm_pix_loss,
as in DOFA's pretraining run) on the masked patches, with DOFA's patchify ordering. Initialised from the full
e100 checkpoint (encoder identical to the DOFA_ViT_base_e100 release, plus its pretrained decoder).
Inside the MAE the bands are fed in B, G, R, NIR order (Sentinel-2 order): the released decoder's output layout is
band-position dependent and reconstructs slightly better that way (step-0 masked loss 0.92 vs 1.01; ~1.0 = no
skill, so the released decoder transfers poorly and is warmed up with the encoder frozen, see train_dofa_mae.py).
The encoder itself is band-order invariant (wavelength-generated patch weights summed over bands).
Two EarthNet2021 changes: frames are 128 px upsampled to 256 px (16 x 16 patches; both learned/fixed position
embeddings resized from 14 x 14, and kept frozen as in DOFA), and cloudy / invalid pixels get zero loss weight
(per-patch normalisation statistics use valid pixels only). DOFA's ImageNet-teacher distillation term is not used.
"""
from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder_dofa import WAVELENGTHS_RGBN, _resize_pos
from .dofa.dofa_v1 import Block, vit_base_patch16
from .dofa.wave_dynamic_layer import Dynamic_MLP_Decoder

MAE_CKPT = "/nfs-stor/diaa.abuhani/eojepa/weights/dofa/DOFA_ViT_base_e100_mae_only.pth"
P = 16


class DOFAMAE(nn.Module):
    def __init__(self, ckpt: str = MAE_CKPT, img_px: int = 256, dec_dim: int = 512, dec_depth: int = 8):
        super().__init__()
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.enc = vit_base_patch16(num_classes=0, global_pool=False)
        self.decoder_embed = nn.Linear(768, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.decoder_blocks = nn.ModuleList([Block(dec_dim, 16, 4.0, qkv_bias=True, norm_layer=norm)
                                             for _ in range(dec_depth)])
        self.decoder_norm = norm(dec_dim)
        self.decoder_pred = Dynamic_MLP_Decoder(wv_planes=128, inter_dim=128, kernel_size=P, decoder_embed=dec_dim)
        sd = torch.load(ckpt, map_location="cpu")["model"]
        self.enc.load_state_dict({k: v for k, v in sd.items() if k in self.enc.state_dict()}, strict=True)
        own = {k: v for k, v in sd.items()
               if k.startswith(("decoder_embed", "decoder_blocks", "decoder_norm", "decoder_pred", "mask_token"))}
        r = self.load_state_dict(own, strict=False)
        assert not r.unexpected_keys and not [k for k in r.missing_keys if not k.startswith("enc.")], r
        grid = img_px // P
        self.img_px, self.grid = img_px, grid
        self.register_buffer("pos", _resize_pos(self.enc.pos_embed[:, 1:].detach(), grid), persistent=False)
        self.register_buffer("dec_pos", _resize_pos(sd["decoder_pos_embed"][:, 1:], grid), persistent=False)
        self.register_buffer("dec_cls_pos", sd["decoder_pos_embed"][:, :1].clone(), persistent=False)
        self.register_buffer("waves", torch.tensor(WAVELENGTHS_RGBN), persistent=False)
        self.register_buffer("waves_bgrn", torch.tensor(WAVELENGTHS_RGBN)[[2, 1, 0, 3]], persistent=False)
        self.enc.pos_embed.requires_grad_(False)                   # fixed in DOFA

    def encoder_state_dict(self) -> dict:
        """Encoder weights in the DOFA release format (loadable by DOFAEncoder)."""
        return {k: v.detach().cpu() for k, v in self.enc.state_dict().items()}

    @staticmethod
    def patchify(x):
        """(N, C, H, W) -> (N, L, P*P*C), DOFA/MAE ordering (p, q, c)."""
        N, C, H, W = x.shape
        h = H // P
        x = x.reshape(N, C, h, P, h, P)
        return torch.einsum("nchpwq->nhwpqc", x).reshape(N, h * h, P * P * C)

    def forward(self, imgs, valid, mask_ratio: float = 0.75):
        """imgs (N, 4, 128, 128) standardised; valid (N, 128, 128) bool. Returns loss and per-image stats."""
        imgs = F.interpolate(imgs[:, [2, 1, 0, 3]].float(), size=(self.img_px, self.img_px), mode="bilinear",
                             align_corners=False)                                        # R,G,B,NIR -> B,G,R,NIR
        valid = F.interpolate(valid[:, None].float(), size=(self.img_px, self.img_px), mode="nearest")
        e = self.enc
        x, wv = e.patch_embed(imgs, self.waves_bgrn)
        x = x + self.pos.to(x.dtype)
        N, L, D = x.shape
        keep = int(L * (1 - mask_ratio))
        ids_shuffle = torch.argsort(torch.rand(N, L, device=x.device), 1)
        ids_restore = torch.argsort(ids_shuffle, 1)
        x = torch.gather(x, 1, ids_shuffle[:, :keep, None].expand(-1, -1, D))
        mask = torch.ones(N, L, device=x.device)
        mask[:, :keep] = 0
        mask = torch.gather(mask, 1, ids_restore)                                         # 1 = masked
        cls = (e.cls_token + e.pos_embed[:, :1]).expand(N, -1, -1)
        x = torch.cat([cls.to(x.dtype), x], 1)
        for blk in e.blocks:
            x = blk(x)
        x = e.norm(x)
        # decoder
        x = self.decoder_embed(x)
        m = self.mask_token.expand(N, L + 1 - x.size(1), -1)
        x_ = torch.cat([x[:, 1:], m.to(x.dtype)], 1)
        x_ = torch.gather(x_, 1, ids_restore[..., None].expand(-1, -1, x.size(-1)))
        x = torch.cat([x[:, :1], x_], 1)
        x = x + torch.cat([self.dec_cls_pos, self.dec_pos], 1).to(x.dtype)
        for blk in self.decoder_blocks:
            x = blk(x)
        pred = self.decoder_pred(self.decoder_norm(x), wv)[:, 1:].float()                # (N, L, P*P*C)
        # loss: per-patch normalised pixels over valid pixels, masked patches only
        tgt = self.patchify(imgs)
        w = self.patchify(valid.expand(-1, imgs.size(1), -1, -1))
        n = w.sum(-1, keepdim=True).clamp(min=1)
        mu = (tgt * w).sum(-1, keepdim=True) / n
        var = ((tgt - mu) ** 2 * w).sum(-1, keepdim=True) / n
        tgt = (tgt - mu) / (var + 1e-6) ** 0.5
        err = ((pred - tgt) ** 2 * w).sum(-1) / n.squeeze(-1)                             # (N, L) per patch
        pw = mask * (w.mean(-1) > 0.5).float()                                            # masked, mostly valid
        loss = (err * pw).sum() / pw.sum().clamp(min=1)
        return loss

    @torch.no_grad()
    def features(self, imgs):
        """Unmasked encoder patch tokens (N, grid^2, 768) for drift monitoring (same path as DOFAEncoder)."""
        imgs = F.interpolate(imgs.float(), size=(self.img_px, self.img_px), mode="bilinear", align_corners=False)
        e = self.enc
        x, _ = e.patch_embed(imgs, self.waves)
        x = x + self.pos.to(x.dtype)
        cls = (e.cls_token + e.pos_embed[:, :1]).expand(x.size(0), -1, -1)
        x = torch.cat([cls.to(x.dtype), x], 1)
        for blk in e.blocks:
            x = blk(x)
        return e.norm(x)[:, 1:]
