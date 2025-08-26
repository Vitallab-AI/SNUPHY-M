# Based on MultiMAE and MAE code bases
# https://github.com/EPFL-VILAB/MultiMAE/
# https://github.com/facebookresearch/mae

import torch
import torch.nn as nn
import numpy as np 

def get_1d_sincos_pos_embed(embed_dim, seq_len, cls_token=False):
    position = np.arange(seq_len)
    div_term = np.exp(np.arange(0, embed_dim, 2) * -(np.log(10000.0) / embed_dim))
    pos_embed = np.zeros((seq_len, embed_dim))
    pos_embed[:, 0::2] = np.sin(position[:, None] * div_term[None, :])
    pos_embed[:, 1::2] = np.cos(position[:, None] * div_term[None, :])

    if cls_token:
        pos_embed = np.vstack([np.zeros(embed_dim), pos_embed])

    return pos_embed

class PatchEmbed(nn.Module):
    def __init__(self, seq_len=1000, patch_size=10, in_chans=1, embed_dim=512):
        super().__init__()
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.proj = nn.Conv1d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)  # (N, embed_dim, num_patches)
        x = x.transpose(1, 2)  # (N, num_patches, embed_dim)
        return x
    
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.,):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
    
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
    
def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DecoderBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.self_attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.query_norm = norm_layer(dim)
        self.context_norm = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, context):
        x = x + self.self_attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
    

class SingleSSL_model(nn.Module):
    def __init__(self, seq_len=1000, patch_size=10, in_chans=1, embed_dim=512, depth=12, num_heads=8,
                 decoder_embed_dim=256, decoder_depth=2, decoder_num_heads=8,
                 mlp_ratio=4., norm_layer=nn.LayerNorm, norm_pix_loss=False, pretrain = True, num_classes = None):
        super().__init__()
        
        self.seq_len = seq_len
        self.patch_size = patch_size       
        self.decoder_embed_dim = decoder_embed_dim 
        self.pretrain = pretrain
        self.num_classes = num_classes
        
        # Encoder specifics
        self.patch_embed = PatchEmbed(seq_len, patch_size, in_chans, embed_dim)
        
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
 
        # 각 모달리티의 patch embedding을 합침
        self.pos_embed = nn.Parameter(torch.from_numpy(get_1d_sincos_pos_embed(embed_dim, num_patches, cls_token=True)).float().unsqueeze(0))

        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads, mlp_ratio, norm_layer=norm_layer) for _ in range(depth)])
        self.norm = norm_layer(embed_dim)
        
        # Decoder specifics
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        self.decoder_pos_embed = nn.Parameter(torch.from_numpy(get_1d_sincos_pos_embed(decoder_embed_dim, num_patches, cls_token=False)).float().unsqueeze(0))
        self.decoder_blocks = DecoderBlock(decoder_embed_dim, decoder_num_heads, mlp_ratio, norm_layer=norm_layer)
        self.decoder_blocks_v2 = nn.ModuleList([TransformerBlock(decoder_embed_dim, decoder_num_heads, mlp_ratio, norm_layer=norm_layer) for _ in range(decoder_depth)])
        
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size * in_chans, bias=True)  # decoder to patch

        self.norm_pix_loss = norm_pix_loss
        
        if not self.pretrain:
            self.classifier = nn.Linear(embed_dim, self.num_classes)

    def unpatching(self, patches):
        signals = patches.reshape(patches.shape[0], -1)
        return signals

    def specific_masking(self, x, masking_points):
        N, L, D = next(iter(x.values())).shape
        unmasked_inputs = {}
        masks = {}
        ids_restores = {}

        for key, val in x.items():
            mask_indices = masking_points[key]
            mask = torch.ones(N, L, device=val.device) 

            if len(mask_indices[0]) > 0:
                for i, index in enumerate(mask_indices):
                    mask[i, index.long()] = 0
            masks[key] = mask.unsqueeze(-1)

            x_masked = val.clone()
            unmasked_sequences = torch.stack([seq[mask[i].bool()] for i, seq in enumerate(x_masked)])
            unmasked_inputs[key] = unmasked_sequences

            unmasked_idx = torch.arange(L, device=val.device).repeat(N, 1)[mask.bool()]
            masked_idx = torch.arange(L, device=val.device).repeat(N, 1)[~mask.bool()]

            ids_restore = torch.cat([unmasked_idx.view(N, -1), masked_idx.view(N, -1)], dim=1)
            ids_restores[key] = ids_restore

        return unmasked_inputs, masks, ids_restores
    
    def forward_encoder(self, x, masking_points):
        # x: (N, L), where L is the sequence length of ECG signals
        # Step 1: Embed patches
        x = self.patch_embed(x['signal'])  # (N, num_patches, embed_dim)

        # Step 2: Add positional embeddings (exclude cls token for now)
        x = x + self.pos_embed[:, 1:, :]
        x = {'signal': x}

        x, mask, ids_restore = self.specific_masking(x, masking_points)
        x = x['signal']

        # Step 4: Append cls token
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)  # (N, 1, embed_dim)
        x = torch.cat((cls_tokens, x), dim=1)  # (N, 1 + num_patches, embed_dim)

        # Step 5: Pass through Transformer blocks
        for blk in self.blocks:
            x = blk(x)

        # Step 6: Apply layer norm
        x = self.norm(x)

        return x, mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        # Decoder forward pass
        x = self.decoder_embed(x)

        nidx = self.seq_len//self.patch_size

        ids_restore = ids_restore['signal']

        # Append mask tokens to sequence
        mask_tokens = self.mask_token.expand(x.shape[0], ids_restore.shape[1] - x.shape[1], -1)
        x_ = torch.cat([x, mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x_.shape[2]))  # 원래 순서로 복원 

        # Add positional embeddings
        x = x_ + self.decoder_pos_embed[:, :, :]

        # Apply Transformer blocks
        # Prediction
        for blk in self.decoder_blocks_v2:
            x = blk(x)
            
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)

        return x

    def forward(self, signals, masking_points, decoder = True):
        # Step 1: Pass through the encoder
        encoded, masks, ids_restore = self.forward_encoder(signals, masking_points)
        # Step 2: Pass through the decoder
        if self.pretrain:
            decoded = self.forward_decoder(encoded, ids_restore)
        
            decoded = self.unpatching(decoded)
            return encoded, decoded, masks
    
        else:
            pooled_encoded = encoded.mean(dim=1)  # (batch_size, feature_dim)
            logits = self.classifier(pooled_encoded)  # (batch_size, num_classes)
            return logits
    
