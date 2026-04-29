import torch
import torch.nn as nn
from einops import rearrange


class CrossAttentionLayer(nn.Module):
    """
    Cross-attention layer with residual connections and feedforward network.
    q attends to k,v via multi-head attention, followed by a two-layer FFN.
    """
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        # Feedforward network
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_model * 4, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, q, k, v):
        """
        Args:
            q: query tensor (batch, seq_len, d_model)
            k: key tensor (batch, seq_len, d_model)
            v: value tensor (batch, seq_len, d_model)
        Returns:
            updated q after cross-attention and FFN (batch, seq_len, d_model)
        """
        # Transpose for MultiheadAttention (expects seq_len, batch, d_model)
        q_t = q.transpose(0, 1)
        k_t = k.transpose(0, 1)
        v_t = v.transpose(0, 1)

        attn_output, _ = self.self_attn(q_t, k_t, v_t)
        # Residual + LayerNorm (post-attention)
        q = q + self.dropout1(attn_output.transpose(0, 1))
        q = self.norm1(q)

        # Feedforward network
        ff_output = self.linear2(self.dropout(torch.relu(self.linear1(q))))
        # Residual + LayerNorm (post-FFN)
        q = q + self.dropout2(ff_output)
        q = self.norm2(q)
        return q


class TopKAttention(nn.Module):
    """
    3D Top-K attention module.
    Applies multi-head attention where only the top K spatial/temporal tokens are kept.
    Several ratios are used simultaneously and their outputs are weighted and summed.
    """
    def __init__(self, dim, num_heads=4, bias=True):
        super(TopKAttention, self).__init__()
        self.num_heads = num_heads

        # Learnable temperature for scaling attention logits
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        # QKV projection + depthwise convolution
        self.qkv = nn.Conv3d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv3d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv3d(dim, dim, kernel_size=1, bias=bias)
        self.attn_drop = nn.Dropout(0.)

        # Learnable weights for combining multiple top‑k ratios
        self.attn_weights = nn.Parameter(torch.tensor([0.2, 0.2, 0.2, 0.2]), requires_grad=True)

    def forward(self, x):
        """
        Args:
            x: 5D tensor (batch, channels, depth, height, width)
        Returns:
            output tensor with same shape as x
        """
        b, c, z, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)  # split into query, key, value

        # Rearrange into (batch, heads, channels_per_head, total_tokens)
        q = rearrange(q, 'b (head c) z h w -> b head c (z h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) z h w -> b head c (z h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) z h w -> b head c (z h w)', head=self.num_heads)

        # Normalize queries and keys
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        _, _, C, _ = q.shape  # C = number of tokens

        # Different top‑k ratios
        ratios = [1/2, 2/3, 3/4, 4/5]
        attn_list = []
        for i, ratio in enumerate(ratios):
            topk = int(C * ratio)
            index = torch.topk(attn, k=topk, dim=-1, largest=True)[1]
            # Mask out non-topk tokens
            mask = torch.zeros_like(attn).scatter_(-1, index, 1.)
            masked_attn = torch.where(mask > 0, attn, torch.full_like(attn, float('-inf')))
            attn_list.append(masked_attn.softmax(dim=-1))

        # Weighted sum of the different top‑k attention outputs
        out = 0
        for i, attn_weighted in enumerate(attn_list):
            out += attn_weighted @ v * self.attn_weights[i]

        # Rearrange back to 5D
        out = rearrange(out, 'b head c (z h w) -> b (head c) z h w', head=self.num_heads, h=h, w=w, z=z)
        out = self.project_out(out)
        return out


class ImageFeatureEncoder(nn.Module):
    """
    Encoder for imaging data.
    Applies TopKAttention, then global average pooling, projection, and a residual connection.
    """
    def __init__(self, img_feat_dim, d_model, dropout=0.2):
        super().__init__()
        self.topk_attn = TopKAttention(dim=img_feat_dim, num_heads=4)
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),                # -> (batch, channels, 1, 1, 1)
            nn.Flatten(start_dim=1),
            nn.Linear(img_feat_dim, d_model),
            nn.BatchNorm1d(d_model),
            nn.ELU(inplace=True),
            nn.Dropout(dropout)
        )
        # Residual projection if dimensions differ
        self.residual_proj = nn.Linear(img_feat_dim, d_model) if img_feat_dim != d_model else nn.Identity()

    def forward(self, x):
        """
        Args:
            x: raw 5D image features (batch, channels, d, h, w)
        Returns:
            (batch, d_model) tensor after attention, pooling and residual
        """
        attn_feat = self.topk_attn(x)                     # still 5D
        proj_feat = self.proj(attn_feat)                  # (batch, d_model)
        # Residual: global average of original features (spatial average)
        residual = self.residual_proj(torch.mean(x, dim=[2, 3, 4]))
        return proj_feat + residual


class MultimodalTopKCrossAttentionTransformer(nn.Module):
    """
    Multimodal fusion module using Top‑K attention for images and cross‑attention
    between image and clinical features.

    The image stream is processed by a TopKAttention encoder.
    Clinical features are projected to d_model.
    Multiple cross‑attention layers allow bidirectional interaction.
    Finally the two streams are fused with learnable weighting and a skip connection.
    """
    def __init__(self, img_feat_dim, clin_feat_dim, d_model=64, nhead=2, num_cross_layers=1, dropout=0.2):
        super().__init__()
        self.d_model = d_model

        self.img_encoder = ImageFeatureEncoder(img_feat_dim, d_model, dropout)

        # Clinical projection
        self.clin_proj = nn.Sequential(
            nn.Linear(clin_feat_dim, d_model),
            nn.BatchNorm1d(d_model),
            nn.ELU(inplace=True),
            nn.Dropout(dropout)
        )
        self.clin_residual_proj = nn.Linear(clin_feat_dim, d_model) if clin_feat_dim != d_model else nn.Identity()

        # Learnable modality weights for fusion
        self.img_weight = nn.Parameter(torch.tensor(1.))
        self.clin_weight = nn.Parameter(torch.tensor(1.))

        # Cross‑attention layers
        self.cross_attn_layers = nn.ModuleList([
            nn.ModuleDict({
                'img_to_clin': CrossAttentionLayer(d_model, nhead, dropout),
                'clin_to_img': CrossAttentionLayer(d_model, nhead, dropout)
            }) for _ in range(num_cross_layers)
        ])

        # Final MLP after fusion
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.BatchNorm1d(d_model),
            nn.ELU(inplace=True),
            nn.Dropout(dropout)
        )

    def forward(self, img_feats, clin_feats):
        """
        Args:
            img_feats: 5D image features (batch, C, D, H, W)
            clin_feats: clinical features (batch, clin_feat_dim)
        Returns:
            fused features (batch, d_model + img_feat_dim + clin_feat_dim)
            (the skip connection concatenates raw spatial‑averaged image + clinical)
        """
        # Spatially average image for the skip connection
        img_feat_flat = torch.mean(img_feats, dim=[2, 3, 4])
        skip_f = torch.cat([img_feat_flat, clin_feats], dim=1)

        # Image encoding (attention + pooling + residual)
        img_feat = self.img_encoder(img_feats)          # (batch, d_model)

        # Clinical encoding (projection + residual)
        clin_proj = self.clin_proj(clin_feats)
        clin_residual = self.clin_residual_proj(clin_feats)
        clin_feat = clin_proj + clin_residual

        # Add a sequence dimension (length 1) for cross‑attention
        img_feat_seq = img_feat.unsqueeze(1)            # (batch, 1, d_model)
        clin_feat_seq = clin_feat.unsqueeze(1)

        # Bidirectional cross‑attention loops
        for cross_attn in self.cross_attn_layers:
            clin_feat_seq = cross_attn['img_to_clin'](q=clin_feat_seq, k=img_feat_seq, v=img_feat_seq)
            img_feat_seq = cross_attn['clin_to_img'](q=img_feat_seq, k=clin_feat_seq, v=clin_feat_seq)

        # Squeeze back
        img_feat = img_feat_seq.squeeze(1)
        clin_feat = clin_feat_seq.squeeze(1)

        # Adaptive weighting (normalized sigmoid)
        img_weight = torch.sigmoid(self.img_weight)
        clin_weight = torch.sigmoid(self.clin_weight)
        total_weight = img_weight + clin_weight
        img_weight = img_weight / total_weight
        clin_weight = clin_weight / total_weight

        # Fuse the two attended modalities
        fused_feat = self.fusion_proj(torch.cat([
            img_feat * img_weight,
            clin_feat * clin_weight
        ], dim=1))

        # Concatenate the fused representation with the skip connection
        output = torch.cat([fused_feat, skip_f], dim=1)
        return output