import torch
from torch import nn
from einops import rearrange
from Src.layer import MultimodalTopKCrossAttentionTransformer
import numpy as np
import numba


@numba.njit
def _func(case_ids, neg_mask):
    """
    Numba-accelerated helper that updates a negative mask matrix
    according to predefined rules per case ID.

    The mask uses codes:
      0 -> ignore, 1 -> negative, 2 -> hard negative (weight 0.5).

    case_ids : 1D array of case identifiers (length = batch_size - 1)
    neg_mask : 2D int array (batch_size - 1) x (batch_size - 1)
    Returns the updated neg_mask.
    """
    dict_caseid_to_neg_or_ignore_or_unknown = {
        -11: np.array([[11, 1], [12, 0], [13, 1], [1, 2], [2, 2], [3, 1]]),  # case1
        11: np.array([[11, 1], [12, 0], [13, 1], [1, 2], [2, 2], [3, 1]]),  # case1
        10: np.array([[11, 2], [12, 0], [13, 2], [1, 2], [2, 2], [3, 2]]),  # case2
        -10: np.array([[11, 2], [12, 2], [13, 2], [1, 2], [2, 2], [3, 2]]),  # case3
        1: np.array([[11, 1], [12, 2], [13, 2], [1, 2], [2, 2], [3, 2]]),  # case4
        -1: np.array([[11, 1], [12, 0], [13, 2], [1, 2], [2, 2], [3, 2]]),  # case5
        0: np.array([[11, 2], [12, 2], [13, 2], [1, 2], [2, 2], [3, 2]]),
    }

    for j in range(neg_mask.shape[-1]):  # iterate over columns (sample index)
        case_id = case_ids[j]
        old_values = neg_mask[j]
        # For each row of the rule, apply mask where old value equals the rule code
        mask = old_values == dict_caseid_to_neg_or_ignore_or_unknown[int(case_id)][:, :1]
        # Replace matched entries with the corresponding target values
        neg_mask[j] = (1 - mask.sum(axis=0)) * old_values + (
                mask * dict_caseid_to_neg_or_ignore_or_unknown[int(case_id)][:, 1:]).sum(axis=0)
    return neg_mask


class LabelDifference(nn.Module):
    """
    Computes pairwise label differences.
    Used inside ProgRnCLoss to define how far apart time labels are.
    """
    def __init__(self, distance_type='l1'):
        super(LabelDifference, self).__init__()
        self.distance_type = distance_type

    def forward(self, labels):
        # labels : (batch_size, 1) or (batch_size,) tensor of continuous time values
        if self.distance_type == 'l1':
            # l1: absolute difference (positive). Shape: (bs, bs)
            return torch.abs(labels[:, None, :] - labels[None, :, :]).sum(dim=-1)
        elif self.distance_type == 'l1_vec':
            # l1_vec: signed difference. Shape: (bs, bs)
            return (labels[None, :, :] - labels[:, None, :]).sum(dim=-1)
        else:
            raise ValueError(f"Unsupported distance type: {self.distance_type}")


class FeatureSimilarity(nn.Module):
    """
    Computes pairwise feature similarity (currently only L2 distance, negated).
    """
    def __init__(self, similarity_type='l2'):
        super(FeatureSimilarity, self).__init__()
        self.similarity_type = similarity_type

    def forward(self, features):
        # features : (batch_size, d_model)
        if self.similarity_type == 'l2':
            # Negative Euclidean distance so larger = more similar
            return -(features[:, None, :] - features[None, :, :]).norm(2, dim=-1)
        else:
            raise ValueError(f"Unsupported similarity type: {self.similarity_type}")


class ProgRnCLoss(nn.Module):
    """
    Prognostic Ranking Contrastive Loss.

    Encourages the model to produce embeddings whose relative distances
    correspond to the relative time-to-event differences, considering
    censoring and event status.

    Parameters:
        temperature: scaling factor for logits
        label_diff: type of label difference ('l1' or 'l1_vec')
        feature_sim: type of feature similarity ('l2')
    """
    def __init__(self, temperature=2, label_diff='l1_vec', feature_sim='l2'):
        super(ProgRnCLoss, self).__init__()
        self.t = temperature
        self.label_diff_fn = LabelDifference(label_diff)
        self.feature_sim_fn = FeatureSimilarity(feature_sim)

    def forward(self, features, y_times, y_events):
        """
        features : (bs, embed_dim) embedding from the model
        y_times : (bs,) or (bs, 1) continuous survival times (e.g., discretized time index)
        y_events : (bs,) event indicators (1 = event, 0 = censored)
        """
        if len(y_times.shape) == 1:
            y_times = y_times[..., None]

        if len(y_events.shape) > 1:
            y_events = y_events.squeeze()

        # Compute pairwise feature similarity (logits)
        logits = self.feature_sim_fn(features).div(self.t)
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)  # for numerical stability
        logits -= logits_max.detach()
        exp_logits = logits.exp()

        # Time differences and sign
        time_diffs = self.label_diff_fn(y_times)  # (bs, bs)
        signs = torch.sign(time_diffs).detach()

        Na = 1e-3  # count of valid anchors
        loss = 0.

        # Loop over each sample as anchor k
        for k in range(y_events.shape[-1]):
            pos_label_diffs = time_diffs[k, :]  # differences from anchor k to all others
            sign = signs[k, :]  # direction of difference

            # Build a 'time_diff' matrix of categories: 0=same, 1=close, 2=medium, 3=far
            time_diff_base = pos_label_diffs.expand([len(pos_label_diffs), len(pos_label_diffs)])
            time_diff = time_diff_base.clone().detach()

            time_diff[pos_label_diffs == 0] = 0
            time_diff[time_diff_base > abs(pos_label_diffs.view(-1, 1))] = 3
            time_diff[(abs(time_diff_base) <= abs(pos_label_diffs.view(-1, 1))) & (abs(time_diff_base) > 0)] = 2
            time_diff[-time_diff_base > abs(pos_label_diffs.view(-1, 1))] = 1
            time_diff.fill_diagonal_(0)

            # Initial negative mask from event status and time category
            neg_mask = y_events * 10 + time_diff
            zero_mask = time_diff != 0
            neg_mask *= zero_mask
            # Remove anchor row and column
            neg_mask = torch.cat((neg_mask[:k], neg_mask[k + 1:]), dim=0)
            neg_mask = torch.cat((neg_mask[:, :k], neg_mask[:, k + 1:]), dim=1)

            # Build case IDs to refine the mask using predefined rules
            case_ids = (y_events + 10 * y_events[k]) * sign
            case_ids = case_ids.detach().cpu().numpy()
            case_ids = np.delete(case_ids, k, axis=0)

            neg_mask = neg_mask.detach().cpu().numpy()
            neg_mask = _func(case_ids, neg_mask)
            neg_mask = torch.from_numpy(neg_mask).to(y_events.device)

            # Combine hard negatives (1) and soft negatives (2 -> weight 0.5)
            neg_mask_final1 = (neg_mask == 1)
            neg_mask_final2 = (neg_mask == 2) * 0.5
            neg_mask_final = neg_mask_final1 + neg_mask_final2

            valid_rows = neg_mask_final.detach().sum(axis=1) > 0
            Np = valid_rows.sum()  # number of positive/valid anchors
            if Np < 1:
                continue
            Na += 1

            # Positive logits: the k-th column (similarity to anchor), excluding self
            pos_logits = logits[:, k]
            pos_logits = torch.cat((pos_logits[:k], pos_logits[k + 1:]), dim=0)
            assert pos_logits.shape[0] == y_times.shape[0] - 1

            # Exclude anchor row and column from exp_logits
            _exp_logits = torch.cat((exp_logits[:k], exp_logits[k + 1:]), dim=0)
            _exp_logits = torch.cat((_exp_logits[:, :k], _exp_logits[:, k + 1:]), dim=1)

            # Compute log-probability of the positive pair relative to weighted negatives
            pos_log_probs = pos_logits[valid_rows] - torch.log(
                (neg_mask_final[valid_rows] * _exp_logits[valid_rows]).sum(dim=-1))
            loss += -(pos_log_probs / Np).sum()

        loss /= Na
        return loss


def conv_3d_block(in_c, out_c, act='lrelu', norm='bn', num_groups=4, *args, **kwargs):
    """
    A standard 3D convolution block: Conv3D -> Normalization -> Activation.
    """
    activations = nn.ModuleDict([
        ['relu', nn.ReLU(inplace=True)],
        ['lrelu', nn.LeakyReLU(0.1, inplace=True)],
        ['elu', nn.ELU(inplace=True)],
    ])

    normalizations = nn.ModuleDict([
        ['bn', nn.BatchNorm3d(out_c)],
        ['gn', nn.GroupNorm(int(out_c / num_groups), out_c)]
    ])

    return nn.Sequential(
        nn.Conv3d(in_c, out_c, *args, **kwargs),
        normalizations[norm],
        activations[act],
    )


def flatten_layers(arr):
    """Flatten a list of lists into a single list."""
    return [i for sub in arr for i in sub]


class survnet_2(torch.nn.Module):
    """
    A simple MLP for clinical features only (no imaging).
    Returns None as the first output (placeholder for embeddings).
    """
    def __init__(self, in_features, out_features):
        super(survnet_2, self).__init__()

        self.fc1 = torch.nn.Linear(in_features, 256)
        self.fc2 = torch.nn.Linear(256, 128)
        self.fc3 = torch.nn.Linear(128, 64)
        self.fc4 = torch.nn.Linear(64, out_features)

        self.relu = torch.nn.ReLU()
        self.BN1 = torch.nn.BatchNorm1d(256)
        self.BN2 = torch.nn.BatchNorm1d(128)
        self.BN3 = torch.nn.BatchNorm1d(64)

        self.dropout = torch.nn.Dropout(0.3)

    def forward(self, x):
        img, clin_var = x  # img is ignored in this network
        x1 = self.fc1(clin_var)
        x2 = self.relu(x1)
        x3 = self.BN1(x2)
        x4 = self.dropout(x3)
        x5 = self.fc2(x4)
        x6 = self.relu(x5)
        x7 = self.BN2(x6)
        x8 = self.dropout(x7)
        x9 = self.fc3(x8)
        x10 = self.relu(x9)
        x11 = self.BN3(x10)
        x12 = self.dropout(x11)
        x13 = self.fc4(x12)
        return None, x13


class CrossAttentionLayer(nn.Module):
    """
    Cross-attention layer with residual connection and layer normalization.
    q attends to k,v using multi-head attention.
    """
    def __init__(self, d_model, nhead=4, dropout=0.1):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.fc = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, q, k, v, mask=None):
        residual = q
        attn_output, _ = self.multihead_attn(q, k, v, attn_mask=mask)
        output = self.fc(self.dropout(attn_output))
        output = self.layer_norm(residual + output)
        return output


class SelfAttentionLayer(nn.Module):
    """
    Standard transformer encoder block: self-attention + feedforward
    with residual connections and layer normalization.
    """
    def __init__(self, d_model, nhead=4, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.fc1 = nn.Linear(d_model, d_model * 4)
        self.fc2 = nn.Linear(d_model * 4, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # Self-attention
        attn_output, _ = self.self_attn(x, x, x, attn_mask=mask)
        x = x + self.dropout(attn_output)
        x = self.layer_norm1(x)

        # Feedforward
        ff_output = self.fc2(self.dropout(torch.relu(self.fc1(x))))
        x = x + self.dropout(ff_output)
        x = self.layer_norm2(x)
        return x


class Attention(nn.Module):
    """
    Custom attention module for 2D feature maps.
    Uses a learnable top-k selection across the channel dimension.
    """
    def __init__(self, dim, num_heads=4, bias=True):
        super(Attention, self).__init__()
        self.num_heads = num_heads

        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.attn_drop = nn.Dropout(0.)

        # Learnable weights for combining multiple top-k attention outputs
        self.attn1 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)
        self.attn2 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)
        self.attn3 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)
        self.attn4 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)

    def forward(self, x):
        b, c, h, w = x.shape

        # QKV projection with depthwise conv
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        _, _, C, _ = q.shape  # C is the number of feature channels

        # Create masks for top-k selection at different ratios
        mask1 = torch.zeros(b, self.num_heads, C, C, device=x.device, requires_grad=False)
        mask2 = torch.zeros(b, self.num_heads, C, C, device=x.device, requires_grad=False)
        mask3 = torch.zeros(b, self.num_heads, C, C, device=x.device, requires_grad=False)
        mask4 = torch.zeros(b, self.num_heads, C, C, device=x.device, requires_grad=False)

        attn = (q @ k.transpose(-2, -1)) * self.temperature

        # Top-k selection: C/2, C*2/3, C*3/4, C*4/5
        index = torch.topk(attn, k=int(C/2), dim=-1, largest=True)[1]
        mask1.scatter_(-1, index, 1.)
        attn1 = torch.where(mask1 > 0, attn, torch.full_like(attn, float('-inf')))

        index = torch.topk(attn, k=int(C*2/3), dim=-1, largest=True)[1]
        mask2.scatter_(-1, index, 1.)
        attn2 = torch.where(mask2 > 0, attn, torch.full_like(attn, float('-inf')))

        index = torch.topk(attn, k=int(C*3/4), dim=-1, largest=True)[1]
        mask3.scatter_(-1, index, 1.)
        attn3 = torch.where(mask3 > 0, attn, torch.full_like(attn, float('-inf')))

        index = torch.topk(attn, k=int(C*4/5), dim=-1, largest=True)[1]
        mask4.scatter_(-1, index, 1.)
        attn4 = torch.where(mask4 > 0, attn, torch.full_like(attn, float('-inf')))

        attn1 = attn1.softmax(dim=-1)
        attn2 = attn2.softmax(dim=-1)
        attn3 = attn3.softmax(dim=-1)
        attn4 = attn4.softmax(dim=-1)

        out1 = (attn1 @ v)
        out2 = (attn2 @ v)
        out3 = (attn3 @ v)
        out4 = (attn4 @ v)

        # Weighted sum of the four top-k attention outputs
        out = out1 * self.attn1 + out2 * self.attn2 + out3 * self.attn3 + out4 * self.attn4

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out


class MultimodalCrossAttentionTransformer(nn.Module):
    """
    Fuses image and clinical features via cross-attention.
    Image and clinical features are projected to d_model, then
    multiple cross-attention layers exchange information.
    The final fused representation concatenates the attended features
    along with a skip connection of the raw features.
    """
    def __init__(self, img_feat_dim, clin_feat_dim, d_model=64,
                 nhead=2,
                 num_cross_layers=1,
                 dropout=0.2):
        super().__init__()
        self.d_model = d_model

        # Projection layers for image and clinical features
        self.img_proj = nn.Sequential(
            nn.Linear(img_feat_dim, d_model),
            nn.BatchNorm1d(d_model),
            nn.ELU(inplace=True),
        )
        self.clin_proj = nn.Sequential(
            nn.Linear(clin_feat_dim, d_model),
            nn.BatchNorm1d(d_model),
            nn.ELU(inplace=True),
        )
        # Residual projection if input dim != d_model
        self.img_residual_proj = nn.Linear(img_feat_dim, d_model) if img_feat_dim != d_model else nn.Identity()
        self.clin_residual_proj = nn.Linear(clin_feat_dim, d_model) if clin_feat_dim != d_model else nn.Identity()

        # Learnable weighting of the two modalities after cross-attention
        self.img_weight = nn.Parameter(torch.tensor(1.))
        self.clin_weight = nn.Parameter(torch.tensor(1.))

        # Cross-attention layers: img attends to clin and vice versa
        self.cross_attn_layers = nn.ModuleList([
            nn.ModuleDict({
                'img_to_clin': CrossAttentionLayer(d_model, nhead, dropout),
                'clin_to_img': CrossAttentionLayer(d_model, nhead, dropout)
            }) for _ in range(num_cross_layers)
        ])

        # Final fusion MLP
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.BatchNorm1d(d_model),
            nn.ELU(inplace=True),
        )

    def forward(self, img_feats, clin_feats):
        # Skip connection: raw concatenated features
        skip_f = torch.cat([img_feats, clin_feats], dim=1)

        # Project and add residual
        img_proj = self.img_proj(img_feats)
        img_residual = self.img_residual_proj(img_feats)
        img_feat = img_proj + img_residual

        clin_proj = self.clin_proj(clin_feats)
        clin_residual = self.clin_residual_proj(clin_feats)
        clin_feat = clin_proj + clin_residual

        # Bidirectional cross-attention
        for cross_attn in self.cross_attn_layers:
            clin_feat = cross_attn['img_to_clin'](q=clin_feat, k=img_feat, v=img_feat)
            img_feat = cross_attn['clin_to_img'](q=img_feat, k=clin_feat, v=clin_feat)

        # Adaptive mixing weights (normalized)
        img_weight = torch.sigmoid(self.img_weight)
        clin_weight = torch.sigmoid(self.clin_weight)

        total_weight = img_weight + clin_weight
        img_weight = img_weight / total_weight
        clin_weight = clin_weight / total_weight

        # Concatenate weighted features and project
        fused_feat = self.fusion_proj(torch.cat([
            img_feat * img_weight,
            clin_feat * clin_weight
        ], dim=1))

        # Add the raw skip connection
        return torch.cat([fused_feat, skip_f], dim=1)


class ChannelAttentionModule(nn.Module):
    """Channel attention for 3D feature maps (SE-like)."""
    def __init__(self, in_channels, reduction=4):
        super(ChannelAttentionModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.fc = nn.Sequential(
            nn.Conv3d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttentionModule(nn.Module):
    """Spatial attention for 3D feature maps."""
    def __init__(self, kernel_size=7):
        super(SpatialAttentionModule, self).__init__()
        self.conv1 = nn.Conv3d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class MSAA(nn.Module):
    """
    Multi-Scale Attention Aggregation module.
    Applies channel and spatial attention, plus multi-scale convolutions (3x3,5x5,7x7),
    then concatenates with the input (skip connection).
    """
    def __init__(self, in_channels, out_channels, factor=4.0):
        super(MSAA, self).__init__()
        dim = int(out_channels // factor)
        self.down = nn.Sequential(
            nn.Conv3d(in_channels, dim, kernel_size=1, stride=1),
            nn.BatchNorm3d(dim),
            nn.ReLU(inplace=True),
        )
        self.conv_3x3 = nn.Sequential(
            nn.Conv3d(dim, dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(dim),
            nn.ReLU(inplace=True),
        )
        self.conv_5x5 = nn.Sequential(
            nn.Conv3d(dim, dim, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm3d(dim),
            nn.ReLU(inplace=True),
        )
        self.conv_7x7 = nn.Sequential(
            nn.Conv3d(dim, dim, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm3d(dim),
            nn.ReLU(inplace=True),
        )
        self.spatial_attention = SpatialAttentionModule()
        self.channel_attention = ChannelAttentionModule(dim)
        self.up = nn.Conv3d(dim, out_channels, kernel_size=1, stride=1)

    def forward(self, x):
        x_fused = self.down(x)
        # Channel attention branch
        x_fused_c = x_fused * self.channel_attention(x_fused)
        # Multi-scale spatial branch
        x_3x3 = self.conv_3x3(x_fused)
        x_5x5 = self.conv_5x5(x_fused)
        x_7x7 = self.conv_7x7(x_fused)
        x_fused_s = x_3x3 + x_5x5 + x_7x7
        x_fused_s = x_fused_s * self.spatial_attention(x_fused_s)

        # Combine and upsample
        x_out = self.up(x_fused_s + x_fused_c)

        # Concatenate with input (skip connection)
        return torch.cat([x_out, x], dim=1)


class Build_model(nn.Module):
    """
    Main survival prediction model.

    Architecture:
      1. 3D CNN extracts image features.
      2. MLP encodes clinical features.
      3. MultimodalTopKCrossAttentionTransformer fuses them.
      4. Fully connected layers produce an embedding and final logits.
    The output logits correspond to MTLR time intervals.

    Parameters:
        in_features: number of clinical features
        n_class: number of time intervals (default 15 for MTLR)
        k1, k2: kernel sizes for conv layers
        n_depth: depth of the final MLP (>0) or identity (0)
        dense_factor: width multiplier for hidden layers
        dropout_rate: dropout rate
    """
    def __init__(self, in_features, n_class=15, k1=7, k2=5, n_depth=1, dense_factor=2, dropout_rate=0.2):
        super().__init__()

        self.duration_index = None  # can be set later for compatibility

        # Clinical feature encoder
        self.ehr = nn.Sequential(
            nn.Linear(in_features, 64)
        )

        # Image feature encoder (3D CNN)
        self.cnn = nn.Sequential(
            conv_3d_block(1, 32, kernel_size=k1),
            nn.MaxPool3d(kernel_size=2, stride=2),
            conv_3d_block(32, 64, kernel_size=k1),
            nn.MaxPool3d(kernel_size=2, stride=2),
            conv_3d_block(64, 128, kernel_size=k2),
            conv_3d_block(128, 128, kernel_size=k2),
            nn.MaxPool3d(kernel_size=2, stride=2),
        )

        # Multimodal fusion using cross-attention
        self.fusion = MultimodalTopKCrossAttentionTransformer(
            img_feat_dim=128,
            clin_feat_dim=64,
            d_model=64,
            nhead=2,
            num_cross_layers=1,
        )

        # Embedding and final layers
        if n_depth == 0:
            self.fc_emb = nn.Identity()
            self.final_layer = nn.Linear(64, n_class, bias=False)
        else:
            # Build a stack of fully connected blocks
            fc_layers = [[nn.Linear(128 + 64 + 64, 64 * dense_factor),
                          nn.BatchNorm1d(64 * dense_factor),
                          nn.ELU(True),
                          nn.Dropout(dropout_rate)]]

            if n_depth > 1:
                fc_layers.extend([[nn.Linear(64 * dense_factor, 64 * dense_factor),
                                   nn.BatchNorm1d(64 * dense_factor),
                                   nn.ELU(True),
                                   nn.Dropout(dropout_rate)] for _ in range(n_depth - 1)])

            fc_layers = flatten_layers(fc_layers)
            self.fc_emb = nn.Sequential(*fc_layers)
            # Reduce embedding to 16, then concatenate raw clinical features for final prediction
            self.final_layer1 = nn.Linear(64 * dense_factor, 16)
            self.final_layer = nn.Linear(16 + in_features, n_class, bias=False)

    def forward(self, x):
        img, clin_var = x
        img_feat = self.cnn(img)         # 3D CNN -> (batch, 128, ...)
        clin_feat = self.ehr(clin_var)   # clinical -> (batch, 64)

        fused_feat = self.fusion(img_feat, clin_feat)  # (batch, 128+64+64)
        x_emb = self.fc_emb(fused_feat)               # final embedding (batch, 64*dense_factor)
        x_emb = self.final_layer1(x_emb)               # compress to 16
        y = torch.cat([x_emb, clin_var], dim=1)        # concatenate raw clinical
        out = self.final_layer(y)                      # (batch, n_class)

        return x_emb, out  # embedding and logits


if __name__ == '__main__':
    # Quick test
    model = Build_model(16, n_depth=3)
    xi = torch.randn(size=(2, 1, 64, 64, 64))  # dummy image
    xc = torch.randn(size=(2, 16))              # dummy clinical
    model([xi, xc])