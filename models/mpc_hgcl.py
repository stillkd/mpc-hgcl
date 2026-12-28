import torch
import torch.nn as nn
import torch.nn.functional as F

from .consensus_encoder import ConsensusEncoder
from .contrast import Contrast
from .mp_encoder import MetaPathEncoder
from .sc_encoder import SchemaEncoder


class MPCHGCL(nn.Module):
    """Meta-path anchor with schema and multi-hop consensus alignment."""

    def __init__(
        self,
        hidden_dim,
        feats_dim_list,
        feat_drop,
        attn_drop,
        P,
        sample_rate,
        nei_num,
        tau,
        lam,
        t_hops,
        t_pe_dim,
        t_n_layers,
        t_n_heads,
        t_dropout,
        t_attention_dropout,
        gamma=0.01,
        variant="full",
    ):
        super(MPCHGCL, self).__init__()
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.variant = variant
        self.fc_list = nn.ModuleList(
            [
                nn.Linear(feats_dim, hidden_dim, bias=True)
                for feats_dim in feats_dim_list
            ]
        )
        for fc in self.fc_list:
            nn.init.xavier_normal_(fc.weight, gain=1.414)

        if feat_drop > 0:
            self.feat_drop = nn.Dropout(feat_drop)
        else:
            self.feat_drop = lambda x: x

        self.mp = MetaPathEncoder(P, hidden_dim, attn_drop)
        self.sc = SchemaEncoder(hidden_dim, sample_rate, nei_num, attn_drop)
        self.contrast = Contrast(hidden_dim, tau, lam)

        self.meta_graph_transformer = ConsensusEncoder(
            hidden_dim=hidden_dim,
            t_hops=t_hops,
            t_pe_dim=t_pe_dim,
            t_n_layers=t_n_layers,
            t_n_heads=t_n_heads,
            t_dropout=t_dropout,
            t_attention_dropout=t_attention_dropout,
        )

        enc = self.meta_graph_transformer
        if variant == "two_view":
            del self.meta_graph_transformer
        elif variant in {"no_transformer", "weighted_hop_sum"}:
            enc.use_transformer = False
            del enc.transformer_encoder
            if variant == "weighted_hop_sum":
                enc.global_hop_logits = nn.Parameter(torch.zeros(enc.num_tokens))
                enc.hop_bias.requires_grad_(False)
        elif variant == "zero_hop_bias":
            nn.init.zeros_(enc.hop_bias)
        elif variant == "no_hop_attention":
            enc.use_hop_attention = False
            enc.hop_bias.requires_grad_(False)
        elif variant == "no_hop_position":
            enc.use_hop_position = False
            enc.pe_embedding.requires_grad_(False)
            if enc.pe_proj is not None:
                enc.pe_proj.requires_grad_(False)
        elif variant == "no_hop_residual":
            enc.use_hop_residual = False
            enc.res_alpha.requires_grad_(False)
        elif variant in {"path_mean", "path_attention"}:
            enc.path_fusion = variant.split("_")[1]

    def forward(self, feats, pos, mps, graphs, neighbors):
        h = [F.elu(self.feat_drop(fc(x))) for fc, x in zip(self.fc_list, feats)]
        mp = self.mp(h[0], mps)
        ns = self.sc(h, neighbors)
        if self.variant == "two_view":
            return self.contrast(mp, ns, pos)
        mh = self.meta_graph_transformer(h[0], graphs)
        if self.variant == "joint_pool":
            return self.joint_pool(mp, ns, mh, pos.to_dense())
        schema_loss = self.contrast(mp, ns, pos)
        consensus_loss = self.contrast(mp, mh, pos)
        if self.variant == "all_pairs":
            return (schema_loss + consensus_loss + self.contrast(ns, mh, pos)) / 3
        if self.variant == "no_ns_loss":
            return consensus_loss
        if self.variant == "no_mh_loss":
            return schema_loss
        return schema_loss + self.gamma * consensus_loss

    def joint_pool(self, mp, ns, mh, mask):
        """Pool the other two views for each of the three anchors."""
        a, b, c = map(self.contrast.proj, (mp, ns, mh))
        ab, ac, bc = (
            self.contrast.sim(a, b),
            self.contrast.sim(a, c),
            self.contrast.sim(b, c),
        )

        def pooled(x, y):
            num = (x * mask).sum(-1) + (y * mask).sum(-1)
            den = x.sum(-1) + y.sum(-1) + 1e-8
            return -torch.log((num / den).clamp_min(1e-12)).mean()

        return (pooled(ab, ac) + pooled(ab.t(), bc) + pooled(ac.t(), bc.t())) / 3

    @torch.no_grad()
    def get_embeds(self, feats, mps):
        """Return the unprojected meta-path representation for evaluation."""
        return self.mp(F.elu(self.fc_list[0](feats[0])), mps)
