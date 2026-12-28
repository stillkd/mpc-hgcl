import torch
import torch.nn as nn
import torch.nn.functional as F


class ConsensusEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim,
        t_hops,
        t_pe_dim,
        t_n_layers,
        t_n_heads,
        t_dropout,
        t_attention_dropout,
    ):
        """Encode an ordered sequence of hop representations for each target node."""
        super(ConsensusEncoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.t_hops = t_hops
        self.num_tokens = t_hops + 1
        self.use_transformer = True
        self.use_hop_attention = True
        self.use_hop_position = True
        self.use_hop_residual = True
        self.path_fusion = "single"
        self.capture_hops = False
        self.hop_records = []

        # 1. Token projection
        self.token_proj = nn.Linear(hidden_dim, hidden_dim)

        # 2. Positional embedding
        self.pe_embedding = nn.Embedding(self.num_tokens, t_pe_dim)
        nn.init.xavier_normal_(self.pe_embedding.weight)

        if t_pe_dim != hidden_dim:
            self.pe_proj = nn.Linear(t_pe_dim, hidden_dim)
        else:
            self.pe_proj = None

        # 3. Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=t_n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=t_dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=t_n_layers
        )

        # 4. Semantic-level Attention
        self.semantic_fc = nn.Linear(hidden_dim, hidden_dim)
        self.semantic_att = nn.Parameter(
            torch.empty(size=(1, hidden_dim)), requires_grad=True
        )
        nn.init.xavier_normal_(self.semantic_att.data, gain=1.414)
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=0)

        # Keep original semantic dropout behavior
        if t_dropout > 0:
            self.attn_drop = nn.Dropout(t_dropout)
        else:
            self.attn_drop = nn.Identity()

        # Extra attention dropout for token-level hop attention
        if t_attention_dropout > 0:
            self.token_attn_drop = nn.Dropout(t_attention_dropout)
        else:
            self.token_attn_drop = nn.Identity()

        # Mild learnable hop prior: slightly favor lower hops at initialization.
        # Example for t_hops=2: [0.0, -0.1, -0.2]
        hop_bias = torch.linspace(0.0, -0.1 * t_hops, steps=self.num_tokens)
        self.hop_bias = nn.Parameter(hop_bias)

        # Small residual to preserve local semantics after transformer encoding.
        # Clamp in forward so it cannot dominate.
        self.res_alpha = nn.Parameter(torch.tensor(0.10))

    def forward(self, h, meta_paths):
        path_embeds = []
        device = h.device

        if self.use_hop_position:
            pe_indices = torch.arange(
                self.num_tokens, dtype=torch.long, device=device
            ).unsqueeze(0)
            pe_vecs = self.pe_embedding(pe_indices)
            if self.pe_proj is not None:
                pe_vecs = self.pe_proj(pe_vecs)

        for adj in meta_paths:
            # Step 1: multi-hop tokens
            tokens = [h]
            curr_h = h
            for _ in range(self.t_hops):
                curr_h = torch.spmm(adj, curr_h)
                tokens.append(curr_h)

            token_seq = torch.stack(tokens, dim=1)  # [N, K+1, D]

            # Step 2: transformer encoding
            token_seq = self.token_proj(token_seq)
            if self.use_hop_position:
                token_seq = token_seq + pe_vecs
            seq_out = (
                self.transformer_encoder(token_seq)
                if self.use_transformer
                else token_seq
            )

            # Step 3: token-level attention with mild hop prior
            if hasattr(self, "global_hop_logits"):
                attn_weights = self.global_hop_logits.softmax(dim=0).expand(
                    seq_out.shape[:2]
                )
            elif self.use_hop_attention:
                q = seq_out[:, 0, :]  # [N, D]
                attn_scores = torch.matmul(
                    q.unsqueeze(1), seq_out.transpose(1, 2)
                ).squeeze(1)
                attn_scores = attn_scores / (self.hidden_dim**0.5)
                attn_scores = attn_scores + self.hop_bias.unsqueeze(0)
                attn_weights = F.softmax(attn_scores, dim=1)
            else:
                # Keep weight dropout in both conditions to isolate learned weighting.
                attn_weights = seq_out.new_full(
                    seq_out.shape[:2], 1.0 / self.num_tokens
                )
            if self.capture_hops:
                self.hop_records.append(
                    {
                        "mean": attn_weights.detach().mean(0).cpu().tolist(),
                        "std": attn_weights.detach().std(0).cpu().tolist(),
                    }
                )
            attn_weights = self.token_attn_drop(attn_weights)

            z_phi = (attn_weights.unsqueeze(2) * seq_out).sum(dim=1)

            # Small residual from encoded 0-hop token, not raw h.
            if self.use_hop_residual:
                alpha = torch.clamp(self.res_alpha, min=0.0, max=0.3)
                z_phi = (1.0 - alpha) * z_phi + alpha * seq_out[:, 0, :]

            path_embeds.append(z_phi)

        # Step 4: semantic-level attention
        beta = []
        attn_curr = self.attn_drop(self.semantic_att)

        for z in path_embeds:
            sp = self.tanh(self.semantic_fc(z)).mean(dim=0)
            beta.append(attn_curr.matmul(sp.t()))

        beta = torch.cat(beta, dim=-1).view(-1)
        beta = self.softmax(beta)

        z_meta = 0
        for i in range(len(path_embeds)):
            z_meta += path_embeds[i] * beta[i]

        # Keep the semantic branch for path fusion and consistent dropout draws.
        if self.path_fusion == "mean":
            return torch.stack(path_embeds).mean(0)
        if self.path_fusion == "attention":
            return z_meta
        assert len(path_embeds) == 1
        return path_embeds[0]
