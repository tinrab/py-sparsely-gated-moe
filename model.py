import torch
import torch.nn as nn
import torch.nn.functional as F
import random


class Expert(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.model(x)


class SparselyGatedMoE(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        n_experts,
        k,  # Number of experts to select
        expert_hidden_dim,
        w_importance=0.01,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_experts = n_experts
        self.k = k
        self.w_importance = w_importance

        # A list of expert networks.
        self.experts = nn.ModuleList(
            [Expert(input_dim, output_dim, expert_hidden_dim) for _ in range(n_experts)]
        )

        # Gating network weights.
        self.w_g = nn.Parameter(torch.randn(input_dim, n_experts))
        self.w_noise = nn.Parameter(torch.randn(input_dim, n_experts))

    def _noisy_top_k_gating(self, x):
        """
        Implements the noisy top-k gating mechanism from the paper.
        It calculates which experts to use and their weights.
        """
        # H(x)_i = (x . W_g)_i + StandardNormal() * Softplus((x . W_noise)_i)
        logits = x @ self.w_g
        noise = torch.randn_like(logits, device=x.device)
        noise_scale = F.softplus(x @ self.w_noise)
        noisy_logits = logits + (noise * noise_scale)

        # Select the top k experts.
        _top_k_logits, top_k_indices = torch.topk(noisy_logits, self.k, dim=1)

        # Create a sparse mask to zero out non-selected experts.
        mask = torch.zeros_like(noisy_logits, device=x.device).scatter_(
            1, top_k_indices, 1
        )

        # Apply softmax to get the final gate scores.
        gating_logits = noisy_logits.where(
            mask.bool(), torch.tensor(float("-inf"), device=x.device)
        )
        gate_scores = F.softmax(gating_logits, dim=1)

        # Importance loss: encourages balanced expert usage
        importance_per_expert = torch.sum(gate_scores, dim=0)
        # Using a stable version of coefficient of variation squared (CV^2)
        mean_importance = importance_per_expert.mean()
        var_importance = importance_per_expert.var()
        l_importance = self.w_importance * (
            var_importance / (mean_importance**2 + 1e-8)
        )

        return gate_scores, top_k_indices, l_importance

    def forward(self, x):
        batch_size, _ = x.shape

        gate_scores, top_k_indices, l_importance = self._noisy_top_k_gating(x)
        flat_top_k_indices = top_k_indices.flatten()
        flat_gate_scores = gate_scores.gather(1, top_k_indices).flatten()

        # Create a batch index to map outputs back to their original position.
        batch_idx = (
            torch.arange(batch_size, device=x.device).unsqueeze(1).repeat(1, self.k)
        ).flatten()

        # Replicate input for each of the k experts it's routed to.
        flat_x = x[batch_idx]

        # Initialize the final output tensor.
        final_output = torch.zeros(batch_size, self.output_dim, device=x.device)

        # Loop over experts (more efficient than looping over batch).
        for i, expert in enumerate(self.experts):
            # Find which inputs in the flattened batch are for this expert.
            expert_mask = flat_top_k_indices == i
            # This only triggers the expert if there are any inputs for it.
            if expert_mask.any():
                expert_inputs = flat_x[expert_mask]
                original_batch_indices = batch_idx[expert_mask]
                current_gate_scores = flat_gate_scores[expert_mask]

                # Compute expert output.
                expert_outputs = expert(expert_inputs)

                # Weight outputs by their gate scores.
                weighted_outputs = expert_outputs * current_gate_scores.unsqueeze(1)

                # Add the weighted outputs to the final result.
                final_output.index_add_(0, original_batch_indices, weighted_outputs)

        return final_output, l_importance


class Encoder(nn.Module):
    def __init__(
        self, input_dim, embed_dim, hidden_dim, n_experts, k, expert_hidden_dim
    ):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, embed_dim)
        self.lstm1 = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.moe = SparselyGatedMoE(
            hidden_dim, hidden_dim, n_experts, k, expert_hidden_dim
        )
        self.lstm2 = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, src):
        embedded = self.embedding(src)
        lstm1_out, (h1, c1) = self.lstm1(embedded)

        # Reshape for MoE layer (apply to each time step).
        batch_size, seq_len, _ = lstm1_out.shape
        lstm1_out_reshaped = lstm1_out.reshape(-1, lstm1_out.size(2))
        moe_out, l_importance_enc = self.moe(lstm1_out_reshaped)
        moe_out = moe_out.reshape(batch_size, seq_len, moe_out.size(1))

        _, (h2, c2) = self.lstm2(moe_out, (h1, c1))
        return h2, c2, l_importance_enc


class Decoder(nn.Module):
    def __init__(
        self, output_dim, embed_dim, hidden_dim, n_experts, k, expert_hidden_dim
    ):
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, embed_dim)
        self.lstm1 = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.moe = SparselyGatedMoE(
            hidden_dim, hidden_dim, n_experts, k, expert_hidden_dim
        )
        self.lstm2 = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, input, hidden, cell):
        input = input.unsqueeze(1)
        embedded = self.embedding(input)

        lstm1_out, (h1, c1) = self.lstm1(embedded, (hidden, cell))
        moe_out, l_importance_dec = self.moe(lstm1_out.squeeze(1))
        lstm2_out, (h2, c2) = self.lstm2(moe_out.unsqueeze(1), (h1, c1))

        prediction = self.fc_out(lstm2_out.squeeze(1))
        return prediction, h2, c2, l_importance_dec


class Seq2SeqMoE(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size = trg.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim

        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        total_l_importance = 0.0

        hidden, cell, l_importance_enc = self.encoder(src)
        total_l_importance += l_importance_enc

        input = trg[:, 0]
        for t in range(1, trg_len):
            output, hidden, cell, l_importance_dec = self.decoder(input, hidden, cell)
            outputs[:, t] = output
            total_l_importance += l_importance_dec

            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input = trg[:, t] if teacher_force else top1

        # Average the importance loss over all steps.
        avg_l_importance = total_l_importance / trg_len

        return outputs, avg_l_importance
