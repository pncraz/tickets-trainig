from __future__ import annotations

import torch
import torch.nn as nn


class HybridTinyModel(nn.Module):
    def __init__(
        self,
        dense_size: int,
        embedding_vocab_size: int,
        embedding_dim: int,
        hidden_size: int,
        label_sizes: dict[str, int],
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(embedding_vocab_size, embedding_dim, padding_idx=0)
        self.base = nn.Sequential(
            nn.Linear(dense_size + embedding_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
        )

        shared_size = hidden_size // 2
        self.department = nn.Linear(shared_size, label_sizes["department"])
        self.sentiment = nn.Linear(shared_size, label_sizes["sentiment"])
        self.lead_intent = nn.Linear(shared_size, label_sizes["lead_intent"])
        self.churn_risk = nn.Linear(shared_size, 1)
        self.intent = nn.Linear(shared_size, label_sizes["intent"])

    def forward(
        self,
        dense: torch.Tensor,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        embeddings = self.embedding(token_ids)
        mask = attention_mask.unsqueeze(-1)
        summed = (embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts

        shared = self.base(torch.cat([dense, pooled], dim=1))
        return {
            "department": self.department(shared),
            "sentiment": self.sentiment(shared),
            "lead_intent": self.lead_intent(shared),
            "churn_risk": self.churn_risk(shared).squeeze(-1),
            "intent": self.intent(shared),
        }
