"""
Persona-to-Prosody Adapter

This module implements the P2P Adapter that bridges the gap between
LLM semantic understanding (emotion embeddings) and TTS acoustic generation
(prosody control features).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple
import math


@dataclass
class ProsodyFeatures:
    """韵律特征输出"""
    pitch_contour: torch.Tensor      # (batch, seq_len) 音高曲线
    duration_scale: torch.Tensor     # (batch, seq_len) 时长缩放
    energy_envelope: torch.Tensor    # (batch, seq_len) 能量包络
    pause_mask: torch.Tensor         # (batch, seq_len) 停顿位置
    style_embedding: torch.Tensor    # (batch, style_dim) 风格嵌入
    
    def to_dict(self):
        return {
            "pitch_contour": self.pitch_contour,
            "duration_scale": self.duration_scale,
            "energy_envelope": self.energy_envelope,
            "pause_mask": self.pause_mask,
            "style_embedding": self.style_embedding,
        }


class PositionalEncoding(nn.Module):
    """位置编码"""
    
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        return x + self.pe[:, :x.size(1)]


class CrossAttentionLayer(nn.Module):
    """Cross-Attention 层"""
    
    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
    
    def forward(
        self,
        query: torch.Tensor,    # (batch, seq_len, d_model)
        key_value: torch.Tensor,  # (batch, 1, d_model) or (batch, context_len, d_model)
    ) -> torch.Tensor:
        # Cross attention
        attn_out, _ = self.cross_attn(query, key_value, key_value)
        query = self.norm1(query + attn_out)
        
        # FFN
        ffn_out = self.ffn(query)
        output = self.norm2(query + ffn_out)
        
        return output


class P2PAdapter(nn.Module):
    """
    Persona-to-Prosody Adapter
    
    将 LLM 输出的情感嵌入转换为 TTS 可用的韵律控制特征
    """
    
    def __init__(
        self,
        llm_dim: int = 4096,        # LLM hidden dimension (Qwen2.5-14B)
        tts_dim: int = 256,          # TTS style embedding dimension
        hidden_dim: int = 512,       # Adapter hidden dimension
        num_heads: int = 8,          # Cross-attention heads
        num_layers: int = 2,         # Number of transformer layers
        max_seq_len: int = 256,      # Maximum sequence length
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.llm_dim = llm_dim
        self.tts_dim = tts_dim
        self.hidden_dim = hidden_dim
        
        # LLM embedding projection
        self.llm_projection = nn.Sequential(
            nn.Linear(llm_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        
        # Text encoding projection (if text features are provided separately)
        self.text_projection = nn.Linear(256, hidden_dim)  # Adjust based on TTS text encoder dim
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(hidden_dim, max_seq_len)
        
        # Cross-attention layers
        self.cross_attn_layers = nn.ModuleList([
            CrossAttentionLayer(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Prosody prediction heads
        self.pitch_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        self.duration_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),  # 确保正值
        )
        
        self.energy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )
        
        self.pause_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),  # 0-1 概率
        )
        
        # Style embedding output
        self.style_projection = nn.Sequential(
            nn.Linear(hidden_dim, tts_dim),
            nn.LayerNorm(tts_dim),
        )
    
    def forward(
        self,
        emotion_embedding: torch.Tensor,   # (batch, llm_dim) from LLM
        text_features: Optional[torch.Tensor] = None,  # (batch, seq_len, text_dim) optional
        seq_len: int = 1,  # Output sequence length if text_features not provided
    ) -> ProsodyFeatures:
        """
        将情感嵌入转换为韵律特征
        
        Args:
            emotion_embedding: LLM 输出的情感嵌入 (batch, llm_dim)
            text_features: 文本特征序列 (batch, seq_len, text_dim), 可选
            seq_len: 如果没有 text_features，输出序列长度
            
        Returns:
            ProsodyFeatures: 韵律控制特征
        """
        batch_size = emotion_embedding.size(0)
        
        # Project LLM embedding
        emotion_hidden = self.llm_projection(emotion_embedding)  # (batch, hidden_dim)
        emotion_hidden = emotion_hidden.unsqueeze(1)  # (batch, 1, hidden_dim)
        
        # Prepare query: either from text features or learned embeddings
        if text_features is not None:
            query = self.text_projection(text_features)  # (batch, seq_len, hidden_dim)
        else:
            # Use learnable embeddings for sequence
            query = emotion_hidden.expand(-1, seq_len, -1)  # (batch, seq_len, hidden_dim)
        
        # Add positional encoding
        query = self.pos_encoding(query)
        
        # Apply cross-attention layers
        hidden = query
        for layer in self.cross_attn_layers:
            hidden = layer(hidden, emotion_hidden)
        
        # Predict prosody features
        pitch = self.pitch_head(hidden).squeeze(-1)       # (batch, seq_len)
        duration = self.duration_head(hidden).squeeze(-1)  # (batch, seq_len)
        energy = self.energy_head(hidden).squeeze(-1)      # (batch, seq_len)
        pause = self.pause_head(hidden).squeeze(-1)        # (batch, seq_len)
        
        # Global style embedding (pooled)
        style = self.style_projection(hidden.mean(dim=1))  # (batch, tts_dim)
        
        return ProsodyFeatures(
            pitch_contour=pitch,
            duration_scale=duration,
            energy_envelope=energy,
            pause_mask=pause,
            style_embedding=style,
        )
    
    def compute_contrastive_loss(
        self,
        llm_embeddings: torch.Tensor,    # (batch, llm_dim)
        tts_embeddings: torch.Tensor,    # (batch, tts_dim)
        temperature: float = 0.07,
    ) -> torch.Tensor:
        """
        计算对比学习损失，对齐 LLM 和 TTS 嵌入空间
        
        使用 InfoNCE loss 将相同样本的 LLM 和 TTS 嵌入拉近
        """
        # Project to same dimension
        llm_proj = self.llm_projection(llm_embeddings)[:, :self.tts_dim]  # (batch, tts_dim)
        
        # Normalize
        llm_proj = F.normalize(llm_proj, dim=-1)
        tts_embeddings = F.normalize(tts_embeddings, dim=-1)
        
        # Compute similarity matrix
        logits = torch.matmul(llm_proj, tts_embeddings.T) / temperature  # (batch, batch)
        
        # Labels: diagonal elements are positive pairs
        labels = torch.arange(logits.size(0), device=logits.device)
        
        # InfoNCE loss (symmetric)
        loss_llm = F.cross_entropy(logits, labels)
        loss_tts = F.cross_entropy(logits.T, labels)
        
        return (loss_llm + loss_tts) / 2
    
    def vad_to_prosody(self, vad: torch.Tensor) -> torch.Tensor:
        """
        将 VAD (Valence-Arousal-Dominance) 向量转换为韵律参数
        
        简化版映射，用于测试
        
        Args:
            vad: (batch, 3) VAD 向量
            
        Returns:
            torch.Tensor: (batch, 4) [pitch_shift, speed_scale, energy_scale, pause_prob]
        """
        valence, arousal, dominance = vad[:, 0], vad[:, 1], vad[:, 2]
        
        # 简单线性映射
        pitch_shift = 1.0 + 0.1 * valence + 0.1 * arousal
        speed_scale = 1.0 + 0.15 * arousal - 0.1 * (1 - dominance)
        energy_scale = 1.0 + 0.2 * arousal + 0.1 * dominance
        pause_prob = 0.3 - 0.1 * arousal + 0.1 * (1 - valence.abs())
        
        return torch.stack([pitch_shift, speed_scale, energy_scale, pause_prob], dim=-1)


# Test
if __name__ == "__main__":
    # 测试 P2P Adapter
    adapter = P2PAdapter()
    print(f"P2P Adapter parameters: {sum(p.numel() for p in adapter.parameters()) / 1e6:.2f}M")
    
    # 模拟输入
    batch_size = 4
    emotion_emb = torch.randn(batch_size, 4096)
    
    # Forward pass
    prosody = adapter(emotion_emb, seq_len=32)
    
    print(f"Pitch contour shape: {prosody.pitch_contour.shape}")
    print(f"Duration scale shape: {prosody.duration_scale.shape}")
    print(f"Style embedding shape: {prosody.style_embedding.shape}")
