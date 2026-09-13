"""
model.py
BABEL Pose-Evidence QA — 模型框架
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

N_JOINTS   = 22
JOINT_DIM  = 3
MAX_FRAMES = 150

# 答案类别数（固定的几类）
N_YES_NO    = 2       # Yes / No
N_DIRECTION = 2       # upward / downward
N_BODYPART  = 6       # head/torso/left_arm/right_arm/left_leg/right_leg


# ===========================================================================
# 1. 运动编码器：Transformer over time
# ===========================================================================

class MotionTransformerEncoder(nn.Module):
    """
    输入  : joints (B, T, 22, 3)，mask (B, T) bool（True=真实帧）
    输出  : feat   (B, D)                   — 池化后的全局运动表征
            attn_w (B, n_heads, T, T) 或 None — 最后一层的时间注意力权重
                                               （调用 encode_with_attn 时返回）
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
        max_frames: int = MAX_FRAMES,
    ):
        super().__init__()
        self.d_model = d_model

        # 关节坐标 → token embedding
        self.input_proj = nn.Linear(N_JOINTS * JOINT_DIM, d_model)

        # 可学习位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, max_frames, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Transformer（Pre-LN 更稳定）
        enc_layer = nn.TransformerEncoderLayer(
            d_model      = d_model,
            nhead        = n_heads,
            dim_feedforward = d_model * 4,
            dropout      = dropout,
            batch_first  = True,
            norm_first   = True,     # Pre-LN
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        joints: torch.Tensor,                  # (B, T, 22, 3)
        mask: Optional[torch.Tensor] = None,   # (B, T) True=real
    ) -> torch.Tensor:                         # (B, D)
        _, feat = self.encode_seq(joints, mask)
        return feat

    def encode_seq(
        self,
        joints: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:    # (seq (B,T,D), feat (B,D))
        B, T, V, C = joints.shape
        x = joints.reshape(B, T, V * C)        # (B, T, 66)
        x = self.input_proj(x)                 # (B, T, D)
        x = x + self.pos_embed[:, :T, :]

        key_pad = (~mask) if mask is not None else None   # True=padding
        x = self.transformer(x, src_key_padding_mask=key_pad)
        x = self.norm(x)

        if mask is not None:
            m = mask.float().unsqueeze(-1)     # (B, T, 1)
            feat = (x * m).sum(1) / m.sum(1).clamp(min=1e-8)
        else:
            feat = x.mean(1)
        return x, feat                         # (B,T,D), (B,D)


# ===========================================================================
# 1b. 基线运动编码器：BiGRU
# ===========================================================================

class GRUMotionEncoder(nn.Module):
    """
    BiGRU 基线：直接对 flatten 后的关节坐标序列做双向 GRU。
    输入  : joints (B, T, 22, 3), mask (B, T)
    输出  : feat (B, D)
    """

    def __init__(self, d_model: int = 256, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Linear(N_JOINTS * JOINT_DIM, d_model)
        self.gru = nn.GRU(
            d_model, d_model // 2,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        joints: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _, feat = self.encode_seq(joints, mask)
        return feat

    def encode_seq(
        self,
        joints: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, V, C = joints.shape
        x = joints.reshape(B, T, V * C)                    # (B, T, 66)
        x = self.input_proj(x)                              # (B, T, D)
        out, _ = self.gru(x)                                # (B, T, D)
        out = self.norm(out)
        if mask is not None:
            m = mask.float().unsqueeze(-1)
            feat = (out * m).sum(1) / m.sum(1).clamp(min=1e-8)
        else:
            feat = out.mean(1)
        return out, feat                                    # (B,T,D), (B,D)


# ===========================================================================
# 1c. 基线运动编码器：ST-GCN
# ===========================================================================

class STGCNMotionEncoder(nn.Module):
    """
    简化的 ST-GCN 基线：空间图卷积 + 时间卷积，替代 Transformer。
    输入  : joints (B, T, V, 3) where V=22
    输出  : feat (B, D)
    """

    def __init__(self, d_model: int = 256, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model

        # SMPL 22 关节邻接矩阵（无向边，含自环）
        A = self._build_adj()
        self.register_buffer("A", A)                        # (V, V)

        # 三层 ST-GCN block：每层 (spatial GCN + temporal conv + ReLU)
        in_chs  = [JOINT_DIM, 64, 128]
        out_chs = [64, 128, d_model]
        self.blocks = nn.ModuleList()
        for cin, cout in zip(in_chs, out_chs):
            self.blocks.append(_STGCNBlock(cin, cout, dropout))

        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    @staticmethod
    def _build_adj() -> torch.Tensor:
        """SMPL 22 关节骨架邻接矩阵（归一化）。"""
        edges = [
            (0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),
            (7,10),(8,11),(9,12),(9,13),(9,14),(12,15),(13,16),(14,17),
            (16,18),(17,19),(18,20),(19,21),
        ]
        A = torch.eye(22)
        for i, j in edges:
            A[i, j] = A[j, i] = 1.0
        D_inv_sqrt = torch.diag(1.0 / torch.sqrt(A.sum(1)))
        return D_inv_sqrt @ A @ D_inv_sqrt                     # (22, 22)

    def forward(
        self,
        joints: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _, feat = self.encode_seq(joints, mask)
        return feat

    def encode_seq(
        self,
        joints: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, V, C = joints.shape
        x = joints.permute(0, 3, 1, 2)                        # (B, C, T, V)
        for blk in self.blocks:
            x = blk(x, self.A)                                 # (B, C_out, T, V)
        x = x.mean(-1)                                         # (B, D, T)
        x = x.permute(0, 2, 1)                                 # (B, T, D)
        x = self.out_proj(x)
        x = self.norm(x)
        if mask is not None:
            m = mask.float().unsqueeze(-1)
            feat = (x * m).sum(1) / m.sum(1).clamp(min=1e-8)
        else:
            feat = x.mean(1)
        return x, feat                                         # (B,T,D), (B,D)


class _STGCNBlock(nn.Module):
    """单层 ST-GCN block：空间 GCN + 时间 1D conv + ReLU + Dropout。"""

    def __init__(self, in_ch: int, out_ch: int, dropout: float):
        super().__init__()
        self.spatial_conv = nn.Conv1d(in_ch * 22, out_ch * 22, 1, groups=22)
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, (5, 1), padding=(2, 0)),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        B, C, T, V = x.shape
        # 空间 GCN：聚合邻居节点
        x = torch.einsum("bctv,vu->bctv", x, A)                # A @ X^T for each (b,c,t)
        # 用分组 conv 实现 per-joint 的线性变换
        x = x.reshape(B, C * V, T)
        x = self.spatial_conv(x)                                # (B, out*V, T)
        x = x.reshape(B, -1, T, V)                              # (B, out, T, V)
        # 时间卷积
        x = self.temporal_conv(x)                               # (B, out, T, V)
        return x


# ===========================================================================
# 2. 问题编码器：BERT + 投影（无 BERT 退化到 BiLSTM）
# ===========================================================================

class QuestionEncoder(nn.Module):
    """
    问题字符串列表 → (B, D) 向量。
    优先使用 BERT（bert-base-uncased），找不到 transformers 时退化到 BiLSTM。
    """

    def __init__(self, d_out: int = 256, max_length: int = 64):
        super().__init__()
        self.d_out = d_out
        self.max_length = max_length
        self.use_bert = False

        try:
            from transformers import BertModel, BertTokenizerFast
            self.tokenizer = BertTokenizerFast.from_pretrained(
                "bert-base-uncased", local_files_only=True)
            self.bert = BertModel.from_pretrained(
                "bert-base-uncased", local_files_only=True)
            self.proj      = nn.Linear(768, d_out)
            self.use_bert  = True
            print("  QuestionEncoder: BERT (bert-base-uncased)")
        except Exception as e:
            import traceback
            print(f"  [DEBUG] BERT 加载失败，实际错误：")
            traceback.print_exc()
            print("  QuestionEncoder: BERT 不可用，使用 BiLSTM 替代。")
            print("  建议: pip install transformers  以启用 BERT。")
            self._build_bilstm(d_out)

    def _build_bilstm(self, d_out: int):
        """BiLSTM 退化版本（字符 n-gram 特征）。"""
        self.vocab: Optional[Dict[str, int]] = None   # 延迟构建
        self.embed  = nn.Embedding(1000, 64, padding_idx=0)
        self.lstm   = nn.LSTM(64, d_out // 2, batch_first=True, bidirectional=True)
        self.proj   = nn.Linear(d_out, d_out)

    def build_vocab(self, questions: List[str]):
        """BiLSTM 模式下：从问题列表构建词表（调用 train 前执行一次）。"""
        if self.use_bert:
            return
        words: set = set()
        for q in questions:
            words.update(q.lower().split())
        self.vocab = {"<PAD>": 0, "<UNK>": 1}
        for w in sorted(words):
            self.vocab[w] = len(self.vocab)
        # 重建 embed 层以匹配词表大小
        old = self.embed
        self.embed = nn.Embedding(
            len(self.vocab), 64, padding_idx=0).to(old.weight.device)

    def _tokenize_simple(self, questions: List[str], device) -> torch.Tensor:
        """BiLSTM 模式下的简单分词。"""
        max_len = 0
        seqs = []
        for q in questions:
            ids = [self.vocab.get(w, 1) for w in q.lower().split()]
            seqs.append(ids)
            max_len = max(max_len, len(ids))
        padded = torch.zeros(len(questions), max_len, dtype=torch.long, device=device)
        for i, ids in enumerate(seqs):
            padded[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        return padded

    def forward(self, questions: List[str], device=None) -> torch.Tensor:
        if device is None:
            device = next(self.parameters()).device

        if self.use_bert:
            enc = self.tokenizer(
                questions,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(device)
            with torch.set_grad_enabled(self.training):
                out = self.bert(**enc)
            cls = out.last_hidden_state[:, 0, :]   # CLS token (B, 768)
            return self.proj(cls)                   # (B, D)
        else:
            if self.vocab is None:
                raise RuntimeError("BiLSTM 模式下请先调用 build_vocab(questions)。")
            ids = self._tokenize_simple(questions, device)
            emb = self.embed(ids)
            _, (h, _) = self.lstm(emb)
            h = torch.cat([h[0], h[1]], dim=-1)    # (B, D)
            return self.proj(h)


# ===========================================================================
# 3. 跨模态注意力：问题 attend to 运动序列
# ===========================================================================

class CrossAttentionFusion(nn.Module):
    """
    问题向量（B, D）作为 Query，attend to 运动序列（B, T, D）。
    输出：融合后的表征（B, 2D）= [attended_motion | question]。
    注意力权重可用于 temporal localization 评测。
    """

    def __init__(self, d_model: int = 256, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True)
        self.norm_q  = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

    def forward(
        self,
        q_feat:     torch.Tensor,                  # (B, D) 问题
        motion_seq: torch.Tensor,                  # (B, T, D) 运动序列
        motion_mask: Optional[torch.Tensor] = None, # (B, T) True=real
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q   = self.norm_q(q_feat).unsqueeze(1)     # (B, 1, D)
        kv  = self.norm_kv(motion_seq)             # (B, T, D)

        key_pad = (~motion_mask) if motion_mask is not None else None

        attended, attn_w = self.attn(
            q, kv, kv,
            key_padding_mask=key_pad,
            need_weights=True,
            average_attn_weights=True,
        )
        attended = attended.squeeze(1)             # (B, D)
        # attn_w: (B, 1, T) → (B, T)
        if attn_w is not None:
            attn_w = attn_w.squeeze(1)

        fused = torch.cat([q_feat, attended], dim=-1)  # (B, 2D)
        return fused, attn_w


# ===========================================================================
# 4. 完整模型：PoseEvidenceQAModel
# ===========================================================================

class PoseEvidenceQAModel(nn.Module):
    """
    输入：
      joints   (B, T, 22, 3)
      mask     (B, T)
      questions List[str]  长度 = B
    输出：
      logits   (B, 2)  Yes/No  → 交叉熵损失
      attn_w   (B, T)  跨模态注意力权重（供 temporal localization 评测）
    """

    def __init__(
        self,
        d_model:      int = 256,
        n_motion_layers: int = 4,
        n_heads:      int = 4,
        dropout:      float = 0.1,
        backbone:     str = "transformer",  # "transformer" | "bigru" | "stgcn"
    ):
        super().__init__()
        self.backbone = backbone
        if backbone == "bigru":
            self.motion_enc = GRUMotionEncoder(d_model, n_layers=n_motion_layers, dropout=dropout)
        elif backbone == "stgcn":
            self.motion_enc = STGCNMotionEncoder(d_model, dropout=dropout)
        else:
            self.motion_enc = MotionTransformerEncoder(
                d_model, n_heads, n_motion_layers, dropout)
        self.question_enc = QuestionEncoder(d_out=d_model)

        # 运动序列保留，供跨模态注意力使用（同时保留 feat 供池化）
        self._motion_seq: Optional[torch.Tensor] = None   # 供外部 hook

        self.cross_attn = CrossAttentionFusion(d_model, n_heads, dropout)

        # 答案分类头（yes_no 为主；其余类型共享同一 yes_no 头）
        self.head_yesno = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, N_YES_NO),
        )

    def _encode_motion_seq(
        self,
        joints: torch.Tensor,
        mask:   Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (seq (B,T,D), feat (B,D))。"""
        return self.motion_enc.encode_seq(joints, mask)

    def forward(
        self,
        joints:    torch.Tensor,
        questions: List[str],
        mask:      Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        device = joints.device

        motion_seq, _    = self._encode_motion_seq(joints, mask)
        q_feat           = self.question_enc(questions, device)
        fused, attn_w    = self.cross_attn(q_feat, motion_seq, mask)
        logits           = self.head_yesno(fused)      # (B, 2)
        return logits, attn_w


# ===========================================================================
# 5. 偏置基线模型
# ===========================================================================

class QuestionOnlyBaseline(PoseEvidenceQAModel):
    """消融：把骨架全部置零，只保留问题信息。"""
    def forward(self, joints, questions, mask=None):
        return super().forward(torch.zeros_like(joints), questions, mask)


class PoseOnlyBaseline(PoseEvidenceQAModel):
    """消融：用空字符串替换问题，只保留骨架信息。"""
    def forward(self, joints, questions, mask=None):
        blank = [""] * len(questions)
        return super().forward(joints, blank, mask)


# ===========================================================================
# 参数量统计工具
# ===========================================================================

def count_params(model: nn.Module) -> Tuple[int, int]:
    """返回 (总参数量, 可训练参数量)。"""
    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ===========================================================================
# 自检
# ===========================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("PoseEvidenceQAModel 自检")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")  # 临时强制 CPU，避免 sm_120 兼容问题
    print(f"  device: {device}")

    B, T = 4, MAX_FRAMES
    joints = torch.randn(B, T, N_JOINTS, JOINT_DIM).to(device)
    # 前 80 帧是真实帧，后 70 帧是填充
    mask   = torch.zeros(B, T, dtype=torch.bool).to(device)
    mask[:, :80] = True
    questions = [
        "Is the person walking?",
        "Does the person's right hand move toward the head?",
        "Which body part is mainly involved in the action?",
        "If the right arm motion is removed, would the action still be recognizable?",
    ]

    model = PoseEvidenceQAModel(d_model=256, n_motion_layers=4).to(device)
    total, trainable = count_params(model)
    print(f"  总参数: {total/1e6:.1f}M  可训练: {trainable/1e6:.1f}M")

    model.eval()
    with torch.no_grad():
        logits, attn_w = model(joints, questions, mask)

    print(f"  logits shape : {logits.shape}   (期望 ({B}, 2))")
    print(f"  attn_w shape : {attn_w.shape}   (期望 ({B}, {T}))")
    print(f"  probs        : {F.softmax(logits, dim=-1).cpu().round(decimals=3).tolist()}")
    print(f"  attn 归一化  : {attn_w.sum(-1).cpu().round(decimals=3).tolist()}")

    print("\n  Baseline 模型检查：")
    q_only  = QuestionOnlyBaseline(d_model=256, n_motion_layers=4).to(device)
    p_only  = PoseOnlyBaseline(d_model=256, n_motion_layers=4).to(device)
    q_only.load_state_dict(model.state_dict())
    p_only.load_state_dict(model.state_dict())
    with torch.no_grad():
        lq, _ = q_only(joints, questions, mask)
        lp, _ = p_only(joints, questions, mask)
    print(f"  question-only logits[0]: {lq[0].cpu().tolist()}")
    print(f"  pose-only     logits[0]: {lp[0].cpu().tolist()}")
    # 共享权重时 question-only 和 pose-only 的 logits 不应相同
    assert not torch.allclose(lq, lp), "基线输出相同，请检查"
    print("  基线输出不同：OK")

    print("\n自检完成。")
