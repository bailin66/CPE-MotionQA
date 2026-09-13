"""
phase4_dataloader.py
BABEL Pose-Evidence QA — 阶段 4：PyTorch Dataset / DataLoader（v5 修订）
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from babel_pose_evidence_qa_schema import (
    QASample, QAType, AnswerType, CFRole,
    BODY_PART_TO_JOINTS, sample_from_json,
)
from phase1_fk_qa import forward_kinematics, detect_up_axis
from phase2_qa_and_cf import freeze_to_initial, _part_cols

# ===========================================================================
# 常量
# ===========================================================================
MAX_SEG_FRAMES = 150       # 填充 / 截断目标帧数（~5 s at 30 fps）
N_JOINTS       = 22
JOINT_DIM      = 3         # x, y, z

# 固定答案索引表（仅对这几类 answer_type 返回有效 answer_idx）
YES_NO_IDX:    Dict[str, int] = {"Yes": 0, "No": 1}
DIRECTION_IDX: Dict[str, int] = {"upward": 0, "downward": 1}
BODY_PART_IDX: Dict[str, int] = {
    "head": 0, "torso": 1,
    "left_arm": 2, "right_arm": 3,
    "left_leg": 4, "right_leg": 5,
    # 多部位答案（body_part QA 里 answer = "left_leg and right_leg" 等）
    "left_leg and right_leg":           4,   # 归到第一个
    "right_arm and left_arm":           3,
    "torso and left_leg and right_leg": 1,
}
# v5 新增：temporal 重新设计后的答案映射（"the first half"/"the second half"）
TEMPORAL_HALF_IDX: Dict[str, int] = {"the first half": 0, "the second half": 1}
CF_ROLE_IDX: Dict[str, int] = {"sensitivity": 0, "invariance": 1}


def _temporal_order_flip(sample_id: str) -> bool:
    """
    [DEPRECATED，v5 起不再被调用，仅保留供代码追溯]
    """
    h = int(hashlib.md5(sample_id.encode()).hexdigest(), 16)
    return (h % 2) == 1


def _answer_idx(qa_type: str, answer_type: str, answer: str) -> int:
    """把字符串答案映射到整数索引，不支持的类型返回 -1。"""
    if answer_type == AnswerType.YES_NO.value:
        return YES_NO_IDX.get(answer, -1)
    if answer_type == AnswerType.MOTION_STATE.value:
        return DIRECTION_IDX.get(answer, -1)
    if answer_type == AnswerType.BODY_PART.value:
        return BODY_PART_IDX.get(answer.lower(), -1)
    # motion_attribute：生成器用 MULTIPLE_CHOICE options=[upward, downward]
    if qa_type == QAType.MOTION_ATTRIBUTE.value:
        return DIRECTION_IDX.get(answer, -1)
    if qa_type == QAType.TEMPORAL.value:
        return TEMPORAL_HALF_IDX.get(answer, -1)
    return -1


# ===========================================================================
# Evidence 部位 multi-hot
# 部位顺序与 N_BODYPART=6 及 body_part 头完全一致
# ===========================================================================
EVIDENCE_PARTS: List[str] = [
    "head", "torso", "left_arm", "right_arm", "left_leg", "right_leg"
]
EVIDENCE_PART_IDX: Dict[str, int] = {p: i for i, p in enumerate(EVIDENCE_PARTS)}


def _evidence_multihot(qa) -> Tuple[np.ndarray, bool]:
    """
    从 qa.evidence[].parts 构造 6 维 multi-hot 向量。
    返回 (vec float32 (6,), has_evidence bool)。
    未知部位名忽略；无任何已知部位时 has_evidence=False。
    """
    vec = np.zeros(len(EVIDENCE_PARTS), dtype=np.float32)
    hit = False
    for ev in qa.evidence:
        for p in ev.parts:
            j = EVIDENCE_PART_IDX.get(p)
            if j is not None:
                vec[j] = 1.0
                hit = True
    return vec, hit


# ===========================================================================
# 动作序列加载 + FK（内存缓存）
# ===========================================================================
class _FKCache:
    """按 clip_id 缓存全序列关节坐标 (T, 22, 3)。懒加载，不预计算。"""

    def __init__(self):
        self._cache: Dict[str, Optional[np.ndarray]] = {}

    def get(self, sample: QASample) -> Optional[np.ndarray]:
        cid = sample.clip.clip_id
        if cid not in self._cache:
            self._cache[cid] = self._compute(sample.clip)
        return self._cache[cid]

    @staticmethod
    def _compute(clip) -> Optional[np.ndarray]:
        # Autodl: read precomputed FK cache if available (avoids CPU FK bottleneck)
        cache_path = Path("data") / "fk_cache" / f"{clip.clip_id}.npy"
        if cache_path.exists():
            return np.load(str(cache_path)).astype(np.float64)

        try:
            from path_utils import load_amass_npz
        except ImportError:
            return None

        npz = None
        for candidate in [clip.npz_path]:
            if candidate and Path(candidate).exists():
                npz = np.load(candidate, allow_pickle=True)
                break
        if npz is None:
            return None

        poses = np.asarray(npz["poses"], dtype=np.float64)
        trans = np.asarray(npz["trans"],  dtype=np.float64)
        return forward_kinematics(poses, trans)   # (T, 22, 3)


# ===========================================================================
# 工具：片段提取、归一化、填充
# ===========================================================================
def _extract_and_pad(
    joints_full: np.ndarray,
    frame_range: Tuple[int, int],
    max_frames: int = MAX_SEG_FRAMES,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    提取片段 → hip-center 归一化 → 填充 / 截断到 max_frames。
    返回 (joints_padded: float32 (max_frames,22,3), mask: bool (max_frames,))
    """
    s, e = frame_range
    seg = joints_full[s:e].astype(np.float32)      # (L, 22, 3)
    L   = len(seg)

    # hip-center：每帧减去 pelvis（joint 0）坐标
    seg = seg - seg[:, 0:1, :]

    # 截断
    if L > max_frames:
        seg = seg[:max_frames]
        L   = max_frames

    # 填充
    pad = np.zeros((max_frames, N_JOINTS, JOINT_DIM), dtype=np.float32)
    pad[:L] = seg
    mask = np.zeros(max_frames, dtype=bool)
    mask[:L] = True
    return pad, mask


def _extract_and_pad_dual(
    joints_full: np.ndarray,
    frame_range_a: Tuple[int, int],
    frame_range_b: Tuple[int, int],
    max_frames: int = MAX_SEG_FRAMES,
) -> Tuple[np.ndarray, np.ndarray]:
    half = max_frames // 2
    seg_a, mask_a = _extract_and_pad(joints_full, frame_range_a, half)
    seg_b, mask_b = _extract_and_pad(joints_full, frame_range_b, half)
    joints = np.concatenate([seg_a, seg_b], axis=0)   # (2*half, 22, 3) == (max_frames, 22, 3)
    mask   = np.concatenate([mask_a, mask_b], axis=0)
    return joints, mask


# ===========================================================================
# 训练 / 验证 Dataset
# ===========================================================================
class BabelPoseQADataset(Dataset):
    """
    逐条加载 QASample 并提取运动特征。

    返回 dict：
      joints       Tensor (max_frames, 22, 3)
      mask         Tensor (max_frames,)  bool
      question     str
      answer       str
      answer_idx   int
      qa_type      str
      sample_id    str
      evidence     Tensor (6,) float32    6 部位 multi-hot
      has_evidence bool                   是否有已知证据部位
    """

    def __init__(
        self,
        jsonl_path: str,
        max_frames: int = MAX_SEG_FRAMES,
        qa_type_filter: Optional[List[str]] = None,
    ):
        self.max_frames = max_frames
        self._fk_cache  = _FKCache()

        self.samples: List[QASample] = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(sample_from_json(line))

        if qa_type_filter:
            self.samples = [s for s in self.samples
                            if s.qa.qa_type.value in qa_type_filter]

        print(f"BabelPoseQADataset: {len(self.samples)} 条样本 "
              f"(filter={qa_type_filter or 'all'})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Optional[Dict]:
        smp = self.samples[idx]
        qa  = smp.qa
        seg = smp.segments[0]

        joints_full = self._fk_cache.get(smp)
        if joints_full is None:
            return None

        if qa.qa_type == QAType.TEMPORAL and len(smp.segments) >= 2:
            seg_a, seg_b = smp.segments[0], smp.segments[1]
            joints, mask = _extract_and_pad_dual(
                joints_full, seg_a.frame_range, seg_b.frame_range, self.max_frames)
        else:
            joints, mask = _extract_and_pad(joints_full, seg.frame_range, self.max_frames)

        ev_vec, has_ev = _evidence_multihot(qa)

        item = {
            "joints":       torch.from_numpy(joints),
            "mask":         torch.from_numpy(mask),
            "question":     qa.question,
            "answer":       qa.answer,
            "answer_idx":   _answer_idx(qa.qa_type.value,
                                        qa.answer_type.value,
                                        qa.answer),
            "qa_type":      qa.qa_type.value,
            "sample_id":    smp.sample_id,
            "evidence":     torch.from_numpy(ev_vec),
            "has_evidence": has_ev,
        }

        return item

    @staticmethod
    def collate_fn(batch: List[Optional[Dict]]) -> Dict:
        """过滤 None（文件缺失），其余字段 stack / list。"""
        batch = [b for b in batch if b is not None]
        if not batch:
            return {}
        return {
            "joints":       torch.stack([b["joints"]     for b in batch]),
            "mask":         torch.stack([b["mask"]       for b in batch]),
            "question":     [b["question"]   for b in batch],
            "answer":       [b["answer"]     for b in batch],
            "answer_idx":   torch.tensor([b["answer_idx"] for b in batch], dtype=torch.long),
            "qa_type":      [b["qa_type"]    for b in batch],
            "sample_id":    [b["sample_id"]  for b in batch],
            "evidence":     torch.stack([b["evidence"]     for b in batch]),
            "has_evidence": torch.tensor([b["has_evidence"] for b in batch], dtype=torch.bool),
        }

    # ===================================================================
    # v8 新增：balanced sampling —— 按 qa_type 等比例采样
    # ===================================================================
    def get_qa_type_weights(self) -> torch.Tensor:
        """
        返回每条样本的采样权重（float32 tensor，长度=len(self.samples)）。
        """
        type_counts: Dict[str, int] = {}
        for smp in self.samples:
            qt = smp.qa.qa_type.value
            type_counts[qt] = type_counts.get(qt, 0) + 1
        weights = torch.tensor(
            [1.0 / type_counts[smp.qa.qa_type.value] for smp in self.samples],
            dtype=torch.float32,
        )
        return weights

    def get_balanced_sampler(self, replacement: bool = True) -> WeightedRandomSampler:
        weights = self.get_qa_type_weights()
        return WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=replacement)


# ===========================================================================
# 子集视图（供 split_by_* 函数内部使用）
# ===========================================================================
class _SubsetPoseQADataset(BabelPoseQADataset):
    """
    BabelPoseQADataset 的子集视图，与父 Dataset 共享 _fk_cache，
    不重复加载 JSONL 文件或重算 FK。
    """

    def __init__(self, parent: BabelPoseQADataset, indices: List[int]):
        # 不调用 super().__init__（避免重复加载 JSONL）
        self.max_frames = parent.max_frames
        self._fk_cache  = parent._fk_cache       # 共享缓存
        self.samples    = [parent.samples[i] for i in indices]


# ===========================================================================
# 严格数据划分函数
# ===========================================================================
def split_by_sequence(
    jsonl_path: str,
    val_ratio: float = 0.15,
    seed: int = 42,
    max_frames: int = MAX_SEG_FRAMES,
    qa_type_filter: Optional[List[str]] = None,
) -> Tuple[BabelPoseQADataset, BabelPoseQADataset]:
    """
    按序列（clip_id）划分 train / val。
    保证同一序列的所有片段在同一分集，防止同序列不同动作片段跨集泄漏。
    """
    full_ds = BabelPoseQADataset(jsonl_path, max_frames=max_frames,
                                 qa_type_filter=qa_type_filter)
    samples = full_ds.samples

    groups: Dict[str, List[int]] = defaultdict(list)
    for i, smp in enumerate(samples):
        groups[smp.clip.clip_id].append(i)

    clip_ids = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(clip_ids)

    n_val   = max(1, int(len(clip_ids) * val_ratio))
    val_set = set(clip_ids[:n_val])

    train_idx = [i for cid in clip_ids if cid not in val_set for i in groups[cid]]
    val_idx   = [i for cid in clip_ids if cid     in val_set for i in groups[cid]]

    ds_train = _SubsetPoseQADataset(full_ds, train_idx)
    ds_val   = _SubsetPoseQADataset(full_ds, val_idx)

    print(f"[sequence split] 序列总数={len(clip_ids)}  "
          f"val_seqs={n_val}  "
          f"train={len(train_idx)}  val={len(val_idx)}")
    return ds_train, ds_val


def split_by_action(
    jsonl_path: str,
    val_ratio: float = 0.15,
    seed: int = 42,
    max_frames: int = MAX_SEG_FRAMES,
    qa_type_filter: Optional[List[str]] = None,
) -> Tuple[BabelPoseQADataset, BabelPoseQADataset]:
    """
    按动作类别（proc_label）划分 train / val。
    验证集包含训练集完全未见过的动作类别，是更严格的泛化性测试。
    """
    full_ds = BabelPoseQADataset(jsonl_path, max_frames=max_frames,
                                 qa_type_filter=qa_type_filter)
    samples = full_ds.samples

    groups: Dict[str, List[int]] = defaultdict(list)
    for i, smp in enumerate(samples):
        label = smp.segments[0].proc_label if smp.segments else "<unknown>"
        groups[label].append(i)

    labels = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(labels)

    n_val   = max(1, int(len(labels) * val_ratio))
    val_set = set(labels[:n_val])

    train_idx = [i for lb in labels if lb not in val_set for i in groups[lb]]
    val_idx   = [i for lb in labels if lb     in val_set for i in groups[lb]]

    ds_train = _SubsetPoseQADataset(full_ds, train_idx)
    ds_val   = _SubsetPoseQADataset(full_ds, val_idx)

    print(f"[action split] 动作类别数={len(labels)}  "
          f"val_actions={n_val}  "
          f"train={len(train_idx)}  val={len(val_idx)}")
    return ds_train, ds_val


def _template_family(qa) -> str:
    """
    把问题模板归入"语义族"。
    """
    t = (qa.question_template or qa.question or "")
    tl = t.lower()
    if "what action" in tl:
        return "what_action"
    if "is the person" in tl:
        return "is_person_doing"
    return t or qa.qa_type.value


def split_by_template(
    jsonl_path: str,
    val_ratio: float = 0.15,
    seed: int = 42,
    max_frames: int = MAX_SEG_FRAMES,
    qa_type_filter: Optional[List[str]] = None,
) -> Tuple[BabelPoseQADataset, BabelPoseQADataset]:
    """
    按"模板族"划分 train / val。
    """
    full_ds = BabelPoseQADataset(jsonl_path, max_frames=max_frames,
                                 qa_type_filter=qa_type_filter)
    samples = full_ds.samples

    fam_groups: Dict[str, List[int]] = defaultdict(list)
    fam_qatype: Dict[str, str] = {}
    for i, smp in enumerate(samples):
        fam = _template_family(smp.qa)
        fam_groups[fam].append(i)
        fam_qatype[fam] = smp.qa.qa_type.value

    # 每个 qa_type 一共有多少个模板族（用于"至少留一个族在 train"的保护）
    type_family_count: Dict[str, int] = defaultdict(int)
    for fam, qt in fam_qatype.items():
        type_family_count[qt] += 1

    families = sorted(fam_groups)
    rng = random.Random(seed)
    rng.shuffle(families)

    total  = len(samples)
    target = int(total * val_ratio)
    val_fams: List[str] = []
    val_count = 0
    type_val_family_count: Dict[str, int] = defaultdict(int)
    for fam in families:
        if val_count >= target:
            break
        # 跳过占比过大的族（否则 val 会被单一族占满、失衡）
        if len(fam_groups[fam]) > total * 0.40:
            continue
        qt = fam_qatype[fam]
        # 保护：不能把某个 qa_type 的全部模板族都划进 val——那会导致该类型
        # train 集里一条样本都不剩，对应 head 完全学不到东西。
        if type_val_family_count[qt] + 1 >= type_family_count[qt]:
            continue
        val_fams.append(fam)
        val_count += len(fam_groups[fam])
        type_val_family_count[qt] += 1
    if not val_fams:                                # 兜底：至少留一个最小族做 val
        val_fams = [min(families, key=lambda f: len(fam_groups[f]))]
    val_set = set(val_fams)

    train_idx = [i for fam in families if fam not in val_set for i in fam_groups[fam]]
    val_idx   = [i for fam in families if fam in val_set     for i in fam_groups[fam]]

    # 标签退化检查：统计 val 侧可评测样本的 (type, answer_idx) 组合数
    def _classes(idxs: List[int]):
        s = set()
        for i in idxs:
            qa = samples[i].qa
            if qa.qa_type.value == "temporal":
                ai = _answer_idx(qa.qa_type.value, qa.answer_type.value, qa.answer)
                s.add(("temporal", ai))
                continue
            ai = _answer_idx(qa.qa_type.value, qa.answer_type.value, qa.answer)
            if ai >= 0:
                s.add((qa.qa_type.value, ai))
        return s

    val_classes = _classes(val_idx)

    # 每个 qa_type 在 train 里是否仍有样本（对应"零训练信号"保护是否真正生效）
    train_types = {samples[i].qa.qa_type.value for i in train_idx}
    val_types   = {samples[i].qa.qa_type.value for i in val_idx}
    starved = sorted(val_types - train_types)

    ds_train = _SubsetPoseQADataset(full_ds, train_idx)
    ds_val   = _SubsetPoseQADataset(full_ds, val_idx)

    print(f"[template split] families={len(families)}  "
          f"val_families={sorted(val_set)}  "
          f"train={len(train_idx)}  val={len(val_idx)}")
    print(f"  各 qa_type 模板族数: {dict(sorted(type_family_count.items()))}")
    print(f"  val 可评测 (type,label) 类别数={len(val_classes)}  (应 >1，避免退化)")
    if len(val_classes) < 2:
        print("  [警告] val 标签仍退化，请调整 val_ratio 或 family 定义再跑")
    if starved:
        print(f"  [警告] 以下 qa_type 在 val 出现但 train 完全没有样本（头会零梯度）: "
              f"{starved} —— 保护逻辑本应阻止这种情况，如出现请检查 family 定义")
    else:
        print("  ✓ 所有出现在 val 的 qa_type，train 集里都还有同类型样本（无零训练信号的类型）")
    return ds_train, ds_val


# ===========================================================================
# Faithfulness 评测 Dataset（含反事实干预）
# ===========================================================================
class CFEvalDataset(BabelPoseQADataset):
    """
    在 BabelPoseQADataset 基础上，对有反事实标注的样本实时生成干预版本。

    额外返回字段：
      joints_cf    (n_cf, max_frames, 22, 3)
      cf_roles     (n_cf,)  0=sensitivity, 1=invariance
      cf_expected  (n_cf,)  期望 answer_idx（-1=未知）
      n_cf         int
    """

    def __init__(self, jsonl_path: str, max_frames: int = MAX_SEG_FRAMES,
                 qa_type_filter=None):
        super().__init__(jsonl_path, max_frames, qa_type_filter)
        # 只保留有 CF 标注的样本
        self.samples = [s for s in self.samples if s.qa.counterfactuals]
        print(f"CFEvalDataset: 过滤后 {len(self.samples)} 条带 CF 标注的样本")

    def __getitem__(self, idx: int) -> Optional[Dict]:
        item = super().__getitem__(idx)
        if item is None:
            return None

        smp = self.samples[idx]
        seg = smp.segments[0]

        is_dual = (smp.qa.qa_type == QAType.TEMPORAL and len(smp.segments) >= 2)
        seg_b = smp.segments[1] if is_dual else None

        joints_full = self._fk_cache.get(smp)
        if joints_full is None:
            return None

        poses_orig = self._load_poses(smp)
        if poses_orig is None:
            return None

        cfs_joints, cfs_roles, cfs_expected = [], [], []
        for cf in smp.qa.counterfactuals:
            if not cf.target_parts:
                continue
            cfr = cf.target_frame_range or seg.frame_range

            # 实时干预：冻结到首帧 + 余弦边界平滑 ramp=5
            poses_cf = freeze_to_initial(
                poses_orig, cf.target_parts, cfr[0], cfr[1], ramp_frames=5
            )
            joints_cf_full = forward_kinematics(poses_cf, self._load_trans(smp))
            if is_dual:
                jcf, _ = _extract_and_pad_dual(
                    joints_cf_full, seg.frame_range, seg_b.frame_range, self.max_frames)
            else:
                jcf, _ = _extract_and_pad(joints_cf_full, seg.frame_range, self.max_frames)
            cfs_joints.append(torch.from_numpy(jcf))

            cfs_roles.append(CF_ROLE_IDX.get(cf.role.value, -1))

            exp_ans = -1
            if cf.expected_answer is not None:
                exp_ans = _answer_idx(smp.qa.qa_type.value,
                                      smp.qa.answer_type.value,
                                      cf.expected_answer)
            cfs_expected.append(exp_ans)

        n_cf = len(cfs_joints)
        if n_cf > 0:
            item["joints_cf"]   = torch.stack(cfs_joints)
            item["cf_roles"]    = torch.tensor(cfs_roles,    dtype=torch.long)
            item["cf_expected"] = torch.tensor(cfs_expected, dtype=torch.long)
        else:
            empty = (0, self.max_frames, N_JOINTS, JOINT_DIM)
            item["joints_cf"]   = torch.zeros(empty)
            item["cf_roles"]    = torch.zeros(0, dtype=torch.long)
            item["cf_expected"] = torch.zeros(0, dtype=torch.long)
        item["n_cf"] = n_cf
        return item

    # ── 辅助：加载 poses / trans（poses 用于 freeze_to_initial）
    _poses_cache: Dict[str, np.ndarray] = {}
    _trans_cache: Dict[str, np.ndarray] = {}

    def _load_poses(self, smp: QASample) -> Optional[np.ndarray]:
        cid = smp.clip.clip_id
        if cid in self._poses_cache:
            return self._poses_cache[cid]
        npz = self._open_npz(smp.clip.npz_path)
        if npz is None:
            return None
        arr = np.asarray(npz["poses"], dtype=np.float64)
        self._poses_cache[cid] = arr
        return arr

    def _load_trans(self, smp: QASample) -> np.ndarray:
        cid = smp.clip.clip_id
        if cid in self._trans_cache:
            return self._trans_cache[cid]
        npz = self._open_npz(smp.clip.npz_path)
        if npz is None:
            T = smp.clip.num_frames
            return np.zeros((T, 3))
        arr = np.asarray(npz["trans"], dtype=np.float64)
        self._trans_cache[cid] = arr
        return arr

    @staticmethod
    def _open_npz(npz_path: str):
        if npz_path and Path(npz_path).exists():
            return np.load(npz_path, allow_pickle=True)
        return None

    @staticmethod
    def collate_fn(batch):
        batch = [b for b in batch if b is not None]
        if not batch:
            return {}
        base = BabelPoseQADataset.collate_fn(batch)
        base["n_cf"] = [b["n_cf"] for b in batch]
        # joints_cf 各样本 n_cf 不同，不 stack — 以 list 返回
        base["joints_cf"]   = [b["joints_cf"]   for b in batch]
        base["cf_roles"]    = [b["cf_roles"]     for b in batch]
        base["cf_expected"] = [b["cf_expected"]  for b in batch]
        return base


class _SubsetCFEvalDataset(CFEvalDataset):
    """
    CFEvalDataset 的子集视图：复用已经加载好的样本列表和 FK/poses/trans 缓存，
    不重新读取 jsonl 文件（用法与 _SubsetPoseQADataset 对 BabelPoseQADataset
    的关系完全一致）。
    """

    def __init__(
        self,
        parent_dataset,
        max_frames: Optional[int] = None,
        precompute_cf: bool = False,
    ):
        # 不调用 CFEvalDataset.__init__ / BabelPoseQADataset.__init__
        # （二者都会重新读文件），直接复用父集合已经加载好的状态。
        self.max_frames = max_frames or getattr(parent_dataset, "max_frames", MAX_SEG_FRAMES)
        self._fk_cache  = parent_dataset._fk_cache          # 共享缓存，不重算 FK
        self.samples    = [s for s in parent_dataset.samples if s.qa.counterfactuals]
        print(f"_SubsetCFEvalDataset: {len(self.samples)} 条带 CF 标注的样本 "
              f"(来自已加载的 {len(parent_dataset.samples)} 条父集合，未重读文件)")

        self.precompute_cf = precompute_cf
        self.precomputed_cf: Optional[List[Dict]] = None

        if precompute_cf and len(self.samples) > 0:
            print(f"  [预计算] 正在为 {len(self.samples)} 条 CF 样本预计算干预动作")
            self.precomputed_cf = []
            for idx in range(len(self.samples)):
                self.precomputed_cf.append(self._compute_one_cf_item(idx))
            print(f"  [预计算] 完成，已缓存 {len(self.precomputed_cf)} 条")

    def _compute_one_cf_item(self, idx: int) -> Dict:
        """只算 CF 部分（不重算 base joints/question），供预计算使用。"""
        smp = self.samples[idx]
        seg = smp.segments[0]
        # v5【bug 修复】：与 CFEvalDataset.__getitem__ 同一处修复，见那边的注释。
        is_dual = (smp.qa.qa_type == QAType.TEMPORAL and len(smp.segments) >= 2)
        seg_b = smp.segments[1] if is_dual else None

        poses_orig = self._load_poses(smp)
        if poses_orig is None:
            empty = (0, self.max_frames, N_JOINTS, JOINT_DIM)
            return {
                "n_cf": 0,
                "joints_cf": torch.zeros(empty),
                "cf_roles": torch.zeros(0, dtype=torch.long),
                "cf_expected": torch.zeros(0, dtype=torch.long),
            }

        cfs_joints, cfs_roles, cfs_expected = [], [], []
        for cf in smp.qa.counterfactuals:
            if not cf.target_parts:
                continue
            cfr = cf.target_frame_range or seg.frame_range

            poses_cf = freeze_to_initial(
                poses_orig, cf.target_parts, cfr[0], cfr[1], ramp_frames=5
            )
            joints_cf_full = forward_kinematics(poses_cf, self._load_trans(smp))
            if is_dual:
                jcf, _ = _extract_and_pad_dual(
                    joints_cf_full, seg.frame_range, seg_b.frame_range, self.max_frames)
            else:
                jcf, _ = _extract_and_pad(joints_cf_full, seg.frame_range, self.max_frames)
            cfs_joints.append(torch.from_numpy(jcf))

            cfs_roles.append(CF_ROLE_IDX.get(cf.role.value, -1))

            exp_ans = -1
            if cf.expected_answer is not None:
                exp_ans = _answer_idx(
                    smp.qa.qa_type.value,
                    smp.qa.answer_type.value,
                    cf.expected_answer,
                )
            cfs_expected.append(exp_ans)

        n_cf = len(cfs_joints)
        if n_cf > 0:
            return {
                "n_cf": n_cf,
                "joints_cf": torch.stack(cfs_joints),
                "cf_roles": torch.tensor(cfs_roles, dtype=torch.long),
                "cf_expected": torch.tensor(cfs_expected, dtype=torch.long),
            }
        else:
            empty = (0, self.max_frames, N_JOINTS, JOINT_DIM)
            return {
                "n_cf": 0,
                "joints_cf": torch.zeros(empty),
                "cf_roles": torch.zeros(0, dtype=torch.long),
                "cf_expected": torch.zeros(0, dtype=torch.long),
            }

    def __getitem__(self, idx: int) -> Optional[Dict]:
        if self.precompute_cf and self.precomputed_cf is not None:
            # 直接用 Babel 的 base 逻辑 + 预计算好的 CF 字段，零计算
            base_item = BabelPoseQADataset.__getitem__(self, idx)
            if base_item is None:
                return None
            base_item.update(self.precomputed_cf[idx])
            return base_item
        else:
            # 回退到原来的实时计算（评测路径默认走这里）
            return CFEvalDataset.__getitem__(self, idx)


# ===========================================================================
# 答案词表工具（ACTION_LABEL / TEMPORAL_RELATION 需要运行时构建）
# ===========================================================================
def build_answer_vocab(
    samples: List[QASample],
    qa_types: List[str],
) -> Dict[str, int]:
    """
    对指定 qa_type 的样本，统计所有 answer 字符串并分配连续索引。
    '<UNK>' 始终在位置 0。
    """
    vocab: Dict[str, int] = {"<UNK>": 0}
    for smp in samples:
        if smp.qa.qa_type.value in qa_types:
            ans = smp.qa.answer
            if ans not in vocab:
                vocab[ans] = len(vocab)
    return vocab


# ===========================================================================
# 自检
# ===========================================================================
if __name__ == "__main__":
    JSONL = Path("data/qa_output/trial_samples_with_neg.jsonl")

    if not JSONL.exists():
        print(f"[跳过真实数据测试] 找不到 {JSONL}")
        print("请先运行 phase3_negatives.py 生成该文件再执行本脚本。")
    else:
        print("=" * 70)
        print("[1] BabelPoseQADataset 基础测试")
        print("=" * 70)
        ds = BabelPoseQADataset(str(JSONL), max_frames=MAX_SEG_FRAMES)
        print(f"  样本数: {len(ds)}")

        item = None
        for i in range(min(50, len(ds))):
            item = ds[i]
            if item is not None:
                break

        if item is None:
            print("  [WARN] 前 50 条样本均无法加载（AMASS 文件不在 npz_path）")
        else:
            print(f"  joints shape  : {item['joints'].shape}")
            print(f"  qa_type       : {item['qa_type']}")
            print(f"  answer        : {item['answer']}  (idx={item['answer_idx']})")
            print(f"  evidence      : {item['evidence'].tolist()}")

        print("\n" + "=" * 70)
        print("[2] split_by_template（v3：模板族划分）")
        print("=" * 70)
        ds_train_t, ds_val_t = split_by_template(str(JSONL))
        print(f"  train: {len(ds_train_t)}  val: {len(ds_val_t)}")

    print("\n自检完成。")
