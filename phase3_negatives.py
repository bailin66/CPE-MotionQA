"""
phase3_negatives.py  (v4)
BABEL Pose-Evidence QA — is_doing 负例生成（支持 --split 参数）

  python phase3_negatives.py --split train   # qa_train.jsonl -> qa_train_with_neg.jsonl
  python phase3_negatives.py --split val     # qa_val.jsonl   -> qa_val_with_neg.jsonl
  python phase3_negatives.py --split test    # qa_test.jsonl  -> qa_test_with_neg.jsonl
  python phase3_negatives.py --legacy-trial  # trial_samples.jsonl -> trial_samples_with_neg.jsonl
"""

from __future__ import annotations
import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import List, Optional, Dict

from babel_pose_evidence_qa_schema import (
    QASample, QAPair, Evidence, Counterfactual,
    QAType, AnswerType, EvidenceKind, EvidenceSource,
    InterventionType, ExpectedEffect, CFRole, CFValidation, QuestionSource,
    validate_sample, sample_to_json, sample_from_json,
)
from phase2_qa_and_cf import ALL_BODY_PARTS  # v4: 用于计算 evidence 的补集

# ── 语义分组（cross-group distractor 优先从不同组选）────────────────────────
SEMANTIC_GROUPS: Dict[str, frozenset] = {
    "locomotion": frozenset({"walk", "run", "jog", "march", "stroll", "sprint"}),
    "lower_body": frozenset({"sit", "sit down", "stand up", "crouch", "squat",
                              "kneel", "jump", "hop", "kick", "get up", "rise"}),
    "upper_body": frozenset({"wave", "gesture", "throw", "take", "place", "reach",
                              "punch", "point", "carry", "drink", "pick up",
                              "lift", "raise", "grab", "grasp", "push", "pull",
                              "scratch", "rub", "hold", "support"}),
    "head":       frozenset({"look", "nod", "shake head", "turn head"}),
    "torso":      frozenset({"turn", "turn around", "rotate", "bend",
                              "bow", "lean", "stretch", "dance", "spin"}),
    "static":     frozenset({"stand", "stand still", "balance", "wait",
                              "idle", "pause", "freeze"}),
}
# 语义空洞标签（不用作 distractor）
SKIP_LABELS = frozenset({"transition", "prepare", "preparation", "misc",
                          "other", "unknown", "n/a",
                          "tpose", "apose", "t pose", "a pose"})

# ===========================================================================
# 路径配置：与 phase1_gen_qa.py 的输出命名保持一致
# ===========================================================================
BABEL_TRAIN_JSON = Path("data/babel/train.json")   # distractor 池始终用它统计频率
QA_DIR           = Path("data/qa_output")

SPLIT_FILES = {
    "train": ("qa_train.jsonl", "qa_train_with_neg.jsonl"),
    "val":   ("qa_val.jsonl",   "qa_val_with_neg.jsonl"),
    "test":  ("qa_test.jsonl",  "qa_test_with_neg.jsonl"),
}
LEGACY_FILES = ("trial_samples.jsonl", "trial_samples_with_neg.jsonl")


# ===========================================================================
# distractor 池
# ===========================================================================
class DistractorPool:
    """
    从 BABEL train.json 统计真实标签频率，构建 distractor 池。
    """

    def __init__(self, train_json_path: str, top_k: int = 60, seed: int = 42):
        self.rng = random.Random(seed)
        self.pool: List[str] = self._build(train_json_path, top_k)
        print(f"  DistractorPool: top-{top_k} 标签共 {len(self.pool)} 个 "
              f"(源: {train_json_path})")
        print(f"  示例: {self.pool[:8]}")

    def _build(self, path: str, top_k: int) -> List[str]:
        with open(path, encoding="utf-8") as f:
            babel = json.load(f)
        counter: Counter = Counter()
        for entry in babel.values():
            for ann_key in ("frame_ann", "seq_ann"):
                ann = entry.get(ann_key)
                if ann and ann.get("labels"):
                    for lb in ann["labels"]:
                        pl = lb.get("proc_label", "").strip().lower()
                        if pl and pl not in SKIP_LABELS:
                            counter[pl] += 1
        top = [label for label, _ in counter.most_common(top_k * 2)
               if label not in SKIP_LABELS][:top_k]
        return top

    def _find_group(self, label: str) -> Optional[str]:
        for group, members in SEMANTIC_GROUPS.items():
            if any(kw in label for kw in members):
                return group
        return None

    def get(self, current_label: str, n: int = 1) -> List[str]:
        """
        为 current_label 挑 n 个 distractor。
        优先从不同语义组中选；池不够时退化到同组（但仍排除 current_label）。
        """
        cl = current_label.lower()
        cur_group = self._find_group(cl)

        cross = [l for l in self.pool
                 if l != cl and self._find_group(l) != cur_group]
        same  = [l for l in self.pool
                 if l != cl and l not in cross]

        candidates = cross if len(cross) >= n else cross + same
        if not candidates:
            return []
        return self.rng.sample(candidates, min(n, len(candidates)))


# ===========================================================================
# 负例生成（逐样本）
# ===========================================================================
def make_negative(pos_sample: QASample, distractor: str) -> QASample:
    """
    由一条 is_doing=Yes 正例，生成对应的 is_doing=No 负例。
    """
    pos_qa = pos_sample.qa
    seg    = pos_sample.segments[0]
    s, e   = seg.frame_range

    evidence_parts = [p for ev in pos_qa.evidence for p in ev.parts]
    non_evidence_parts = [p for p in ALL_BODY_PARTS if p not in set(evidence_parts)]

    cfs: List[Counterfactual] = []
    if non_evidence_parts:
        cfs.append(Counterfactual(
            intervention=InterventionType.FREEZE_TO_INITIAL,
            role=CFRole.INVARIANCE,
            expected_effect=ExpectedEffect.ANSWER_SHOULD_REMAIN,
            target_parts=non_evidence_parts,
            target_frame_range=(s, e),
            expected_answer="No",
            validation=CFValidation.ASSUMED,
            description=(f"Freeze {non_evidence_parts} (parts NOT involved in the actual "
                         f"action '{seg.proc_label}'): freezing them still leaves the actual "
                         f"motion pattern intact, so the (correct) 'No' answer about the "
                         f"unrelated action '{distractor}' should not change."),
        ))

    return QASample(
        sample_id=pos_sample.sample_id.replace("_act_isdoing", "_act_isdoing_neg")
                  + f"_vs_{distractor.replace(' ', '_')}",
        clip=pos_sample.clip,
        segments=pos_sample.segments,
        split=pos_sample.split,
        qa=QAPair(
            qa_type=QAType.ACTION,
            question=f"Is the person {distractor}?",
            question_template="Is the person [distractor]?",
            question_source=QuestionSource.TEMPLATE,
            answer="No",
            answer_type=AnswerType.YES_NO,
            evidence=list(pos_qa.evidence),
            counterfactuals=cfs,           # ← v3 修复：此前误传 []，导致负例 CF 丢失
        ),
    )


# ===========================================================================
# 批量添加负例
# ===========================================================================
def add_negatives(
    samples: List[QASample],
    pool: DistractorPool,
    ratio: float = 1.0,
) -> List[QASample]:
    """
    对所有 is_doing=Yes 样本，生成对应的负例。
    ratio=1.0 表示 1:1（每正例配 1 条负例）。
    返回仅包含负例的列表（调用方自行合并）。
    """
    negatives: List[QASample] = []
    n_per = max(1, round(ratio))

    for smp in samples:
        qa = smp.qa
        if (qa.qa_type != QAType.ACTION
                or qa.answer != "Yes"
                or qa.answer_type != AnswerType.YES_NO
                or len(smp.segments) != 1):
            continue
        actual_label = smp.segments[0].proc_label
        distractors = pool.get(actual_label, n=n_per)
        for d in distractors:
            negatives.append(make_negative(smp, d))

    return negatives


# ===========================================================================
# 主流程：对指定 split 的 QA 文件补负例
# ===========================================================================
def process_file(input_jsonl: Path, output_jsonl: Path, pool: DistractorPool,
                  split_label: str):
    assert input_jsonl.exists(), f"找不到 {input_jsonl}"

    print("=" * 70)
    print(f"添加 is_doing 负例  [split={split_label}]")
    print(f"  输入: {input_jsonl}")
    print(f"  输出: {output_jsonl}")
    print("=" * 70)

    print(f"\n读取 {input_jsonl} ...")
    samples: List[QASample] = []
    with open(input_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(sample_from_json(line))
    print(f"  已读入 {len(samples)} 条样本")

    before = Counter(s.qa.qa_type.value for s in samples)
    print(f"  加入负例前分布: {dict(sorted(before.items()))}")

    negatives = add_negatives(samples, pool, ratio=1.0)
    print(f"\n  生成负例: {len(negatives)} 条")

    check = random.Random(0).sample(negatives, min(100, len(negatives))) if negatives else []
    n_err = sum(
        len([i for i in validate_sample(s) if i.startswith("ERROR")])
        for s in check
    )
    print(f"  随机校验 {len(check)} 条负例，ERROR = {n_err}（应为 0）")

    neg_cf = sum(len(s.qa.counterfactuals) for s in negatives)
    print(f"  负例携带 CF 标注总数: {neg_cf}  (v4 修复后应 > 0 且上面 ERROR 应为 0)")

    combined = samples + negatives
    _rnd = random.Random(42)
    _rnd.shuffle(combined)

    after = Counter(s.qa.qa_type.value for s in combined)
    isdoing_yes = sum(1 for s in combined
                      if s.qa.qa_type == QAType.ACTION
                      and s.qa.answer == "Yes"
                      and s.qa.answer_type == AnswerType.YES_NO)
    isdoing_no  = sum(1 for s in combined
                      if s.qa.qa_type == QAType.ACTION
                      and s.qa.answer == "No"
                      and s.qa.answer_type == AnswerType.YES_NO)

    print(f"\n  合并后总数: {len(combined)} 条")
    print(f"  各类分布: {dict(sorted(after.items()))}")
    print(f"  is_doing Yes/No: {isdoing_yes} / {isdoing_no}  "
          f"(ratio {isdoing_yes/(isdoing_no+1e-9):.2f})")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for s in combined:
            f.write(sample_to_json(s, indent=None) + "\n")
    print(f"\n  已保存到 {output_jsonl}")

    previews = [s for s in negatives if s.qa.qa_type == QAType.ACTION][:3]
    if previews:
        print("\n  负例预览（3 条）：")
        for s in previews:
            ev_parts = [p for ev in s.qa.evidence for p in ev.parts]
            cf_status = ("无" if not s.qa.counterfactuals
                         else "/".join(cf.role.value for cf in s.qa.counterfactuals))
            actual_label = s.segments[0].proc_label if s.segments else "?"
            print(f"    Q: {s.qa.question}")
            print(f"       A: {s.qa.answer} | 证据部位(来自真实动作): {ev_parts} | CF: {cf_status}")
            print(f"       来自: {actual_label} 片段")


# ===========================================================================
# 入口
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(
        description="给 is_doing QA 补负例（支持官方 split；distractor 池取自 train.json）")
    ap.add_argument("--split", choices=["train", "val", "test"], default=None,
                    help="对哪个官方 split 的 QA 文件补负例（默认 train）")
    ap.add_argument("--legacy-trial", action="store_true",
                    help="兼容旧的一次性 trial 文件：trial_samples.jsonl -> *_with_neg.jsonl")
    args = ap.parse_args()

    print(f"构建 distractor 池 (from {BABEL_TRAIN_JSON}) ...")
    pool = DistractorPool(str(BABEL_TRAIN_JSON))

    if args.legacy_trial:
        in_name, out_name = LEGACY_FILES
        process_file(QA_DIR / in_name, QA_DIR / out_name, pool, "train")
    else:
        split = args.split or "train"
        in_name, out_name = SPLIT_FILES[split]
        process_file(QA_DIR / in_name, QA_DIR / out_name, pool, split)


if __name__ == "__main__":
    main()
