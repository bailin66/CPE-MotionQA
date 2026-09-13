"""
phase1_gen_qa.py  (v3)
BABEL Pose-Evidence QA — QA 数据集生成脚本（支持官方 split）
==============================================================
  python phase1_gen_qa.py --babel-split train   # → data/qa_output/qa_train.jsonl
  python phase1_gen_qa.py --babel-split val     # → data/qa_output/qa_val.jsonl
"""

from __future__ import annotations
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from babel_pose_evidence_qa_schema import sample_to_json, validate_sample
from phase2_qa_and_cf import build_qa_for_sequence_v2

# ===========================================================================
# 路径配置
# ===========================================================================
BABEL_DIR  = Path("data/babel")
OUTPUT_DIR = Path("data/qa_output")

# BABEL split 名 → 输入文件 / 输出文件 / 样本 split 标记
SPLIT_TABLE = {
    "train": ("train.json", "qa_train.jsonl", "train"),
    "val":   ("val.json",   "qa_val.jsonl",   "val"),
    "test":  ("test.json",  "qa_test.jsonl",  "test"),
}


def main():
    parser = argparse.ArgumentParser(
        description="Generate BABEL Pose-Evidence QA for a given official split")
    parser.add_argument(
        "--babel-split", choices=["train", "val", "test"], default="train",
        help="Which official BABEL split to read (train/val/test).",
    )
    args = parser.parse_args()

    in_name, out_name, split_label = SPLIT_TABLE[args.babel_split]
    babel_json = BABEL_DIR / in_name
    out_jsonl  = OUTPUT_DIR / out_name

    assert babel_json.exists(), f"找不到 {babel_json}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"BABEL Pose-Evidence QA — 生成 QA（official split = {args.babel_split}）")
    print("=" * 70)

    # 加载 BABEL 标注
    print(f"\n[1] 加载 {babel_json} ...")
    with open(babel_json, encoding="utf-8") as f:
        babel = json.load(f)
    print(f"  {in_name} 总条目: {len(babel)}")

    # 只取有帧级标注（frame_ann）且有 feat_p 的序列
    entries = {
        sid: entry for sid, entry in babel.items()
        if (entry.get("feat_p")
            and entry.get("frame_ann")
            and entry["frame_ann"].get("labels"))
    }
    print(f"  有帧级标注的序列: {len(entries)} 条")
    if not entries:
        print("  [警告] 该文件没有带 frame_ann 的序列（extra_* 文件即属此类，无法生成 QA）。")
        return

    try:
        from tqdm import tqdm
        iterator = tqdm(entries.items(), desc="生成 QA", unit="seq")
    except ImportError:
        n_total = len(entries)
        def _gen(items):
            for i, (sid, entry) in enumerate(items):
                if i % 200 == 0:
                    print(f"    进度: {i}/{n_total} ...")
                yield sid, entry
        iterator = _gen(entries.items())

    # 逐序列生成 QA（split 标记用官方 split）
    print(f"\n[2] 逐序列生成 QA（split='{split_label}'） ...")
    all_samples = []
    n_skip = 0
    for sid, entry in iterator:
        feat_p = entry["feat_p"]
        try:
            samples = build_qa_for_sequence_v2(feat_p, entry, split=split_label)
            all_samples.extend(samples)
        except FileNotFoundError:
            n_skip += 1
        except Exception:
            n_skip += 1

    print(f"\n  生成样本总数: {len(all_samples)}")
    print(f"  跳过序列数（多为本地缺 AMASS npz）: {n_skip}")

    type_cnt = Counter(s.qa.qa_type.value for s in all_samples)
    print(f"\n  各类 QA 分布:")
    for qt, n in sorted(type_cnt.items()):
        print(f"    {qt:<25s} {n}")

    if "counterfactual" in type_cnt:
        print(f"\n  [警告] 仍有 {type_cnt['counterfactual']} 条 COUNTERFACTUAL 类样本！"
              f"请确认 phase2 为 v2 版本。")
    else:
        print(f"\n  ✓ 无独立 COUNTERFACTUAL 类样本（已消除泄漏）")

    cf_role_cnt = Counter()
    for s in all_samples:
        for cf in s.qa.counterfactuals:
            cf_role_cnt[cf.role.value] += 1
    print(f"\n  CF 标注分布: sensitivity={cf_role_cnt.get('sensitivity',0)}  "
          f"invariance={cf_role_cnt.get('invariance',0)}")

    # 随机校验
    print(f"\n[3] 随机校验样本格式 ...")
    check_n = min(300, len(all_samples))
    check = random.Random(0).sample(all_samples, check_n)
    n_err = sum(len([i for i in validate_sample(s) if i.startswith("ERROR")])
                for s in check)
    print(f"  抽查 {check_n} 条，ERROR = {n_err}（应为 0）")

    # 写入（打乱顺序）
    print(f"\n[4] 写入 {out_jsonl} ...")
    random.Random(42).shuffle(all_samples)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(sample_to_json(s, indent=None) + "\n")
    print(f"  ✓ 已写入 {len(all_samples)} 条样本，split='{split_label}'")

    print("\n" + "=" * 70)
    print("完成。若要给 is_doing 补负例，请对该文件跑 phase3_negatives.py")
    print("（记得把其中的输入/输出路径改成本 split 对应的文件）。")
    print("=" * 70)


if __name__ == "__main__":
    main()
