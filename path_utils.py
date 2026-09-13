"""
path_utils.py
BABEL-AMASS 路径解析工具
放在 BABEL/ 目录下，后续所有数据加载代码 import 这个模块即可

使用示例:
    from path_utils import resolve_amass_path, AMASS_DIR
    local_path = resolve_amass_path("KIT/KIT/6/WalkingStraight_poses.npz")
"""

from pathlib import Path

# ── 路径配置（如需修改只改这里）──────────────────────────────
BASE_DIR  = Path(__file__).parent          # 本文件所在目录（BABEL/）
AMASS_DIR = BASE_DIR / "data" / "amass"
BABEL_DIR = BASE_DIR / "data" / "babel"
# ─────────────────────────────────────────────────────────────

# 未下载的数据集（不报错，静默跳过）
NOT_DOWNLOADED = {"DFaust67", "TCDhandMocap"}


def resolve_amass_path(feat_p: str) -> Path | None:
    """
    把 BABEL 里的 feat_p 字符串解析成本地真实路径。

    BABEL feat_p 有两种结构：
      ① 原始路径可用（如 BMLrub/BioMotionLab_NTroje/...）
         → 直接返回
      ② 第一层是多余的集合名（如 KIT/KIT/... 或 MPIHDM05/MPI_HDM05/...）
         → 跳过第一层后返回

    返回值：
      Path 对象（文件存在）  → 找到了
      None                  → 未找到（未下载或路径有误）
    """
    if not feat_p:
        return None

    # 策略 1：原始路径（处理 BMLrub 这类已手动建好外层目录的情况）
    p = AMASS_DIR / feat_p
    if p.exists():
        return p

    # 策略 2：跳过第一层集合名（处理所有 XX/XX/... 双层结构）
    parts = Path(feat_p).parts
    if len(parts) >= 2:
        p = AMASS_DIR / Path(*parts[1:])
        if p.exists():
            return p

    # 两种策略都找不到
    root = Path(feat_p).parts[0] if parts else ""
    if root not in NOT_DOWNLOADED:
        # 只对"应该有但没找到"的打印警告，未下载的静默
        pass  # 调用方自行处理 None

    return None


def load_amass_npz(feat_p: str):
    """
    直接加载一条 AMASS npz 文件，返回 numpy NpzFile 对象。
    找不到时返回 None。
    """
    import numpy as np
    path = resolve_amass_path(feat_p)
    if path is None:
        return None
    return np.load(path, allow_pickle=True)
