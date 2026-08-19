#!/usr/bin/env python3
"""扫描真实三分集，写出 mix/s1[/s2][/enroll] manifest。不合成。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}
ROLE_ALIASES = {
    "mix": ("mix", "mixture", "mixed", "noisy"),
    "s1": ("s1", "target", "spk1", "clean", "src1"),
    "s2": ("s2", "interferer", "spk2", "noise", "src2"),
    "enroll": ("enroll", "enrol", "kws", "ref", "aux", "enrollment"),
}


def _is_audio(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in AUDIO_EXT


def _index_dir(d: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not d.is_dir():
        return out
    for f in d.rglob("*"):
        if _is_audio(f):
            out[f.stem] = f
    return out


def _role_dir(split_dir: Path, role: str) -> Path | None:
    names = ROLE_ALIASES[role]
    for n in names:
        p = split_dir / n
        if p.is_dir():
            return p
    return None


def find_split_dir(root: Path, split: str) -> Path | None:
    cands = [
        root / split,
        root / "wav" / split,
        root / "data" / "wav" / split,
        root / "data" / split,
    ]
    for p in cands:
        if p.is_dir():
            return p
    return None


def scan_split(split_dir: Path, split: str) -> list[dict]:
    mix_d = _role_dir(split_dir, "mix")
    s1_d = _role_dir(split_dir, "s1")
    if mix_d is None or s1_d is None:
        # 扁平：split_dir 本身就是 wav，无法配对则报错
        raise SystemExit(
            f"{split}: 需要 {split_dir}/mix 与 {split_dir}/s1（同名 wav）。"
            f" 现有: {[p.name for p in split_dir.iterdir() if p.is_dir()]}"
        )
    mix_idx = _index_dir(mix_d)
    s1_idx = _index_dir(s1_d)
    s2_d = _role_dir(split_dir, "s2")
    en_d = _role_dir(split_dir, "enroll")
    s2_idx = _index_dir(s2_d) if s2_d else {}
    en_idx = _index_dir(en_d) if en_d else {}
    stems = sorted(set(mix_idx) & set(s1_idx))
    if not stems:
        raise SystemExit(f"{split}: mix 与 s1 没有同名文件 {mix_d} vs {s1_d}")
    rows = []
    for stem in stems:
        enroll = en_idx.get(stem)
        rows.append({
            "uid": f"{split}_{stem}",
            "split": split,
            "stem": stem,
            "mix_path": str(mix_idx[stem].resolve()),
            "target_path": str(s1_idx[stem].resolve()),
            "s2_path": str(s2_idx[stem].resolve()) if stem in s2_idx else "",
            "enroll_path": str(enroll.resolve()) if enroll else "",
        })
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="扫描 train/val/test，不合成 mix")
    p.add_argument("--data-root", type=Path, default=Path("/root/autodl-tmp"))
    p.add_argument("--out-dir", type=Path, default=Path("manifests"))
    p.add_argument("--splits", default="train,val,test")
    args = p.parse_args()
    root = args.data_root.expanduser().resolve()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        sd = find_split_dir(root, split)
        if sd is None:
            print(f"[WARN] 跳过缺失 split={split} under {root}")
            continue
        rows = scan_split(sd, split)
        dest = out / f"{split}.jsonl"
        with dest.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_en = sum(1 for r in rows if r["enroll_path"])
        n_s2 = sum(1 for r in rows if r["s2_path"])
        print(f"[OK] {split} n={len(rows)} enroll={n_en} s2={n_s2} → {dest}")
        if n_en == 0:
            print(f"     无 enroll/kws：将用 s1 算 ECAPA（说话人条件，非再合成）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
