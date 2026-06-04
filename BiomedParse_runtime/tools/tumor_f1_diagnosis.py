"""Diagnose tumor/instance F1 failures from per-case BiomedParse survey rows."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = WORKSPACE / "BiomedParse_runtime/eval_outputs/per_label_survey/per_case_tumor.jsonl"
DEFAULT_OUT_DIR = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research"


def read_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def mean(values):
    values = [float(v) for v in values]
    return sum(values) / len(values) if values else 0.0


def median(values):
    values = sorted(float(v) for v in values)
    if not values:
        return 0.0
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def summarize(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)

    out = []
    for name, items in groups.items():
        f1 = [float(r["F1"]) for r in items]
        dsc_tp = [float(r["DSC_TP"]) for r in items]
        n = len(items)
        out.append(
            {
                key: name,
                "n": n,
                "mean_f1": mean(f1),
                "median_f1": median(f1),
                "min_f1": min(f1),
                "max_f1": max(f1),
                "zero_f1_cases": sum(v == 0 for v in f1),
                "low_f1_cases": sum(v < 0.5 for v in f1),
                "mean_dsc_tp": mean(dsc_tp),
                "median_dsc_tp": median(dsc_tp),
                "zero_f1_rate": sum(v == 0 for v in f1) / n,
                "low_f1_rate": sum(v < 0.5 for v in f1) / n,
            }
        )
    out.sort(key=lambda r: (r["mean_f1"], -r["n"], r[key]))
    return out


def risk_level(row):
    if row["F1"] == 0:
        return "漏检"
    if row["F1"] < 0.5 and row["DSC_TP"] >= 0.75:
        return "候选数量/F1问题"
    if row["F1"] < 0.5:
        return "低F1"
    if row["DSC_TP"] < 0.75:
        return "边界质量问题"
    return "相对正常"


def write_tsv(path: Path, rows, columns):
    with path.open("w", encoding="utf-8") as f:
        f.write("\t".join(columns) + "\n")
        for row in rows:
            vals = []
            for col in columns:
                val = row.get(col, "")
                if isinstance(val, float):
                    vals.append(f"{val:.6f}")
                else:
                    vals.append(str(val))
            f.write("\t".join(vals) + "\n")


def write_report(path: Path, rows, by_dataset, by_name, worst_cases):
    total = len(rows)
    zero = sum(r["F1"] == 0 for r in rows)
    low = sum(r["F1"] < 0.5 for r in rows)
    ok_f1 = sum(r["F1"] >= 0.5 for r in rows)
    ok_dsc = sum(r["DSC_TP"] >= 0.75 for r in rows)
    with path.open("w", encoding="utf-8") as f:
        f.write("# 问题 2 研究进度：肿瘤 F1 诊断\n\n")
        f.write("## 当前结论\n\n")
        f.write("本阶段先不接入 SAM3，优先诊断 BiomedParse 直接文本分割的肿瘤/实例 F1 失败来源。\n\n")
        f.write("现有结果显示，肿瘤任务的首要问题是检测/实例匹配 F1，而不是单纯边界 Dice。\n\n")
        f.write("## 总览\n\n")
        f.write("| 指标 | 数量 |\n|---|---:|\n")
        f.write(f"| 肿瘤/实例病例数 | {total} |\n")
        f.write(f"| F1 = 0 的病例 | {zero} |\n")
        f.write(f"| F1 < 0.5 的病例 | {low} |\n")
        f.write(f"| F1 >= 0.5 的病例 | {ok_f1} |\n")
        f.write(f"| DSC_TP >= 0.75 的病例 | {ok_dsc} |\n\n")

        f.write("## 最差数据集\n\n")
        f.write("| 数据集 | 病例数 | 平均 F1 | F1<0.5 比例 | F1=0 比例 | 平均 DSC_TP |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for row in by_dataset[:12]:
            f.write(
                f"| {row['dataset']} | {row['n']} | {row['mean_f1']:.4f} | "
                f"{row['low_f1_rate']:.2f} | {row['zero_f1_rate']:.2f} | {row['mean_dsc_tp']:.4f} |\n"
            )
        f.write("\n")

        f.write("## 最差目标类别\n\n")
        f.write("| 目标 | 病例数 | 平均 F1 | F1<0.5 比例 | F1=0 比例 | 平均 DSC_TP |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for row in by_name[:20]:
            f.write(
                f"| {row['name']} | {row['n']} | {row['mean_f1']:.4f} | "
                f"{row['low_f1_rate']:.2f} | {row['zero_f1_rate']:.2f} | {row['mean_dsc_tp']:.4f} |\n"
            )
        f.write("\n")

        f.write("## 优先处理病例\n\n")
        f.write("| 病例 | 数据集 | 目标 | F1 | DSC_TP | 风险类型 | 原始 prompt |\n")
        f.write("|---|---|---|---:|---:|---|---|\n")
        for row in worst_cases[:40]:
            prompt = row.get("prompt", "").replace("|", "/")
            f.write(
                f"| {row['file']} | {row['dataset']} | {row['name']} | "
                f"{row['F1']:.4f} | {row['DSC_TP']:.4f} | {row['risk']} | {prompt} |\n"
            )
        f.write("\n")

        f.write("## 下一步实验\n\n")
        f.write("1. 先做 prompt ensemble，不接入 SAM3。\n")
        f.write("2. 优先选择 `F1=0` 或 `F1<0.5 且 DSC_TP>=0.75` 的病例。\n")
        f.write("3. 比较原始 prompt、器官+lesion prompt、疾病名称 prompt、通用 lesion prompt 的 union 结果。\n")
        f.write("4. 指标只看 `F1`、`Recall`、`Precision`、`DSC_TP`，其中 F1 和 Recall 优先。\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--max-worst", type=int, default=120)
    args = parser.parse_args()

    rows = list(read_rows(Path(args.input)))
    for row in rows:
        row["F1"] = float(row["F1"])
        row["DSC_TP"] = float(row["DSC_TP"])
        row["risk"] = risk_level(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_dataset = summarize(rows, "dataset")
    by_name = summarize(rows, "name")
    worst_cases = sorted(
        rows,
        key=lambda r: (
            r["F1"],
            -float(r["DSC_TP"]),
            r["dataset"],
            r["file"],
        ),
    )[: args.max_worst]

    write_tsv(
        out_dir / "tumor_f1_by_dataset.tsv",
        by_dataset,
        ["dataset", "n", "mean_f1", "median_f1", "zero_f1_cases", "low_f1_cases", "zero_f1_rate", "low_f1_rate", "mean_dsc_tp"],
    )
    write_tsv(
        out_dir / "tumor_f1_by_name.tsv",
        by_name,
        ["name", "n", "mean_f1", "median_f1", "zero_f1_cases", "low_f1_cases", "zero_f1_rate", "low_f1_rate", "mean_dsc_tp"],
    )
    write_tsv(
        out_dir / "tumor_f1_worst_cases.tsv",
        worst_cases,
        ["file", "dataset", "name", "F1", "DSC_TP", "risk", "prompt"],
    )
    write_report(out_dir / "TUMOR_F1_DIAGNOSIS.md", rows, by_dataset, by_name, worst_cases)
    print(json.dumps({"rows": len(rows), "out_dir": str(out_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
