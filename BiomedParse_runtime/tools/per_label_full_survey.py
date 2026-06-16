"""Per-label organ and tumor summaries for the BiomedParse full_survey run.

The full_survey results only store per-case metrics. This script reuses those
metrics where they are already label-specific, and reruns only multi-label
semantic cases when per-label Dice is required.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


WORKSPACE = Path(__file__).resolve().parents[2]
BIO_ROOT = WORKSPACE / "BiomedParse"
sys.path.insert(0, str(BIO_ROOT))

from eval_cvpr25_direct import evaluate_case, load_model  # noqa: E402
from inference import postprocess  # noqa: E402
from src.CVPR25_text_eval import evaluate_segmentation  # noqa: E402
from utils import process_input, process_output  # noqa: E402


DEFAULT_RESULTS = WORKSPACE / "BiomedParse_runtime/eval_outputs/full_survey/results.jsonl"
DEFAULT_IMG_DIR = WORKSPACE / "dataset/3D_val_npz"
DEFAULT_GT_DIR = WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text"
DEFAULT_CKPT = WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt"
DEFAULT_OUT = WORKSPACE / "BiomedParse_runtime/eval_outputs/per_label_survey"


DATASET_PREFIXES = [
    "CT_COVID-19-20-CT-SegChallenge",
    "CT_COVID19-CT-Seg-Bench",
    "CT_totalseg-vertebrae",
    "CT_AbdomenAtlas",
    "CT_AirwayTree",
    "CT_LungLesions",
    "CT_LungMasks",
    "CT_TCIA-LCTSC",
    "CT_AbdTumor",
    "CT_GTVpEnhance",
    "CT_GTVpNCCT",
    "CT_HaN-Seg",
    "CT_TotalSeg",
    "MR_QIN-PROSTATE-Lesion",
    "MR_QIN-PROSTATE-Prostate",
    "MR_ProstateADC",
    "MR_ProstateT2",
    "MR_heart-ACDC",
    "MR_crossmoda",
    "MR_AMOSMR",
    "MR_BraTS-T1c",
    "MR_BraTS-T1n",
    "MR_BraTS-T2f",
    "MR_BraTS-T2w",
    "MR_CHAOS-T1",
    "MR_CHAOS-T2",
    "MR_Heart",
    "MR_ISLES2022",
    "MR_Spider",
    "MR_WMH",
    "MR_totalseg",
    "US_Cardiac",
    "US_Low-limb-Leg10",
    "US_Low-limb-Leg11",
    "US_Low-limb-Leg12",
    "US_Low-limb-Leg15",
    "US_Low-limb-Leg16",
    "US_Low-limb-Leg19",
    "US_Low-limb-Leg28",
    "US_Low-limb-Leg35",
    "US_Low-limb-Leg40",
    "US_Low-limb-Leg44",
    "Microscopy_SELMA3D",
    "PET_autoPET",
    "CT_AMOS",
    "CT_Aorta",
    "MR_Head",
]


def is_number(value):
    return isinstance(value, (int, float)) and not math.isnan(value)


def dataset_name(filename):
    stem = filename[:-4] if filename.endswith(".npz") else filename
    for prefix in DATASET_PREFIXES:
        if stem.startswith(prefix + "_") or stem == prefix:
            return prefix
    return "_".join(stem.split("_")[:2])


def side(text):
    if re.search(r"\bleft\b|left-|left-sided", text):
        return "left"
    if re.search(r"\bright\b|right-|right-sided", text):
        return "right"
    return ""


def canonical_name(prompt):
    """Map prompt text to a stable English-ish organ/tumor name for summaries."""
    s = str(prompt).lower().replace("+", " ")
    sd = side(s)
    sided = {
        "kidney": "kidney",
        "renal": "kidney",
        "nephric": "kidney",
        "adrenal": "adrenal gland",
        "lung": "lung",
        "pulmonary anatomy": "lung",
        "pulmonary field": "lung",
        "pulmonary structure": "lung",
        "humer": "humerus",
        "femor": "femur",
        "femur": "femur",
        "hip": "hip",
        "scapula": "scapula",
        "shoulder blade": "scapula",
        "clavicula": "clavicle",
        "clavicle": "clavicle",
        "gluteus maximus": "gluteus maximus",
        "gluteus medius": "gluteus medius",
        "gluteus minimus": "gluteus minimus",
        "iliopsoas": "iliopsoas",
        "autochthon": "autochthon",
        "common carotid artery": "common carotid artery",
        "common carotid arterial": "common carotid artery",
        "carotid artery": "carotid artery",
        "subclavian artery": "subclavian artery",
        "subclavian arterial": "subclavian artery",
        "brachiocephalic vein": "brachiocephalic vein",
        "brachiocephalic venous": "brachiocephalic vein",
        "iliac artery": "iliac artery",
        "iliac arterial": "iliac artery",
        "iliac vena": "iliac vein",
        "iliac venous": "iliac vein",
        "iliac vein": "iliac vein",
        "optic nerve": "optic nerve",
        "cochlea": "cochlea",
        "eyeball": "eyeball",
        "lacrimal gland": "lacrimal gland",
        "submandibular gland": "submandibular gland",
        "parotid gland": "parotid gland",
    }
    for key, name in sided.items():
        if key in s:
            return f"{sd} {name}".strip()

    rules = [
        (r"spleen|splenic", "spleen"),
        (r"gallbladder", "gallbladder"),
        (r"esophagus|esophageal", "esophagus"),
        (r"liver|hepatic", "liver"),
        (r"stomach|gastric", "stomach"),
        (r"aortic vessel|aorta|aortic", "aorta"),
        (r"inferior vena cava|ivc|postcava", "inferior vena cava"),
        (r"superior vena cava|superior vena caval", "superior vena cava"),
        (r"pancreas|pancreatic", "pancreas"),
        (r"duodenum|duodenal", "duodenum"),
        (r"bladder|vesical|urinary bladder", "urinary bladder"),
        (r"prostate/uterus|prostatic/uterine", "prostate/uterus"),
        (r"transition zone", "prostate transition zone"),
        (r"prostate lesion|prostate lesions", "prostate lesion"),
        (r"prostate", "prostate"),
        (r"airway|bronchial branches", "airway tree"),
        (r"trachea", "trachea"),
        (r"left ventricle|left ventricular", "left ventricle"),
        (r"right ventricle|right ventricular", "right ventricle"),
        (r"left atrium|left atrial cavity|left atrial endocardial", "left atrium"),
        (r"myocardium|myocardial", "myocardium"),
        (r"left atrial appendage", "left atrial appendage"),
        (r"heart|cardiac structure|cardiac anatomy", "heart"),
        (r"pulmonary vein|pulmonary venous", "pulmonary vein"),
        (r"brachiocephalic trunk", "brachiocephalic trunk"),
        (r"portal vein and splenic vein|portal and splenic venous|portal/splenic", "portal and splenic vein"),
        (r"spinal cord", "spinal cord"),
        (r"spinal canal", "spinal canal"),
        (r"intervertebral disc|intervertebral discs|disc anatomy", "intervertebral disc"),
        (r"sacrum|sacral", "sacrum"),
        (r"vertebrae c1", "vertebra C1"),
        (r"vertebrae c2", "vertebra C2"),
        (r"vertebrae c3", "vertebra C3"),
        (r"vertebrae c4", "vertebra C4"),
        (r"vertebrae c5", "vertebra C5"),
        (r"vertebrae c6", "vertebra C6"),
        (r"vertebrae c7", "vertebra C7"),
        (r"vertebrae t1", "vertebra T1"),
        (r"vertebrae t2", "vertebra T2"),
        (r"vertebrae t3", "vertebra T3"),
        (r"vertebrae t4", "vertebra T4"),
        (r"vertebrae t5", "vertebra T5"),
        (r"vertebrae t6", "vertebra T6"),
        (r"vertebrae t7", "vertebra T7"),
        (r"vertebrae t8", "vertebra T8"),
        (r"vertebrae t9", "vertebra T9"),
        (r"vertebrae t10", "vertebra T10"),
        (r"vertebrae t11", "vertebra T11"),
        (r"vertebrae t12", "vertebra T12"),
        (r"vertebrae l1", "vertebra L1"),
        (r"vertebrae l2", "vertebra L2"),
        (r"vertebrae l3", "vertebra L3"),
        (r"vertebrae l4", "vertebra L4"),
        (r"vertebrae l5", "vertebra L5"),
        (r"vertebrae s1", "vertebra S1"),
        (r"vertebrae|vertebral", "vertebrae"),
        (r"skull", "skull"),
        (r"small bowel", "small bowel"),
        (r"colon", "colon"),
        (r"thyroid", "thyroid"),
        (r"arytenoids", "arytenoids"),
        (r"brainstem|brain stem", "brainstem"),
        (r"buccal mucosa", "buccal mucosa"),
        (r"oral cavity", "oral cavity"),
        (r"cricopharyngeal inlet", "cricopharyngeal inlet"),
        (r"larynx-glottis|glottic", "larynx glottis"),
        (r"larynx-supraglottic|supraglottic", "larynx supraglottis"),
        (r"lips", "lips"),
        (r"optic chiasm", "optic chiasm"),
        (r"pituitary", "pituitary gland"),
        (r"soleus", "soleus"),
        (r"gastrocnemius medialis", "gastrocnemius medialis"),
        (r"gastrocnemius lateralis", "gastrocnemius lateralis"),
        (r"non-enhancing tumor core", "non-enhancing tumor core"),
        (r"flair hyperintensity", "FLAIR hyperintensity"),
        (r"enhancing tissue", "enhancing tissue"),
        (r"resection cavity", "resection cavity"),
        (r"vestibular schwannoma", "vestibular schwannoma"),
        (r"head-neck cancer", "head-neck cancer"),
        (r"hepatic neoplasm|liver tumors|liver tumor", "liver tumor"),
        (r"covid-19|covid19", "COVID-19 infection"),
        (r"lymph node", "lymph node"),
        (r"pulmonary lesion|lung lesion", "lung lesion"),
        (r"stroke lesion", "stroke lesion"),
        (r"white matter hyperintensities", "white matter hyperintensities"),
        (r"gtvp|gtvn|tumor extent|brain tumor", "head/brain tumor"),
        (r"lesion delineation in whole body pet", "PET lesion"),
        (r"neural activity", "neural activity marker"),
        (r"brain", "brain"),
    ]
    for pat, name in rules:
        if re.search(pat, s):
            return name
    return str(prompt)


def dice_binary(gt_mask, pred_mask):
    gt_sum = int(gt_mask.sum())
    pred_sum = int(pred_mask.sum())
    denom = gt_sum + pred_sum
    if denom == 0:
        return float("nan")
    inter = int(np.logical_and(gt_mask, pred_mask).sum())
    return 2.0 * inter / denom


def load_rows(results_path):
    rows = []
    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_done(path):
    done = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                done.add(json.loads(line)["file"])
    return done


def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def per_label_rows(filename, gt, pred, prompts, source, case_metric):
    rows = []
    ids = sorted(int(k) for k in prompts if k != "instance_label")
    for label_id in ids:
        # Some validation files contain prompts for the full dataset taxonomy
        # but only annotate a subset of those labels. Such absent labels are
        # undefined for per-label Dice and must not be counted as model misses.
        if not np.any(gt == label_id):
            continue
        prompt = str(prompts[str(label_id)])
        dsc = dice_binary(gt == label_id, pred == label_id)
        if math.isnan(dsc):
            continue
        rows.append(
            {
                "file": filename,
                "dataset": dataset_name(filename),
                "task": "semantic",
                "label_id": label_id,
                "name": canonical_name(prompt),
                "prompt": prompt,
                "dice": round(float(dsc), 6),
                "case_dsc": case_metric,
                "source": source,
            }
        )
    return rows


def evaluate_case_prompt_chunked(
    model,
    img_path,
    gt_path,
    device,
    slice_batch_size,
    prompt_chunk_size,
    threshold=0.5,
    amp_dtype="",
):
    """Evaluate a multi-prompt case by splitting prompts to reduce GPU memory.

    BiomedParse 3D internally tiles image features by the number of prompts. For
    TotalSeg-style cases with many labels, prompt chunking lowers the peak GPU
    memory at the cost of extra forward passes. The final multiclass mask is
    assembled by streaming per-prompt probabilities against a 0.5 background.
    """
    npz_data = np.load(img_path, allow_pickle=True)
    imgs = npz_data["imgs"]
    text_prompts = npz_data["text_prompts"].item()

    ids = sorted(int(k) for k in text_prompts if k != "instance_label")
    imgs, pad_width, padded_size, valid_axis = process_input(imgs, 512)
    imgs = imgs.to(device).int()

    n_slices = int(imgs.shape[0])
    best_prob = torch.full((n_slices, 512, 512), 0.5, dtype=torch.float32)
    pred_labels = torch.zeros((n_slices, 512, 512), dtype=torch.int16)

    if amp_dtype == "fp16":
        autocast_dtype = torch.float16
    elif amp_dtype == "bf16":
        autocast_dtype = torch.bfloat16
    else:
        autocast_dtype = None

    for start in range(0, len(ids), prompt_chunk_size):
        chunk_ids = ids[start : start + prompt_chunk_size]
        text = "[SEP]".join(str(text_prompts[str(i)]) for i in chunk_ids)
        input_tensor = {"image": imgs.unsqueeze(0), "text": [text]}

        with torch.inference_mode():
            if autocast_dtype is None:
                output = model(input_tensor, mode="eval", slice_batch_size=slice_batch_size)
            else:
                with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                    output = model(input_tensor, mode="eval", slice_batch_size=slice_batch_size)

        mask_preds = output["predictions"]["pred_gmasks"]
        mask_preds = F.interpolate(
            mask_preds.float(),
            size=(512, 512),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        # Keep this chunk local to avoid holding all prompt logits on GPU.
        probs = postprocess(
            mask_preds,
            output["predictions"]["object_existence"],
            threshold=threshold,
            do_nms=False,
        ).detach().float().cpu()

        for local_idx, label_id in enumerate(chunk_ids):
            prob = probs[local_idx]
            update = prob > best_prob
            pred_labels[update] = int(label_id)
            best_prob[update] = prob[update]

        del input_tensor, output, mask_preds, probs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pred = process_output(pred_labels, pad_width, padded_size, valid_axis)
    gt = np.load(gt_path, allow_pickle=True)["gts"]
    metric = evaluate_segmentation(
        gt_npz=gt,
        seg_npz=pred,
        instance_label=int(text_prompts["instance_label"]),
        class_ids=ids,
    )
    return metric, pred


def summarize(rows, key_metric, task):
    groups = defaultdict(list)
    for r in rows:
        name = canonical_name(r.get("prompt", r.get("name", "")))
        groups[(name, r["dataset"])].append(r)
    summary = []
    for (name, dataset), vals in groups.items():
        nums = [float(v[key_metric]) for v in vals if is_number(v.get(key_metric))]
        if not nums:
            continue
        prompts = sorted(set(v.get("prompt", "") for v in vals if v.get("prompt")))
        summary.append(
            {
                "task": task,
                "name": name,
                "dataset": dataset,
                "prompt": " | ".join(prompts[:5]),
                "n": len(nums),
                "mean": float(np.mean(nums)),
                "median": float(np.median(nums)),
                "min": float(np.min(nums)),
                "max": float(np.max(nums)),
                "source": ",".join(sorted(set(v.get("source", "") for v in vals))),
            }
        )
    summary.sort(key=lambda x: (x["mean"], x["n"]), reverse=True)
    return summary


def summarize_unique_organs(label_rows, organ_summary):
    by_name = defaultdict(list)
    for r in label_rows:
        if r.get("task") == "semantic" and is_number(r.get("dice")):
            name = canonical_name(r.get("prompt", r.get("name", "")))
            by_name[name].append(r)

    best_by_name = {}
    for r in organ_summary:
        cur = best_by_name.get(r["name"])
        if cur is None or (r["mean"], r["n"]) > (cur["mean"], cur["n"]):
            best_by_name[r["name"]] = r

    rows = []
    for name, vals in by_name.items():
        scores = [float(v["dice"]) for v in vals if is_number(v.get("dice"))]
        if not scores:
            continue
        best = best_by_name.get(name, {})
        rows.append(
            {
                "name": name,
                "n": len(scores),
                "pooled_mean": float(np.mean(scores)),
                "pooled_median": float(np.median(scores)),
                "pooled_min": float(np.min(scores)),
                "pooled_max": float(np.max(scores)),
                "datasets": ",".join(sorted(set(v.get("dataset", "") for v in vals))),
                "best_dataset": best.get("dataset", ""),
                "best_mean": float(best.get("mean", float("nan"))),
                "best_n": int(best.get("n", 0) or 0),
                "best_source": best.get("source", ""),
            }
        )
    rows.sort(key=lambda x: (x["best_mean"], x["pooled_mean"], x["n"]), reverse=True)
    return rows


def write_tsv(path, rows):
    cols = ["task", "name", "dataset", "n", "mean", "median", "min", "max", "source", "prompt"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            out = []
            for c in cols:
                v = r.get(c, "")
                if isinstance(v, float):
                    v = f"{v:.6f}"
                out.append(str(v).replace("\t", " "))
            f.write("\t".join(out) + "\n")


CN_NAMES = {
    "right lung": "右肺",
    "left lung": "左肺",
    "liver": "肝脏",
    "spleen": "脾脏",
    "aorta": "主动脉",
    "prostate": "前列腺",
    "prostate transition zone": "前列腺移行区",
    "left ventricle": "左心室",
    "airway tree": "气道树",
    "right kidney": "右肾",
    "left kidney": "左肾",
    "heart": "心脏",
    "left atrium": "左心房",
    "right femur": "右股骨",
    "left femur": "左股骨",
    "brain": "脑",
    "stomach": "胃",
    "spinal cord": "脊髓",
    "inferior vena cava": "下腔静脉",
    "superior vena cava": "上腔静脉",
    "urinary bladder": "膀胱",
    "left gluteus medius": "左臀中肌",
    "right gluteus medius": "右臀中肌",
    "right autochthon": "右侧椎旁固有肌",
    "left autochthon": "左侧椎旁固有肌",
    "myocardium": "心肌",
    "right iliopsoas": "右髂腰肌",
    "left iliopsoas": "左髂腰肌",
    "right gluteus minimus": "右臀小肌",
    "left gluteus minimus": "左臀小肌",
    "trachea": "气管",
    "oral cavity": "口腔",
    "left brachiocephalic vein": "左头臂静脉",
    "right brachiocephalic vein": "右头臂静脉",
    "right gluteus maximus": "右臀大肌",
    "left gluteus maximus": "左臀大肌",
    "skull": "颅骨",
    "pancreas": "胰腺",
    "FLAIR hyperintensity": "FLAIR 高信号区",
    "esophagus": "食管",
    "right hip": "右髋骨",
    "left hip": "左髋骨",
    "brainstem": "脑干",
    "right parotid gland": "右腮腺",
    "left parotid gland": "左腮腺",
    "thyroid": "甲状腺",
    "right eyeball": "右眼球",
    "left eyeball": "左眼球",
    "vertebrae": "椎骨",
    "gallbladder": "胆囊",
    "duodenum": "十二指肠",
    "small bowel": "小肠",
    "colon": "结肠",
    "gallbladder": "胆囊",
    "esophagus": "食管",
    "thyroid": "甲状腺",
    "right parotid gland": "右腮腺",
    "left parotid gland": "左腮腺",
    "right eyeball": "右眼球",
    "left eyeball": "左眼球",
    "vertebrae": "椎骨",
    "brainstem": "脑干",
    "superior vena cava": "上腔静脉",
    "right iliac vein": "右髂静脉",
    "left iliac vein": "左髂静脉",
    "right iliac artery": "右髂动脉",
    "left iliac artery": "左髂动脉",
    "right hip": "右髋骨",
    "left hip": "左髋骨",
    "right clavicle": "右锁骨",
    "left clavicle": "左锁骨",
    "right scapula": "右肩胛骨",
    "left scapula": "左肩胛骨",
    "right humerus": "右肱骨",
    "left humerus": "左肱骨",
    "pulmonary vein": "肺静脉",
    "brachiocephalic trunk": "头臂干",
    "left atrial appendage": "左心耳",
    "right subclavian artery": "右锁骨下动脉",
    "left subclavian artery": "左锁骨下动脉",
    "right common carotid artery": "右颈总动脉",
    "left common carotid artery": "左颈总动脉",
    "right submandibular gland": "右下颌下腺",
    "left submandibular gland": "左下颌下腺",
    "right ventricle": "右心室",
    "intervertebral disc": "椎间盘",
    "sacrum": "骶骨",
    "soleus": "比目鱼肌",
    "gastrocnemius medialis": "腓肠肌内侧头",
    "gastrocnemius lateralis": "腓肠肌外侧头",
    "vestibular schwannoma": "前庭神经鞘瘤",
    "FLAIR hyperintensity": "FLAIR 高信号区",
    "non-enhancing tumor core": "非强化肿瘤核心",
    "enhancing tissue": "强化组织",
    "resection cavity": "术后切除腔",
}


def cn_name(name):
    return CN_NAMES.get(name, name)


def write_unique_tsv(path, rows):
    cols = [
        "chinese_name",
        "name",
        "n",
        "pooled_mean",
        "pooled_median",
        "pooled_min",
        "pooled_max",
        "datasets",
        "best_dataset",
        "best_mean",
        "best_n",
        "best_source",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            out = []
            for c in cols:
                v = cn_name(r.get("name", "")) if c == "chinese_name" else r.get(c, "")
                if isinstance(v, float):
                    v = f"{v:.6f}"
                out.append(str(v).replace("\t", " "))
            f.write("\t".join(out) + "\n")


def source_cn(source):
    mapping = {
        "rerun_prediction": "重跑预测后逐标签计算",
        "saved_prediction": "复用已保存预测逐标签计算",
        "full_survey_single_label_case_metric": "复用 full_survey 单标签病例指标",
        "full_survey_case_metric": "复用 full_survey 实例病例指标",
    }
    parts = [mapping.get(s, s) for s in str(source).split(",") if s]
    return "；".join(parts)


def missing_details(missing_multi, img_dir):
    by_dataset = defaultdict(int)
    unknown_pairs = defaultdict(int)
    unknown_names = defaultdict(int)
    for fn in missing_multi:
        ds = dataset_name(fn)
        by_dataset[ds] += 1
        img_path = Path(img_dir) / fn
        if not img_path.exists():
            continue
        prompts = np.load(img_path, allow_pickle=True)["text_prompts"].item()
        for k, prompt in prompts.items():
            if k == "instance_label":
                continue
            name = canonical_name(str(prompt))
            unknown_pairs[(ds, name)] += 1
            unknown_names[name] += 1
    ds_rows = sorted(by_dataset.items(), key=lambda x: (-x[1], x[0]))
    pair_rows = sorted(unknown_pairs.items(), key=lambda x: (-x[1], x[0][0], x[0][1]))
    return ds_rows, pair_rows, unknown_names


def write_report(path, organ_summary, unique_organs, tumor_summary, missing_multi, img_dir):
    organ_ok85 = [r for r in organ_summary if r["mean"] > 0.85]
    organ_ok75 = [r for r in organ_summary if r["mean"] >= 0.75]
    unique_ok85 = [r for r in unique_organs if r["best_mean"] > 0.85]
    unique_ok75 = [r for r in unique_organs if r["best_mean"] >= 0.75]
    unique_not_ok85 = [r for r in unique_organs if r["best_mean"] <= 0.85]
    pooled_unique_ok85 = [r for r in unique_organs if r["pooled_mean"] > 0.85]
    pooled_unique_ok75 = [r for r in unique_organs if r["pooled_mean"] >= 0.75]
    tumor_ok75 = [r for r in tumor_summary if r["mean"] >= 0.75]
    missing_by_dataset, unknown_pairs, unknown_names = missing_details(missing_multi, img_dir)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# BiomedParse full_survey 逐标签评估报告\n\n")
        f.write("本报告复用 full_survey 已有指标；对多标签语义分割病例，在已有预测或补跑预测的基础上逐标签计算 Dice。\n\n")
        f.write("## 总览\n\n")
        f.write(f"- 平均 Dice > 0.85 的器官/结构（器官名称去重，按最佳数据集证据）：{len(unique_ok85)} 种\n")
        f.write(f"- 已完成评估但平均 Dice <= 0.85 的器官/结构（器官名称去重，按最佳数据集证据）：{len(unique_not_ok85)} 种\n")
        f.write(f"- 平均 Dice >= 0.75 的器官/结构（器官名称去重，按最佳数据集证据）：{len(unique_ok75)} 种\n")
        f.write(f"- 平均 Dice > 0.85 的器官/结构（器官名称去重，跨数据集合并均值）：{len(pooled_unique_ok85)} 种\n")
        f.write(f"- 平均 Dice >= 0.75 的器官/结构（器官名称去重，跨数据集合并均值）：{len(pooled_unique_ok75)} 种\n")
        f.write(f"- 平均 Dice > 0.85 的数据集-器官/结构组合：{len(organ_ok85)} 个\n")
        f.write(f"- 平均 Dice >= 0.75 的数据集-器官/结构组合：{len(organ_ok75)} 个\n")
        f.write(f"- 平均 DSC_TP >= 0.75 的肿瘤/实例分割组：{len(tumor_ok75)} 个\n")
        f.write(f"- 尚未完成逐标签补跑的多标签语义病例：{len(missing_multi)} 例\n")
        f.write(f"- 尚未完成逐标签补跑的数据集：{len(missing_by_dataset)} 个\n")
        f.write(f"- 分割准确度仍未知的器官/结构名称：{len(unknown_names)} 个\n")
        f.write(f"- 分割准确度仍未知的数据集-器官/结构组合：{len(unknown_pairs)} 个\n\n")

        f.write("## 分割准确度达标的器官/结构（去重）\n\n")
        f.write("达标标准采用项目指标口径：平均 Dice > 0.85。同一个器官在多个数据集中出现时，只保留平均 Dice 最高的数据集作为依据，同时保留跨数据集合并均值供审阅。\n\n")
        f.write("| 中文名称 | 原始英文标签 | 最佳证据数据集 | 病例数 | 最佳平均 Dice | 跨数据集合并平均 Dice | 覆盖数据集 | 指标来源 |\n")
        f.write("|---|---|---:|---:|---:|---:|---|---|\n")
        for r in unique_ok85:
            f.write(
                f"| {cn_name(r['name'])} | {r['name']} | {r['best_dataset']} | {r['best_n']} | {r['best_mean']:.4f} | "
                f"{r['pooled_mean']:.4f} | {r['datasets']} | {source_cn(r['best_source'])} |\n"
            )

        f.write("\n## 已评估但未达标的器官/结构（去重）\n\n")
        f.write("未达标标准：按最佳数据集证据统计，平均 Dice <= 0.85。该表只列已经有逐标签 Dice 的器官/结构；仍缺补跑的放在后面的“分割准确度仍未知”部分。\n\n")
        f.write("| 中文名称 | 原始英文标签 | 最佳证据数据集 | 病例数 | 最佳平均 Dice | 跨数据集合并平均 Dice | 覆盖数据集 | 指标来源 |\n")
        f.write("|---|---|---:|---:|---:|---:|---|---|\n")
        for r in unique_not_ok85:
            f.write(
                f"| {cn_name(r['name'])} | {r['name']} | {r['best_dataset']} | {r['best_n']} | {r['best_mean']:.4f} | "
                f"{r['pooled_mean']:.4f} | {r['datasets']} | {source_cn(r['best_source'])} |\n"
            )

        f.write("\n## Dice > 0.85 的数据集-器官/结构组合\n\n")
        f.write("这一节保留每条结论的数据集来源；因此同一器官可能在不同数据集中重复出现。\n\n")
        f.write("| 器官/结构 | 数据集 | 病例数 | 平均 Dice | 最低 Dice | 指标来源 |\n")
        f.write("|---|---:|---:|---:|---:|---|\n")
        for r in organ_ok85:
            f.write(f"| {r['name']} | {r['dataset']} | {r['n']} | {r['mean']:.4f} | {r['min']:.4f} | {source_cn(r['source'])} |\n")

        f.write("\n## 肿瘤/实例分割结果\n\n")
        f.write("| 肿瘤/实例类别 | 数据集 | 病例数 | 平均 DSC_TP | 指标来源 |\n")
        f.write("|---|---:|---:|---:|---|\n")
        for r in tumor_summary:
            f.write(f"| {r['name']} | {r['dataset']} | {r['n']} | {r['mean']:.4f} | {source_cn(r['source'])} |\n")

        if missing_by_dataset:
            f.write("\n## 尚未完成逐标签补跑的数据集\n\n")
            f.write("| 数据集 | 未完成病例数 |\n")
            f.write("|---|---:|\n")
            for ds, n in missing_by_dataset:
                f.write(f"| {ds} | {n} |\n")

        if unknown_pairs:
            f.write("\n## 分割准确度仍未知的器官/结构\n\n")
            f.write("以下为仍缺逐标签 Dice 的数据集-器官/结构组合；同一器官在不同数据集或模态中单独计数。\n\n")
            f.write("| 数据集 | 器官/结构 | 涉及病例数 |\n")
            f.write("|---|---|---:|\n")
            for (ds, name), n in unknown_pairs:
                f.write(f"| {ds} | {name} | {n} |\n")

        if missing_multi:
            f.write("\n## 尚未完成逐标签补跑的病例\n\n")
            f.write("这些多标签语义分割病例还需要补跑预测后，才能给出严格的逐器官 Dice 结论。\n\n")
            for fn in missing_multi[:300]:
                f.write(f"- {fn}\n")
            if len(missing_multi) > 300:
                f.write(f"- ... 另有 {len(missing_multi) - 300} 例\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--img-dir", default=str(DEFAULT_IMG_DIR))
    parser.add_argument("--gt-dir", default=str(DEFAULT_GT_DIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--datasets", default="", help="Comma-separated dataset prefixes to rerun. Empty = all.")
    parser.add_argument("--max-rerun", type=int, default=0, help="0 = no limit")
    parser.add_argument("--slice-batch-size", type=int, default=1)
    parser.add_argument("--prompt-chunk-size", type=int, default=0, help="0 = run all prompts together; >0 splits prompts to lower GPU memory.")
    parser.add_argument("--amp", choices=["", "fp16", "bf16"], default="", help="Optional autocast dtype for prompt-chunked inference.")
    parser.add_argument("--reuse-only", action="store_true", help="Do not run model; only reuse existing full_survey/preds.")
    parser.add_argument("--cuda-device", default="", help="Example: 0. Empty keeps current CUDA_VISIBLE_DEVICES.")
    args = parser.parse_args()

    if args.cuda_device:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_device

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "preds"
    pred_dir.mkdir(exist_ok=True)
    per_case_path = out_dir / "per_case_label.jsonl"
    tumor_case_path = out_dir / "per_case_tumor.jsonl"
    missing_path = out_dir / "missing_multilabel_cases.json"

    rows = load_rows(Path(args.results))
    full_by_file = {r["file"]: r for r in rows}
    datasets_filter = {d.strip() for d in args.datasets.split(",") if d.strip()}

    done_labels = read_done(per_case_path)
    done_tumors = read_done(tumor_case_path)
    model = None
    rerun_count = 0
    missing_multi = []
    start = time.time()

    for idx, r in enumerate(rows, start=1):
        fn = r["file"]
        ds = dataset_name(fn)
        if datasets_filter and ds not in datasets_filter:
            continue
        img_path = Path(args.img_dir) / fn
        gt_path = Path(args.gt_dir) / fn
        if not img_path.exists() or not gt_path.exists():
            continue
        prompts = np.load(img_path, allow_pickle=True)["text_prompts"].item()
        ids = sorted(int(k) for k in prompts if k != "instance_label")
        is_instance = int(prompts.get("instance_label", -1)) == 1
        is_semantic = int(prompts.get("instance_label", -1)) == 0

        if is_instance and fn not in done_tumors and is_number(r.get("F1")):
            prompt = str(prompts[str(ids[0])]) if ids else ""
            append_jsonl(
                tumor_case_path,
                {
                    "file": fn,
                    "dataset": ds,
                    "task": "instance",
                    "label_id": ids[0] if ids else "",
                    "name": canonical_name(prompt),
                    "prompt": prompt,
                    "F1": r.get("F1"),
                    "DSC_TP": r.get("DSC_TP"),
                    "source": "full_survey_case_metric",
                },
            )
            continue

        if not is_semantic or fn in done_labels or not is_number(r.get("DSC")):
            continue

        if len(ids) == 1:
            prompt = str(prompts[str(ids[0])])
            append_jsonl(
                per_case_path,
                {
                    "file": fn,
                    "dataset": ds,
                    "task": "semantic",
                    "label_id": ids[0],
                    "name": canonical_name(prompt),
                    "prompt": prompt,
                    "dice": r["DSC"],
                    "case_dsc": r["DSC"],
                    "source": "full_survey_single_label_case_metric",
                },
            )
            continue

        pred_path = pred_dir / fn
        if pred_path.exists():
            gt = np.load(gt_path, allow_pickle=True)["gts"]
            pred = np.load(pred_path, allow_pickle=True)["segs"]
            for row in per_label_rows(fn, gt, pred, prompts, "saved_prediction", r["DSC"]):
                append_jsonl(per_case_path, row)
            continue

        if args.reuse_only:
            missing_multi.append(fn)
            continue

        if args.max_rerun and rerun_count >= args.max_rerun:
            missing_multi.append(fn)
            continue

        if model is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Loading model on {device}", flush=True)
            model = load_model(args.checkpoint, "biomedparse_3D").to(device).eval()
        try:
            torch.cuda.empty_cache()
            if args.prompt_chunk_size > 0 and len(ids) > args.prompt_chunk_size:
                metric, pred = evaluate_case_prompt_chunked(
                    model,
                    str(img_path),
                    str(gt_path),
                    device,
                    slice_batch_size=args.slice_batch_size,
                    prompt_chunk_size=args.prompt_chunk_size,
                    amp_dtype=args.amp,
                )
            else:
                metric, pred = evaluate_case(
                    model,
                    str(img_path),
                    str(gt_path),
                    device,
                    slice_batch_size=args.slice_batch_size,
                )
            np.savez_compressed(pred_path, segs=pred)
            gt = np.load(gt_path, allow_pickle=True)["gts"]
            for row in per_label_rows(fn, gt, pred, prompts, "rerun_prediction", metric["DSC"]):
                append_jsonl(per_case_path, row)
            rerun_count += 1
            print(
                json.dumps(
                    {"done": idx, "file": fn, "dataset": ds, "DSC": metric["DSC"], "rerun_count": rerun_count},
                    ensure_ascii=True,
                ),
                flush=True,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            missing_multi.append(fn)
            print(json.dumps({"file": fn, "error": "OOM"}, ensure_ascii=True), flush=True)
        except Exception as exc:
            torch.cuda.empty_cache()
            missing_multi.append(fn)
            print(json.dumps({"file": fn, "error": str(exc)[:200]}, ensure_ascii=True), flush=True)

    label_rows = []
    if per_case_path.exists():
        with open(per_case_path, "r", encoding="utf-8") as f:
            label_rows = [json.loads(line) for line in f if line.strip()]
    tumor_rows = []
    if tumor_case_path.exists():
        with open(tumor_case_path, "r", encoding="utf-8") as f:
            tumor_rows = [json.loads(line) for line in f if line.strip()]

    organ_summary = summarize(label_rows, "dice", "semantic")
    unique_organs = summarize_unique_organs(label_rows, organ_summary)
    tumor_summary = summarize(tumor_rows, "DSC_TP", "instance")
    write_tsv(out_dir / "organ_summary.tsv", organ_summary)
    write_unique_tsv(out_dir / "organ_unique_summary.tsv", unique_organs)
    write_tsv(out_dir / "tumor_summary.tsv", tumor_summary)
    with open(missing_path, "w", encoding="utf-8") as f:
        json.dump(sorted(set(missing_multi)), f, ensure_ascii=False, indent=2)
    write_report(out_dir / "PER_LABEL_REPORT.md", organ_summary, unique_organs, tumor_summary, sorted(set(missing_multi)), args.img_dir)

    print(
        json.dumps(
            {
                "label_rows": len(label_rows),
                "tumor_rows": len(tumor_rows),
                "organ_summary": len(organ_summary),
                "tumor_summary": len(tumor_summary),
                "missing_multi": len(set(missing_multi)),
                "rerun_count": rerun_count,
                "elapsed_sec": round(time.time() - start, 2),
                "out_dir": str(out_dir),
            },
            ensure_ascii=True,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
