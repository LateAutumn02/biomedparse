import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)

from src.CVPR25_text_eval import evaluate_segmentation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--pred", required=True)
    args = parser.parse_args()

    img = np.load(args.img, allow_pickle=True)
    gt = np.load(args.gt, allow_pickle=True)["gts"]
    pred = np.load(args.pred, allow_pickle=True)["segs"]
    text_prompts = img["text_prompts"].item()
    ids = sorted(int(k) for k in text_prompts.keys() if k != "instance_label")
    metric = evaluate_segmentation(
        gt_npz=gt,
        seg_npz=pred,
        instance_label=int(text_prompts["instance_label"]),
        class_ids=ids,
    )
    print(metric)


if __name__ == "__main__":
    main()
