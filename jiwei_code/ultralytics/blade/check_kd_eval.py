"""Self-test COCO matching and operating points with perfect detections and tied scores."""

import eval_kd as e


def check():
    dets = [
        dict(image_id=a["image_id"], category_id=a["category_id"], score=0.9, bbox=a["bbox"])
        for a in e.truth["annotations"]
    ]
    for split, row in e.evaluate_dets(dets).items():
        assert abs(row["mAP50_95"] - 100) < 1e-6 and row["R_lt16"] == 100
        print(split, row["n_img"], row["n_gt"], "perfect AP and recall")
    fp = dict(image_id=0, category_id=2, bbox=[0, 0, 1, 1], score=0.91)
    hits, errors, threshold = e.match([fp] * 49 + dets + [dict(fp, score=0.88)] * 3)
    assert len(errors) == 49 and len(hits) == 353 and threshold == 0.9
    assert e.match([fp] * 50 + dets) == (set(), [], None)
    print("49 false positives and tied scores OK")


if __name__ == "__main__":
    check()
