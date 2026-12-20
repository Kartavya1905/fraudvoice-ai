"""Evaluate the semantic engine + fusion on the intent set (text only).

Usage: python scripts/eval_semantic.py dev     (used while developing rules)
       python scripts/eval_semantic.py test    (run once, after rules are frozen)
Mapping for scoring: caution HIGH_RISK/CAUTION -> "suspicious";
INSUFFICIENT_EVIDENCE -> "ambiguous"; LOW_RISK -> "legit".
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.contracts import CautionLevel, QualityStatus, ResultOrigin, Status, TranscriptResult  # noqa: E402
from src.evaluation import binary_report  # noqa: E402
from src.fusion import fuse  # noqa: E402
from src.semantic import analyze_transcript  # noqa: E402

MAP = {CautionLevel.HIGH_RISK: "suspicious", CautionLevel.CAUTION: "suspicious",
       CautionLevel.INSUFFICIENT_EVIDENCE: "ambiguous", CautionLevel.LOW_RISK: "legit",
       CautionLevel.ANALYSIS_UNAVAILABLE: "ambiguous"}


def main(split: str) -> int:
    rows = [json.loads(l) for l in open(ROOT / "data/evaluation/intent_set.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["split"] == split]
    out, errors = [], []
    for r in rows:
        tr = TranscriptResult(Status.AVAILABLE, r["text"], (), "reference_text", ResultOrigin.LOCAL)
        sem = analyze_transcript(r["text"])
        a = fuse(None, tr, sem, QualityStatus.GOOD)
        pred = MAP[a.caution_level]
        out.append({"id": r["id"], "label": r["label"], "subtype": r["subtype"], "pred": pred,
                    "caution": a.caution_level.value, "rule": a.policy_rule_id, "semantic_risk": sem.risk.value,
                    "direct": list(sem.direct_categories)})
        if pred != r["label"]:
            errors.append(out[-1] | {"text": r["text"]})
    labels = ["suspicious", "legit", "ambiguous"]
    confusion = {t: {p: sum(1 for o in out if o["label"] == t and o["pred"] == p) for p in labels} for t in labels}
    binary = binary_report([1 if o["label"] == "suspicious" else 0 for o in out],
                           [1 if o["pred"] == "suspicious" else 0 for o in out])
    acc3 = sum(o["label"] == o["pred"] for o in out) / len(out)
    res = {"split": split, "n": len(out), "label_counts": Counter(o["label"] for o in out),
           "three_class_accuracy": acc3, "confusion_rows_true_cols_pred": confusion,
           "binary_suspicious_vs_rest": binary, "errors": errors, "per_item": out}
    dest = ROOT / "artifacts/evaluation" / f"semantic_eval_{split}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("split", "n", "three_class_accuracy", "confusion_rows_true_cols_pred",
                                          "binary_suspicious_vs_rest")}, indent=1))
    for e in errors:
        print(f"MISS {e['id']} true={e['label']} pred={e['pred']} rule={e['rule']} direct={e['direct']} :: {e['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
