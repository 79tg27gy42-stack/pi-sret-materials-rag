"""Score a completed Phi extraction audit annotation sheet."""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
from pathlib import Path

if __package__:
    from .inputs import inputs
else:
    from inputs import inputs

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = inputs() / "data/audits/extraction_gold_audit.csv"
DEFAULT_OUT = ROOT / "results" / "reproduced_extraction_audit"
CATEGORIES = ["material", "formula", "numeric_value", "unit", "property", "phase", "structure", "method", "evidence", "qualifier"]


def _normalise(category: str, value: str) -> str:
    text = " ".join(value.strip().lower().split())
    if category == "numeric_value":
        try:
            number = Decimal(text.replace("−", "-"))
            if not number:
                return "0"
            fixed = format(number, "f")
            return fixed.rstrip("0").rstrip(".") if "." in fixed else fixed
        except InvalidOperation:
            return text
    if category == "unit":
        return {"kelvin": "k", "ev per atom": "ev/atom", "ev / atom": "ev/atom"}.get(text, text)
    return text


def _items(category: str, value: object) -> set[str]:
    if pd.isna(value):
        return set()
    return {_normalise(category, item) for item in str(value).split(";") if item.strip()}


def _metrics(tp: int, fp: int, fn: int) -> dict[str, float | int | None]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision is None and recall is None:
        f1 = None
    elif (precision or 0.0) + (recall or 0.0) == 0:
        f1 = 0.0
    else:
        f1 = 2 * float(precision) * float(recall) / (float(precision) + float(recall))
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def evaluate(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(columns={"predicted_value": "predicted_numeric_value", "gold_value": "gold_numeric_value"})
    if not frame.columns.is_unique:
        raise ValueError("Duplicate field columns in annotation sheet")
    complete = frame["annotation_complete"].astype(str).str.strip().str.lower().isin({"yes", "true", "1"})
    if not complete.all():
        raise ValueError(f"Extraction audit is incomplete: {int((~complete).sum())} rows require annotation_complete=yes.")
    rows = []
    totals = {"tp": 0, "fp": 0, "fn": 0}
    for category in CATEGORIES:
        tp = fp = fn = gold_count = predicted_count = 0
        for row in frame.itertuples(index=False):
            predicted_value = getattr(row, f"pred_{category}", getattr(row, f"predicted_{category}", ""))
            gold_value = getattr(row, f"gold_{category}", "")
            predicted = _items(category, predicted_value)
            gold = _items(category, gold_value)
            tp += len(predicted & gold)
            fp += len(predicted - gold)
            fn += len(gold - predicted)
            gold_count += len(gold)
            predicted_count += len(predicted)
        metric = _metrics(tp, fp, fn)
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        rows.append({"extraction_type": category, "gold_n": gold_count, "pred_n": predicted_count, **metric})
    rows.append({"extraction_type": "overall_micro", "gold_n": None, "pred_n": None, **_metrics(**totals)})
    return pd.DataFrame(rows)


def reextract(frame: pd.DataFrame) -> pd.DataFrame:
    """Regenerate only predictions, preserving all reference fields and source text."""
    if __package__:
        from .build_extraction_audit_template import _predict
    else:
        from build_extraction_audit_template import _predict
    result = frame.copy()
    if frame["record_id"].duplicated().any() or frame["record_id"].eq("").any():
        raise ValueError("Each response must have a unique nonempty record_id")
    predictions = [_predict(q, a) for q, a in zip(frame["question"], frame["answer"])]
    for category in CATEGORIES:
        result["pred_" + category] = [row["predicted_" + category] for row in predictions]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archived", action="store_true", help="Score the supplied prediction columns")
    source.add_argument("--reextract", action="store_true", help="Re-extract from answer text. Default for the bundled audit.")
    args = parser.parse_args()
    frame = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    if args.reextract or (not args.archived and args.input.resolve() == DEFAULT_INPUT.resolve()):
        frame = reextract(frame)
    result = evaluate(frame)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "extraction_predictions.csv", index=False)
    result.to_csv(args.output_dir / "extraction_audit_results.csv", index=False)
    print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
