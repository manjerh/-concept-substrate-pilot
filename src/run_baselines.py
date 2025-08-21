import json, os
from collections import Counter

DATA_DIR = "data"
RESULTS_DIR = "results"

def load_jsonl(path):
    rows = []
    with open(path, "r") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

def majority_predict(train_rows):
    labels = [r["label"] for r in train_rows]
    maj = Counter(labels).most_common(1)[0][0]
    return maj

def f1_score(y_true, y_pred):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    if tp == 0 and (fp > 0 or fn > 0): return 0.0
    if tp == 0 and fp == 0 and fn == 0: return 1.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0: return 0.0
    return 2 * precision * recall / (precision + recall)

def accuracy(y_true, y_pred):
    return sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true)

def candidates_from(train_rows):
    values = {
        "color": sorted({r["color"] for r in train_rows}),
        "shape": sorted({r["shape"] for r in train_rows}),
        "size":  sorted({r["size"]  for r in train_rows}),
    }
    cands = []
    for attr, vals in values.items():
        for v in vals:
            cands.append((attr, v))
    return cands

def apply_rule(rule_predicates, row):
    for (attr, val) in rule_predicates:
        if row[attr] == val:
            return 1
    return 0

def greedy_rule(train_rows, max_terms=2):
    cands = candidates_from(train_rows)
    selected = []
    best_f1 = -1.0

    y_true = [r["label"] for r in train_rows]

    while len(selected) < max_terms:
        best_local = None
        best_local_f1 = best_f1
        for cand in cands:
            trial = selected + [cand]
            y_pred = [apply_rule(trial, r) for r in train_rows]
            f1 = f1_score(y_true, y_pred)
            if f1 > best_local_f1:
                best_local_f1 = f1
                best_local = cand
        if best_local is None:
            break
        selected.append(best_local)
        best_f1 = best_local_f1
        cands = [c for c in cands if c != best_local]

    return selected

def format_rule_text(rule):
    if not rule:
        return "IF (no predicate) THEN class=0"
    parts = [f"{attr}=={val}" for (attr, val) in rule]
    cond = " OR ".join(parts)
    return f"IF ({cond}) THEN class=1 ELSE class=0"

def eval_model(predict_fn, rows):
    y_true = [r["label"] for r in rows]
    y_pred = predict_fn(rows)
    def acc(y_true, y_pred):
        return sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true)
    def f1(y_true, y_pred):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
        if tp == 0 and (fp > 0 or fn > 0): return 0.0
        if tp == 0 and fp == 0 and fn == 0: return 1.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        if precision + recall == 0: return 0.0
        return 2 * precision * recall / (precision + recall)
    return {"accuracy": acc(y_true, y_pred), "f1": f1(y_true, y_pred)}

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train = load_jsonl(os.path.join(DATA_DIR, "train.jsonl"))
    test_id = load_jsonl(os.path.join(DATA_DIR, "test_id.jsonl"))
    test_ood = load_jsonl(os.path.join(DATA_DIR, "test_ood.jsonl"))

    maj_label = max([0,1], key=[r["label"] for r in train].count)
    maj_predict_fn = lambda rows: [maj_label for _ in rows]
    def eval_split(predict_fn, rows):
        y_true = [r["label"] for r in rows]
        y_pred = predict_fn(rows)
        return {
            "accuracy": sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true),
            "f1": (lambda yt, yp: (
                (lambda tp, fp, fn: (
                    0.0 if (tp==0 and (fp>0 or fn>0)) else 
                    (1.0 if (tp==0 and fp==0 and fn==0) else
                     (0.0 if (tp+fp==0 or tp+fn==0) else 2*(tp/(tp+fp))*(tp/(tp+fn))/((tp/(tp+fp))+(tp/(tp+fn)))))
                ))(
                    sum(1 for yt1, yp1 in zip(yt, yp) if yt1==1 and yp1==1),
                    sum(1 for yt1, yp1 in zip(yt, yp) if yt1==0 and yp1==1),
                    sum(1 for yt1, yp1 in zip(yt, yp) if yt1==1 and yp1==0)
                )
            ))(y_true, y_pred)
        }
    maj_id = eval_split(maj_predict_fn, test_id)
    maj_ood = eval_split(maj_predict_fn, test_ood)

    # Greedy rule
    def candidates_from(rows):
        values = {
            "color": sorted({r["color"] for r in rows}),
            "shape": sorted({r["shape"] for r in rows}),
            "size":  sorted({r["size"]  for r in rows}),
        }
        cands = []
        for a, vs in values.items():
            for v in vs:
                cands.append((a,v))
        return cands
    def apply_rule(rule, row):
        return 1 if any(row[a]==v for (a,v) in rule) else 0
    def greedy_rule(rows, max_terms=2):
        cands = candidates_from(rows)
        selected, best_f1 = [], -1.0
        y_true = [r["label"] for r in rows]
        def f1(yp):
            tp = sum(1 for yt, yp1 in zip(y_true, yp) if yt==1 and yp1==1)
            fp = sum(1 for yt, yp1 in zip(y_true, yp) if yt==0 and yp1==1)
            fn = sum(1 for yt, yp1 in zip(y_true, yp) if yt==1 and yp1==0)
            if tp == 0 and (fp > 0 or fn > 0): return 0.0
            if tp == 0 and fp == 0 and fn == 0: return 1.0
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            if precision + recall == 0: return 0.0
            return 2 * precision * recall / (precision + recall)
        while len(selected) < max_terms:
            best_local, best_local_f1 = None, best_f1
            for cand in cands:
                trial = selected + [cand]
                y_pred = [apply_rule(trial, r) for r in rows]
                val = f1(y_pred)
                if val > best_local_f1:
                    best_local, best_local_f1 = cand, val
            if best_local is None:
                break
            selected.append(best_local)
            best_f1 = best_local_f1
            cands = [c for c in cands if c != best_local]
        return selected
    rule = greedy_rule(train, max_terms=2)
    rule_text = "IF (" + " OR ".join([f"{a}=={v}" for (a,v) in rule]) + ") THEN class=1 ELSE class=0" if rule else "IF (no predicate) THEN class=0"
    rule_predict_fn = lambda rows: [1 if any(r[a]==v for (a,v) in rule) else 0 for r in rows]

    def eval_model(predict_fn, rows):
        y_true = [r["label"] for r in rows]
        y_pred = predict_fn(rows)
        acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true)
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
        if tp == 0 and (fp > 0 or fn > 0):
            f1 = 0.0
        elif tp == 0 and fp == 0 and fn == 0:
            f1 = 1.0
        else:
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        return {"accuracy": acc, "f1": f1}

    rule_id = eval_model(rule_predict_fn, test_id)
    rule_ood = eval_model(rule_predict_fn, test_ood)

    metrics = {
        "majority": {
            "id_accuracy": round(maj_id["accuracy"], 4),
            "id_f1": round(maj_id["f1"], 4),
            "ood_accuracy": round(maj_ood["accuracy"], 4),
            "ood_f1": round(maj_ood["f1"], 4)
        },
        "greedy_rule": {
            "selected_rule": rule_text,
            "id_accuracy": round(rule_id["accuracy"], 4),
            "id_f1": round(rule_id["f1"], 4),
            "ood_accuracy": round(rule_ood["accuracy"], 4),
            "ood_f1": round(rule_ood["f1"], 4)
        }
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(RESULTS_DIR, "report.md"), "w") as f:
        f.write("# Concept-Substrate Pilot — Report\n\n")
        f.write("**Learned rule (greedy):**\n\n> " + rule_text + "\n\n")
        f.write("**Metrics:**\n\n")
        f.write("**Majority baseline**\n")
        f.write(f"- ID:  accuracy={metrics['majority']['id_accuracy']}, F1={metrics['majority']['id_f1']}\n")
        f.write(f"- OOD: accuracy={metrics['majority']['ood_accuracy']}, F1={metrics['majority']['ood_f1']}\n\n")
        f.write("**Greedy concept rule**\n")
        f.write(f"- ID:  accuracy={metrics['greedy_rule']['id_accuracy']}, F1={metrics['greedy_rule']['id_f1']}\n")
        f.write(f"- OOD: accuracy={metrics['greedy_rule']['ood_accuracy']}, F1={metrics['greedy_rule']['ood_f1']}\n\n")
        f.write("_Reproducibility: standard library only; fixed generation seed in `src/prepare_data.py`._\n")

    print("Wrote results/metrics.json and results/report.md")
    print(rule_text)

if __name__ == "__main__":
    main()
