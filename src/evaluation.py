from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
)


def evaluate_predictions(
    y_true,
    y_pred,
    scores=None,
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true, y_pred,
            zero_division=0,
        ),

        "recall": recall_score(
            y_true, y_pred,
            zero_division=0,
        ),

        "f1": f1_score(
            y_true, y_pred,
            zero_division=0,
        ),

        "fpr": fp / (fp + tn)
        if fp + tn else 0,

        "fnr": fn / (fn + tp)
        if fn + tp else 0,

        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }

    if scores is not None:

        metrics["roc_auc"] = roc_auc_score(
            y_true,
            scores,
        )

    return metrics


def select_threshold(y_true, scores):

    import numpy as np

    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = (
        precision_recall_curve(y_true, scores)
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))

    return (
        float(thresholds[best_index]),
        float(f1_values[best_index]),
    )

def select_fpr_threshold(
    y_true,
    scores,
    target_fpr=0.05,
):

    import numpy as np

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    benign_scores = np.sort(
        scores[y_true == 0]
    )

    if len(benign_scores) == 0:
        raise ValueError(
            "No benign validation samples."
        )

    if not 0 <= target_fpr < 1:
        raise ValueError("Invalid target FPR.")

    max_fp = int(
        np.floor(
            target_fpr * len(benign_scores)
        )
    )

    index = len(benign_scores) - max_fp - 1

    threshold = np.nextafter(
        float(benign_scores[index]),
        np.inf,
    )

    return float(threshold)