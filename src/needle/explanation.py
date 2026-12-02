"""Reproducible global and actual-outcome local explanations."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .features import BEHAVIORAL_FEATURES
from .modeling import SEED


def explain(model, frame, labels, scores, threshold, output):
    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(len(frame), min(1000, len(frame)), replace=False))
    predictions = scores >= threshold
    locals_ = {}
    for name, truth, prediction in [('TP', 1, 1), ('TN', 0, 0), ('FP', 0, 1), ('FN', 1, 0)]:
        candidates = np.flatnonzero((np.asarray(labels) == truth) & (predictions == prediction))
        if len(candidates):
            # Middle score within each outcome: avoids choosing spectacular extremes.
            locals_[name] = int(candidates[np.argmin(abs(scores[candidates] - np.median(scores[candidates])))])
    positions = np.unique(np.r_[sample, list(locals_.values())]).astype(int)
    x = model.transform(frame.iloc[positions])
    if model.family == 'lightgbm':
        contributions = model.estimator.booster_.predict(x, pred_contrib=True)
        values, baseline = contributions[:, :-1], contributions[:, -1]
        names, scale = model.columns, 'raw margin (log-odds)'
        target_score = model.estimator.booster_.predict(x, raw_score=True)
    elif model.family == 'forest':
        import shap
        dense = x.toarray() if hasattr(x, 'toarray') else x
        shap_values = shap.TreeExplainer(model.estimator)(dense, check_additivity=True)
        values = shap_values.values[:, :, 1]
        baseline = shap_values.base_values[:, 1]
        names = list(model.preprocessor.get_feature_names_out())
        scale = 'uncalibrated class-1 score'
        target_score = model.estimator.predict_proba(x)[:, 1]
    else:
        dense = x.toarray() if hasattr(x, 'toarray') else x
        values = dense * model.estimator.coef_[0]
        baseline = np.full(len(x), model.estimator.intercept_[0]) if not hasattr(x, 'toarray') else np.full(x.shape[0], model.estimator.intercept_[0])
        names = list(model.preprocessor.get_feature_names_out())
        scale = 'raw margin (log-odds), linear contributions'
        target_score = model.estimator.decision_function(x)
        pd.DataFrame({'feature': names, 'coefficient': model.estimator.coef_[0]}).to_csv(output / 'coefficients.csv', index=False)
    np.testing.assert_allclose(baseline + values.sum(axis=1), target_score, rtol=1e-5, atol=1e-5)
    # Aggregate one-hot levels and missingness indicators back to original variables.
    origins = []
    for name in names:
        clean = name.split('__')[-1].removeprefix('missingindicator_')
        match = next((c for c in sorted(model.columns, key=len, reverse=True)
                      if clean == c or clean.startswith(c + '_')), None)
        origins.append(match or clean)
    aggregated = pd.DataFrame(values.T).groupby(origins, sort=False).sum().T
    aggregated.columns.name = None
    global_values = aggregated.iloc[np.searchsorted(positions, sample)]
    importance = global_values.abs().mean().sort_values(ascending=False)
    pd.DataFrame({'mean_abs_contribution': importance,
                  'mean_signed_contribution': global_values.mean()}).to_csv(output / 'global_importance.csv')
    importance.head(20).sort_values().plot.barh(figsize=(9, 7), color='#326a91')
    plt.xlabel('Mean absolute contribution'); plt.title(f'Global explanation: {scale}')
    plt.tight_layout(); plt.savefig(output / 'figures/08_global_importance.png', dpi=150); plt.close()
    top = importance.head(10).index
    fig, axes = plt.subplots(len(top), 1, figsize=(9, max(5, len(top)*.65)), sharex=True)
    for ax, feature in zip(np.atleast_1d(axes), top):
        raw = frame.iloc[sample][feature]
        if pd.api.types.is_numeric_dtype(raw):
            color = raw.rank(pct=True).fillna(.5).to_numpy()
        else:
            color = np.full(len(raw), .5)
        ax.scatter(global_values[feature], rng.uniform(-.25, .25, len(sample)), c=color,
                   cmap='coolwarm', vmin=0, vmax=1, s=5, alpha=.5)
        ax.axvline(0, color='grey', lw=.5); ax.set_yticks([]); ax.set_ylabel(feature, rotation=0, ha='right', fontsize=7)
    axes[-1].set_xlabel(f'Signed contribution: {scale}; blue = low, red = high (numeric)')
    fig.tight_layout(); fig.savefig(output / 'figures/09_signed_contributions.png', dpi=150); plt.close(fig)
    groups = {'behavior': [], 'identifiers': [], 'transaction': []}
    for c in aggregated:
        group = 'behavior' if c in BEHAVIORAL_FEATURES else 'identifiers' if c in ('customer','merchant') else 'transaction'
        groups[group].append(c)
    group_importance = {g: float(global_values[cols].abs().sum(axis=1).mean()) for g, cols in groups.items()}
    records = []
    for outcome, position in locals_.items():
        i = int(np.searchsorted(positions, position))
        row = aggregated.iloc[i]
        selected = row.loc[row.abs().nlargest(12).index].sort_values()
        selected.plot.barh(figsize=(9, 5), color=['#bd503d' if v>0 else '#326a91' for v in selected])
        plt.title(f'{outcome} | row {frame.index[position]} | score {scores[position]:.4f} | threshold {threshold:.4f}')
        plt.xlabel(scale); plt.tight_layout(); plt.savefig(output / f'figures/local_{outcome}.png', dpi=150); plt.close()
        records.append(dict(outcome=outcome, row_id=int(frame.index[position]), label=int(np.asarray(labels)[position]),
                            score=float(scores[position]), baseline=float(baseline[i]),
                            contributions={k: float(v) for k,v in row.items()},
                            features={k: (None if pd.isna(v) else v) for k,v in frame.iloc[position][model.columns].items()}))
    details = dict(scale=scale, global_sample='Uniform seed 42, up to 1000 temporal test rows',
                   global_row_ids=frame.index[sample].tolist(), local_sampling='Closest to median score within each TP/TN/FP/FN group; first row breaks ties',
                   group_mean_absolute_contributions=group_importance, local=records,
                   unavailable_outcomes=sorted(set(['TP','TN','FP','FN'])-set(locals_)),
                   additivity_max_error=float(np.max(abs(baseline+values.sum(axis=1)-target_score))))
    (output / 'explanations.json').write_text(json.dumps(details, indent=2, ensure_ascii=False, default=str))
