"""Strictly earlier-step behavior; no label-dependent calculations."""
import numpy as np
import pandas as pd
from .data import enrich_transactions, ENRICHMENT_COLUMNS

ADDITIONAL_FEATURES = (
    'customer_prior_mean_amount', 'customer_prior_std_amount',
    'amount_to_customer_prior_mean', 'amount_customer_prior_zscore',
    'customer_count_last_5', 'customer_spend_last_5',
    'customer_count_last_20', 'customer_spend_last_20',
    'customer_steps_since_previous', 'pair_steps_since_previous',
    'merchant_prior_mean_amount',
)
BEHAVIORAL_FEATURES = (*ENRICHMENT_COLUMNS, *ADDITIONAL_FEATURES)
FEATURE_SETS = {
    'E1': ['amount', 'category'],
    'E2': ['amount', 'category', 'age', 'gender'],
    'E3': ['amount', 'category', 'age', 'gender', *BEHAVIORAL_FEATURES],
    'E4': ['amount', 'category', 'age', 'gender', *BEHAVIORAL_FEATURES, 'customer', 'merchant'],
    'E5': ['customer', 'merchant'],
}
CATEGORICAL = ['category', 'age', 'gender', 'customer', 'merchant']


def build_features(prepared):
    """Preserve input index/order, add three historical counts and 11 features.

    Windows are [step-window, step). Sample SD uses n-1 and needs n>=2.
    Undefined means, SD, ratios, z-scores and recencies remain NaN.
    Empty windows/count histories are legitimately zero.
    """
    out = enrich_transactions(prepared)
    # Reset only the working index: joins must never depend on input index uniqueness.
    work = prepared[['step', 'customer', 'merchant', 'amount']].reset_index(drop=True)
    work['_square'] = work.amount ** 2
    for keys, prefix in [(['customer'], 'customer'), (['merchant'], 'merchant'),
                         (['customer', 'merchant'], 'pair')]:
        cols = [*keys, 'step']
        agg = work.groupby(cols, observed=True, sort=True).agg(
            count=('amount', 'size'), total=('amount', 'sum'), square=('_square', 'sum')
        ).reset_index()
        group = agg.groupby(keys, observed=True, sort=False)
        prior = group[['count', 'total', 'square']].cumsum() - agg[['count', 'total', 'square']]
        agg['mean'] = prior.total / prior['count'].replace(0, np.nan)
        if prefix == 'customer':
            numerator = prior.square - prior.total ** 2 / prior['count'].replace(0, np.nan)
            agg['std'] = np.sqrt(numerator.clip(lower=0) / (prior['count'] - 1).where(prior['count'] >= 2))
        agg['recency'] = agg.step - group.step.shift(1)
        if prefix == 'customer':
            # One vectorized search per customer, not per transaction.
            for window in (5, 20):
                counts = np.zeros(len(agg), dtype=np.int64)
                spending = np.zeros(len(agg))
                for positions in group.indices.values():
                    steps = agg.step.to_numpy()[positions]
                    left = np.searchsorted(steps, steps - window, side='left')
                    for field, dest in [('count', counts), ('total', spending)]:
                        values = agg[field].to_numpy()[positions]
                        cumulative = np.r_[0, np.cumsum(values)]
                        dest[positions] = cumulative[:-1] - cumulative[left]
                agg[f'count_{window}'] = counts
                agg[f'spend_{window}'] = spending
        lookup = agg.set_index(cols)
        aligned = lookup.reindex(pd.MultiIndex.from_frame(work[cols]))
        if prefix in ('customer', 'merchant'):
            out[f'{prefix}_prior_mean_amount'] = aligned['mean'].to_numpy()
        if prefix == 'customer':
            out['customer_prior_std_amount'] = aligned['std'].to_numpy()
            out['customer_steps_since_previous'] = aligned.recency.to_numpy()
            for window in (5, 20):
                out[f'customer_count_last_{window}'] = aligned[f'count_{window}'].to_numpy(dtype='int64')
                out[f'customer_spend_last_{window}'] = aligned[f'spend_{window}'].to_numpy()
        if prefix == 'pair':
            out['pair_steps_since_previous'] = aligned.recency.to_numpy()
    mean = out.customer_prior_mean_amount
    std = out.customer_prior_std_amount
    out['amount_to_customer_prior_mean'] = out.amount / mean.where(mean > 0)
    out['amount_customer_prior_zscore'] = (out.amount - mean) / std.where(std > 0)
    if np.isinf(out[list(BEHAVIORAL_FEATURES)].to_numpy()).any():
        raise ValueError('Infinite historical features')
    return out


def temporal_masks(frame):
    if not frame.step.between(0, 179).all():
        raise ValueError('Expected BankSim steps 0..179')
    return {
        'train': frame.step.between(0, 119).to_numpy(),
        'validation': frame.step.between(120, 143).to_numpy(),
        'test': frame.step.between(144, 179).to_numpy(),
    }
