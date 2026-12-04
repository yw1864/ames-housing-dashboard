"""Check saved evidence and arithmetic without training or scoring models."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def rows(path):
    with (ROOT / 'data' / path).open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))

def close(actual, expected):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-8):
        raise AssertionError(f'Expected {expected}; found {actual}')

def main():
    manifest = json.loads((ROOT / 'data/source_manifest.json').read_text())
    for entry in manifest['files']:
        assert hashlib.sha256((ROOT / entry['path']).read_bytes()).hexdigest() == entry['sha256'], entry['path']
    development = {r['model']: r for r in rows('C/overall_metrics.csv')}
    oof = rows('B/oof_predictions.csv')
    assert len(oof) == 5 * 1168
    models = set(development)
    assert len(models) == 5
    outcomes = {}
    for model in models:
        observations = [r for r in oof if r['model'] == model]
        assert len(observations) == len({r['Id'] for r in observations}) == 1168
        fold_sizes = Counter(int(r['fold']) for r in observations)
        assert [fold_sizes[k] for k in range(1, 6)] == [234, 234, 234, 233, 233]
        for r in observations:
            current = (r['fold'], float(r['SalePrice']), float(r['actual_log_price']))
            if r['Id'] in outcomes:
                assert outcomes[r['Id']] == current
            outcomes[r['Id']] = current
        close(development[model]['log_RMSE'], math.sqrt(sum((float(r['actual_log_price']) - float(r['predicted_log_price'])) ** 2 for r in observations) / 1168))
        close(development[model]['MAE_USD'], sum(abs(float(r['SalePrice']) - float(r['predicted_price'])) for r in observations) / 1168)
        close(development[model]['MAPE_pct'], sum(abs(float(r['SalePrice']) - float(r['predicted_price'])) / float(r['SalePrice']) for r in observations) / 1168 * 100)
    holdout = {r['model']: r for r in rows('D/holdout_metrics.csv')}
    assert set(holdout) == models
    assert all(int(r['n_holdout']) == 292 for r in holdout.values())
    for r in rows('D/development_vs_holdout.csv'):
        for metric in ['log_RMSE', 'MAE_USD']:
            close(r[metric], holdout[r['model']][metric])
            close(r['development_OOF_' + metric], development[r['model']][metric])
    for r in rows('D/holdout_pairwise_bootstrap.csv'):
        close(r['difference'], float(holdout[r['candidate']][r['metric']]) - float(holdout[r['reference']][r['metric']]))
        assert (float(r['ci_low']) <= 0 <= float(r['ci_high'])) == (r['interval_contains_zero'].lower() == 'true')
        assert int(r['bootstrap_replicates']) == 5000
    for r in rows('D/holdout_metric_intervals.csv'):
        close(r['point_estimate'], holdout[r['model']][r['metric']])
        assert float(r['ci_low']) <= float(r['point_estimate']) <= float(r['ci_high'])
    status = json.loads((ROOT / 'data/D/evaluation_status.json').read_text())
    assert status['status'] == 'completed' and status['holdout_evaluated']
    frozen = json.loads((ROOT / 'data/D/frozen_protocol.json').read_text())
    assert hashlib.sha256(json.dumps(frozen['specification'], sort_keys=True).encode()).hexdigest() == frozen['specification_sha256']
    for name, digest in status['outputs_sha256'].items():
        p = ROOT / 'data/D' / name
        if p.exists():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, name
    assert frozen['specification_sha256'] == status['specification_sha256']
    audit = json.loads((ROOT / 'data/D/independent_validation.json').read_text())
    assert audit['audit_status'] == 'PASS'
    folds = rows('A/cv_folds.csv')
    assert {r['Id'] for r in folds} == set(outcomes)
    for r in folds:
        assert int(outcomes[r['Id']][0]) == int(r['validation_fold'])
    split = rows('A/split_manifest.csv')
    assert sorted(Counter(r['subset'] for r in split).values()) == [292, 1168]
    assert len({r['Id'] for r in split}) == 1460
    curve = rows('B/model_size_results.csv')
    minimum = min(curve, key=lambda r: float(r['mean_fold_log_RMSE']))
    cutoff = float(minimum['mean_fold_log_RMSE']) + float(minimum['standard_error'])
    chosen = min((r for r in curve if float(r['mean_fold_log_RMSE']) <= cutoff), key=lambda r: int(r['total_variables']))
    assert int(chosen['total_variables']) == 8
    nested = rows('B/robustness/nested_selection_folds.csv')
    counts = Counter(int(r['validation_fold']) for r in folds)
    nested_metric = rows('B/robustness/nested_selection_metrics.csv')[0]
    close(nested_metric['log_RMSE'], math.sqrt(sum(counts[int(r['fold'])] * float(r['log_RMSE']) ** 2 for r in nested) / 1168))
    frequency = {r['predictor']: int(r['folds_selected']) for r in rows('B/robustness/selection_frequency.csv')}
    assert frequency['BsmtExposure'] == 0
    assert all(frequency[name] == 5 for name in ['Neighborhood', 'OverallCond', 'GarageCars'])
    print(json.dumps({'status': 'PASS', 'evidence_files': len(manifest['files']),
                      'development_prediction_rows': len(oof), 'development_sales_per_model': 1168,
                      'holdout_models': len(holdout), 'holdout_sales_per_model': 292,
                      'selected_predictor_blocks': 8,
                      'scope': 'Hashes, development OOF arithmetic, and recorded holdout summaries checked. No models fitted; holdout raw predictions are not included.'}, indent=2))

if __name__ == '__main__':
    main()
