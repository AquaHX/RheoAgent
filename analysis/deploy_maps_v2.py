"""Tolerance maps of Results 2.3: develop candidate models, calibrate the one-sided conformal threshold, freeze, and confirm on new simulated conditions.

Usage: python deploy_maps_v2.py {develop,calibrate,freeze,confirm} --task {pouring,transporting}
"""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np, joblib
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import os
from paths import MAPS, PANELS, TRANSPORT_SEED43  # noqa: E402
from tolerance_v2_models import normalize, make_model  # noqa: E402
from deploy_maps import CANDIDATES  # noqa: E402

OUT = Path(os.environ.get('RHEO_MAPS', MAPS)); PANELS_NEW = OUT / 'panels'   # set RHEO_MAPS to rebuild the maps elsewhere
OLD = MAPS / 'panels/base_panels'
SIM = PANELS
FORMAL43 = TRANSPORT_SEED43
ALPHA = 0.05; Q = 95.; DELTA = 2.
TASKS = ('pouring', 'transporting')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(quality):
    """Criterion score in pp: both qualities >= 95 % and full-description minus material-agnostic <= 2 pp."""
    q = np.asarray(quality, float)
    return np.minimum.reduce([q[:, 0] - Q, q[:, 1] - Q, DELTA - q[:, 0] + q[:, 1]])


def pouring_quality(directory):
    out = []
    for model in ('oracle', 'blind_all'):
        rows = sorted(csv.DictReader(open(Path(directory) / f'{model}/episodes.csv')), key=lambda r: int(r['row']))
        assert [int(r['row']) for r in rows] == list(range(len(rows))) and not any(r['invalid'] == 'True' for r in rows)
        out.append([float(r['quality_pct']) for r in rows])
    return np.array(out).T


def transport_quality(directory):
    out = []
    for model in ('oracle', 'blind_all'):
        rows = sorted(csv.DictReader(open(Path(directory) / f'{model}_episodes.csv')), key=lambda r: int(r['sample_id']))
        assert [int(r['sample_id']) for r in rows] == list(range(len(rows))) and not any(r['invalid_episode'] == 'True' for r in rows)
        out.append([100 * float(r['arrival_window_collection_mean']) for r in rows])
    return np.array(out).T


def simulated(task, stage):
    """Qualities of a simulated panel stage (chunked transporting runs are concatenated in row order)."""
    if task == 'pouring':
        chunks = sorted((SIM / f'pouring/{stage}').glob('chunk*')) or [SIM / f'pouring/{stage}']
        return np.concatenate([pouring_quality(c) for c in chunks])
    chunks = sorted((SIM / f'transport/{stage}').glob('chunk*')) or [SIM / f'transport/{stage}']
    return np.concatenate([transport_quality(c / 'evaluation') for c in chunks])


def development(task):
    """Materials, qualities, CV groups and full-domain flags of the 8,192 development conditions."""
    panel = np.load(OLD / 'development.npz'); new = np.load(MAPS / 'panels/development_new.npz')
    x_panel, x_new = panel['materials'].astype(float), new['parameters'].astype(float)
    if task == 'pouring':
        q_panel = panel['pouring']
        old = np.load(OLD / 'development_augmented_adaptive_pouring.npz'); conf = np.load(OLD / 'confirmation_comparison.npz')
        known = np.r_[old['materials'], conf['materials']].astype(float); kq = np.r_[old['pouring'], conf['pouring_actual']]
        lookup = {tuple(np.round(m, 6)): q for m, q in zip(known, kq)}
        q_glob = np.array([lookup[tuple(np.round(m, 6))] for m in x_new[:6144]])
        q_new = np.r_[q_glob, pouring_quality(SIM / 'pouring/development_corner')]
    else:
        q_panel = transport_quality(FORMAL43); q_new = simulated(task, 'development')
    x = np.r_[x_panel, x_new]; quality = np.r_[q_panel, q_new]
    groups = np.r_[panel['groups'], 100000 + np.arange(len(x_new))]
    full_domain = np.r_[np.ones(len(x_panel), bool), new['cohort'] == 'full_domain_sobol']
    assert len(x) == 8192 and np.isfinite(quality).all()
    return x, quality, groups, full_domain


def threshold(s_hat, s_true):
    """One-sided class-conditional split conformal: predicted tolerant when s_hat > t, with at most alpha of
    non-tolerant calibration conditions above t (finite-sample corrected)."""
    a = np.sort(s_hat[s_true < 0])[::-1]; n = len(a)
    k = int(np.floor(ALPHA * (n + 1)))
    return float(a[k - 1]) if k >= 1 else float(np.inf)


def stability(s_true, original_row, copy):
    """Per original condition: label of the original and whether both perturbed copies share it."""
    n = int((copy == 0).sum()); lab = np.zeros((n, 3), bool)
    for c in range(3):
        sel = copy == c; lab[original_row[sel], c] = s_true[sel] >= 0
    return lab[:, 0], lab.all(1) | ~lab.any(1)


def develop(task):
    path = OUT / f'{task}_selected.joblib'; assert not path.exists(), f'{path} exists'
    x_raw, quality, groups, full = development(task)
    x = normalize(x_raw); s_true = score(quality); tol = s_true >= 0
    np.savez_compressed(OUT / f'{task}_development_data.npz', materials=x_raw, quality=quality, groups=groups, full_domain=full)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=20261022).split(x, tol, groups))
    rows = []
    for index, config in enumerate(CANDIDATES):
        started = time.time(); oof = np.full_like(quality, np.nan, dtype=float)
        for fold, (train, val) in enumerate(folds):
            model = make_model(config, 20261022 + fold); model.fit(x[train], quality[train])
            oof[val] = np.clip(model.predict(x[val]), 0, 100)
        s_hat = score(oof); pred = np.zeros(len(x), bool)
        for train, val in folds:
            pred[val] = s_hat[val] > threshold(s_hat[train], s_true[train])
        g = full
        row = dict(index=index, config=config, recall=float(pred[g & tol].mean()),
                   false_accept_rate=float(pred[g & ~tol].mean()), mae_pp=float(np.abs(s_hat - s_true)[g].mean()),
                   seconds=round(time.time() - started, 1))
        rows.append(row); print(json.dumps(row), flush=True)
        np.savez_compressed(OUT / f'{task}_candidate_{index:02d}_oof.npz', predicted=oof, s_hat=s_hat, predicted_tolerant=pred)
    best = max(rows, key=lambda r: (r['recall'], -r['mae_pp']))
    model = make_model(best['config'], 20262022); model.fit(x, quality)
    joblib.dump(dict(task=task, model=model, config=best['config'], q=Q, delta=DELTA, alpha=ALPHA,
                     parameter_order=['K', 'rho', 'tau_y', 'n', 'lambda']), path)
    (OUT / f'{task}_development.json').write_text(json.dumps(dict(
        candidates=rows, selected=best, development_n=len(x), tolerant_share=float(tol.mean()),
        model_sha256=sha(path), prereg_sha256=sha(OUT / 'prereg.json')), indent=2) + '\n')


def predict(task, parameters):
    bundle = joblib.load(OUT / f'{task}_selected.joblib')
    return np.clip(bundle['model'].predict(normalize(np.asarray(parameters, float))), 0, 100)


def calibrate(task):
    path = OUT / f'{task}_threshold.json'; assert not path.exists()
    panel = np.load(MAPS / 'panels/calibration_all.npz'); quality = simulated(task, 'calibration')
    s_true = score(quality); s_hat = score(predict(task, panel['parameters']))
    orig = panel['copy'] == 0
    t = threshold(s_hat[orig], s_true[orig])
    label, stable = stability(s_true, panel['original_row'], panel['copy'])
    path.write_text(json.dumps(dict(task=task, alpha=ALPHA, threshold_pp=t, n_tolerant=int(label.sum()), n_non_tolerant=int((~label).sum()),
                                    stable_share=float(stable.mean()), calibration_panel_sha256=sha(MAPS / 'panels/calibration_all.npz'),
                                    model_sha256=sha(OUT / f'{task}_selected.joblib')), indent=2) + '\n')
    np.savez_compressed(OUT / f'{task}_calibration_outcomes.npz', quality=quality, s_hat=s_hat, s_true=s_true, stable=stable)
    print(path.read_text())


def freeze(task):
    path = OUT / f'{task}_frozen_confirmation.npz'; assert not path.exists()
    panel = np.load(MAPS / 'panels/confirmation_all.npz'); t = json.loads((OUT / f'{task}_threshold.json').read_text())['threshold_pp']
    predicted = predict(task, panel['parameters']); s_hat = score(predicted)
    np.savez_compressed(path, predicted=predicted, s_hat=s_hat, predicted_tolerant=s_hat > t)
    receipt = dict(task=task, status='FROZEN_BEFORE_CONFIRMATION_SIMULATIONS', time_unix=time.time(), frozen_sha256=sha(path),
                   model_sha256=sha(OUT / f'{task}_selected.joblib'), threshold_sha256=sha(OUT / f'{task}_threshold.json'),
                   confirmation_panel_sha256=sha(MAPS / 'panels/confirmation_all.npz'),
                   predicted_tolerant_originals=int((s_hat > t)[panel['copy'] == 0].sum()))
    (OUT / f'{task}_freeze_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n'); print(json.dumps(receipt, indent=2))


def confirm(task):
    path = OUT / f'{task}_confirmation_results.json'; assert not path.exists()
    receipt = json.loads((OUT / f'{task}_freeze_receipt.json').read_text())
    assert sha(OUT / f'{task}_frozen_confirmation.npz') == receipt['frozen_sha256']
    panel = np.load(MAPS / 'panels/confirmation_all.npz'); frozen = np.load(OUT / f'{task}_frozen_confirmation.npz')
    quality = simulated(task, 'confirmation'); s_true = score(quality)
    label, stable = stability(s_true, panel['original_row'], panel['copy'])
    orig = panel['copy'] == 0; pred = frozen['predicted_tolerant'][orig]; s, sh = s_true[orig], frozen['s_hat'][orig]
    x = panel['parameters'][orig]

    def block(sel):
        fa = pred & ~label & sel; fr = ~pred & label & sel
        return dict(n=int(sel.sum()), tolerant=int((label & sel).sum()), non_tolerant=int((~label & sel).sum()),
                    accuracy=float((pred == label)[sel].mean()) if sel.any() else None,
                    false_accepts=int(fa.sum()), false_accept_rate=float(fa.sum() / max(1, (~label & sel).sum())),
                    false_rejects=int(fr.sum()), false_reject_rate=float(fr.sum() / max(1, (label & sel).sum())),
                    severe_false_accepts=int((fa & (s < -2)).sum()))
    errors = [dict(row=int(i), kind='false_accept' if pred[i] else 'false_reject', stable=bool(stable[i]), s_true=float(s[i]),
                   s_hat=float(sh[i]), quality=quality[orig][i].tolist(), parameters=x[i].tolist()) for i in np.where(pred != label)[0]]
    result = dict(task=task, all=block(np.ones(len(s), bool)), stable=block(stable), band=block(~stable),
                  score_mae_pp=float(np.abs(sh - s).mean()), errors=errors)
    np.savez_compressed(OUT / f'{task}_confirmation_outcomes.npz', quality=quality, s_true=s_true, label=label, stable=stable)
    path.write_text(json.dumps(result, indent=2) + '\n'); print(json.dumps({k: v for k, v in result.items() if k != 'errors'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['develop', 'calibrate', 'freeze', 'confirm'])
    p.add_argument('--task', choices=TASKS, required=True); a = p.parse_args()
    with threadpool_limits(limits=4):
        {'develop': develop, 'calibrate': calibrate, 'freeze': freeze, 'confirm': confirm}[a.stage](a.task)
