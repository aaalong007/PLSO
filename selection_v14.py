"""LLM coarse-to-fine subset search on fixed internal validation folds.

Full-pool training is a reference only. Every eligible LLM output is a proper
subset. Regional model defaults are defined in config/.
"""
import copy
import json
import math
from pathlib import Path
import re
import numpy as np
import v13_selector_frozen as previous

core = previous.core
MODELS, GROUPS = previous.MODELS, previous.GROUPS
parallel, clean = previous.parallel, previous.clean
digest, write_json = previous.digest, previous.write_json
fixed_parameters = previous.fixed_parameters
RANKS = ('redundant', 'diverse', 'typical', 'atypical')
STARTS = (.4, .6, .8, .9, .95, 1.)


def validate_operation(op):
    if not isinstance(op, dict) or set(op) != {'action', 'group', 'count', 'rank', 'offset'}:
        raise ValueError('Operation requires action/group/count/rank/offset')
    if op['action'] not in ('add', 'delete', 'swap') or op['rank'] not in RANKS:
        raise ValueError('Invalid operation action/rank')
    if type(op['group']) is not int or op['group'] not in range(-1, 6):
        raise ValueError('group must be -1 or 0..5')
    if op['action'] == 'swap' and op['group'] == -1:
        raise ValueError('Swaps must stay within one semantic group')
    if type(op['count']) is not int or op['count'] not in (1, 2, 3, 5, 10, 20):
        raise ValueError('count must be 1/2/3/5/10/20 samples')
    if type(op['offset']) is not int or op['offset'] not in (0, 1, 2):
        raise ValueError('offset must be 0/1/2')


def validate_policy(policy):
    if not isinstance(policy, dict) or set(policy) != {'start_fraction', 'operations'}:
        raise ValueError('Invalid policy fields')
    if type(policy['start_fraction']) not in (int, float) or policy['start_fraction'] not in STARTS:
        raise ValueError('Invalid start fraction')
    if not isinstance(policy['operations'], list) or len(policy['operations']) > 6:
        raise ValueError('At most six sequential operations allowed')
    for op in policy['operations']:
        validate_operation(op)


class Context(previous.Context):
    """A context is built only from its own internal training fold."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial_cache, self.policy_cache = {}, {}

    def initial(self, fraction):
        if fraction not in self.initial_cache:
            self.initial_cache[fraction] = super().initial(fraction)
        return self.initial_cache[fraction].copy()

    @staticmethod
    def shifted(order, offset):
        return np.roll(order, -min(offset, max(0, len(order) - 1)))

    def apply(self, selected, op):
        validate_operation(op)
        selected = np.asarray(selected, dtype=int).copy()
        count, group = op['count'], op['group']
        if op['action'] == 'swap':
            inside = selected[self.groups[selected] == group]
            outside = np.setdiff1d(np.flatnonzero(self.groups == group), selected)
            count = min(count, len(inside), len(outside))
            order = self.shifted(self.ordered(inside, selected, 'redundant', True), op['offset'])
            selected = np.setdiff1d(selected, order[:count])
            rank = 'diverse' if op['rank'] == 'redundant' else op['rank']
            for _ in range(count):
                order = self.shifted(self.ordered(outside, selected, rank, False), op['offset'])
                row = int(order[0])
                selected = np.append(selected, row)
                outside = outside[outside != row]
        elif op['action'] == 'delete':
            inside = selected if group == -1 else selected[self.groups[selected] == group]
            order = self.shifted(self.ordered(inside, selected, op['rank'], True), op['offset'])
            removed = 0
            for row in order:
                trial = selected[selected != row]
                if removed < count and self.admissible(trial):
                    selected, removed = trial, removed + 1
                if removed == count:
                    break
        else:
            outside = np.setdiff1d(np.arange(self.n), selected)
            if group != -1:
                outside = outside[self.groups[outside] == group]
            for _ in range(min(count, len(outside))):
                order = self.shifted(self.ordered(outside, selected, op['rank'], False), op['offset'])
                row = next((int(i) for i in order if self.admissible(np.append(selected, i))), None)
                if row is None:
                    break
                selected = np.append(selected, row)
                outside = outside[outside != row]
        selected = np.sort(selected)
        self.check(selected)
        return selected

    def execute(self, policy):
        validate_policy(policy)
        key = digest(policy)
        if key not in self.policy_cache:
            selected = self.initial(policy['start_fraction'])
            for op in policy['operations']:
                selected = self.apply(selected, op)
            self.policy_cache[key] = selected
        return self.policy_cache[key].copy()


class FixedValidationEngine:
    def masks(self, policy):
        return [f.context.execute(policy) for f in self.folds]

    def manifest(self):
        return [{'repeat': f.repeat, 'fold': f.fold, 'training_rows': f.train_rows.tolist(),
                 'validation_rows': f.valid_rows.tolist(), 'scaler_fit_rows': f.train_rows.tolist(),
                 'training_group_counts': f.context.describe()} for f in self.folds]

    def evaluate(self, policy):
        profiles = self.masks(policy)
        def worker(names, jobs):
            result = {}
            for model_name in names:
                values = []
                for index, (f, mask) in enumerate(zip(self.folds, profiles)):
                    key = digest({'fold': index, 'selected_training_rows': f.train_rows[mask].tolist()})
                    if key not in self.cache[model_name]:
                        model = core.make_regressor(model_name, jobs, self.devices, 100, self.args.seed)
                        if clean(model.get_params()) != self.parameters[model_name]:
                            raise RuntimeError('Predictor parameters changed')
                        model.fit(f.X_train[mask], f.y_train[mask])
                        core.verify_fitted_device(model, model_name, self.devices)
                        pred = np.asarray(model.predict(f.X_valid), dtype=float)
                        err = pred - f.y_valid
                        metric = {'R2': float(core.r2_score(f.y_valid, pred)), 'RMSE': float(np.sqrt(np.mean(err ** 2))),
                                  'MAE': float(np.mean(abs(err))), 'predictions': pred.tolist(),
                                  'actual_AGB': f.y_valid.tolist(), 'validation_rows': f.valid_rows.tolist(),
                                  'repeat': f.repeat, 'fold': f.fold, 'selected_training_count': len(mask),
                                  'AGB_mean': float(f.y_valid.mean()), 'AGB_std': float(f.y_valid.std())}
                        if not all(np.isfinite(metric[k]) for k in ('R2', 'RMSE', 'MAE')) or metric['RMSE'] <= 1e-12:
                            raise RuntimeError('Invalid internal validation metric')
                        bins = np.searchsorted(f.context.edges, f.y_valid, side='right')
                        metric['group_feedback'] = [{'AGB_group': int(g), 'count': int(np.sum(bins == g)),
                            'RMSE': float(np.sqrt(np.mean(err[bins == g] ** 2))), 'MAE': float(np.mean(abs(err[bins == g]))),
                            'bias': float(np.mean(err[bins == g]))} for g in np.unique(bins)]
                        self.cache[model_name][key] = metric
                        self.fits[model_name] += 1
                    values.append(self.cache[model_name][key])
                result[model_name] = values
                self.events.append({'model': model_name, 'backend': 'cpu' if model_name == 'RF' else self.devices[model_name],
                                    'verified_fitted_device': True, 'cpu_threads': jobs})
            return result
        result = parallel(worker, self.devices, self.args.n_jobs)
        return [{m: result[m][i] for m in MODELS} for i in range(len(self.folds))]


def assess(values, references, stability=.25):
    if len(values)!=len(references):
        raise ValueError('Candidate and reference validation folds differ')
    for value,reference in zip(values,references):
        for model in MODELS:
            if 'validation_rows' in value[model] and (value[model]['validation_rows']!=reference[model]['validation_rows']
                    or value[model]['actual_AGB']!=reference[model]['actual_AGB']):
                raise ValueError('Fixed internal validation rows/labels changed')
    r2_gain = np.array([[v[m]['R2'] - r[m]['R2'] for m in MODELS] for v, r in zip(values, references)])
    rmse_gain = np.array([[1 - v[m]['RMSE'] / r[m]['RMSE'] for m in MODELS] for v, r in zip(values, references)])
    mae_gain = np.array([[1 - v[m]['MAE'] / r[m]['MAE'] for m in MODELS] for v, r in zip(values, references)])
    r2, rmse, mae = r2_gain.mean(axis=0), rmse_gain.mean(axis=0), mae_gain.mean(axis=0)
    objectives = np.concatenate([r2, rmse, mae])
    models = {}
    for i, name in enumerate(MODELS):
        groups = {}
        for value in values:
            for group in value[name]['group_feedback']:
                g = groups.setdefault(group['AGB_group'], [0, 0., 0., 0.])
                g[0] += group['count']; g[1] += group['count'] * group['RMSE'] ** 2
                g[2] += group['count'] * group['MAE']; g[3] += group['count'] * group['bias']
        models[name] = {'R2_mean': float(np.mean([v[name]['R2'] for v in values])),
                        'R2_std': float(np.std([v[name]['R2'] for v in values])),
                        'RMSE_mean': float(np.mean([v[name]['RMSE'] for v in values])),
                        'MAE_mean': float(np.mean([v[name]['MAE'] for v in values])),
                        'group_feedback': [{'AGB_group': group, 'RMSE': math.sqrt(g[1] / g[0]),
                                            'MAE': g[2] / g[0], 'bias': g[3] / g[0]} for group, g in sorted(groups.items())],
                        'worst_folds': [{k: v[name][k] for k in ('repeat', 'fold', 'R2', 'RMSE', 'AGB_std')}
                                        for v in sorted(values, key=lambda v: v[name]['R2'])[:3]]}
    return {'rank': [float(objectives.min()), float(r2.min()), float(r2.mean()), float(rmse.mean()),
                     float(mae.mean()), -stability * float(r2_gain.std(axis=0).mean())],
            'joint_improvement': bool(np.all(objectives > 1e-12)),
            'R2_gain': dict(zip(MODELS, map(float, r2))), 'relative_RMSE_gain': dict(zip(MODELS, map(float, rmse))),
            'relative_MAE_gain': dict(zip(MODELS, map(float, mae))), 'objectives': objectives.tolist(), 'models': models,
            'fold_R2_gain': r2_gain.tolist(), 'fold_RMSE_gain': rmse_gain.tolist()}


def frontier(rows):
    result = []
    for row in rows:
        value = np.asarray(row['score']['objectives'])
        if not any(np.all(np.asarray(other['score']['objectives']) >= value) and
                   np.any(np.asarray(other['score']['objectives']) > value) for other in rows if other is not row):
            result.append(row)
    return sorted(result, key=lambda r: tuple(r['score']['rank']), reverse=True)


def parse_choices(text, menu, count):
    text = text.strip()
    if text.startswith('```'):
        match = re.fullmatch(r'```(?:json)?\s*([\s\S]*?)```\s*', text, re.IGNORECASE)
        if not match:
            raise ValueError('Return one JSON object')
        text = match.group(1)
    def unique(pairs):
        data = {}
        for k, v in pairs:
            if k in data:
                raise ValueError('Duplicate JSON key')
            data[k] = v
        return data
    data = json.loads(text, object_pairs_hook=unique)
    if not isinstance(data, dict) or set(data) != {'choices'} or not isinstance(data['choices'], list):
        raise ValueError('Return exactly {"choices":[menu_id,...]}')
    if not 1 <= len(data['choices']) <= count:
        raise ValueError('Return between one and required_count choices')
    valid = {item['id'] for item in menu}
    if any(type(i) is not int or i not in valid for i in data['choices']):
        raise ValueError('Unknown menu ID')
    # Deduplicate genuine choices only; never invent a replacement.
    return list(dict.fromkeys(data['choices']))


class Study:
    def __init__(self, engine, args, client, folder, identity):
        self.engine, self.args, self.client = engine, args, client
        self.folder, self.identity = Path(folder), identity
        self.folder.mkdir(parents=True, exist_ok=True)
        self.history, self.pending, self.requests = [], [], []
        self.coarse_elites = []
        self.references = None

    def save(self):
        write_json(self.folder / 'checkpoint.json', {'identity': self.identity, 'history': self.history,
            'pending': self.pending, 'requests': self.requests, 'coarse_elites': self.coarse_elites,
            'cache': self.engine.cache, 'fits': self.engine.fits})

    def restore(self):
        saved = json.loads((self.folder / 'checkpoint.json').read_text(encoding='utf-8'))
        if saved['identity'] != self.identity:
            raise ValueError('Resume identity changed')
        for name in ('history', 'pending', 'requests', 'coarse_elites'):
            setattr(self, name, saved[name])
        self.engine.cache, self.engine.fits = saved['cache'], saved['fits']

    def initialize(self):
        full = {'start_fraction': 1., 'operations': []}
        self.references = self.engine.evaluate(full)
        if not any(r['id'] == 'R0' for r in self.history):
            self.record('R0', 'internal_reference_only', full)
        for i, fraction in enumerate((.4, .6, .8, .9, .95)):
            if not any(r['id'] == 'W' + str(i) for r in self.history):
                self.record('W' + str(i), 'warm_start', {'start_fraction': fraction, 'operations': []})
    def measure_single_samples(self):
        # Complete coarse search before calibrating
        # one-sample changes around its actual elite subsets before fine repair.
        self.set_elites()
        probes = []
        for group in range(6):
            for j,rank in enumerate(('redundant', 'atypical')):
                parent=self.coarse_elites[(group+j)%len(self.coarse_elites)]
                probes.append((parent, {'action': 'delete', 'group': group, 'count': 1, 'rank': rank, 'offset': 0}))
        for action in ('add', 'swap'):
            for group in range(6):
                parent=self.coarse_elites[(group+(action=='swap'))%len(self.coarse_elites)]
                probes.append((parent, {'action': action, 'group': group, 'count': 1,
                                       'rank': 'diverse', 'offset': 0}))
        for i, (parent_id, op) in enumerate(probes):
            if any(r['id'] == 'P' + str(i) for r in self.history):
                continue
            parent = next(r for r in self.history if r['id'] == parent_id)
            policy = copy.deepcopy(parent['policy']); policy['operations'].append(op)
            self.record('P' + str(i), 'single_sample_measurement', policy, parent_id, op, 'fine_calibration')

    def llm_rows(self):
        return [r for r in self.history if r['source'] == 'llm']

    def set_elites(self):
        if self.coarse_elites:
            return
        coarse = [r for r in self.llm_rows() if r['phase'] == 'coarse' and len(r['policy']['operations']) <= 3]
        ordered = frontier(coarse)
        ordered += [r for r in sorted(coarse, key=lambda r: tuple(r['score']['rank']), reverse=True) if r not in ordered]
        # Prefer different retained counts among the three starting basins.
        chosen = []
        for row in ordered:
            if not any(abs(row['full_pool_selected_count'] - p['full_pool_selected_count']) < 3 for p in chosen):
                chosen.append(row)
            if len(chosen) == 3:
                break
        for row in ordered:
            if len(chosen) >= min(3, len(coarse)):
                break
            if row not in chosen:
                chosen.append(row)
        self.coarse_elites = [r['id'] for r in chosen]
        self.save()

    def parents(self, phase):
        if phase == 'fine':
            self.set_elites()
            rows = [r for r in self.llm_rows() if r['phase'] == 'fine' or r['id'] in self.coarse_elites]
            fine_done = sum(r['phase'] == 'fine' for r in self.llm_rows())
            minimum_parent_depth = 1 + min(2, 3 * fine_done // (self.args.candidate_budget - self.args.coarse_budget))
            rows = [r for r in rows if len(r['policy']['operations']) >= minimum_parent_depth]
        else:
            rows = [r for r in self.history if r['source'] in ('warm_start', 'internal_reference_only', 'llm')]
        rows = [r for r in rows if len(r['policy']['operations']) < 6]
        ranked = sorted(rows, key=lambda r: tuple(r['score']['rank']), reverse=True)
        chosen = {r['id']: r for r in [*frontier(rows)[:5], *ranked[:5], *rows[-3:]]}
        if phase == 'coarse':
            chosen.update({r['id']: r for r in rows if r['source'] != 'llm'})
        else:
            chosen.update({r['id']: r for r in rows if r['id'] in self.coarse_elites})
        return list(chosen.values())

    def menu(self, phase, required):
        parents = self.parents(phase)
        seen = {r['signature'] for r in self.history} | {r['signature'] for r in self.pending}
        counts = (5, 10, 20) if phase == 'coarse' else (1, 2, 3, 5)
        menu = []
        for cycle in range(300):
            for j, parent in enumerate(parents):
                op = {'action': ('delete', 'swap', 'add')[(cycle // 6 + j) % 3],
                      'group': (cycle + j) % 6, 'count': counts[(cycle // 3 + j) % len(counts)],
                      'rank': RANKS[(cycle // 2 + j) % len(RANKS)], 'offset': (cycle // 24) % 3}
                policy = copy.deepcopy(parent['policy']); policy['operations'].append(op)
                try:
                    signature = self.engine.signature(policy)
                    if signature in seen:
                        continue
                    info = self.engine.candidate_info(policy)
                except ValueError:
                    continue
                seen.add(signature)
                menu.append({'id': len(menu), 'parent_id': parent['id'], 'operation': op, 'policy': policy,
                             'signature': signature, 'selected_count': info['full_pool_selected_count'],
                             'fold_training_count_range': [min(info['internal_training_counts']), max(info['internal_training_counts'])],
                             'depth': len(policy['operations']), 'phase': phase})
                if len(menu) >= self.args.menu_size:
                    return menu
        if len(menu) < required:
            raise RuntimeError('Not enough distinct genuine subset menu candidates; no random fallback')
        return menu

    def messages(self, menu, count, phase, error):
        def brief(row):
            score = {k: v for k, v in row['score'].items() if not k.startswith('fold_')}
            return {'id': row['id'], 'parent_id': row['parent_id'], 'policy': row['policy'],
                    'operation': row['operation'], 'selected_count': row['full_pool_selected_count'], 'score': score}
        rows = self.llm_rows()
        top = sorted(rows, key=lambda r: tuple(r['score']['rank']), reverse=True)[:4]
        shown = {r['id']: r for r in [*self.parents(phase), *top, *rows[-3:]]}
        measured = [brief(r) for r in self.history if r['source'] == 'single_sample_measurement']
        public_menu = [{k: v for k, v in item.items() if k not in ('policy', 'signature')} for item in menu]
        payload = {'task': 'Choose sample-selection operations from this exact menu. Predictors are fixed and all three share a subset.',
            'phase': phase, 'required_count': count, 'coarse_elite_ids': self.coarse_elites,
            'objective': 'Maximize the minimum of all three models R2 gains, relative RMSE gains and relative MAE gains on identical fixed validation rows; then mean gains and stability.',
            'parents_and_feedback': [brief(r) for r in shown.values()],
            'single_sample_measured_effects': measured,
            'menu': public_menu, 'response_format': {'choices': [item['id'] for item in menu[:count]]},
            'constraints': ['Return 1..required_count distinct menu IDs only. The example is a schema, not a recommended answer.',
                            'Fine phase must extend genuine scored LLM candidates; never restart from a warm start in this phase.',
                            f'The final output must contain fewer than {len(self.engine.rows)} samples. All-sample training is a reference only.',
                            'Model parameters, features and prediction backends cannot be changed.',
                            'Choose complementary operations to repair the weakest model/metric, not only XGBoost.',
                            'Single-sample measured effects are conditional observations, not additive causal or Shapley values.',
                            'High error or spectral atypicality alone does not prove an incorrect measurement.'],
            'format_error': error}
        return [{'role': 'system', 'content': 'You guide a coarse-to-fine sample-subset search using actual measured feedback. Return strict JSON only.'},
                {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False, allow_nan=False)}]

    def request(self, count, phase):
        menu = self.menu(phase, count)
        error = None
        for attempt in range(self.args.repair_attempts + 1):
            text, _ = self.client.complete(self.messages(menu, count, phase, error))
            self.requests.append({'phase': phase, 'attempt': attempt, 'requested': count,
                                  'metadata': getattr(self.client, 'last_response_metadata', None)})
            self.save()
            try:
                choices = parse_choices(text, menu, count)
                self.pending = [copy.deepcopy(menu[i]) for i in choices]
                self.save()
                return
            except (ValueError, TypeError, KeyError) as exc:
                error = str(exc)
        raise RuntimeError('LLM menu choices invalid after bounded repairs: ' + str(error))

    def run(self):
        if (self.folder / 'checkpoint.json').exists():
            self.restore()
        self.initialize()
        while len(self.llm_rows()) < self.args.candidate_budget:
            done = len(self.llm_rows())
            phase = 'coarse' if done < self.args.coarse_budget else 'fine'
            if phase=='fine':
                self.measure_single_samples()
            remaining = self.args.coarse_budget - done if phase == 'coarse' else self.args.candidate_budget - done
            if not self.pending:
                self.request(min(self.args.batch_size, remaining), phase)
            item = self.pending.pop(0)
            self.engine.candidate_info(item['policy'])
            self.record('L' + str(done), 'llm', item['policy'], item['parent_id'], item['operation'], item['phase'])
        fine = [r for r in self.llm_rows() if r['phase'] == 'fine']
        assert all(next(p for p in self.history if p['id'] == r['parent_id'])['source'] == 'llm' for r in fine)
        write_json(self.folder / 'search_complete.json', {'demo': self.identity['demo'], 'LLM_candidates': len(self.llm_rows()),
                   'coarse_candidates': self.args.coarse_budget, 'fine_candidates': len(fine),
                   'coarse_elites': self.coarse_elites, 'fits': self.engine.fits})
        return self
