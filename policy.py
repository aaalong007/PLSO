"""V14 selection adapted from fullpool_v14, with split-specific feature sets."""
import json
from pathlib import Path
import selection_v14 as s
import numpy as np


class Engine(s.FixedValidationEngine):
    """The history and menu use only counts and signatures from the training folds."""
    def __init__(self, folds, rows, args, devices):
        self.folds, self.rows = folds, rows
        self.args, self.devices = args, devices
        self.parameters = s.fixed_parameters(args, devices)
        self.cache = {m:{} for m in s.MODELS}
        self.fits = {m:0 for m in s.MODELS}
        self.events = []

    def signature(self, policy):
        return s.digest([f.train_rows[m].tolist() for f,m in zip(self.folds,self.masks(policy))])

    def candidate_info(self, policy):
        counts = [len(m) for m in self.masks(policy)]
        if any(not f.context.minimum <= n < len(f.train_rows) for f,n in zip(self.folds,counts)):
            raise ValueError('Each training fold must retain a proper subset')
        # Legacy V14 field name required by Study.menu and set_elites.
        return dict(full_pool_selected_count=round(np.mean(counts)), internal_training_counts=counts,
                    signature=self.signature(policy))


class Study(s.Study):
    def record(self, identifier, source, policy, parent=None, operation=None, phase=None):
        values = self.engine.evaluate(policy)
        counts = [len(m) for m in self.engine.masks(policy)]
        self.history.append(dict(id=identifier, source=source, phase=phase, policy=policy,
            parent_id=parent, operation=operation, signature=self.engine.signature(policy),
            full_pool_selected_count=round(np.mean(counts)), selected_training_counts=counts,
            score=s.assess(values,self.references,self.args.stability_weight)))
        print('V14',identifier,'offline' if source=='llm' and self.identity['demo'] else source,phase,'mean retained',round(np.mean(counts),1),flush=True)
        self.save()

    def messages(self, menu, count, phase, error):
        messages = super().messages(menu,count,phase,error)
        messages[0]['content'] += ' selected_count is the rounded mean across internal training folds.'
        return messages

def select(rows, context, args, client, folder, identity, engine, confirm):
    """Search with raw or fold-specific predictors plus the RTM proxy; all candidate validation rows remain fixed."""
    folder = Path(folder)
    completed = folder / 'selection_complete.json'
    if completed.exists():
        saved = json.loads(completed.read_text(encoding='utf-8'))
        if saved['identity'] != identity:
            raise ValueError('Completed selection identity changed')
        if not 0 < saved['selected_count'] < len(rows):
            raise RuntimeError('A complete-pool output is not permitted')
        return saved
    s.write_json(folder/'search_fixed_splits.json',engine.manifest())
    study = Study(engine,args,client,folder/'search',identity).run()
    candidates = study.llm_rows()
    if len(candidates) != args.candidate_budget:
        raise RuntimeError('Incomplete LLM search budget')
    # Consider both balanced candidates and the non-dominated frontier.
    ranked = sorted(candidates,key=lambda r:tuple(r['score']['rank']),reverse=True)
    pool = ranked[:3] + s.frontier(candidates)
    pool += ranked
    shortlist,seen=[],set()
    for row in pool:
        if row['signature'] not in seen:
            shortlist.append(row);seen.add(row['signature'])
        if len(shortlist)>=args.confirm_top:
            break
    s.write_json(folder/'confirmation_fixed_splits.json',confirm.manifest())
    cp=folder/'confirmation_checkpoint.json'
    if cp.exists():
        old=json.loads(cp.read_text(encoding='utf-8'))
        if old['identity']!=identity:raise ValueError('Confirmation identity changed')
        confirm.cache,confirm.fits=old['cache'],old['fits']
    full={'start_fraction':1.,'operations':[]}
    references=confirm.evaluate(full)
    results=[]
    for row in shortlist:
        try:
            info=confirm.candidate_info(row['policy'])
        except ValueError as exc:
            s.write_json(folder/('invalid_'+row['id']+'.json'),dict(reason=str(exc),policy=row['policy']))
            continue
        score=s.assess(confirm.evaluate(row['policy']),references,args.stability_weight)
        results.append({'id':row['id'],'policy':row['policy'],'source':'llm','phase':row['phase'],
                        'mean_train_count_rounded':info['full_pool_selected_count'],'score':score})
        s.write_json(cp,{'identity':identity,'cache':confirm.cache,'fits':confirm.fits})
    if not results:raise RuntimeError('No genuine LLM-generated subset; no fallback allowed')
    best=max(results,key=lambda r:tuple(r['score']['rank']))
    selected=context.execute(best['policy'])
    if not 0<len(selected)<len(rows):raise RuntimeError('Full-pool fallback forbidden')
    saved={'identity':identity,'policy':best['policy'],'source_id':best['id'],'selected_source_is_LLM':not identity['demo'],
        'selected_rows':rows[selected].tolist(),'selected_count':len(selected),'keep_fraction':len(selected)/len(rows),
        'accepted_reduction':True,'internal_joint_improvement':best['score']['joint_improvement'],
        'selection_outcome':'qualified_real_subset' if best['score']['joint_improvement'] else 'best_real_subset_target_not_met',
        'full_pool_fallback_allowed':False,'confirmation_candidates':results,
        'group_coverage':context.describe(selected),'coarse_elites':study.coarse_elites,
        'search_fits':engine.fits,'confirmation_fits':confirm.fits,'LLM_candidates':len(candidates),
        'LLM_coarse_candidates':sum(r['phase']=='coarse' for r in candidates),
        'LLM_fine_candidates':sum(r['phase']=='fine' for r in candidates),
        'multi_step_candidates':sum(len(r['policy']['operations'])>=2 for r in candidates),
        'LLM_requests':len(study.requests),'parameter_search':False,
        'protocol_note':'Candidate training selections are fold-local; every internal validation fold is unchanged. Shortlist counts are mean training counts. Only the outer holdout can evaluate the final model.'}
    if identity['demo']:
        saved['selection_outcome'] = 'synthetic_offline_only'
        saved['source'] = 'offline_menu_stub'
    s.write_json(completed,saved)
    return saved
