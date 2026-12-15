"""Static-contract advantage learning on a broader, queue-observed cohort."""
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .event_learning import EventValueNet,load_groups,tensors,losses,choice_summary


def dataset(root,cfg):
    new=load_groups(root,cfg['gamma'])
    previous=load_groups(cfg['reused_training_groups']['root'],cfg['gamma'])
    reuse=[]
    for g in previous:
        if g['case']['partition'] not in cfg['reused_training_groups']['partitions']:continue
        g=copy.deepcopy(g)
        g['case']['prior_partition']=g['case']['partition'];g['case']['partition']='training'
        g['reused_training']=True;reuse.append(g)
    for g in new:g['reused_training']=False
    all_groups=reuse+new
    assert len({g['key'] for g in all_groups})==len(all_groups)
    maps={}
    for g in all_groups:
        m=g['case'].get('map_family',g['case']['layout']);part=g['case']['partition']
        if m in maps:assert maps[m]==part
        maps[m]=part
    return all_groups


class AdvantageEventNet(EventValueNet):
    def __init__(self,hidden=96,variant='advantage_event',gamma=.99,constant_continuation=False):
        base_variant='no_queue' if variant=='no_queue_advantage' else 'event_value'
        super().__init__(hidden,base_variant,gamma)
        self.study_variant=variant
        self.constant_continuation=constant_continuation

    def forward(self,x,descriptors):
        output=super().forward(x,descriptors)
        if self.constant_continuation:
            duration=output['log_duration'].clamp(0,np.log(350)).exp()
            # No learned terminal-before-next claim is possible without either
            # class. Fit the observed event-continuation subset explicitly.
            output['q']=output['event_r']+self.gamma**duration*output['next_v']
        return output


def training_tensors(groups,device):
    data=tensors(groups,device)
    anchors=[]
    for group,ids in zip(groups,data['groups']):
        offset=next(j for j,a in enumerate(group['labels']) if a['candidate']==group['event']['static_index'])
        anchors.extend([ids[offset]]*len(ids))
    data['anchor']=torch.tensor(anchors,device=device,dtype=torch.long)
    return data


def support(data):
    a=data['outcome'];positive=a.sum(0);negative=len(a)-positive
    assert (positive>0).all() and (negative>0).all(), 'Both terminal classes required before fitting'
    weights=(negative/positive).sqrt().clamp(1,10)
    return dict(outcome_pos_weight=weights,
        terminal_binary=torch.unique(data['terminal']).numel()==2,
        finite_binary=torch.unique(data['finite']).numel()==2)


def objective(model,data,training_support):
    base=losses(model,data);result=model(data['x'],data['d'])
    base.pop('total')
    w=data['weight'];mean=lambda x:(x*w).sum()/w.sum()
    base['outcome']=.2*mean(F.binary_cross_entropy_with_logits(result['outcome'],data['outcome'],
        pos_weight=training_support['outcome_pos_weight'],reduction='none').mean(-1))
    if not training_support['terminal_binary']:base.pop('terminal')
    if not training_support['finite_binary']:base.pop('finite')
    if model.study_variant!='absolute_event':
        base['q']=.1*base['q']
        delta=result['q']-result['q'][data['anchor']]
        truth=data['q']-data['q'][data['anchor']]
        base['advantage']=4*mean((delta-truth)**2)
    base['total']=sum(base.values())
    return base


@torch.no_grad()
def predict(model,groups):
    result=[];device=next(model.parameters()).device
    for group in groups:
        labels=group['labels'];e=group['event'];a=len(labels)
        x=torch.tensor(np.asarray([e['x']]*a,np.float32),device=device)
        d=torch.tensor(np.asarray([e['descriptors'][l['candidate']] for l in labels],np.float32),device=device)
        output=model(x,d);q=output['q'].cpu().numpy()
        original=next(j for j,l in enumerate(labels) if l['candidate']==e['static_index'])
        result.append(dict(key=group['key'],case=group['case']['id'],map_family=group['case'].get('map_family',group['case']['layout']),
            partition=group['case']['partition'],tick=e['tick'],candidates=[l['candidate'] for l in labels],
            static_local=original,q=q.tolist(),advantage=(q-q[original]).tolist(),
            true_q=[l['targets']['q'] for l in labels],true_utility=[l['utility'] for l in labels],
            outcomes=[l['outcome'] for l in labels],predicted_outcomes=output['outcome'].sigmoid().cpu().numpy().tolist(),
            pending_request=any(p['outstanding'] for p in e['lawful']['requests'])))
    return result


def evaluate(rows,selected):
    evaluated=[]
    for row,index in zip(rows,selected):
        static=row['static_local'];base=row['outcomes'][static];chosen=row['outcomes'][index]
        evaluated.append(dict(key=row['key'],map_family=row['map_family'],static_candidate=row['candidates'][static],
            selected_candidate=row['candidates'][index],static_outcome=base,selected_outcome=chosen,
            utility_gain=row['true_utility'][index]-row['true_utility'][static],
            success_gain=int(chosen['success'])-int(base['success']),success_lost=bool(base['success'] and not chosen['success']),
            contact_added=bool(chosen['geometric_contact'] and not base['geometric_contact'])))
    summary=choice_summary(evaluated)
    if evaluated:
        summary.update(state_mean_utility_gain=float(np.mean([r['utility_gain'] for r in evaluated])),
            selected_success=sum(r['selected_outcome']['success'] for r in evaluated),
            selected_contact=sum(r['selected_outcome']['geometric_contact'] for r in evaluated),
            selected_timeout=sum(r['selected_outcome']['timeout'] for r in evaluated))
    return evaluated,summary


def calibrate(predictions):
    assert len(predictions)==3
    residual={}
    for index,row in enumerate(predictions[0]):
        arrays=np.asarray([p[index]['advantage'] for p in predictions])
        assert all(p[index]['key']==row['key'] for p in predictions)
        truth=np.asarray(row['true_q'])-row['true_q'][row['static_local']]
        value=float(np.max(arrays.max(0)-truth))
        residual[row['map_family']]=max(residual.get(row['map_family'],0.),value)
    return dict(margin=max(0.,float(np.quantile(list(residual.values()),.95,method='higher'))),
        per_map_max_overestimation=residual,calibration_maps=len(residual),not_a_safety_certificate=True)


def ensemble(predictions,margin):
    indices=[];decisions=[]
    for j,row in enumerate(predictions[0]):
        advantages=np.asarray([p[j]['advantage'] for p in predictions])
        assert all(p[j]['key']==row['key'] for p in predictions)
        low=advantages.min(0);best=int(np.argmax(low));accepted=bool(low[best]>margin)
        index=best if accepted else row['static_local'];indices.append(index)
        decisions.append(dict(key=row['key'],minimum_seed_advantage=low.tolist(),margin=margin,
            accepted=accepted,chosen_local_index=index))
    rows,summary=evaluate(predictions[0],indices)
    return dict(decisions=decisions,outcomes=rows,summary=summary)
