"""Binary ranking metrics, including tied-score thresholds, without sklearn."""
import numpy as np

def roc_auc_score(y,score):
    y=np.asarray(y,dtype=np.int64);score=np.asarray(score)
    order=np.argsort(score,kind='stable');s=score[order];target=y[order]
    ends=np.r_[np.flatnonzero(np.diff(s)),len(s)-1];starts=np.r_[0,ends[:-1]+1]
    rank=np.repeat((starts+ends)/2+1,ends-starts+1)
    pos=target.sum();neg=len(y)-pos
    if pos==0 or neg==0:raise ValueError('Both classes required for AUC')
    return float((rank[target==1].sum()-pos*(pos+1)/2)/(pos*neg))

def average_precision_score(y,score):
    y=np.asarray(y,dtype=np.int64);score=np.asarray(score)
    if not y.sum():return 0.
    order=np.argsort(-score,kind='stable');s=score[order];target=y[order]
    ends=np.r_[np.flatnonzero(np.diff(s)),len(s)-1]
    tp=np.cumsum(target)[ends];precision=tp/(ends+1)
    return float(np.sum(precision*np.diff(np.r_[0,tp]))/y.sum())
