"""Plot actual completed training episodes, retaining failed episodes."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_training(training_dir,output):
    path=Path(training_dir)/'episodes.csv'
    if not path.exists():return
    rows=list(csv.DictReader(path.open(encoding='utf-8')))
    if not rows:return
    style=Path(__file__).resolve().parents[2]/'configs/publication.mplstyle'
    if style.exists():plt.style.use(style)
    step=np.array([int(r['training_step']) for r in rows])
    reward=np.array([float(r['episode_reward']) for r in rows])
    success=np.array([r['goal']=='True' for r in rows],float)
    collision=np.array([r['collision']=='True' for r in rows],float)
    def rolling(x):return np.array([np.mean(x[max(0,i-49):i+1]) for i in range(len(x))])
    fig,ax=plt.subplots(1,2,figsize=(7,2.8),layout='constrained')
    ax[0].scatter(step,reward,s=3,alpha=.15,color='.4')
    ax[0].plot(step,rolling(reward),color='#0072B2',label='Mean, last ≤50 episodes')
    ax[0].set(xlabel='Real interaction steps',ylabel='Episode return',title='A  Training return')
    ax[0].legend(fontsize=7)
    ax[1].plot(step,rolling(success),color='#009E73',label='Reached')
    ax[1].plot(step,rolling(collision),'--',color='#D55E00',label='Collision')
    ax[1].set(xlabel='Real interaction steps',ylabel='Fraction, last ≤50 episodes',ylim=(0,1),title='B  Training outcomes')
    ax[1].legend(fontsize=7)
    for suffix in ['png','pdf']:fig.savefig(Path(output)/f'learning_curve.{suffix}',dpi=300)
    plt.close(fig)
