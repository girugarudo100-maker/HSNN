#!/usr/bin/env python3
"""
experiment_v19.py  前頭前野的機能強化実験
統合層の質を上げることで v18 の 5T 性能崩壊（fit=-1.39）を回復できるか

Change1: 統合ニューロンの維持コスト削減  (E_maintain × 0.5)
Change2: 統合ニューロンの優先学習       (lambda × 2.0)
Change3: 専門ニューロンの過発火抑制     (fire>0.8 → ×0.7)
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np, time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def pearsonr(x, y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    if x.std()<1e-10 or y.std()<1e-10: return (0.,1.)
    return (float(np.corrcoef(x,y)[0,1]),0.)

def relu(x): return np.maximum(0,x)
def softmax(x): e=np.exp(x-x.max()); return e/(e.sum()+1e-10)

N=200; N_ACT=4; N_CH=9; EPS_GEN=8; SEEDS=[0,1]
D_SPATIAL=5.0; LR_MIN=0.001; LR_MAX=0.20
N_GEN_ABL  = 25   # Steps 2-6 (ablation)
N_GEN_SCALE= 20   # Step 7 (scaling)
N_GEN_FGT  = 12   # Step 9 (forgetting, per phase)

def get_lr(steps,max_steps=50,lr_min=LR_MIN,lr_max=LR_MAX,power=1.0):
    return lr_min+(lr_max-lr_min)*(steps/max(max_steps,1))**power


# ─── タスク T1-T10 ───────────────────────────────────────────────

class Task1Grid:
    def __init__(self,size=5): self.size=size
    def reset(self,rng):
        self.pos=np.array([self.size//2]*2); self.mine=rng.integers(0,self.size,2)
        while np.array_equal(self.mine,self.pos): self.mine=rng.integers(0,self.size,2)
        self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH); o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        o[2]=(self.mine[0]-self.pos[0])/self.size; o[3]=(self.mine[1]-self.pos[1])/self.size
        o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        hit=np.array_equal(self.pos,self.mine)
        return self._obs(),(-5. if hit else 1.),hit or self.t>=50

class Task2Grid:
    def __init__(self,size=5,T_move=3): self.size=size; self.T_move=T_move
    def reset(self,rng):
        self.pos=np.array([self.size//2]*2)
        corners=[(0,0),(0,self.size-1),(self.size-1,0),(self.size-1,self.size-1)]
        self.pred=np.array(corners[int(rng.integers(0,4))])
        self.food=rng.integers(1,self.size-1,2); self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH); o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        o[2]=(self.pred[0]-self.pos[0])/self.size; o[3]=(self.pred[1]-self.pos[1])/self.size
        o[4]=(self.food[0]-self.pos[0])/self.size; o[5]=(self.food[1]-self.pos[1])/self.size
        o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        if self.t%self.T_move==0:
            diff=self.pos-self.pred
            if abs(diff[0])>=abs(diff[1]): self.pred+=np.array([int(np.sign(diff[0])),0])
            else: self.pred+=np.array([0,int(np.sign(diff[1]))])
            self.pred[:]=np.clip(self.pred,0,self.size-1)
        if np.array_equal(self.pos,self.pred): return self._obs(),-5.,True
        return self._obs(),(2. if np.array_equal(self.pos,self.food) else 0.5),self.t>=50

class Task3Grid:
    def __init__(self,size=5,fi=10): self.size=size; self.fi=fi
    def reset(self,rng):
        self.pos=np.array([self.size//2]*2); self._rng=rng
        self.food=rng.integers(0,self.size,2); self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH); o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        o[2]=(self.food[0]-self.pos[0])/self.size; o[3]=(self.food[1]-self.pos[1])/self.size
        o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        if np.array_equal(self.pos,self.food):
            de=3.; self.food=self._rng.integers(0,self.size,2)
        elif self.t%self.fi==0:
            self.food=self._rng.integers(0,self.size,2); de=0.
        else: de=0.
        return self._obs(),de,self.t>=50

class Task4Grid:
    def __init__(self,size=5): self.size=size
    def reset(self,rng):
        self.pos=np.array([0,0]); self.goal=np.array([self.size-1,self.size-1])
        self.visited=set(); self.visited.add((0,0)); self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH); o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        o[2]=(self.goal[0]-self.pos[0])/self.size; o[3]=(self.goal[1]-self.pos[1])/self.size
        o[4]=len(self.visited)/25.; o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        new_pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        key=(int(new_pos[0]),int(new_pos[1]))
        if key in self.visited: de=-1.
        else: de=1.; self.visited.add(key); self.pos=new_pos.copy()
        if np.array_equal(new_pos,self.goal): return self._obs(),5.,True
        return self._obs(),de,self.t>=50

class Task5Grid:
    def __init__(self,size=5,n_mines=3): self.size=size; self.n_mines=n_mines
    def reset(self,rng):
        self.pos=np.array([self.size//2]*2)
        self.mines=[rng.integers(0,self.size,2) for _ in range(self.n_mines)]
        self.remaining=list(range(self.n_mines)); self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH); o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        if self.remaining:
            m=self.mines[self.remaining[0]]
            o[2]=(m[0]-self.pos[0])/self.size; o[3]=(m[1]-self.pos[1])/self.size
        o[4]=len(self.remaining)/self.n_mines; o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        hit_idx=[i for i in self.remaining if np.array_equal(self.pos,self.mines[i])]
        if hit_idx:
            for i in hit_idx: self.remaining.remove(i)
            if not self.remaining: return self._obs(),5.,True
            return self._obs(),3.,False
        return self._obs(),-0.5,self.t>=50

class Task6Grid:
    def __init__(self,size=5): self.size=size
    def reset(self,rng):
        self.pos=np.array([self.size//2]*2); self.mines=[]
        while len(self.mines)<2:
            m=rng.integers(0,self.size,2)
            if not any(np.array_equal(m,x) for x in self.mines) and not np.array_equal(m,self.pos):
                self.mines.append(m.copy())
        self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH); o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        dists=[np.linalg.norm(self.pos-m) for m in self.mines]
        ni=int(np.argmin(dists)); near=self.mines[ni]; other=self.mines[1-ni]
        o[2]=(near[0]-self.pos[0])/self.size; o[3]=(near[1]-self.pos[1])/self.size
        o[4]=(other[0]-self.pos[0])/self.size; o[5]=(other[1]-self.pos[1])/self.size
        o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        if any(np.array_equal(self.pos,m) for m in self.mines): return self._obs(),-5.,True
        return self._obs(),1.,self.t>=50

class Task7Grid:
    def __init__(self,size=5,T_move=3): self.size=size; self.T_move=T_move
    def reset(self,rng):
        self.pos=np.array([self.size//2]*2)
        corners=[(0,0),(0,self.size-1),(self.size-1,0),(self.size-1,self.size-1)]
        i=int(rng.integers(0,4))
        self.preds=[np.array(corners[i]),np.array(corners[(i+2)%4])]
        self.food=rng.integers(1,self.size-1,2); self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH); o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        o[2]=(self.preds[0][0]-self.pos[0])/self.size; o[3]=(self.preds[0][1]-self.pos[1])/self.size
        o[4]=(self.preds[1][0]-self.pos[0])/self.size; o[5]=(self.preds[1][1]-self.pos[1])/self.size
        o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        if self.t%self.T_move==0:
            for p in self.preds:
                diff=self.pos-p
                if abs(diff[0])>=abs(diff[1]): p+=np.array([int(np.sign(diff[0])),0])
                else: p+=np.array([0,int(np.sign(diff[1]))])
                p[:]=np.clip(p,0,self.size-1)
        if any(np.array_equal(self.pos,p) for p in self.preds): return self._obs(),-5.,True
        return self._obs(),(2. if np.array_equal(self.pos,self.food) else 0.3),self.t>=50

class Task8Grid:
    def __init__(self,size=5): self.size=size; self.fmi=5
    def reset(self,rng):
        self.pos=np.array([self.size//2]*2); self._rng=rng
        self.food=rng.integers(0,self.size,2); self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH); o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        o[2]=(self.food[0]-self.pos[0])/self.size; o[3]=(self.food[1]-self.pos[1])/self.size
        o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        if self.t%self.fmi==0:
            diff=self.pos-self.food
            if abs(diff[0])>=abs(diff[1]): self.food+=np.array([int(np.sign(diff[0])),0])
            else: self.food+=np.array([0,int(np.sign(diff[1]))])
            self.food[:]=np.clip(self.food,0,self.size-1)
        if np.array_equal(self.pos,self.food):
            self.food=self._rng.integers(0,self.size,2); return self._obs(),3.,False
        return self._obs(),-0.1,self.t>=50

class Task9Grid:
    WALLS=frozenset([(0,2),(1,1),(2,3),(3,2),(4,1)])
    def __init__(self,size=5): self.size=size
    def reset(self,rng):
        self.pos=np.array([0,0]); self.goal=np.array([self.size-1,self.size-1])
        self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH); o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        o[2]=(self.goal[0]-self.pos[0])/self.size; o[3]=(self.goal[1]-self.pos[1])/self.size
        for di,(dy,dx) in enumerate([(-1,0),(1,0),(0,-1),(0,1)]):
            np_=np.clip(self.pos+[dy,dx],0,self.size-1)
            o[4+di]=1. if (int(np_[0]),int(np_[1])) in self.WALLS else 0.
        o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        new_pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        if (int(new_pos[0]),int(new_pos[1])) in self.WALLS:
            return self._obs(),-0.5,self.t>=50
        self.pos=new_pos
        if np.array_equal(self.pos,self.goal): return self._obs(),5.,True
        return self._obs(),0.5,self.t>=50

class Task10Grid:
    def __init__(self,size=5,T_move=4): self.size=size; self.T_move=T_move
    def reset(self,rng):
        self.pos=np.array([0,0]); self.pred=np.array([self.size-1,self.size-1])
        self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH); o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        o[2]=(self.pred[0]-self.pos[0])/self.size; o[3]=(self.pred[1]-self.pos[1])/self.size
        o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        if self.t%self.T_move==0:
            diff=self.pos-self.pred
            if abs(diff[0])>=abs(diff[1]): self.pred-=np.array([int(np.sign(diff[0])),0])
            else: self.pred-=np.array([0,int(np.sign(diff[1]))])
            self.pred[:]=np.clip(self.pred,0,self.size-1)
        if np.array_equal(self.pos,self.pred): return self._obs(),5.,True
        return self._obs(),-0.2,self.t>=50

class _InvTask:
    def __init__(self,inner): self.inner=inner
    def reset(self,rng): return -self.inner.reset(rng)
    def step(self,act):
        o,de,d=self.inner.step(act); return -o,de,d

class _HalfTask:
    def __init__(self,inner): self.inner=inner
    def reset(self,rng): return self.inner.reset(rng)
    def step(self,act):
        o,de,d=self.inner.step(act); return o,de*0.5,d

def _mkI(c):
    def f(): return _InvTask(c())
    return f

def _mkH(c):
    def f(): return _HalfTask(c())
    return f

_B5=[Task1Grid,Task2Grid,Task3Grid,Task4Grid,Task5Grid]
ALL_TASK_FACTORIES=(
    [Task1Grid,Task2Grid,Task3Grid,Task4Grid,Task5Grid,
     Task6Grid,Task7Grid,Task8Grid,Task9Grid,Task10Grid]+
    [_mkI(c) for c in _B5]+[_mkH(c) for c in _B5]
)


# ─────────────────────────────────────────────────────────────────
# 汎用 k タスク環境
# ─────────────────────────────────────────────────────────────────

class MultiTaskKEnv:
    def __init__(self,n_tasks=5,with_id=False,task_factories=None):
        if task_factories is not None:
            self.grids=[f() for f in task_factories]; self.n_tasks=len(task_factories)
        else:
            self.n_tasks=n_tasks
            self.grids=[ALL_TASK_FACTORIES[i]() for i in range(n_tasks)]
        self.with_id=with_id; self.task_idx=0
    def reset(self,rng,task_idx=None):
        self.task_idx=int(task_idx) if task_idx is not None else int(rng.integers(0,self.n_tasks))
        obs9=self.grids[self.task_idx].reset(rng); return self._make(obs9)
    def step(self,act):
        obs9,de,done=self.grids[self.task_idx].step(act); return self._make(obs9),de,done
    def _make(self,obs9):
        obs=np.zeros(self.n_tasks*N_CH)
        obs[self.task_idx*N_CH:(self.task_idx+1)*N_CH]=obs9
        if self.with_id:
            oh=np.zeros(self.n_tasks); oh[self.task_idx]=1.
            obs=np.concatenate([obs,oh])
        return obs
    @property
    def task(self): return self.task_idx


# ─────────────────────────────────────────────────────────────────
# MultiTaskHSNN_v19 — 3変更を統合
# prefrontal_mode: 'none'|'change1'|'change2'|'change3'|'all'
# ─────────────────────────────────────────────────────────────────

class MultiTaskHSNN_v19:
    def __init__(self, seed, n_neurons=None, n_tasks=5, D_spatial=D_SPATIAL,
                 lr_min=LR_MIN, lr_max=LR_MAX, power=1.0, E_maintain=0.002,
                 no_spatial_cost=False, inherit_mode='proportional', n_extra_in=0,
                 prefrontal_mode='none',
                 e_maintain_factor=0.5,
                 integration_bonus=2.0,
                 suppression_factor=0.7,
                 suppression_threshold=0.8):
        nn=n_neurons if n_neurons is not None else N
        self.nn=nn; self.n_tasks=n_tasks; self.n_ch=N_CH
        self.E_maintain=E_maintain; self.D_spatial=D_spatial
        self.lr_min=lr_min; self.lr_max=lr_max; self.power=power
        self.inherit_mode=inherit_mode; self.no_spatial_cost=no_spatial_cost
        self.eta=0.07; self.beta=0.05; self.gamma=0.3
        self.tau_trace=0.5; self.tau_wm=0.95; self.sparse=1e-4
        self.alpha_role=0.7; self.pass_rate=0.75
        self.prefrontal_mode=prefrontal_mode
        self.e_maintain_factor=e_maintain_factor
        self.integration_bonus=integration_bonus
        self.suppression_factor=suppression_factor
        self.suppression_threshold=suppression_threshold

        rng=np.random.default_rng(seed); self.rng=rng
        self.pos=rng.random((nn,2)); self.pos_x=self.pos[:,0]

        n_task_in=n_tasks*N_CH; n_in=n_task_in+n_extra_in
        self.n_in=n_in; self.n_task_in=n_task_in
        centers=np.linspace(0,1,n_tasks) if n_tasks>1 else np.array([0.5])

        if no_spatial_cost:
            self.lr_mask=np.ones((nn,n_in)); self.cost_mask=np.zeros((nn,n_in))
        else:
            self.lr_mask=np.zeros((nn,n_in))
            for k,c in enumerate(centers):
                lr_k=np.exp(-np.abs(self.pos_x-c)*D_spatial)
                self.lr_mask[:,k*N_CH:(k+1)*N_CH]=lr_k[:,None]
            if n_extra_in>0: self.lr_mask[:,n_task_in:]=1.0
            self.cost_mask=1.0-self.lr_mask/(self.lr_mask.max()+1e-8)

        s=0.2
        self.Win=np.zeros((nn,n_in))
        if no_spatial_cost:
            self.Win=rng.normal(0,s,(nn,n_in))
        else:
            for k,c in enumerate(centers):
                lr_k=np.exp(-np.abs(self.pos_x-c)*D_spatial)
                self.Win[:,k*N_CH:(k+1)*N_CH]=rng.normal(0,s,(nn,N_CH))*lr_k[:,None]
            if n_extra_in>0: self.Win[:,n_task_in:]=rng.normal(0,s,(nn,n_extra_in))
        self.Wact=rng.normal(0,s,(N_ACT,nn))
        self.tr=np.zeros((nn,n_in)); self.wm=np.zeros(nn)
        self.Win_init=self.Win.copy(); self.Wact_init=self.Wact.copy()
        self.role_memory=rng.random(nn); self.neuron_fitness=np.zeros(nn)
        self.fire_sum=np.zeros((n_tasks,nn)); self.n_fire=np.zeros(n_tasks)

        # v19 追加
        self.integration_scores=np.zeros(nn)   # 動的に更新される統合スコア
        self.pe_int_sum=0.; self.pe_int_n=0     # 統合層PE追跡
        self.pe_spec_sum=0.; self.pe_spec_n=0   # 専門層PE追跡
        self.int_score_history=[]               # 統合スコア平均の推移

    def reset_ep(self,seed):
        rng=np.random.default_rng(seed); ns=0.03
        self.Win=self.Win_init+rng.normal(0,ns,self.Win_init.shape)*self.lr_mask
        self.Wact=self.Wact_init+rng.normal(0,ns,self.Wact_init.shape)
        self.tr[:]=0; self.wm[:]=0

    def evolve(self):
        total=self.neuron_fitness.sum()
        p=(self.neuron_fitness/total) if total>1e-12 else np.ones(self.nn)/self.nn
        p=np.clip(p,0,None); p/=p.sum()
        if self.rng.random()<self.pass_rate:
            idx=self.rng.choice(self.nn,self.nn,replace=True,p=p)
            new_role=self.role_memory[idx]*self.alpha_role+self.rng.random(self.nn)*(1-self.alpha_role)
        else: new_role=self.rng.random(self.nn)
        self.role_memory=np.clip(new_role,0,1); self.neuron_fitness=np.zeros(self.nn)

    def update_integration_scores(self, threshold=0.3):
        na=self.n_tasks
        if sum(1 for k in range(na) if self.n_fire[k]>0)<2: return
        rates=np.array([self.fire_sum[k]/(self.n_fire[k]+1e-8) for k in range(na)])
        peak=rates.max(0)+1e-8
        active=rates/peak>threshold
        self.integration_scores=active.sum(0)/na
        self.int_score_history.append(float(self.integration_scores.mean()))

    def step(self, obs, de, task_idx=0):
        h=relu(self.Win@obs); h/=(h.max()+1e-8)
        self.fire_sum[task_idx]+=h; self.n_fire[task_idx]+=1

        pe_per_neuron=np.abs(h-self.wm)
        pe=float(pe_per_neuron.mean())
        self.wm=self.tau_wm*self.wm+(1-self.tau_wm)*h

        # PE追跡 (統合層 vs 専門層)
        int_mask=self.integration_scores>0.5
        spec_mask=self.integration_scores<0.2
        if int_mask.any():
            self.pe_int_sum+=float(pe_per_neuron[int_mask].mean()); self.pe_int_n+=1
        if spec_mask.any():
            self.pe_spec_sum+=float(pe_per_neuron[spec_mask].mean()); self.pe_spec_n+=1

        if de>0:
            em=(self.role_memory>0.6).astype(float)
            self.neuron_fitness+=de*h*em; self.role_memory+=0.01*h*em
        elif de<0:
            im=(self.role_memory<0.4).astype(float)
            self.neuron_fitness+=abs(de)*h*im*0.5; self.role_memory-=0.01*h*im
        self.role_memory=np.clip(self.role_memory,0,1)

        sign_de=np.sign(de) if de!=0 else 0.
        lam=self.eta*(pe**self.beta)*(abs(de)**self.gamma)*sign_de

        # Change3: 専門層の過発火抑制 (適格トレースの計算に使う h を修正)
        h_tr=h.copy()
        if self.prefrontal_mode in ('change3','all'):
            suppress=spec_mask & (h>self.suppression_threshold)
            h_tr[suppress]*=self.suppression_factor

        self.tr=self.tau_trace*self.tr+np.outer(h_tr,obs)

        # Change2: 統合ニューロンの優先更新
        if self.prefrontal_mode in ('change2','all'):
            bonus=np.ones(self.nn); bonus[int_mask]=self.integration_bonus
            self.Win+=lam*self.tr*self.lr_mask*bonus[:,None]
        else:
            self.Win+=lam*self.tr*self.lr_mask

        # Change1: 統合ニューロンの維持コスト削減
        if self.prefrontal_mode in ('change1','all'):
            ef=np.ones(self.nn); ef[int_mask]=self.e_maintain_factor
            self.Win-=(self.E_maintain*ef[:,None])*self.Win*self.cost_mask
        else:
            self.Win-=self.E_maintain*self.Win*self.cost_mask

        self.Win-=self.sparse*np.sign(self.Win)
        probs=softmax(self.Wact@h)
        act=int(np.random.choice(N_ACT,p=probs))
        return act,pe,h.copy()

    def inherit(self,steps_survived,max_steps=50):
        mode=self.inherit_mode
        if mode=='none': return
        elif mode=='fixed': lr=0.033
        elif mode=='binary': lr=0.15 if steps_survived==max_steps else 0.
        elif mode=='proportional': lr=get_lr(steps_survived,max_steps,self.lr_min,self.lr_max,self.power)
        else: lr=0.
        self.Win_init+=lr*(self.Win-self.Win_init)
        self.Wact_init+=lr*(self.Wact-self.Wact_init)

    def reset_fire(self): self.fire_sum[:]=0; self.n_fire[:]=0

    def task_selectivity_k(self,k):
        fk=self.fire_sum[k]/(self.n_fire[k]+1e-8)
        others=[j for j in range(self.n_tasks) if j!=k and self.n_fire[j]>0]
        if not others: return np.zeros(self.nn)
        f_others=np.mean([self.fire_sum[j]/(self.n_fire[j]+1e-8) for j in others],axis=0)
        return (fk-f_others)/(fk+f_others+1e-8)

    def mean_abs_corr(self,n_active=None):
        na=n_active if n_active else self.n_tasks
        corrs=[abs(pearsonr(self.pos_x,self.task_selectivity_k(k))[0]) for k in range(na)]
        return float(np.mean(corrs))

    def integration_ratio(self,threshold=0.3,n_active=None):
        na=n_active if n_active else self.n_tasks
        rates=np.array([self.fire_sum[k]/(self.n_fire[k]+1e-8) for k in range(na)])
        peak=rates.max(0)+1e-8; active=rates/peak>threshold
        return float((active.sum(0)>=2).mean())

    def get_pe_stats(self):
        pe_int=self.pe_int_sum/max(self.pe_int_n,1)
        pe_spec=self.pe_spec_sum/max(self.pe_spec_n,1)
        return pe_int, pe_spec

    def int_layer_stats(self):
        n_int=int((self.integration_scores>0.5).sum())
        n_spec=int((self.integration_scores<0.2).sum())
        return n_int, n_spec


# ─────────────────────────────────────────────────────────────────
# 学習ループ
# ─────────────────────────────────────────────────────────────────

def run_ep(agent,env,seed,task_force=None,max_steps=50):
    rng=np.random.default_rng(seed)
    obs=env.reset(rng,task_idx=task_force)
    agent.reset_ep(seed); total=0.; de=0.; steps=0; tidx=env.task
    for _ in range(max_steps):
        act,pe,h=agent.step(obs,de,task_idx=tidx)
        obs,de,done=env.step(act); total+=de; steps+=1
        if done: break
    agent.inherit(steps,max_steps=max_steps)
    return total,steps

def run_gen(agent,env,gen_idx,seed_off,task_force=None):
    scores=[run_ep(agent,env,gen_idx*10000+ep+seed_off,task_force=task_force)[0]
            for ep in range(EPS_GEN)]
    return float(np.mean(scores))

def eval_fit(agent,env,seed_off,n_gen=4,task_force=None):
    return float(np.mean([run_gen(agent,env,g+9000,seed_off,task_force=task_force)
                          for g in range(n_gen)]))

def measure_sel(agent,env,n_ep=50,seed_off=500000):
    agent.reset_fire(); n_tasks=env.n_tasks
    for ep in range(n_ep):
        tidx=ep%n_tasks; rng=np.random.default_rng(seed_off+ep)
        obs=env.reset(rng,task_idx=tidx); de=0.; agent.reset_ep(seed_off+ep)
        for _ in range(50):
            act,pe,h=agent.step(obs,de,task_idx=tidx)
            obs,de,done=env.step(act)
            if done: break

def train_v19(agent,env,n_gen,seed_off,task_force=None):
    scores=[]
    for g in range(n_gen):
        sc=run_gen(agent,env,g,seed_off,task_force=task_force)
        scores.append(sc); agent.evolve()
        if (g+1)%5==0 or g==n_gen-1:
            agent.update_integration_scores()
    return scores


# ═════════════════════════════════════════════════════════════════
print("="*68)
print(" experiment_v19: 前頭前野的機能強化")
print(f" N={N}  EPS_GEN={EPS_GEN}  SEEDS={SEEDS}")
print(" Change1:維持コスト削減  Change2:優先更新  Change3:過発火抑制")
print("="*68)
t_total=time.time()

N_TASKS_ABL = 10   # Steps 2-6 の基本タスク数


# ══ Steps 2-6: アブレーション (各変更の独立効果) ═════════════════
print(f"\n[Steps2-6] 変更アブレーション ({N_TASKS_ABL}T, {N_GEN_ABL}世代)")
modes=[
    ('none',    '変更なし (baseline)'),
    ('change1', 'C1: 維持コスト×0.5'),
    ('change2', 'C2: 優先更新×2.0'),
    ('change3', 'C3: 過発火抑制×0.7'),
    ('all',     'All: 1+2+3統合'),
]
results_abl={}; agents_abl={}

for mode,desc in modes:
    t0=time.time(); fits=[]; corrs=[]; irs=[]
    last_ag=None
    for sd in SEEDS:
        ag=MultiTaskHSNN_v19(sd,n_tasks=N_TASKS_ABL,prefrontal_mode=mode)
        env=MultiTaskKEnv(n_tasks=N_TASKS_ABL)
        train_v19(ag,env,N_GEN_ABL,sd)
        measure_sel(ag,env,n_ep=N_TASKS_ABL*20,seed_off=100000+sd*1000)
        ag.update_integration_scores()
        fit=eval_fit(ag,env,sd,n_gen=4)
        c=ag.mean_abs_corr(n_active=N_TASKS_ABL)
        ir=ag.integration_ratio(n_active=N_TASKS_ABL)
        fits.append(fit); corrs.append(c); irs.append(ir)
        last_ag=ag
    r={'fit':float(np.mean(fits)),'corr':float(np.mean(corrs)),'ir':float(np.mean(irs)),
       'desc':desc}
    results_abl[mode]=r; agents_abl[mode]=last_ag
    print(f"  {mode:8s} ({desc[:16]:16s}): fit={r['fit']:.2f}  "
          f"corr={r['corr']:.3f}  ir={r['ir']:.3f}  ({time.time()-t0:.1f}s)")

# 判定
fit_baseline=results_abl['none']['fit']
fit_all=results_abl['all']['fit']
q1_c1=results_abl['change1']['fit']>fit_baseline
q2_c2=results_abl['change2']['fit']>fit_baseline
q3_c3_helps=results_abl['change3']['fit']>fit_baseline
q_all_best=fit_all==max(r['fit'] for r in results_abl.values())
print(f"\n  baseline fit={fit_baseline:.2f}")
print(f"  C1 improve: {'YES' if q1_c1 else 'NO'}  "
      f"C2 improve: {'YES' if q2_c2 else 'NO'}  "
      f"C3 improve: {'YES' if q3_c3_helps else 'NO'}  "
      f"All best: {'YES' if q_all_best else 'NO'}")


# ══ Step 7: タスク数スケーリング (改良前後比較) ═══════════════════
print(f"\n[Step7] タスク数スケーリング 'none' vs 'all'  ({N_GEN_SCALE}世代)")
task_counts=[2,5,10,20]

# v18比較値 (report_v18.mdより)
v18_ref={'corr':{2:0.851,5:0.412,10:0.470,20:0.427},
         'fit': {2:13.52, 5:-1.39, 10:2.11, 20:-2.00}}

results_scale={}
for mode in ('none','all'):
    results_scale[mode]={}
    for nt in task_counts:
        t0=time.time(); fits=[]; corrs=[]
        for sd in SEEDS:
            ag=MultiTaskHSNN_v19(sd,n_tasks=nt,prefrontal_mode=mode)
            env=MultiTaskKEnv(n_tasks=nt)
            train_v19(ag,env,N_GEN_SCALE,sd)
            measure_sel(ag,env,n_ep=nt*20,seed_off=200000+sd*1000)
            ag.update_integration_scores()
            fits.append(eval_fit(ag,env,sd,n_gen=4))
            corrs.append(ag.mean_abs_corr(n_active=nt))
        results_scale[mode][nt]={'fit':float(np.mean(fits)),'corr':float(np.mean(corrs))}
    fits_str='  '.join(f'{nt}T:{results_scale[mode][nt]["fit"]:.2f}' for nt in task_counts)
    print(f"  {mode:5s}: {fits_str}  ({time.time()-t0:.1f}s total)")

# Q3: 5Tの性能崩壊が回復したか
fit_5t_none=results_scale['none'][5]['fit']
fit_5t_all=results_scale['all'][5]['fit']
q3_5t_recovery=fit_5t_all>0.0
q4_collapse_later=(results_scale['all'][5]['corr']>0.3 and
                   results_scale['none'][5]['corr']<=0.3)
print(f"\n  5T fit: none={fit_5t_none:.2f}  all={fit_5t_all:.2f}  "
      f"→ Q3(5T回復): {'YES' if q3_5t_recovery else 'NO'}")


# ══ Step 8: 統合層の「賢さ」測定 ══════════════════════════════════
print("\n[Step8] 統合層 PE vs 専門層 PE (none vs all @10T)")
pe_results={}
for mode in ('none','all'):
    ag=agents_abl[mode]
    pe_int,pe_spec=ag.get_pe_stats()
    n_int,n_spec=ag.int_layer_stats()
    int_score_mean=float(ag.integration_scores.mean())
    pe_results[mode]={'pe_int':pe_int,'pe_spec':pe_spec,'n_int':n_int,'n_spec':n_spec,
                      'int_score':int_score_mean}
    q5_smarter=(pe_int>pe_spec) if mode=='all' else None
    print(f"  {mode:5s}: PE_int={pe_int:.4f}  PE_spec={pe_spec:.4f}  "
          f"n_int={n_int}  n_spec={n_spec}")

q5_integration_smarter=(pe_results['all']['pe_int']>pe_results['none']['pe_int'] or
                        pe_results['all']['pe_spec']<pe_results['none']['pe_spec'])
print(f"  Q5 統合層がより賢く: {'YES' if q5_integration_smarter else 'NO'}")


# ══ Step 9: 壊滅的忘却への影響 ═══════════════════════════════════
print(f"\n[Step9] 壊滅的忘却テスト  A({N_GEN_FGT}gen)→B({N_GEN_FGT}gen)→eval")
fgt_results={}
for mode in ('none','all'):
    t0=time.time(); fits_a=[]; fits_c=[]
    for sd in SEEDS:
        ag=MultiTaskHSNN_v19(sd,n_tasks=10,prefrontal_mode=mode)
        env=MultiTaskKEnv(n_tasks=10)
        # Phase A: タスク1のみ
        train_v19(ag,env,N_GEN_FGT,sd+10000,task_force=0)
        fit_a=eval_fit(ag,env,sd+10000,n_gen=3,task_force=0)
        # Phase B: 全タスク
        train_v19(ag,env,N_GEN_FGT,sd+20000)
        # Phase C: タスク1の評価
        fit_c=eval_fit(ag,env,sd+30000,n_gen=3,task_force=0)
        fits_a.append(fit_a); fits_c.append(fit_c)
    fa=float(np.mean(fits_a)); fc=float(np.mean(fits_c))
    fgt=(fa-fc)/(abs(fa)+1e-8)
    fgt_results[mode]={'fit_a':fa,'fit_c':fc,'fgt':fgt}
    print(f"  {mode:5s}: fit_A={fa:.2f}  fit_C={fc:.2f}  "
          f"忘却={fgt:.1%}  ({time.time()-t0:.1f}s)")

fgt_improved=(fgt_results['all']['fgt']<fgt_results['none']['fgt'])
print(f"  忘却改善: {'YES' if fgt_improved else 'NO'}  "
      f"({fgt_results['none']['fgt']:.1%} → {fgt_results['all']['fgt']:.1%})")


# ══ 可視化 ══════════════════════════════════════════════════════
print("\n[図] 可視化生成...")
fig=plt.figure(figsize=(24,18))
gs=GridSpec(3,4,figure=fig,hspace=0.55,wspace=0.42)
fig.suptitle("experiment_v19: Prefrontal Enhancement — Integration Layer Quality",
             fontsize=12,fontweight='bold')

mode_labels=[m for m,_ in modes]
mode_short=['None','C1','C2','C3','All']
COLS=['#607D8B','#2196F3','#FF9800','#9C27B0','#F44336']

# ── Row1: アブレーション棒グラフ ──────────────────────────────
ax=fig.add_subplot(gs[0,:2])
fit_vals=[results_abl[m]['fit'] for m in mode_labels]
bars=ax.bar(mode_short,fit_vals,color=COLS,edgecolor='black',linewidth=0.8,alpha=0.85)
for bar,v in zip(bars,fit_vals):
    ypos=v+0.1 if v>=0 else v-0.3
    ax.text(bar.get_x()+bar.get_width()/2,ypos,f'{v:.2f}',
            ha='center',fontsize=11,fontweight='bold')
ax.axhline(0,color='black',linewidth=0.8,linestyle='-')
ax.axhline(fit_baseline,color='gray',linewidth=1.5,linestyle='--',label=f'baseline={fit_baseline:.2f}')
ax.set_ylabel('fit_mean'); ax.legend(fontsize=9)
ax.set_title(f'Fig A: 各変更の独立効果 ({N_TASKS_ABL}T, {N_GEN_ABL}gen)\nAll={fit_all:.2f} vs baseline={fit_baseline:.2f}')
ax.grid(True,alpha=0.3,axis='y')

ax=fig.add_subplot(gs[0,2])
corr_vals=[results_abl[m]['corr'] for m in mode_labels]
ir_vals=[results_abl[m]['ir'] for m in mode_labels]
x=np.arange(len(mode_short)); w=0.35
ax.bar(x-w/2,corr_vals,w,label='|corr|',color=COLS,alpha=0.8,edgecolor='black')
ax.bar(x+w/2,ir_vals,w,label='ir',color=COLS,alpha=0.4,edgecolor='black',hatch='//')
ax.set_xticks(x); ax.set_xticklabels(mode_short)
ax.set_ylim(0,1); ax.legend(fontsize=8)
ax.set_title('Fig B: corr & ir'); ax.grid(True,alpha=0.3,axis='y')

ax=fig.add_subplot(gs[0,3])
pe_modes=['none','all']
pe_int_vals=[pe_results[m]['pe_int'] for m in pe_modes]
pe_spec_vals=[pe_results[m]['pe_spec'] for m in pe_modes]
x2=np.arange(2); w2=0.35
bars1=ax.bar(x2-w2/2,pe_int_vals,w2,label='PE_integrators',color=['#9E9E9E','#F44336'],alpha=0.85,edgecolor='black')
bars2=ax.bar(x2+w2/2,pe_spec_vals,w2,label='PE_specialists',color=['#9E9E9E','#F44336'],alpha=0.4,edgecolor='black',hatch='//')
for bar,v in zip(list(bars1)+list(bars2),[*pe_int_vals,*pe_spec_vals]):
    ax.text(bar.get_x()+bar.get_width()/2,v+0.0005,f'{v:.3f}',
            ha='center',fontsize=9,fontweight='bold')
ax.set_xticks(x2); ax.set_xticklabels(['None','All'])
ax.legend(fontsize=8)
ax.set_title('Fig C: PE comparison\n(integrators vs specialists)')
ax.grid(True,alpha=0.3,axis='y')

# ── Row2: タスク数スケーリング ────────────────────────────────
xt_labels=[f'{nt}T' for nt in task_counts]
for col,(mode,color,label) in enumerate([('none','#607D8B','None'),('all','#F44336','All')]):
    ax=fig.add_subplot(gs[1,col])
    fits=[results_scale[mode][nt]['fit'] for nt in task_counts]
    corrs=[results_scale[mode][nt]['corr'] for nt in task_counts]
    ax2=ax.twinx()
    ax.plot(xt_labels,fits,'o-',color=color,linewidth=2.5,markersize=9,label='fit')
    ax2.plot(xt_labels,corrs,'s--',color=color,linewidth=2,markersize=8,alpha=0.6,label='corr')
    ax.axhline(0,color='black',linewidth=0.8)
    for x,v in zip(xt_labels,fits):
        ax.annotate(f'{v:.1f}',(x,v),textcoords='offset points',xytext=(0,10),ha='center',fontsize=10)
    ax.set_ylabel('fit_mean',color=color); ax2.set_ylabel('|corr|',color=color)
    ax2.set_ylim(0,1)
    ax.set_title(f'Fig D{col+1}: Scaling [{label}]\nC1 only: {fits[1]:.1f} @ 5T')
    ax.grid(True,alpha=0.3)

# ── Row2: 比較差分 ────────────────────────────────────────────
ax=fig.add_subplot(gs[1,2])
fit_diff=[results_scale['all'][nt]['fit']-results_scale['none'][nt]['fit']
          for nt in task_counts]
bars=ax.bar(xt_labels,fit_diff,
            color=['#4CAF50' if d>0 else '#F44336' for d in fit_diff],
            edgecolor='black',linewidth=0.8,alpha=0.85)
for bar,v in zip(bars,fit_diff):
    ax.text(bar.get_x()+bar.get_width()/2,v+0.05 if v>=0 else v-0.3,f'{v:+.2f}',
            ha='center',fontsize=11,fontweight='bold')
ax.axhline(0,color='black',linewidth=1)
ax.set_ylabel('fit(All) - fit(None)'); ax.set_title('Fig E: 改良による性能差 (All-None)')
ax.grid(True,alpha=0.3,axis='y')

ax=fig.add_subplot(gs[1,3])
fgt_modes=['none','all']
fa_vals=[fgt_results[m]['fit_a'] for m in fgt_modes]
fc_vals=[fgt_results[m]['fit_c'] for m in fgt_modes]
x3=np.arange(2); w3=0.35
ax.bar(x3-w3/2,fa_vals,w3,label='fit_A (T1 alone)',color=['#2196F3','#2196F3'],alpha=0.85,edgecolor='black')
ax.bar(x3+w3/2,fc_vals,w3,label='fit_C (after 10T)',
       color=['#F44336' if fgt_results[m]['fgt']>0 else '#4CAF50' for m in fgt_modes],
       alpha=0.85,edgecolor='black')
ax.axhline(0,color='black',linewidth=0.8)
for i,m in enumerate(fgt_modes):
    ax.text(i,max(fa_vals[i],fc_vals[i])+0.5,
            f"fgt={fgt_results[m]['fgt']:.1%}",ha='center',fontsize=10,fontweight='bold')
ax.set_xticks(x3); ax.set_xticklabels(['None','All'])
ax.legend(fontsize=9)
ax.set_title('Fig F: 壊滅的忘却テスト\nPhase A vs C @10T')
ax.grid(True,alpha=0.3,axis='y')

# ── Row3: 統合スコア推移 + サマリー ──────────────────────────
ax=fig.add_subplot(gs[2,:2])
for mode,color in [('none','#607D8B'),('all','#F44336')]:
    hist=agents_abl[mode].int_score_history
    if hist:
        ax.plot(hist,color=color,linewidth=2,label=mode)
ax.set_xlabel('integration_scores update step (every 5 gens)')
ax.set_ylabel('mean integration_score')
ax.set_title('Fig G: 統合スコア収束推移 (@10T)')
ax.legend(fontsize=9); ax.grid(True,alpha=0.3)

ax=fig.add_subplot(gs[2,2])
n_int_vals=[pe_results[m]['n_int'] for m in ['none','all']]
n_spec_vals=[pe_results[m]['n_spec'] for m in ['none','all']]
x4=np.arange(2); w4=0.35
ax.bar(x4-w4/2,n_int_vals,w4,label='n_integration(>0.5)',color=['#9E9E9E','#F44336'],alpha=0.85,edgecolor='black')
ax.bar(x4+w4/2,n_spec_vals,w4,label='n_specialist(<0.2)',color=['#9E9E9E','#2196F3'],alpha=0.85,edgecolor='black',hatch='//')
ax.set_xticks(x4); ax.set_xticklabels(['None','All']); ax.legend(fontsize=8)
ax.set_title('Fig H: 統合層 / 専門層 ニューロン数'); ax.grid(True,alpha=0.3,axis='y')

ax=fig.add_subplot(gs[2,3])
ax.axis('off')
q1_str='YES ✓' if q1_c1 else 'NO ✗'
q2_str='YES ✓' if q2_c2 else 'NO ✗'
q3_str='YES ✓' if q3_5t_recovery else 'NO ✗'
q4_str='YES ✓' if q4_collapse_later else 'N/A'
q5_str='YES ✓' if q5_integration_smarter else 'NO ✗'
fgt_str='YES ✓' if fgt_improved else 'NO ✗'
summary_lines=[
    "Q1: C1で fit改善?",
    f"   {q1_str}  ({fit_baseline:.2f} → {results_abl['change1']['fit']:.2f})",
    "",
    "Q2: C2で学習加速?",
    f"   {q2_str}  ({fit_baseline:.2f} → {results_abl['change2']['fit']:.2f})",
    "",
    "Q3: 5T性能崩壊が回復?",
    f"   {q3_str}  ({fit_5t_none:.2f} → {fit_5t_all:.2f})",
    "",
    "Q4: 崩壊点が遅くなった?",
    f"   {q4_str}",
    "",
    "Q5: 統合層がより賢く?",
    f"   {q5_str}",
    "",
    "忘却の改善?",
    f"   {fgt_str}  "
    f"({fgt_results['none']['fgt']:.1%}→{fgt_results['all']['fgt']:.1%})",
]
for i,line in enumerate(summary_lines):
    color='green' if 'YES' in line else ('red' if 'NO' in line else 'black')
    ax.text(0.02,0.97-i*0.065,line,transform=ax.transAxes,
            fontsize=9.5,family='monospace',va='top',color=color)
ax.set_title("Summary")

plt.savefig('results_v19.png',dpi=120,bbox_inches='tight')
print("  -> results_v19.png saved")


# ══ レポート ═════════════════════════════════════════════════════
elapsed=time.time()-t_total

abl_table=''
for mode,desc in modes:
    r=results_abl[mode]
    abl_table+=f"| {mode:8s} | {desc[:18]:18s} | {r['fit']:.2f} | {r['corr']:.3f} | {r['ir']:.3f} |\n"

scale_table=''
for nt in task_counts:
    rn=results_scale['none'][nt]; ra=results_scale['all'][nt]
    diff=ra['fit']-rn['fit']
    scale_table+=(f"| {nt:2d}T | {rn['fit']:.2f} | {ra['fit']:.2f} | {diff:+.2f} "
                  f"| {rn['corr']:.3f} | {ra['corr']:.3f} |\n")

# 理論的解釈
if q3_5t_recovery:
    theory=("「統合層の質を上げることで5Tの性能崩壊が回復した。\n"
            " 専門層の薄さ（1タスクあたり数個のニューロン）は問題ではなく、\n"
            " 統合層が入力を適切に処理できないことが性能崩壊の原因だった。\n"
            " これは前頭前野の役割——少ない専門野でも統合の質で補える——\n"
            " の計算的実証と解釈できる。」")
else:
    theory=("「統合層の質を上げても5Tの性能崩壊は完全には回復しなかった。\n"
            " 性能崩壊はより根本的な問題（タスク干渉 or 入力空間の複雑さ）\n"
            " に起因する可能性がある。次のステップ: タスク類似度に基づく\n"
            " スケジューリング or 学習率の適応的制御。」")

report=f"""# 前頭前野的機能強化実験 v19 報告書
「統合層の質を上げることで性能崩壊を回復できるか」

## 核心の二文

「{N_TASKS_ABL}Tベースライン fit={fit_baseline:.2f}、
 全変更(All)適用後 fit={fit_all:.2f}（{'+' if fit_all>fit_baseline else ''}{fit_all-fit_baseline:.2f}）。
 Q3: 5T性能崩壊の回復 → {'YES ✓' if q3_5t_recovery else 'NO ✗'} (none={fit_5t_none:.2f} → all={fit_5t_all:.2f})」

「PE_integrators(None)={pe_results['none']['pe_int']:.4f}、
 PE_integrators(All)={pe_results['all']['pe_int']:.4f}。
 忘却改善 → {'YES ✓' if fgt_improved else 'NO ✗'} ({fgt_results['none']['fgt']:.1%} → {fgt_results['all']['fgt']:.1%})」

## 1. 各変更の独立効果 ({N_TASKS_ABL}T, {N_GEN_ABL}世代)

| 条件 | 説明 | fit_mean | |corr| | ir |
|------|------|---------|-------|-----|
{abl_table}
Q1 C1(維持コスト削減)で改善: {q1_str}
Q2 C2(優先更新)で改善:       {q2_str}
C3(過発火抑制)で改善:        {'YES ✓' if q3_c3_helps else 'NO ✗'}
All統合が最良:               {'YES ✓' if q_all_best else 'NO ✗'}

## 2. タスク数スケーリング比較 (none vs all)

| タスク数 | fit(None) | fit(All) | 差 | corr(None) | corr(All) |
|---------|-----------|----------|-----|-----------|----------|
{scale_table}
Q3 5T性能崩壊の回復: {q3_str}  ({fit_5t_none:.2f} → {fit_5t_all:.2f})
Q4 崩壊点が遅延:     {q4_str}

v18参照: 5T=-1.39, 10T=2.11, 20T=-2.00

## 3. 統合層の「賢さ」測定

| 条件 | PE_integrators | PE_specialists | n_int | n_spec |
|------|---------------|----------------|-------|--------|
| None | {pe_results['none']['pe_int']:.4f} | {pe_results['none']['pe_spec']:.4f} | {pe_results['none']['n_int']} | {pe_results['none']['n_spec']} |
| All  | {pe_results['all']['pe_int']:.4f} | {pe_results['all']['pe_spec']:.4f} | {pe_results['all']['n_int']} | {pe_results['all']['n_spec']} |

Q5 統合層がより賢く: {q5_str}

## 4. 壊滅的忘却への影響

| 条件 | fit_A (T1のみ) | fit_C (10T後) | 忘却率 |
|------|--------------|-------------|-------|
| None | {fgt_results['none']['fit_a']:.2f} | {fgt_results['none']['fit_c']:.2f} | {fgt_results['none']['fgt']:.1%} |
| All  | {fgt_results['all']['fit_a']:.2f} | {fgt_results['all']['fit_c']:.2f} | {fgt_results['all']['fgt']:.1%} |

忘却の改善: {fgt_str}

## 5. 理論的解釈（論文への追加候補）

{theory}

実験完了: elapsed={elapsed:.0f}s
"""
with open('report_v19.md','w',encoding='utf-8') as f:
    f.write(report)
print("  -> report_v19.md saved")
print(f"\n実験完了: elapsed={elapsed:.0f}s")
