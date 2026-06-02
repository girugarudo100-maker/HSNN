#!/usr/bin/env python3
"""
experiment_v18.py  ストレステスト：HSNNの限界と崩壊パターン
タスク量増加による崩壊点特定 + 仮説否定実験 (18a-d)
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
N_GEN_STRESS=20; N_GEN_FALSIF=20; N_GEN_SCALE=15

def get_lr(steps, max_steps=50, lr_min=LR_MIN, lr_max=LR_MAX, power=1.0):
    return lr_min+(lr_max-lr_min)*(steps/max(max_steps,1))**power


# ── T1-T5 (v17と同じ) ─────────────────────────────────────────────

class Task1Grid:
    def __init__(self, size=5): self.size=size
    def reset(self, rng):
        self.pos=np.array([self.size//2]*2)
        self.mine=rng.integers(0,self.size,2)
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
    def __init__(self, size=5, T_move=3): self.size=size; self.T_move=T_move
    def reset(self, rng):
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
    def __init__(self, size=5, food_interval=10): self.size=size; self.food_interval=food_interval
    def reset(self, rng):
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
        elif self.t%self.food_interval==0:
            self.food=self._rng.integers(0,self.size,2); de=0.
        else: de=0.
        return self._obs(),de,self.t>=50

class Task4Grid:
    def __init__(self, size=5): self.size=size
    def reset(self, rng):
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
    def __init__(self, size=5, n_mines=3): self.size=size; self.n_mines=n_mines
    def reset(self, rng):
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


# ── T6-T10 新規タスク ─────────────────────────────────────────────

class Task6Grid:
    """T6: 地雷2個（難易度上昇）"""
    def __init__(self, size=5): self.size=size
    def reset(self, rng):
        self.pos=np.array([self.size//2]*2); self.mines=[]
        while len(self.mines)<2:
            m=rng.integers(0,self.size,2)
            if not any(np.array_equal(m,x) for x in self.mines) and not np.array_equal(m,self.pos):
                self.mines.append(m.copy())
        self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH); o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        dists=[np.linalg.norm(self.pos-m) for m in self.mines]
        ni=int(np.argmin(dists)); near=self.mines[ni]
        o[2]=(near[0]-self.pos[0])/self.size; o[3]=(near[1]-self.pos[1])/self.size
        other=self.mines[1-ni]
        o[4]=(other[0]-self.pos[0])/self.size; o[5]=(other[1]-self.pos[1])/self.size
        o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        if any(np.array_equal(self.pos,m) for m in self.mines): return self._obs(),-5.,True
        return self._obs(),1.,self.t>=50

class Task7Grid:
    """T7: 捕食者2体（複数脅威）"""
    def __init__(self, size=5, T_move=3): self.size=size; self.T_move=T_move
    def reset(self, rng):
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
    """T8: 食物が動く（動的環境）"""
    def __init__(self, size=5): self.size=size; self.fmi=5
    def reset(self, rng):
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
    """T9: 迷路（固定壁あり 5×5）"""
    WALLS=frozenset([(0,2),(1,1),(2,3),(3,2),(4,1)])
    def __init__(self, size=5): self.size=size
    def reset(self, rng):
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
    """T10: 逆捕食者（捕食者を追う）"""
    def __init__(self, size=5, T_move=4): self.size=size; self.T_move=T_move
    def reset(self, rng):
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


# ── T11-T20 ラッパー ──────────────────────────────────────────────

class _InvertedTask:
    def __init__(self, inner): self.inner=inner
    def reset(self, rng): return -self.inner.reset(rng)
    def step(self, act):
        obs,de,done=self.inner.step(act); return -obs,de,done

class _HalfEnergyTask:
    def __init__(self, inner): self.inner=inner
    def reset(self, rng): return self.inner.reset(rng)
    def step(self, act):
        obs,de,done=self.inner.step(act); return obs,de*0.5,done

def _make_inv(cls):
    def f(): return _InvertedTask(cls())
    return f

def _make_half(cls):
    def f(): return _HalfEnergyTask(cls())
    return f

_BASE5=[Task1Grid,Task2Grid,Task3Grid,Task4Grid,Task5Grid]

ALL_TASK_FACTORIES=(
    [Task1Grid,Task2Grid,Task3Grid,Task4Grid,Task5Grid,
     Task6Grid,Task7Grid,Task8Grid,Task9Grid,Task10Grid]+
    [_make_inv(c) for c in _BASE5]+   # T11-T15
    [_make_half(c) for c in _BASE5]   # T16-T20
)
assert len(ALL_TASK_FACTORIES)==20


# ─────────────────────────────────────────────────────────────────
# 汎用 k タスク環境
# ─────────────────────────────────────────────────────────────────

class MultiTaskKEnvV18:
    def __init__(self, n_tasks=5, with_id=False, task_factories=None):
        if task_factories is not None:
            self.grids=[f() for f in task_factories]; self.n_tasks=len(task_factories)
        else:
            assert n_tasks<=len(ALL_TASK_FACTORIES), f"max 20 tasks, got {n_tasks}"
            self.n_tasks=n_tasks
            self.grids=[ALL_TASK_FACTORIES[i]() for i in range(n_tasks)]
        self.with_id=with_id; self.task_idx=0

    def reset(self, rng, task_idx=None):
        self.task_idx=int(task_idx) if task_idx is not None else int(rng.integers(0,self.n_tasks))
        obs9=self.grids[self.task_idx].reset(rng); return self._make(obs9)

    def step(self, act):
        obs9,de,done=self.grids[self.task_idx].step(act); return self._make(obs9),de,done

    def _make(self, obs9):
        obs=np.zeros(self.n_tasks*N_CH)
        obs[self.task_idx*N_CH:(self.task_idx+1)*N_CH]=obs9
        if self.with_id:
            one_hot=np.zeros(self.n_tasks); one_hot[self.task_idx]=1.
            obs=np.concatenate([obs,one_hot])
        return obs

    @property
    def task(self): return self.task_idx


# ─────────────────────────────────────────────────────────────────
# 多タスク空間 HSNN (n_neurons パラメータ追加)
# ─────────────────────────────────────────────────────────────────

class MultiTaskHSNN:
    def __init__(self, seed, n_neurons=None, n_tasks=5, D_spatial=D_SPATIAL,
                 lr_min=LR_MIN, lr_max=LR_MAX, power=1.0, E_maintain=0.002,
                 no_spatial_cost=False, inherit_mode='proportional', n_extra_in=0):
        nn=n_neurons if n_neurons is not None else N
        self.nn=nn; self.n_tasks=n_tasks; self.n_ch=N_CH
        self.E_maintain=E_maintain; self.D_spatial=D_spatial
        self.lr_min=lr_min; self.lr_max=lr_max; self.power=power
        self.inherit_mode=inherit_mode; self.no_spatial_cost=no_spatial_cost
        self.eta=0.07; self.beta=0.05; self.gamma=0.3
        self.tau_trace=0.5; self.tau_wm=0.95; self.sparse=1e-4
        self.alpha_role=0.7; self.pass_rate=0.75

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

    def reset_ep(self, seed):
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

    def step(self, obs, de, task_idx=0):
        h=relu(self.Win@obs); h/=(h.max()+1e-8)
        self.fire_sum[task_idx]+=h; self.n_fire[task_idx]+=1
        pe=float(np.abs(h-self.wm).mean())
        self.wm=self.tau_wm*self.wm+(1-self.tau_wm)*h
        if de>0:
            em=(self.role_memory>0.6).astype(float)
            self.neuron_fitness+=de*h*em; self.role_memory+=0.01*h*em
        elif de<0:
            im=(self.role_memory<0.4).astype(float)
            self.neuron_fitness+=abs(de)*h*im*0.5; self.role_memory-=0.01*h*im
        self.role_memory=np.clip(self.role_memory,0,1)
        sign_de=np.sign(de) if de!=0 else 0.
        lam=self.eta*(pe**self.beta)*(abs(de)**self.gamma)*sign_de
        self.tr=self.tau_trace*self.tr+np.outer(h,obs)
        self.Win+=lam*self.tr*self.lr_mask
        self.Win-=self.E_maintain*self.Win*self.cost_mask
        self.Win-=self.sparse*np.sign(self.Win)
        probs=softmax(self.Wact@h)
        act=int(np.random.choice(N_ACT,p=probs))
        return act,pe,h.copy()

    def inherit(self, steps_survived, max_steps=50):
        mode=self.inherit_mode
        if mode=='none': return
        elif mode=='fixed': lr=0.033
        elif mode=='binary': lr=0.15 if steps_survived==max_steps else 0.
        elif mode=='proportional': lr=get_lr(steps_survived,max_steps,self.lr_min,self.lr_max,self.power)
        else: lr=0.
        self.Win_init+=lr*(self.Win-self.Win_init)
        self.Wact_init+=lr*(self.Wact-self.Wact_init)

    def reset_fire(self): self.fire_sum[:]=0; self.n_fire[:]=0

    def task_selectivity_k(self, k):
        fk=self.fire_sum[k]/(self.n_fire[k]+1e-8)
        others=[j for j in range(self.n_tasks) if j!=k and self.n_fire[j]>0]
        if not others: return np.zeros(self.nn)
        f_others=np.mean([self.fire_sum[j]/(self.n_fire[j]+1e-8) for j in others],axis=0)
        return (fk-f_others)/(fk+f_others+1e-8)

    def mean_abs_corr(self, axis=0, n_active=None):
        na=n_active if n_active else self.n_tasks
        proj=self.pos[:,axis]
        corrs=[abs(pearsonr(proj,self.task_selectivity_k(k))[0]) for k in range(na)]
        return float(np.mean(corrs))

    def integration_ratio(self, threshold=0.3, n_active=None):
        na=n_active if n_active else self.n_tasks
        rates=np.array([self.fire_sum[k]/(self.n_fire[k]+1e-8) for k in range(na)])
        peak=rates.max(0)+1e-8; active=rates/peak>threshold
        return float((active.sum(0)>=2).mean())

    def n_specialized(self, threshold=0.3, n_active=None):
        na=n_active if n_active else self.n_tasks
        rates=np.array([self.fire_sum[k]/(self.n_fire[k]+1e-8) for k in range(na)])
        peak=rates.max(0)+1e-8; active=rates/peak>threshold
        return int((active.sum(0)==1).sum())

    def random_projection_rank(self, n_rand=100, rng_seed=42):
        rng2=np.random.default_rng(rng_seed)
        sel0=self.task_selectivity_k(0)
        corr_x=abs(pearsonr(self.pos[:,0],sel0)[0])
        rand_corrs=[]
        for _ in range(n_rand):
            v=rng2.standard_normal(2); v/=(np.linalg.norm(v)+1e-8)
            proj=self.pos@v
            rand_corrs.append(abs(pearsonr(proj,sel0)[0]))
        rank_pct=float(np.mean(np.array(rand_corrs)>=corr_x)*100)
        return corr_x, rand_corrs, rank_pct


# ─────────────────────────────────────────────────────────────────
# 学習ループ
# ─────────────────────────────────────────────────────────────────

def run_ep(agent, env, seed, task_force=None, max_steps=50):
    rng=np.random.default_rng(seed)
    obs=env.reset(rng,task_idx=task_force)
    agent.reset_ep(seed); total=0.; de=0.; steps=0; tidx=env.task
    for _ in range(max_steps):
        act,pe,h=agent.step(obs,de,task_idx=tidx)
        obs,de,done=env.step(act); total+=de; steps+=1
        if done: break
    agent.inherit(steps,max_steps=max_steps)
    return total,steps

def run_gen(agent, env, gen_idx, seed_off, task_force=None):
    scores=[run_ep(agent,env,gen_idx*10000+ep+seed_off,task_force=task_force)[0]
            for ep in range(EPS_GEN)]
    return float(np.mean(scores))

def eval_fit(agent, env, seed_off, n_gen=4, task_force=None):
    return float(np.mean([run_gen(agent,env,g+9000,seed_off,task_force=task_force)
                          for g in range(n_gen)]))

def measure_sel(agent, env, n_ep=50, seed_off=500000):
    agent.reset_fire(); n_tasks=env.n_tasks
    for ep in range(n_ep):
        tidx=ep%n_tasks; rng=np.random.default_rng(seed_off+ep)
        obs=env.reset(rng,task_idx=tidx); de=0.; agent.reset_ep(seed_off+ep)
        for _ in range(50):
            act,pe,h=agent.step(obs,de,task_idx=tidx)
            obs,de,done=env.step(act)
            if done: break

def train(agent, env, n_gen, seed_off, task_force=None):
    scores=[]
    for g in range(n_gen):
        sc=run_gen(agent,env,g,seed_off,task_force=task_force)
        scores.append(sc); agent.evolve()
    return scores


# ═════════════════════════════════════════════════════════════════
print("="*68)
print(" experiment_v18: ストレステスト — HSNNの限界を探る")
print(f" N={N}  EPS_GEN={EPS_GEN}  SEEDS={SEEDS}  max_tasks=20")
print("="*68)
t_total=time.time()


# ══ Step 2: タスク数スケーリング ═════════════════════════════════
print("\n[Step2] タスク数スケーリング  (2→5→10→15→20T)")
task_counts=[2,5,10,15,20]
results_stress={}; agents_stress={}

for nt in task_counts:
    t0=time.time(); corrs,irs,nss,fits=[],[],[],[]
    last_ag=None
    for sd in SEEDS:
        ag=MultiTaskHSNN(sd,n_tasks=nt)
        env=MultiTaskKEnvV18(n_tasks=nt)
        train(ag,env,N_GEN_STRESS,sd)
        measure_sel(ag,env,n_ep=nt*20,seed_off=100000+sd*1000)
        c=ag.mean_abs_corr(axis=0,n_active=nt)
        ir=ag.integration_ratio(n_active=nt)
        ns=ag.n_specialized(n_active=nt)
        fit=eval_fit(ag,env,sd,n_gen=4)
        corrs.append(c); irs.append(ir); nss.append(ns); fits.append(fit)
        last_ag=ag
    ns_mean=float(np.mean(nss))
    r={'corr':float(np.mean(corrs)),'ir':float(np.mean(irs)),
       'ns':ns_mean,'fit':float(np.mean(fits)),
       'ci':float(nt/max(ns_mean,1))}
    results_stress[nt]=r; agents_stress[nt]=last_ag
    print(f"  {nt:2d}T: corr={r['corr']:.3f}  ir={r['ir']:.3f}  "
          f"ns={r['ns']:.0f}  fit={r['fit']:.2f}  CI={r['ci']:.2f}  ({time.time()-t0:.1f}s)")

# 崩壊点
fit_2t=results_stress[2]['fit']
n_tasks_corr_collapse=next((nt for nt in task_counts if results_stress[nt]['corr']<0.3),None)
n_tasks_fit_drop=next((nt for nt in task_counts if results_stress[nt]['fit']<fit_2t*0.5),None)
n_tasks_ir_sat=next((nt for nt in task_counts if results_stress[nt]['ir']>0.9),None)

corr_vals=[results_stress[nt]['corr'] for nt in task_counts]
fit_vals=[results_stress[nt]['fit'] for nt in task_counts]
ir_vals=[results_stress[nt]['ir'] for nt in task_counts]
corr_drop=corr_vals[0]-corr_vals[-1]
fit_drop=max(fit_vals[0]-min(fit_vals),0.)
ir_rise=ir_vals[-1]-ir_vals[0]

if n_tasks_corr_collapse and (task_counts.index(n_tasks_corr_collapse)<=2):
    gradual_str='急激'; is_abrupt=True
else:
    gradual_str='緩やか'; is_abrupt=False

if corr_drop>0.3 and fit_drop>3.0: collapse_pattern='A (空間的・性能的崩壊)'
elif corr_drop>0.3 and fit_drop<=3.0: collapse_pattern='A (空間的崩壊先行)'
elif fit_drop>5.0 and corr_drop<=0.3: collapse_pattern='B (性能的崩壊先行)'
elif ir_rise>0.7: collapse_pattern='C (統合的飽和)'
else: collapse_pattern='D (緩やかな低下)'

print(f"\n  n_tasks_corr_collapse (corr<0.3): {n_tasks_corr_collapse}T")
print(f"  n_tasks_fit_drop  (fit<50% 2T):  {n_tasks_fit_drop}T")
print(f"  n_tasks_ir_sat    (ir>0.9):       {n_tasks_ir_sat}T")
print(f"  崩壊パターン: {collapse_pattern}")
print(f"  崩壊様式:     {gradual_str}")


# ══ Step 3: 仮説否定実験 ═════════════════════════════════════════
print("\n[Step3] 仮説否定実験 (18a〜d)")

# ── 18a: 空間コストなし + 識別子あり ─────────────────────────────
print("  [18a] 空間コストなし + 識別子あり → 局在は起きるか")
corrs_18a=[]
for sd in SEEDS:
    ag=MultiTaskHSNN(sd,n_tasks=5,no_spatial_cost=True,n_extra_in=5)
    env=MultiTaskKEnvV18(n_tasks=5,with_id=True)
    train(ag,env,N_GEN_FALSIF,sd)
    measure_sel(ag,env,n_ep=100,seed_off=300000+sd*100)
    corrs_18a.append(ag.mean_abs_corr(axis=0))
corr_18a=float(np.mean(corrs_18a))
surprising_18a=corr_18a>0.3
print(f"    corr={corr_18a:.3f} → "
      +("★SURPRISING★ 識別子だけで局在発生！" if surprising_18a else "期待通り: 空間コストなしでは局在なし"))

# ── 18b: pos_y vs pos_x の相関 ─────────────────────────────────
print("  [18b] corr(pos_x) vs corr(pos_y)")
ag_5t=agents_stress[5]
measure_sel(ag_5t,MultiTaskKEnvV18(n_tasks=5),n_ep=100,seed_off=400000)
corr_18b_x=ag_5t.mean_abs_corr(axis=0)
corr_18b_y=ag_5t.mean_abs_corr(axis=1)
ratio_xy=corr_18b_y/(corr_18b_x+1e-8)
surprising_18b=ratio_xy>0.5
print(f"    corr_x={corr_18b_x:.3f}  corr_y={corr_18b_y:.3f}  比率={ratio_xy:.3f} → "
      +("★SURPRISING★ y軸も強い相関！" if surprising_18b else "期待通り: x軸が支配的"))

# ── 18c: ランダム投影 100個との比較 ─────────────────────────────
print("  [18c] ランダム投影 100個: pos_xの順位は")
ag_2t=agents_stress[2]
measure_sel(ag_2t,MultiTaskKEnvV18(n_tasks=2),n_ep=40,seed_off=450000)
corr_x_18c,rand_corrs_18c,rank_pct_18c=ag_2t.random_projection_rank(n_rand=100,rng_seed=42)
surprising_18c=rank_pct_18c>10.0
print(f"    pos_x相関={corr_x_18c:.3f}  ランダムの{rank_pct_18c:.1f}%がpos_xより高い → "
      +("★SURPRISING★ pos_xは特別でない！" if surprising_18c else f"期待通り: pos_xは上位{100-rank_pct_18c:.0f}%"))

# ── 18d: 類似タスク (T1 vs T6) の空間的重複 ─────────────────────
print("  [18d] 類似タスク T1(地雷1) vs T6(地雷2) 空間的重複")
overlap_vals_18d=[]
ag_18d_last=None
for sd in SEEDS:
    ag=MultiTaskHSNN(sd,n_tasks=2)
    env=MultiTaskKEnvV18(n_tasks=2,task_factories=[Task1Grid,Task6Grid])
    train(ag,env,N_GEN_FALSIF,sd)
    measure_sel(ag,env,n_ep=40,seed_off=500000+sd*100)
    sel_t1=ag.task_selectivity_k(0); sel_t6=ag.task_selectivity_k(1)
    spec_x1=ag.pos_x[sel_t1>0.3]; spec_x6=ag.pos_x[sel_t6>0.3]
    mx1=float(np.mean(spec_x1)) if len(spec_x1)>3 else 0.5
    mx6=float(np.mean(spec_x6)) if len(spec_x6)>3 else 0.5
    overlap_vals_18d.append(abs(mx1-mx6)); ag_18d_last=ag
overlap_18d=float(np.mean(overlap_vals_18d))
surprising_18d=overlap_18d<0.05
print(f"    T1専門x平均 vs T6専門x平均: 差={overlap_18d:.3f} → "
      +("★SURPRISING★ 類似タスクが別領域！" if surprising_18d else "期待通り: 類似タスクは近い領域を使用"))

any_surprising=any([surprising_18a,surprising_18b,surprising_18c,surprising_18d])
surprising_items=[n for n,s in [('18a',surprising_18a),('18b',surprising_18b),
                                  ('18c',surprising_18c),('18d',surprising_18d)] if s]
if any_surprising:
    print(f"\n  ★★★ 驚く結果が出た！: {', '.join(surprising_items)} ★★★")
else:
    print("\n  全ての仮説否定実験: 期待通りの結果")


# ══ Step 5: ニューロン数スケーリング ═════════════════════════════
print("\n[Step5] ニューロン数スケーリング")
collapse_nt=n_tasks_corr_collapse if n_tasks_corr_collapse else task_counts[-1]
print(f"  使用タスク数: {collapse_nt}T")
n_neuron_list=[100,200,400,800]
results_scale={}
for nn_ in n_neuron_list:
    t0=time.time(); corrs=[]
    for sd in SEEDS:
        ag=MultiTaskHSNN(sd,n_neurons=nn_,n_tasks=collapse_nt)
        env=MultiTaskKEnvV18(n_tasks=collapse_nt)
        train(ag,env,N_GEN_SCALE,sd)
        measure_sel(ag,env,n_ep=collapse_nt*15,seed_off=600000+sd*1000)
        corrs.append(ag.mean_abs_corr(axis=0,n_active=collapse_nt))
    results_scale[nn_]=float(np.mean(corrs))
    print(f"  N={nn_:4d}: corr={results_scale[nn_]:.3f}  ({time.time()-t0:.1f}s)")

# neurons_per_task at which corr recovers
recover_threshold=0.3
npt_recover=next((nn_/collapse_nt for nn_ in n_neuron_list
                  if results_scale[nn_]>recover_threshold),None)
if npt_recover:
    scale_finding=f"corr>0.3 が復活する最小N/task ≈ {npt_recover:.0f} 個/タスク"
else:
    scale_finding=f"テスト範囲 N=[100..800] では {collapse_nt}T での局在復活なし"
print(f"  スケーリング知見: {scale_finding}")


# ══ 可視化 ═══════════════════════════════════════════════════════
print("\n[図] 可視化生成...")
fig=plt.figure(figsize=(24,18))
gs=GridSpec(3,4,figure=fig,hspace=0.55,wspace=0.42)
fig.suptitle("experiment_v18: Stress Test — Limits of HSNN",
             fontsize=13,fontweight='bold')

xtick_labels=[str(nt)+'T' for nt in task_counts]
COLORS=['#2196F3','#4CAF50','#FF9800','#9C27B0','#F44336']

# ── Row1: ストレステスト主要指標 ─────────────────────────────────
ax=fig.add_subplot(gs[0,:2])
ax.plot(xtick_labels,corr_vals,'bo-',linewidth=2.5,markersize=10,label='|corr(pos_x,sel)|')
ax.axhline(0.3,color='red',linestyle='--',linewidth=1.5,label='collapse threshold 0.3')
for x,v in zip(xtick_labels,corr_vals):
    ax.annotate(f'{v:.3f}',(x,v),textcoords='offset points',xytext=(0,10),ha='center',fontsize=11,fontweight='bold')
if n_tasks_corr_collapse:
    idx=task_counts.index(n_tasks_corr_collapse)
    ax.annotate('崩壊\n▼',(xtick_labels[idx],corr_vals[idx]),
                xytext=(xtick_labels[idx],corr_vals[idx]+0.12),
                ha='center',fontsize=11,color='red',fontweight='bold')
ax.set_ylim(0,1.05); ax.set_xlabel('n_tasks'); ax.set_ylabel('|corr|')
ax.set_title(f'Fig A: 空間的機能局在 vs タスク数\nパターン: {collapse_pattern}  様式: {gradual_str}')
ax.legend(fontsize=9); ax.grid(True,alpha=0.3)

ax=fig.add_subplot(gs[0,2])
ax.bar(xtick_labels,ir_vals,color=COLORS,edgecolor='black',linewidth=0.8,alpha=0.85)
for x,v in zip(xtick_labels,ir_vals):
    ax.text(xtick_labels.index(x),v+0.01,f'{v:.2f}',ha='center',fontsize=10,fontweight='bold')
ax.axhline(0.9,color='red',linestyle='--',linewidth=1.2,label='saturation 0.9')
ax.set_ylim(0,1.05); ax.set_ylabel('integration_ratio')
ax.set_title('Fig B: 統合ニューロン割合'); ax.legend(fontsize=9); ax.grid(True,alpha=0.3,axis='y')

ax=fig.add_subplot(gs[0,3])
ns_vals=[results_stress[nt]['ns'] for nt in task_counts]
ci_vals=[results_stress[nt]['ci'] for nt in task_counts]
ax.plot(xtick_labels,ns_vals,'gs-',linewidth=2,markersize=9,label='n_specialized')
ax2b=ax.twinx()
ax2b.plot(xtick_labels,ci_vals,'r^--',linewidth=2,markersize=8,label='collapse_index')
ax2b.axhline(1.0,color='orange',linestyle=':',linewidth=1.5)
ax.set_ylabel('n_specialized',color='green'); ax2b.set_ylabel('collapse_index',color='red')
ax.set_title('Fig C: 専門化ニューロン / 崩壊指標')
lines1,_=ax.get_legend_handles_labels(); lines2,_=ax2b.get_legend_handles_labels()
ax.legend(lines1+lines2,['n_spec','CI'],fontsize=9,loc='upper right'); ax.grid(True,alpha=0.3)

# ── Row2: fit + N scaling ─────────────────────────────────────
ax=fig.add_subplot(gs[1,:2])
ax.plot(xtick_labels,fit_vals,'mo-',linewidth=2.5,markersize=10)
ax.axhline(fit_2t*0.5,color='red',linestyle='--',linewidth=1.5,label=f'50% of 2T fit ({fit_2t*0.5:.1f})')
for x,v in zip(xtick_labels,fit_vals):
    ax.annotate(f'{v:.1f}',(x,v),textcoords='offset points',xytext=(0,10),ha='center',fontsize=11)
ax.set_ylabel('fit_mean'); ax.set_xlabel('n_tasks')
ax.set_title('Fig D: 平均性能 vs タスク数'); ax.legend(fontsize=9); ax.grid(True,alpha=0.3)

ax=fig.add_subplot(gs[1,2:])
nn_labels=[str(nn_) for nn_ in n_neuron_list]
scale_vals=[results_scale[nn_] for nn_ in n_neuron_list]
bars=ax.bar(nn_labels,scale_vals,
            color=['#F44336','#2196F3','#4CAF50','#FF9800'][:len(n_neuron_list)],
            edgecolor='black',linewidth=0.8,alpha=0.85)
for bar,v in zip(bars,scale_vals):
    ax.text(bar.get_x()+bar.get_width()/2,v+0.01,f'{v:.3f}',
            ha='center',fontsize=11,fontweight='bold')
ax.axhline(0.3,color='red',linestyle='--',linewidth=1.5,label='threshold 0.3')
ax.set_ylim(0,1.0); ax.set_xlabel(f'N (n_neurons)  @ {collapse_nt}T')
ax.set_ylabel('|corr|'); ax.set_title(f'Fig E: ニューロン数スケーリング @ {collapse_nt}T\n{scale_finding}')
ax.legend(fontsize=9); ax.grid(True,alpha=0.3,axis='y')

# ── Row3: 仮説否定実験 ────────────────────────────────────────
ax=fig.add_subplot(gs[2,0])
vals_18a=[results_stress[5]['corr'],corr_18a]
labels_18a=['C0 (空間コストあり)','18a (空間コストなし\n+識別子あり)']
cols_18a=['#4CAF50','#F44336' if surprising_18a else '#9E9E9E']
bars_a=ax.bar(labels_18a,vals_18a,color=cols_18a,edgecolor='black',linewidth=0.8,alpha=0.85)
for bar,v in zip(bars_a,vals_18a):
    ax.text(bar.get_x()+bar.get_width()/2,v+0.01,f'{v:.3f}',ha='center',fontsize=12,fontweight='bold')
ax.axhline(0.3,color='red',linestyle='--',linewidth=1.5)
ax.set_ylim(0,1.0); ax.set_ylabel('|corr|')
title_18a='18a ★SURPRISING★' if surprising_18a else '18a 期待通り'
ax.set_title(f'Fig F: {title_18a}\n空間コストなし+ID → localization?')
ax.grid(True,alpha=0.3,axis='y')

ax=fig.add_subplot(gs[2,1])
vals_18b=[corr_18b_x,corr_18b_y]
cols_18b=['#2196F3','#F44336' if surprising_18b else '#9E9E9E']
bars_b=ax.bar(['corr_x (pos_x)','corr_y (pos_y)'],vals_18b,
              color=cols_18b,edgecolor='black',linewidth=0.8,alpha=0.85)
for bar,v in zip(bars_b,vals_18b):
    ax.text(bar.get_x()+bar.get_width()/2,v+0.01,f'{v:.3f}',ha='center',fontsize=12,fontweight='bold')
ax.set_ylim(0,1.0); ax.set_ylabel('|corr|')
title_18b='18b ★SURPRISING★' if surprising_18b else '18b 期待通り'
ax.set_title(f'Fig G: {title_18b}\nx軸 vs y軸の比較 (5T, 比率={ratio_xy:.2f})')
ax.grid(True,alpha=0.3,axis='y')

ax=fig.add_subplot(gs[2,2])
ax.hist(rand_corrs_18c,bins=20,color='lightblue',edgecolor='gray',alpha=0.8,label='ランダム投影')
ax.axvline(corr_x_18c,color='red',linewidth=2.5,label=f'pos_x ({corr_x_18c:.3f})')
ax.set_xlabel('|corr|'); ax.set_ylabel('count')
title_18c='18c ★SURPRISING★' if surprising_18c else '18c 期待通り'
ax.set_title(f'Fig H: {title_18c}\npos_x は上位{100-rank_pct_18c:.0f}% (n=100投影)')
ax.legend(fontsize=9); ax.grid(True,alpha=0.3)

ax=fig.add_subplot(gs[2,3])
summary_lines=[
    f"Q1 崩壊タスク数: {n_tasks_corr_collapse}T (corr<0.3)",
    f"   fit崩壊:      {n_tasks_fit_drop}T",
    f"   ir飽和:       {n_tasks_ir_sat}T",
    "",
    f"Q2 崩壊パターン:",
    f"   {collapse_pattern}",
    "",
    f"Q3 崩壊様式: {gradual_str}",
    "",
    f"Q4 仮説否定実験:",
    f"   18a corr={corr_18a:.3f} {'★SURPRISING' if surprising_18a else 'OK'}",
    f"   18b ratio={ratio_xy:.3f} {'★SURPRISING' if surprising_18b else 'OK'}",
    f"   18c rank={rank_pct_18c:.1f}% {'★SURPRISING' if surprising_18c else 'OK'}",
    f"   18d overlap={overlap_18d:.3f} {'★SURPRISING' if surprising_18d else 'OK'}",
    "",
    f"Q5 ニューロンスケーリング:",
    f"   {scale_finding[:40]}",
    "",
    f"驚く結果: {'あり → '+str(surprising_items) if any_surprising else 'なし'}",
]
ax.axis('off')
for i,line in enumerate(summary_lines):
    color='red' if '★' in line else 'black'
    ax.text(0.02,0.97-i*0.062,line,transform=ax.transAxes,
            fontsize=9,family='monospace',va='top',color=color)
ax.set_title("Summary")

plt.savefig('results_v18.png',dpi=120,bbox_inches='tight')
print("  -> results_v18.png saved")


# ══ レポート生成 ═════════════════════════════════════════════════
elapsed=time.time()-t_total

stress_table=''
for nt in task_counts:
    r=results_stress[nt]
    stress_table+=(f"| {nt:2d}T | {r['corr']:.3f} | {r['ir']:.3f} | "
                   f"{r['ns']:.0f} | {r['fit']:.2f} | {r['ci']:.2f} |\n")

scale_table=''.join(f"| N={nn_} | {results_scale[nn_]:.3f} |\n" for nn_ in n_neuron_list)

surprising_detail=''
if any_surprising:
    surprising_detail="### ★ 驚く結果 ★\n\n"
    if surprising_18a:
        surprising_detail+=(f"**18a**: 空間コストなし+識別子あり で corr={corr_18a:.3f} > 0.3\n"
                            "→ タスク識別子だけで一定の空間局在が発生した。\n"
                            "→ 空間コストは「必要条件ではなかった」可能性を示唆。\n\n")
    if surprising_18b:
        surprising_detail+=(f"**18b**: corr_y={corr_18b_y:.3f}、corr_x/y比率={ratio_xy:.3f}\n"
                            "→ y軸でも有意な相関が生じた。\n"
                            "→ 測定軸の選択が結果に影響している可能性。\n\n")
    if surprising_18c:
        surprising_detail+=(f"**18c**: pos_x よりランダム投影の {rank_pct_18c:.1f}% が高い相関\n"
                            "→ x軸は特別な軸ではなかった可能性。\n"
                            "→ 局在はx軸に依存せず、汎用的に生じる。\n\n")
    if surprising_18d:
        surprising_detail+=(f"**18d**: T1 vs T6 の空間的分離 = {overlap_18d:.3f} < 0.05\n"
                            "→ 類似タスク（地雷1個 vs 地雷2個）が異なる空間領域を占有。\n"
                            "→ 空間分離は意味的類似性ではなく入力統計量に基づく。\n\n")

report=f"""# ストレステスト実験 v18 報告書
「タスク量増加によるHSNNの限界と崩壊パターン」

## 核心の一文

「HSNNは {n_tasks_corr_collapse if n_tasks_corr_collapse else '20T以下では'}タスクで空間的崩壊（corr<0.3）を示した。
 崩壊パターンは{collapse_pattern}、様式は{gradual_str}。
 仮説否定実験: {'驚く結果あり → ' + str(surprising_items) if any_surprising else '全て期待通り（仮説は否定されなかった）'}」

## 1. タスク数スケーリング結果

| タスク数 | |corr| | int_ratio | n_spec | fit_mean | collapse_index |
|---------|--------|-----------|--------|---------|----------------|
{stress_table}
### 崩壊点
- corr<0.3 (空間的崩壊):    {n_tasks_corr_collapse}T
- fit<50% of 2T (性能崩壊): {n_tasks_fit_drop}T
- ir>0.9  (統合的飽和):     {n_tasks_ir_sat}T

## 2. 崩壊パターン分析

**パターン: {collapse_pattern}**
**様式: {gradual_str}**

corr の低下幅: {corr_drop:.3f} ({corr_vals[0]:.3f} → {corr_vals[-1]:.3f})
fit の変化幅: {fit_drop:.2f}
ir の上昇幅:  {ir_rise:.3f} ({ir_vals[0]:.3f} → {ir_vals[-1]:.3f})

{('急激な崩壊: タスク数が閾値を超えた瞬間に corr が急落。' if is_abrupt else
  '緩やかな低下: タスク数増加とともに単調に低下。「老化」型。')}

## 3. 仮説否定実験 (18a〜d)

| 実験 | 内容 | 結果 | 驚く? |
|------|------|------|-------|
| 18a | 空間コストなし+識別子 | corr={corr_18a:.3f} | {'★YES★' if surprising_18a else 'NO'} |
| 18b | pos_y vs pos_x | y/x比率={ratio_xy:.3f} | {'★YES★' if surprising_18b else 'NO'} |
| 18c | ランダム投影順位 | 上位{100-rank_pct_18c:.0f}% | {'★YES★' if surprising_18c else 'NO'} |
| 18d | 類似タスク重複 | 差={overlap_18d:.3f} | {'★YES★' if surprising_18d else 'NO'} |

{surprising_detail}

## 4. ニューロン数スケーリング (@{collapse_nt}T)

| N | |corr| |
|---|-------|
{scale_table}
{scale_finding}

## 5. 論文 Limitations 節への追加

「空間コストによる機能局在は N={N} ニューロンで {n_tasks_corr_collapse if n_tasks_corr_collapse else '>20'}
タスクまで維持された（崩壊パターン: {collapse_pattern}）。
{f'局在の維持には 1 タスクあたり約 {npt_recover:.0f} 個のニューロンが必要であることが示唆される。' if npt_recover else
 'テスト範囲内では崩壊からの回復に必要なニューロン数を特定できなかった。'}
タスク数が閾値を超えると{gradual_str}な崩壊が起き、統合ニューロンの割合が増大する。
これは生物学的前頭前野の拡張プロセスの限界モデルに対応する可能性がある。」

実験完了: elapsed={elapsed:.0f}s
"""

with open('report_v18.md','w',encoding='utf-8') as f:
    f.write(report)
print("  -> report_v18.md saved")
print(f"\n実験完了: elapsed={elapsed:.0f}s")
