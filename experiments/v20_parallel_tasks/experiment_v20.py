#!/usr/bin/env python3
"""
experiment_v20.py  並列タスク環境実験
「タスクを同時並列にすると前頭前野的な能動的統合が生まれるか」
新指標: competition_selectivity
  逐次: 統合ニューロンはタスクAもBも同じように反応 → sel ≈ 0
  並列: 統合ニューロンが「地雷が近い」vs「捕食者が近い」で差異化 → sel > 0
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
N_GEN_MAIN  = 25   # steps 2-3
N_GEN_SWITCH= 15   # step 4 (per phase)
N_GEN_TRIPLE= 20   # step 5
N_GEN_TIME  = 20   # step 6


# ═══════════════════════════════════════════════════════════════════
# 逐次タスク環境（ベースライン）
# ═══════════════════════════════════════════════════════════════════

class Task1Grid:
    """地雷回避タスク"""
    def __init__(self,size=5): self.size=size
    def reset(self,rng):
        self.pos=np.array([self.size//2]*2)
        self.mine=rng.integers(0,self.size,2)
        while np.array_equal(self.mine,self.pos):
            self.mine=rng.integers(0,self.size,2)
        self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH)
        o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        o[2]=(self.mine[0]-self.pos[0])/self.size
        o[3]=(self.mine[1]-self.pos[1])/self.size
        o[8]=self.t/50.; return o.clip(-1,1)
    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.size-1); self.t+=1
        hit=np.array_equal(self.pos,self.mine)
        return self._obs(),(-5. if hit else 1.),hit or self.t>=50

class Task2Grid:
    """捕食者回避タスク"""
    def __init__(self,size=5,T_move=3): self.size=size; self.T_move=T_move
    def reset(self,rng):
        self.pos=np.array([self.size//2]*2)
        corners=[(0,0),(0,self.size-1),(self.size-1,0),(self.size-1,self.size-1)]
        self.pred=np.array(corners[int(rng.integers(0,4))])
        self.food=rng.integers(1,self.size-1,2); self.t=0; return self._obs()
    def _obs(self):
        o=np.zeros(N_CH)
        o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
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

class SeqEnv2:
    """逐次2タスク環境 (18-dim obs: task0 or task1 active)"""
    n_tasks=2
    def __init__(self):
        self.grids=[Task1Grid(),Task2Grid()]
        self.task_idx=0
    def reset(self,rng,task_idx=None):
        self.task_idx=int(task_idx) if task_idx is not None else int(rng.integers(0,2))
        obs9=self.grids[self.task_idx].reset(rng)
        out=np.zeros(18); out[self.task_idx*9:(self.task_idx+1)*9]=obs9; return out
    def step(self,act):
        obs9,de,done=self.grids[self.task_idx].step(act)
        out=np.zeros(18); out[self.task_idx*9:(self.task_idx+1)*9]=obs9; return out,de,done
    @property
    def task(self): return self.task_idx
    def dominant_threat(self): return self.task_idx


# ═══════════════════════════════════════════════════════════════════
# 並列タスク環境（新設計）
# ═══════════════════════════════════════════════════════════════════

def _place(rng, n, size, avoid):
    items=[]
    while len(items)<n:
        p=rng.integers(0,size,2).copy()
        if not any(np.array_equal(p,x) for x in avoid+items):
            items.append(p)
    return items


class ParallelDangerEnv:
    """地雷2個+捕食者1体+食料3個 同時並列 (18-dim obs)"""
    GRID=5; N_MINES=2; N_FOOD=3; T_PRED=3; MAX_T=50
    n_tasks=2

    def reset(self,rng,task_idx=None):
        self._rng=rng; self.pos=np.array([2,2])
        self.mines=_place(rng,self.N_MINES,self.GRID,[self.pos])
        corners=[np.array(c) for c in [(0,0),(0,4),(4,0),(4,4)]]
        self.pred=corners[int(rng.integers(0,4))].copy()
        while any(np.array_equal(self.pred,x) for x in [self.pos]+self.mines):
            self.pred=corners[int(rng.integers(0,4))].copy()
        self.foods=_place(rng,self.N_FOOD,self.GRID,[self.pos]+self.mines+[self.pred])
        self.t=0; return self._obs()

    def _obs(self):
        ch1=np.zeros(9); ch2=np.zeros(9)
        ch1[0]=self.pos[0]/self.GRID; ch1[1]=self.pos[1]/self.GRID
        md=[np.linalg.norm(self.pos-m) for m in self.mines]
        if md:
            ni=int(np.argmin(md)); nm=self.mines[ni]
            ch1[2]=(nm[0]-self.pos[0])/self.GRID; ch1[3]=(nm[1]-self.pos[1])/self.GRID
            ch1[4]=md[ni]/(self.GRID*1.414)
        ch2[0]=self.pos[0]/self.GRID; ch2[1]=self.pos[1]/self.GRID
        pd=np.linalg.norm(self.pos-self.pred)
        ch2[2]=(self.pred[0]-self.pos[0])/self.GRID; ch2[3]=(self.pred[1]-self.pos[1])/self.GRID
        ch2[4]=pd/(self.GRID*1.414)
        fd=[np.linalg.norm(self.pos-f) for f in self.foods]
        if fd:
            nfi=int(np.argmin(fd)); nf=self.foods[nfi]
            ch2[5]=(nf[0]-self.pos[0])/self.GRID; ch2[6]=(nf[1]-self.pos[1])/self.GRID
        ch2[8]=self.t/self.MAX_T
        return np.concatenate([ch1,ch2]).clip(-1,1)

    def mine_dist(self):
        return float(min(np.linalg.norm(self.pos-m) for m in self.mines)) if self.mines else 999.
    def pred_dist(self):
        return float(np.linalg.norm(self.pos-self.pred))
    def dominant_threat(self):
        return 0 if self.mine_dist()<=self.pred_dist() else 1

    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.GRID-1); self.t+=1
        for m in self.mines:
            if np.array_equal(self.pos,m): return self._obs(),-5.,True
        if self.t%self.T_PRED==0:
            diff=self.pos-self.pred
            if abs(diff[0])>=abs(diff[1]): self.pred+=np.array([int(np.sign(diff[0])),0])
            else: self.pred+=np.array([0,int(np.sign(diff[1]))])
            self.pred[:]=np.clip(self.pred,0,self.GRID-1)
        if np.array_equal(self.pos,self.pred): return self._obs(),-5.,True
        de=0.
        new_foods=[]
        for f in self.foods:
            if np.array_equal(self.pos,f):
                de+=3.; new_foods.append(self._rng.integers(0,self.GRID,2).copy())
            else: new_foods.append(f)
        self.foods=new_foods
        if de==0.: de=0.5
        return self._obs(),de,self.t>=self.MAX_T


class TripleThreatEnv:
    """地雷2+捕食者1+毒食料3（食料3と見た目同じ）(27-dim obs)"""
    GRID=5; N_MINES=2; N_FOOD=3; N_POISON=3; T_PRED=3; MAX_T=50
    n_tasks=3

    def reset(self,rng,task_idx=None):
        self._rng=rng; self.pos=np.array([2,2])
        self.mines=_place(rng,self.N_MINES,self.GRID,[self.pos])
        corners=[np.array(c) for c in [(0,0),(0,4),(4,0),(4,4)]]
        self.pred=corners[int(rng.integers(0,4))].copy()
        avoid=[self.pos]+self.mines
        while any(np.array_equal(self.pred,x) for x in avoid):
            self.pred=corners[int(rng.integers(0,4))].copy()
        fp=_place(rng,self.N_FOOD+self.N_POISON,self.GRID,avoid+[self.pred])
        self.foods=fp[:self.N_FOOD]; self.poisons=fp[self.N_FOOD:]
        self.t=0; return self._obs()

    def _obs(self):
        ch1=np.zeros(9); ch2=np.zeros(9); ch3=np.zeros(9)
        ch1[0]=self.pos[0]/self.GRID; ch1[1]=self.pos[1]/self.GRID
        md=[np.linalg.norm(self.pos-m) for m in self.mines]
        if md:
            ni=int(np.argmin(md)); nm=self.mines[ni]
            ch1[2]=(nm[0]-self.pos[0])/self.GRID; ch1[3]=(nm[1]-self.pos[1])/self.GRID
            ch1[4]=md[ni]/(self.GRID*1.414)
        ch2[0]=self.pos[0]/self.GRID; ch2[1]=self.pos[1]/self.GRID
        ch2[2]=(self.pred[0]-self.pos[0])/self.GRID; ch2[3]=(self.pred[1]-self.pos[1])/self.GRID
        ch2[4]=np.linalg.norm(self.pos-self.pred)/(self.GRID*1.414)
        ch3[0]=self.pos[0]/self.GRID; ch3[1]=self.pos[1]/self.GRID
        all_fp=self.foods+self.poisons
        if all_fp:
            fpd=[np.linalg.norm(self.pos-f) for f in all_fp]
            nfi=int(np.argmin(fpd)); nf=all_fp[nfi]
            ch3[2]=(nf[0]-self.pos[0])/self.GRID; ch3[3]=(nf[1]-self.pos[1])/self.GRID
            ch3[4]=fpd[nfi]/(self.GRID*1.414)
        ch3[8]=self.t/self.MAX_T
        return np.concatenate([ch1,ch2,ch3]).clip(-1,1)

    def dominant_threat(self):
        md=min(np.linalg.norm(self.pos-m) for m in self.mines) if self.mines else 999.
        pd=float(np.linalg.norm(self.pos-self.pred))
        all_fp=self.foods+self.poisons
        fd=min(np.linalg.norm(self.pos-f) for f in all_fp) if all_fp else 999.
        return int(np.argmin([md,pd,fd]))

    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos=np.clip(self.pos+[dy,dx],0,self.GRID-1); self.t+=1
        for m in self.mines:
            if np.array_equal(self.pos,m): return self._obs(),-5.,True
        if self.t%self.T_PRED==0:
            diff=self.pos-self.pred
            if abs(diff[0])>=abs(diff[1]): self.pred+=np.array([int(np.sign(diff[0])),0])
            else: self.pred+=np.array([0,int(np.sign(diff[1]))])
            self.pred[:]=np.clip(self.pred,0,self.GRID-1)
        if np.array_equal(self.pos,self.pred): return self._obs(),-5.,True
        for p in self.poisons:
            if np.array_equal(self.pos,p): return self._obs(),-5.,True
        de=0.; new_foods=[]
        for f in self.foods:
            if np.array_equal(self.pos,f):
                de+=3.; new_foods.append(self._rng.integers(0,self.GRID,2).copy())
            else: new_foods.append(f)
        self.foods=new_foods
        if de==0.: de=0.5
        return self._obs(),de,self.t>=self.MAX_T


class TimeConflictEnv:
    """時間競合: 急いで食料を取る vs 慎重に地雷を避ける (18-dim obs)"""
    GRID=5; N_MINES=2; FOOD_LIFETIME=5; FOOD_INTERVAL=4; MAX_T=50
    n_tasks=2

    def reset(self,rng,task_idx=None):
        self._rng=rng; self.pos=np.array([2,2])
        self.mines=_place(rng,self.N_MINES,self.GRID,[self.pos])
        self.food=None; self.food_ttl=0; self.next_food=self.FOOD_INTERVAL
        self.energy=15.; self.t=0
        self.energy_log=[]  # (energy, food_approach) per step
        return self._obs()

    def _obs(self):
        ch1=np.zeros(9); ch2=np.zeros(9)
        ch1[0]=self.pos[0]/self.GRID; ch1[1]=self.pos[1]/self.GRID
        md=[np.linalg.norm(self.pos-m) for m in self.mines]
        if md:
            ni=int(np.argmin(md)); nm=self.mines[ni]
            ch1[2]=(nm[0]-self.pos[0])/self.GRID; ch1[3]=(nm[1]-self.pos[1])/self.GRID
            ch1[4]=md[ni]/(self.GRID*1.414)
        ch2[0]=self.pos[0]/self.GRID; ch2[1]=self.pos[1]/self.GRID
        if self.food is not None:
            ch2[2]=(self.food[0]-self.pos[0])/self.GRID
            ch2[3]=(self.food[1]-self.pos[1])/self.GRID
            ch2[4]=self.food_ttl/self.FOOD_LIFETIME
        ch2[7]=min(self.energy/15.,1.); ch2[8]=self.t/self.MAX_T
        return np.concatenate([ch1,ch2]).clip(-1,1)

    def mine_dist(self):
        return float(min(np.linalg.norm(self.pos-m) for m in self.mines)) if self.mines else 999.
    def food_dist(self):
        return float(np.linalg.norm(self.pos-self.food)) if self.food is not None else 999.
    def dominant_threat(self):
        return 0 if self.mine_dist()<=self.food_dist() else 1

    def step(self,act):
        dy,dx=[(-1,0),(1,0),(0,-1),(0,1)][act%4]
        new_pos=np.clip(self.pos+[dy,dx],0,self.GRID-1); self.t+=1; self.energy-=1.
        food_d_before=self.food_dist()
        for m in self.mines:
            if np.array_equal(new_pos,m): return self._obs(),-5.,True
        self.pos=new_pos
        food_d_after=self.food_dist()
        moved_toward=(food_d_before-food_d_after)>0 if self.food is not None else False
        self.energy_log.append({'energy':float(self.energy),'toward_food':moved_toward,
                                'food_exists':self.food is not None})
        # Food lifecycle
        self.next_food-=1
        if self.next_food<=0 and self.food is None:
            cands=[np.array([r,c]) for r in range(self.GRID) for c in range(self.GRID)
                   if not any(np.array_equal(np.array([r,c]),x) for x in [self.pos]+self.mines)]
            if cands:
                self.food=cands[int(self._rng.integers(0,len(cands)))]
                self.food_ttl=self.FOOD_LIFETIME; self.next_food=self.FOOD_INTERVAL
        de=0.
        if self.food is not None:
            self.food_ttl-=1
            if np.array_equal(self.pos,self.food):
                self.energy=min(self.energy+10.,20.); de=10.; self.food=None
                self.next_food=self.FOOD_INTERVAL
            elif self.food_ttl<=0: self.food=None
        if de==0.: de=0.3
        if self.energy<=0: return self._obs(),-2.,True
        return self._obs(),de,self.t>=self.MAX_T


# ═══════════════════════════════════════════════════════════════════
# HSNN (MultiTaskHSNN_v19 の prefrontal_mode='none' 相当、簡潔版)
# ═══════════════════════════════════════════════════════════════════

class HSNN:
    def __init__(self,seed,n_tasks=2,D_spatial=D_SPATIAL,
                 lr_min=LR_MIN,lr_max=LR_MAX,n_neurons=None):
        nn=n_neurons if n_neurons else N
        self.nn=nn; self.n_tasks=n_tasks
        self.D_spatial=D_spatial; self.lr_min=lr_min; self.lr_max=lr_max
        self.eta=0.07; self.beta=0.05; self.gamma=0.3
        self.tau_trace=0.5; self.tau_wm=0.95; self.sparse=1e-4
        self.alpha_role=0.7; self.pass_rate=0.75; self.E_maintain=0.002

        rng=np.random.default_rng(seed); self.rng=rng
        self.pos=rng.random((nn,2)); self.pos_x=self.pos[:,0]
        n_in=n_tasks*N_CH; self.n_in=n_in
        centers=np.linspace(0,1,n_tasks) if n_tasks>1 else np.array([0.5])

        self.lr_mask=np.zeros((nn,n_in))
        for k,c in enumerate(centers):
            lk=np.exp(-np.abs(self.pos_x-c)*D_spatial)
            self.lr_mask[:,k*N_CH:(k+1)*N_CH]=lk[:,None]
        self.cost_mask=1.-self.lr_mask/(self.lr_mask.max()+1e-8)

        s=0.2
        self.Win=np.zeros((nn,n_in))
        for k,c in enumerate(centers):
            lk=np.exp(-np.abs(self.pos_x-c)*D_spatial)
            self.Win[:,k*N_CH:(k+1)*N_CH]=rng.normal(0,s,(nn,N_CH))*lk[:,None]
        self.Wact=rng.normal(0,s,(N_ACT,nn))
        self.tr=np.zeros((nn,n_in)); self.wm=np.zeros(nn)
        self.Win_init=self.Win.copy(); self.Wact_init=self.Wact.copy()
        self.role_memory=rng.random(nn); self.neuron_fitness=np.zeros(nn)
        self.fire_sum=np.zeros((n_tasks,nn)); self.n_fire=np.zeros(n_tasks)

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

    def step(self,obs,de,task_idx=0):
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

    def inherit(self,steps,max_steps=50):
        lr=LR_MIN+(LR_MAX-LR_MIN)*(steps/max(max_steps,1))
        self.Win_init+=lr*(self.Win-self.Win_init)
        self.Wact_init+=lr*(self.Wact-self.Wact_init)

    def reset_fire(self): self.fire_sum[:]=0; self.n_fire[:]=0

    def mean_abs_corr(self):
        na=self.n_tasks
        corrs=[abs(pearsonr(self.pos_x,self._sel(k))[0]) for k in range(na)]
        return float(np.mean(corrs))

    def _sel(self,k):
        fk=self.fire_sum[k]/(self.n_fire[k]+1e-8)
        others=[j for j in range(self.n_tasks) if j!=k and self.n_fire[j]>0]
        if not others: return np.zeros(self.nn)
        fo=np.mean([self.fire_sum[j]/(self.n_fire[j]+1e-8) for j in others],axis=0)
        return (fk-fo)/(fk+fo+1e-8)

    def integration_ratio(self,threshold=0.3):
        rates=np.array([self.fire_sum[k]/(self.n_fire[k]+1e-8) for k in range(self.n_tasks)])
        peak=rates.max(0)+1e-8; active=rates/peak>threshold
        return float((active.sum(0)>=2).mean())


# ═══════════════════════════════════════════════════════════════════
# competition_selectivity 計算
# ═══════════════════════════════════════════════════════════════════

def competition_sel(agent):
    """
    統合ニューロン（両文脈で活性）のcompetition selectivity。
    逐次: 統合ニューロンはf0≈f1 → sel≈0
    並列: 統合ニューロンはf_mine≠f_pred → sel>0
    """
    if agent.n_fire[0]<1 or agent.n_fire[1]<1:
        return 0., 0.
    r0=agent.fire_sum[0]/(agent.n_fire[0]+1e-8)
    r1=agent.fire_sum[1]/(agent.n_fire[1]+1e-8)
    peak=np.maximum(r0,r1)+1e-8
    int_mask=(r0/peak>0.3)&(r1/peak>0.3)  # 両文脈で活性=統合ニューロン
    sel_all=np.abs(r0-r1)/(r0+r1+1e-8)
    if int_mask.sum()<1:
        return 0., 0.
    return float(sel_all[int_mask].mean()), float(int_mask.sum())

def spatial_cs_corr(agent):
    """competition_sel の空間相関 (A専門/B専門の「境界」に高い?)"""
    if agent.n_fire[0]<1 or agent.n_fire[1]<1:
        return 0.
    r0=agent.fire_sum[0]/(agent.n_fire[0]+1e-8)
    r1=agent.fire_sum[1]/(agent.n_fire[1]+1e-8)
    sel=np.abs(r0-r1)/(r0+r1+1e-8)
    return float(pearsonr(agent.pos_x,sel)[0])


# ═══════════════════════════════════════════════════════════════════
# 学習・評価ループ
# ═══════════════════════════════════════════════════════════════════

def run_ep(agent,env,seed,max_steps=50):
    rng=np.random.default_rng(seed)
    obs=env.reset(rng); agent.reset_ep(seed)
    total=0.; de=0.; steps=0
    for _ in range(max_steps):
        tidx=env.dominant_threat()
        act,pe,h=agent.step(obs,de,task_idx=tidx)
        obs,de,done=env.step(act); total+=de; steps+=1
        if done: break
    agent.inherit(steps,max_steps=max_steps)
    return total,steps

def run_gen(agent,env,gen_idx,seed_off):
    scores=[run_ep(agent,env,gen_idx*10000+ep+seed_off)[0] for ep in range(EPS_GEN)]
    return float(np.mean(scores))

def train(agent,env,n_gen,seed_off):
    scores=[]
    for g in range(n_gen):
        scores.append(run_gen(agent,env,g,seed_off))
        agent.evolve()
    return scores

def eval_fit(agent,env,seed_off,n_gen=4):
    return float(np.mean([run_gen(agent,env,g+9000,seed_off) for g in range(n_gen)]))

def measure(agent,env,n_ep=None,seed_off=500000):
    na=agent.n_tasks
    if n_ep is None: n_ep=na*20
    agent.reset_fire()
    for ep in range(n_ep):
        rng=np.random.default_rng(seed_off+ep)
        obs=env.reset(rng); de=0.; agent.reset_ep(seed_off+ep)
        for _ in range(50):
            tidx=env.dominant_threat()
            act,pe,h=agent.step(obs,de,task_idx=tidx)
            obs,de,done=env.step(act)
            if done: break


# ═══════════════════════════════════════════════════════════════════
# メイン実験
# ═══════════════════════════════════════════════════════════════════
print("="*68)
print(" experiment_v20: 並列タスク環境実験")
print(f" N={N}  EPS_GEN={EPS_GEN}  SEEDS={SEEDS}")
print(" 「タスクを同時並列にすると前頭前野的統合が生まれるか」")
print("="*68)
t_total=time.time()

# ─────────────────────────────────────────────────────────────────
# Step 2: 逐次ベースライン (Condition A)
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step2] 逐次ベースライン ({N_GEN_MAIN}世代)")
res_seq={'fits':[],'corrs':[],'irs':[],'cs':[],'n_int':[]}
agents_seq=[]
t0=time.time()
for sd in SEEDS:
    ag=HSNN(sd,n_tasks=2)
    env=SeqEnv2()
    train(ag,env,N_GEN_MAIN,sd)
    measure(ag,env,n_ep=40,seed_off=100000+sd*1000)
    fit=eval_fit(ag,env,sd,n_gen=4)
    cs,ni=competition_sel(ag)
    res_seq['fits'].append(fit)
    res_seq['corrs'].append(ag.mean_abs_corr())
    res_seq['irs'].append(ag.integration_ratio())
    res_seq['cs'].append(cs); res_seq['n_int'].append(ni)
    agents_seq.append(ag)
rseq={k:float(np.mean(v)) for k,v in res_seq.items()}
print(f"  fit={rseq['fits']:.2f}  corr={rseq['corrs']:.3f}  "
      f"ir={rseq['irs']:.3f}  cs_int={rseq['cs']:.3f}  n_int={rseq['n_int']:.0f}  ({time.time()-t0:.1f}s)")

# ─────────────────────────────────────────────────────────────────
# Step 3: 並列タスク実験 (Condition B)
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step3] 並列タスク (ParallelDangerEnv, {N_GEN_MAIN}世代)")
res_par={'fits':[],'corrs':[],'irs':[],'cs':[],'n_int':[],'spa_cs':[]}
agents_par=[]
t0=time.time()
for sd in SEEDS:
    ag=HSNN(sd,n_tasks=2)
    env=ParallelDangerEnv()
    train(ag,env,N_GEN_MAIN,sd)
    measure(ag,env,n_ep=40,seed_off=200000+sd*1000)
    fit=eval_fit(ag,env,sd,n_gen=4)
    cs,ni=competition_sel(ag)
    spa=spatial_cs_corr(ag)
    res_par['fits'].append(fit)
    res_par['corrs'].append(ag.mean_abs_corr())
    res_par['irs'].append(ag.integration_ratio())
    res_par['cs'].append(cs); res_par['n_int'].append(ni)
    res_par['spa_cs'].append(spa)
    agents_par.append(ag)
rpar={k:float(np.mean(v)) for k,v in res_par.items()}
print(f"  fit={rpar['fits']:.2f}  corr={rpar['corrs']:.3f}  "
      f"ir={rpar['irs']:.3f}  cs_int={rpar['cs']:.3f}  n_int={rpar['n_int']:.0f}  ({time.time()-t0:.1f}s)")

q1_cs=rpar['cs']>rseq['cs']
print(f"\n  Q1: competition_sel 並列({rpar['cs']:.3f}) > 逐次({rseq['cs']:.3f}): "
      f"{'YES' if q1_cs else 'NO'}")

# ─────────────────────────────────────────────────────────────────
# Step 4: 段階的並列 (Condition C: 逐次→並列 切り替え)
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step4] 段階的並列 逐次{N_GEN_SWITCH}世代→並列{N_GEN_SWITCH}世代")
res_sw={'cs_before':[],'cs_after':[],'fit_before':[],'fit_after':[]}
t0=time.time()
for sd in SEEDS:
    ag=HSNN(sd,n_tasks=2)
    # Phase A: 逐次
    envA=SeqEnv2(); train(ag,envA,N_GEN_SWITCH,sd+5000)
    measure(ag,envA,n_ep=40,seed_off=300000+sd*1000)
    cs_b,_=competition_sel(ag)
    fit_b=eval_fit(ag,envA,sd+5000,n_gen=3)
    # Phase B: 並列に切り替え
    envB=ParallelDangerEnv(); train(ag,envB,N_GEN_SWITCH,sd+6000)
    measure(ag,envB,n_ep=40,seed_off=310000+sd*1000)
    cs_a,_=competition_sel(ag)
    fit_a=eval_fit(ag,envB,sd+6000,n_gen=3)
    res_sw['cs_before'].append(cs_b); res_sw['cs_after'].append(cs_a)
    res_sw['fit_before'].append(fit_b); res_sw['fit_after'].append(fit_a)
rsw={k:float(np.mean(v)) for k,v in res_sw.items()}
q5_adapt=rsw['cs_after']>rsw['cs_before']
print(f"  cs: 逐次後={rsw['cs_before']:.3f} → 並列後={rsw['cs_after']:.3f}  "
      f"fit: {rsw['fit_before']:.2f}→{rsw['fit_after']:.2f}  "
      f"Q5(適応): {'YES' if q5_adapt else 'NO'}  ({time.time()-t0:.1f}s)")

# ─────────────────────────────────────────────────────────────────
# Step 5: TripleThreatEnv (3危険並列)
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step5] TripleThreatEnv 3危険並列 ({N_GEN_TRIPLE}世代)")
res_tri={'fits':[],'corrs':[],'cs01':[],'cs12':[],'cs02':[]}
t0=time.time()
for sd in SEEDS:
    ag=HSNN(sd,n_tasks=3)
    env=TripleThreatEnv(); train(ag,env,N_GEN_TRIPLE,sd+7000)
    measure(ag,env,n_ep=60,seed_off=400000+sd*1000)
    fit=eval_fit(ag,env,sd+7000,n_gen=4)
    res_tri['fits'].append(fit)
    res_tri['corrs'].append(ag.mean_abs_corr())
    # 3ペアの competition_sel
    def cs_pair(ag,i,j):
        if ag.n_fire[i]<1 or ag.n_fire[j]<1: return 0.
        ri=ag.fire_sum[i]/(ag.n_fire[i]+1e-8)
        rj=ag.fire_sum[j]/(ag.n_fire[j]+1e-8)
        return float(np.abs(ri-rj).mean()/(ri+rj+1e-8).mean())
    res_tri['cs01'].append(cs_pair(ag,0,1))
    res_tri['cs12'].append(cs_pair(ag,1,2))
    res_tri['cs02'].append(cs_pair(ag,0,2))
rtri={k:float(np.mean(v)) for k,v in res_tri.items()}
print(f"  fit={rtri['fits']:.2f}  corr={rtri['corrs']:.3f}  "
      f"cs(mine/pred)={rtri['cs01']:.3f}  cs(pred/fp)={rtri['cs12']:.3f}  ({time.time()-t0:.1f}s)")

# ─────────────────────────────────────────────────────────────────
# Step 6: TimeConflictEnv (内部状態依存的優先付け)
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step6] TimeConflictEnv エネルギー依存的行動切り替え ({N_GEN_TIME}世代)")
res_tc={'fits':[],'hi_toward':[],'lo_toward':[]}
t0=time.time()
ENERGY_THRESH=8.
for sd in SEEDS:
    ag=HSNN(sd,n_tasks=2)
    env=TimeConflictEnv(); train(ag,env,N_GEN_TIME,sd+8000)
    # エネルギー水準別の食料接近率を測定
    hi_toward=[]; lo_toward=[]; fit_ep=[]
    for ep in range(60):
        env2=TimeConflictEnv(); rng=np.random.default_rng(800000+ep*137)
        obs=env2.reset(rng); de=0.; ag.reset_ep(800000+ep)
        total_de=0.
        for _ in range(50):
            act,pe,h=ag.step(obs,de,task_idx=env2.dominant_threat())
            obs,de,done=env2.step(act); total_de+=de
            if done: break
        fit_ep.append(total_de)
        for rec in env2.energy_log:
            if not rec['food_exists']: continue
            if rec['energy']>ENERGY_THRESH:
                hi_toward.append(float(rec['toward_food']))
            else:
                lo_toward.append(float(rec['toward_food']))
    res_tc['fits'].append(float(np.mean(fit_ep)))
    res_tc['hi_toward'].append(float(np.mean(hi_toward)) if hi_toward else 0.5)
    res_tc['lo_toward'].append(float(np.mean(lo_toward)) if lo_toward else 0.5)
rtc={k:float(np.mean(v)) for k,v in res_tc.items()}
q4_energy_switch=rtc['lo_toward']>rtc['hi_toward']+0.05
print(f"  fit={rtc['fits']:.2f}  "
      f"食料接近率: 高エネ={rtc['hi_toward']:.3f}  低エネ={rtc['lo_toward']:.3f}  "
      f"Q4(エネルギー切り替え): {'YES' if q4_energy_switch else 'NO'}  ({time.time()-t0:.1f}s)")

# ─────────────────────────────────────────────────────────────────
# Step 7: competition_selectivityの空間分布
# ─────────────────────────────────────────────────────────────────
print("\n[Step7] competition_sel の空間分布 (並列 vs 逐次)")
spa_par=float(np.mean([spatial_cs_corr(ag) for ag in agents_par]))
spa_seq=float(np.mean([spatial_cs_corr(ag) for ag in agents_seq]))
print(f"  空間相関: 並列={spa_par:.3f}  逐次={spa_seq:.3f}")
q3_spatial=abs(spa_par)>abs(spa_seq)+0.05
print(f"  Q3(統合層が境界に): {'YES' if q3_spatial else 'NO'}")

# ─────────────────────────────────────────────────────────────────
# Step 8: 完全比較表
# ─────────────────────────────────────────────────────────────────
print("\n[Step8] 逐次 vs 並列 完全比較")
print(f"  {'指標':30s}  {'逐次':>8}  {'並列':>8}  {'差':>8}")
print(f"  {'-'*56}")
metrics_cmp=[
    ('fit_mean',     rseq['fits'],  rpar['fits']),
    ('|corr|',       rseq['corrs'], rpar['corrs']),
    ('integration_ratio', rseq['irs'], rpar['irs']),
    ('competition_sel (統合層)', rseq['cs'], rpar['cs']),
    ('空間相関(cs)',  spa_seq,        spa_par),
]
for name,v_seq,v_par in metrics_cmp:
    diff=v_par-v_seq
    marker=' <-' if abs(diff)>0.05 else ''
    print(f"  {name:30s}  {v_seq:8.3f}  {v_par:8.3f}  {diff:+8.3f}{marker}")

q2_fit=rpar['fits']>rseq['fits']
print(f"\n  Q2: 並列 fit({rpar['fits']:.2f}) > 逐次 fit({rseq['fits']:.2f}): "
      f"{'YES' if q2_fit else 'NO'}")


# ═══════════════════════════════════════════════════════════════════
# 可視化
# ═══════════════════════════════════════════════════════════════════
print("\n[図] 可視化生成...")
fig=plt.figure(figsize=(22,16))
gs=GridSpec(3,4,figure=fig,hspace=0.55,wspace=0.42)
fig.suptitle("experiment_v20: Parallel Task Environments — Active Integration",
             fontsize=12,fontweight='bold')

COLS={'seq':'#607D8B','par':'#F44336','sw':'#FF9800','tri':'#9C27B0','tc':'#009688'}

# ── Row1 col0-1: competition_sel (逐次 vs 並列) ───────────────
ax=fig.add_subplot(gs[0,:2])
conds=['逐次(A)','並列(B)','切替後(C)']
cs_vals=[rseq['cs'],rpar['cs'],rsw['cs_after']]
colors=[COLS['seq'],COLS['par'],COLS['sw']]
bars=ax.bar(conds,cs_vals,color=colors,edgecolor='black',linewidth=0.8,alpha=0.85)
for bar,v in zip(bars,cs_vals):
    ax.text(bar.get_x()+bar.get_width()/2,v+0.005,f'{v:.3f}',ha='center',fontsize=12,fontweight='bold')
ax.axhline(0.1,color='green',linewidth=1.5,linestyle='--',label='threshold=0.1')
ax.set_ylabel('competition_selectivity (統合層)'); ax.legend(fontsize=9)
ax.set_title(f'Fig A: competition_selectivity\n逐次→並列で能動的統合が生まれるか (Q1)')
ax.grid(True,alpha=0.3,axis='y'); ax.set_ylim(0,max(cs_vals)*1.4+0.05)

# ── Row1 col2: fit比較 ──────────────────────────────────────
ax=fig.add_subplot(gs[0,2])
fit_vals=[rseq['fits'],rpar['fits'],rtri['fits'],rtc['fits']]
fit_labels=['逐次','並列','Triple','TimeConf']
fit_colors=[COLS['seq'],COLS['par'],COLS['tri'],COLS['tc']]
bars=ax.bar(fit_labels,fit_vals,color=fit_colors,edgecolor='black',linewidth=0.8,alpha=0.85)
for bar,v in zip(bars,fit_vals):
    ax.text(bar.get_x()+bar.get_width()/2,v+(0.3 if v>=0 else -0.6),f'{v:.1f}',
            ha='center',fontsize=11,fontweight='bold')
ax.axhline(0,color='black',linewidth=0.8)
ax.set_ylabel('fit_mean')
ax.set_title(f'Fig B: fit_mean 各条件比較\n(Q2: 並列>逐次?)')
ax.grid(True,alpha=0.3,axis='y')

# ── Row1 col3: corr & ir 比較 ──────────────────────────────
ax=fig.add_subplot(gs[0,3])
x=np.arange(2); w=0.35
corr_cmp=[rseq['corrs'],rpar['corrs']]
ir_cmp=[rseq['irs'],rpar['irs']]
ax.bar(x-w/2,corr_cmp,w,label='|corr|',color=[COLS['seq'],COLS['par']],alpha=0.85,edgecolor='black')
ax.bar(x+w/2,ir_cmp,w,label='int_ratio',color=[COLS['seq'],COLS['par']],alpha=0.4,edgecolor='black',hatch='//')
for i,(c,ir) in enumerate(zip(corr_cmp,ir_cmp)):
    ax.text(i-w/2,c+0.01,f'{c:.2f}',ha='center',fontsize=10)
    ax.text(i+w/2,ir+0.01,f'{ir:.2f}',ha='center',fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(['逐次','並列'])
ax.set_ylim(0,1.1); ax.legend(fontsize=8)
ax.set_title('Fig C: corr & integration_ratio'); ax.grid(True,alpha=0.3,axis='y')

# ── Row2 col0: 段階的切り替え ─────────────────────────────
ax=fig.add_subplot(gs[1,0])
phases=['逐次後\n(cs_before)','並列後\n(cs_after)']
sw_cs=[rsw['cs_before'],rsw['cs_after']]
bars=ax.bar(phases,sw_cs,color=[COLS['seq'],COLS['par']],edgecolor='black',alpha=0.85)
for bar,v in zip(bars,sw_cs):
    ax.text(bar.get_x()+bar.get_width()/2,v+0.004,f'{v:.3f}',ha='center',fontsize=12,fontweight='bold')
ax.set_ylabel('competition_sel (統合層)')
ax.set_title(f'Fig D: 段階的並列\n逐次→並列切り替え (Q5)')
ax.grid(True,alpha=0.3,axis='y'); ax.set_ylim(0,max(sw_cs)*1.5+0.05)

# ── Row2 col1: TripleThreat CS ──────────────────────────
ax=fig.add_subplot(gs[1,1])
pair_labels=['mine/pred','pred/fp','mine/fp']
pair_vals=[rtri['cs01'],rtri['cs12'],rtri['cs02']]
bars=ax.bar(pair_labels,pair_vals,color=COLS['tri'],edgecolor='black',alpha=0.85)
for bar,v in zip(bars,pair_vals):
    ax.text(bar.get_x()+bar.get_width()/2,v+0.003,f'{v:.3f}',ha='center',fontsize=12)
ax.set_ylabel('competition_sel (全ニューロン)')
ax.set_title('Fig E: TripleThreat\n3ペア危険の差異化')
ax.grid(True,alpha=0.3,axis='y')

# ── Row2 col2: TimeConflict ─────────────────────────────
ax=fig.add_subplot(gs[1,2])
energy_labels=[f'高エネ\n(>{ENERGY_THRESH:.0f})',f'低エネ\n(<{ENERGY_THRESH:.0f})']
toward_vals=[rtc['hi_toward'],rtc['lo_toward']]
bars=ax.bar(energy_labels,toward_vals,color=[COLS['tc'],'#FF9800'],edgecolor='black',alpha=0.85)
for bar,v in zip(bars,toward_vals):
    ax.text(bar.get_x()+bar.get_width()/2,v+0.005,f'{v:.3f}',ha='center',fontsize=12,fontweight='bold')
ax.axhline(0.5,color='gray',linewidth=1.5,linestyle='--',label='chance')
ax.set_ylabel('食料接近率'); ax.set_ylim(0,1); ax.legend(fontsize=9)
ax.set_title('Fig F: TimeConflict\nエネルギー依存的優先付け (Q4)')
ax.grid(True,alpha=0.3,axis='y')

# ── Row2 col3: 空間分布 ─────────────────────────────────
ax=fig.add_subplot(gs[1,3])
ag_par=agents_par[0]; ag_seq=agents_seq[0]
r0p=ag_par.fire_sum[0]/(ag_par.n_fire[0]+1e-8)
r1p=ag_par.fire_sum[1]/(ag_par.n_fire[1]+1e-8)
cs_pp=np.abs(r0p-r1p)/(r0p+r1p+1e-8)
r0s=ag_seq.fire_sum[0]/(ag_seq.n_fire[0]+1e-8)
r1s=ag_seq.fire_sum[1]/(ag_seq.n_fire[1]+1e-8)
cs_ss=np.abs(r0s-r1s)/(r0s+r1s+1e-8)
ax.scatter(ag_par.pos_x,cs_pp,alpha=0.3,s=15,c=COLS['par'],label=f'並列 r={spa_par:.2f}')
ax.scatter(ag_seq.pos_x,cs_ss,alpha=0.3,s=15,c=COLS['seq'],label=f'逐次 r={spa_seq:.2f}')
ax.set_xlabel('pos_x'); ax.set_ylabel('competition_sel')
ax.set_title('Fig G: cs の空間分布\n(Q3: 境界に集中?)'); ax.legend(fontsize=8)
ax.grid(True,alpha=0.3)

# ── Row3: ニューロン別 fire_sum ヒートマップ ─────────────────
for col,(ag,label,color) in enumerate([(agents_seq[0],'逐次',COLS['seq']),
                                        (agents_par[0],'並列',COLS['par'])]):
    ax=fig.add_subplot(gs[2,col])
    rates=np.array([ag.fire_sum[k]/(ag.n_fire[k]+1e-8) for k in range(2)])
    # pos_x でソート
    idx=np.argsort(ag.pos_x)
    im=ax.imshow(rates[:,idx],aspect='auto',cmap='hot',vmin=0)
    plt.colorbar(im,ax=ax,fraction=0.046)
    ax.set_yticks([0,1]); ax.set_yticklabels(['threat0','threat1'])
    ax.set_xlabel('ニューロン (pos_x でソート)')
    ax.set_title(f'Fig H{col+1}: 発火率ヒートマップ [{label}]')

# ── Row3 col2-3: サマリー ──────────────────────────────
ax=fig.add_subplot(gs[2,2:])
ax.axis('off')
q1s='YES ✓' if q1_cs else 'NO ✗'
q2s='YES ✓' if q2_fit else 'NO ✗'
q3s='YES ✓' if q3_spatial else 'NO ✗'
q4s='YES ✓' if q4_energy_switch else 'NO ✗'
q5s='YES ✓' if q5_adapt else 'NO ✗'
lines=[
    "Q1: competition_sel 並列>逐次?",
    f"   {q1s}  (逐次={rseq['cs']:.3f} → 並列={rpar['cs']:.3f})",
    "",
    "Q2: 並列の fit > 逐次?",
    f"   {q2s}  (逐次={rseq['fits']:.2f} → 並列={rpar['fits']:.2f})",
    "",
    "Q3: cs が境界に集中?",
    f"   {q3s}  (逐次 r={spa_seq:.3f} / 並列 r={spa_par:.3f})",
    "",
    "Q4: エネルギーで行動切り替え?",
    f"   {q4s}  (高={rtc['hi_toward']:.3f} / 低={rtc['lo_toward']:.3f})",
    "",
    "Q5: 逐次→並列への適応?",
    f"   {q5s}  ({rsw['cs_before']:.3f} → {rsw['cs_after']:.3f})",
]
for i,line in enumerate(lines):
    color='green' if 'YES' in line else ('red' if 'NO' in line else 'black')
    ax.text(0.02,0.98-i*0.073,line,transform=ax.transAxes,
            fontsize=9.5,family='monospace',va='top',color=color)
ax.set_title("Summary")

plt.savefig('results_v20.png',dpi=120,bbox_inches='tight')
print("  -> results_v20.png saved")


# ═══════════════════════════════════════════════════════════════════
# レポート
# ═══════════════════════════════════════════════════════════════════
elapsed=time.time()-t_total

cmp_table=''.join(
    f"| {n:30s} | {vs:8.3f} | {vp:8.3f} | {vp-vs:+8.3f} |\n"
    for n,vs,vp in metrics_cmp)

if q1_cs:
    theory=(
        "「並列タスク環境は統合ニューロンに能動的な競合解決を要求する。\n"
        " 逐次タスクでは統合ニューロンはどちらのタスク文脈にも等しく反応する\n"
        " （受動的識別）が、並列タスクでは「地雷が近い時」と「捕食者が近い時」\n"
        " で異なる応答を示す（能動的統合）。\n"
        " HSNNの実装を変えずに環境の設計だけで前頭前野的な統合が引き出せた。」")
else:
    theory=(
        "「並列タスクでの competition_selectivity の増加は確認できなかった。\n"
        " 考えられる理由: (1) 25世代では統合層の特化が不十分、\n"
        " (2) 並列環境の危険が逐次タスクと等価な情報を持ち、差異化圧力が弱い、\n"
        " (3) competition_selectivity 閾値の設定に問題がある可能性。\n"
        " 次のステップ: 世代数増加 or 危険の出現タイミングを制御した実験。」")

report=f"""# 並列タスク環境実験 v20 報告書
「タスクを同時並列にすると前頭前野的な能動的統合が生まれるか」

## 核心の二文

「competition_selectivity（統合層）: 逐次={rseq['cs']:.3f} → 並列={rpar['cs']:.3f}。
 Q1 能動的統合の出現: {'YES ✓' if q1_cs else 'NO ✗'}。
 fit: 逐次={rseq['fits']:.2f} vs 並列={rpar['fits']:.2f} (Q2: {'YES ✓' if q2_fit else 'NO ✗'})。」

「段階的切り替え: cs={rsw['cs_before']:.3f}→{rsw['cs_after']:.3f} (Q5適応: {'YES ✓' if q5_adapt else 'NO ✗'})。
 TimeConflict: 高エネ={rtc['hi_toward']:.3f} vs 低エネ={rtc['lo_toward']:.3f} (Q4: {'YES ✓' if q4_energy_switch else 'NO ✗'})。」

## 1. 逐次 vs 並列 完全比較

| 指標 | 逐次 | 並列 | 差 |
|------|------|------|-----|
{cmp_table}
## 2. 各問への回答

Q1 competition_sel 並列>逐次:  {q1s}  (逐次={rseq['cs']:.3f} / 並列={rpar['cs']:.3f})
Q2 並列の fit > 逐次:          {q2s}  (逐次={rseq['fits']:.2f} / 並列={rpar['fits']:.2f})
Q3 cs が境界に集中:            {q3s}  (逐次 r={spa_seq:.3f} / 並列 r={spa_par:.3f})
Q4 エネルギーで行動切り替え:   {q4s}  (高エネ={rtc['hi_toward']:.3f} / 低エネ={rtc['lo_toward']:.3f})
Q5 逐次→並列への適応:         {q5s}  ({rsw['cs_before']:.3f} → {rsw['cs_after']:.3f})

## 3. TripleThreatEnv (3危険並列)

fit={rtri['fits']:.2f}  |corr|={rtri['corrs']:.3f}
competition_sel: mine/pred={rtri['cs01']:.3f}  pred/fp={rtri['cs12']:.3f}  mine/fp={rtri['cs02']:.3f}

## 4. 理論的解釈

{theory}

実験完了: elapsed={elapsed:.0f}s
"""
with open('report_v20.md','w',encoding='utf-8') as f:
    f.write(report)
print("  -> report_v20.md saved")
print(f"\n実験完了: elapsed={elapsed:.0f}s")
