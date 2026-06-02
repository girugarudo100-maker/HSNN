#!/usr/bin/env python3
"""experiment_v24.py  物理的発火判定への置き換え
「winner-take-all（h/h.max()）を 絶対閾値発火 + 恒常性可塑性（層A）に置き換える」
v23の根本問題: h/h.max() により1ニューロンのみ発火 → gini=0.99 が必然
解決策: 絶対閾値 V >= V_thresh（ニューロンごとに異なる）+ 恒常性でTARGET_RATE維持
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

def gini_coef(x):
    x=np.sort(np.abs(np.asarray(x,float))); n=len(x); s=x.sum()
    if s<1e-10: return 0.
    cum=np.cumsum(x)
    return float(1.-2.*cum.sum()/(n*s)+1./n)

N=200; N_ACT=4; N_CH=9; EPS_GEN=8; SEEDS=[0,1]
D_SPATIAL=5.0; LR_MIN=0.001; LR_MAX=0.20
N_GEN_MAIN=25; N_GEN_SENS=20; N_GEN_SCALE=20

V_THRESH_INIT    = 0.3   # 初期閾値
TARGET_RATE      = 0.1   # 目標発火率（全ニューロン中10%）
HOMEO_RATE       = 0.005 # 恒常性学習率（ゆっくり調整）
HOMEO_DECAY      = 0.95  # 恒常性EMA減衰
FIRE_COST_K_DEF  = 1.0   # 連続発火コスト（v23より）
FIRE_RATE_DECAY  = 0.9   # 発火コストEMA減衰


# ═══════════════════════════════════════════════════════════════════
# タスク環境（v23と同一）
# ═══════════════════════════════════════════════════════════════════

class Task1Grid:
    def __init__(self,size=5): self.size=size
    def reset(self,rng):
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
        elif self.t%self.fi==0: self.food=self._rng.integers(0,self.size,2); de=0.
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
        hit=[i for i in self.remaining if np.array_equal(self.pos,self.mines[i])]
        if hit:
            for i in hit: self.remaining.remove(i)
            if not self.remaining: return self._obs(),5.,True
            return self._obs(),3.,False
        return self._obs(),-0.5,self.t>=50

class SeqEnv2:
    n_tasks=2
    def __init__(self):
        self.grids=[Task1Grid(),Task2Grid()]; self.task_idx=0
    def reset(self,rng,task_idx=None):
        self.task_idx=int(task_idx) if task_idx is not None else int(rng.integers(0,2))
        obs9=self.grids[self.task_idx].reset(rng)
        out=np.zeros(18); out[self.task_idx*9:(self.task_idx+1)*9]=obs9; return out
    def step(self,act):
        obs9,de,done=self.grids[self.task_idx].step(act)
        out=np.zeros(18); out[self.task_idx*9:(self.task_idx+1)*9]=obs9; return out,de,done
    def dominant_threat(self): return self.task_idx

class MultiTaskSeqEnv:
    def __init__(self,n_tasks=5):
        bases=[Task1Grid,Task2Grid,Task3Grid,Task4Grid,Task5Grid]
        self.grids=[bases[i%len(bases)]() for i in range(n_tasks)]
        self.n_tasks=n_tasks; self.task_idx=0
    def reset(self,rng,task_idx=None):
        self.task_idx=int(task_idx) if task_idx is not None else int(rng.integers(0,self.n_tasks))
        obs9=self.grids[self.task_idx].reset(rng)
        out=np.zeros(self.n_tasks*N_CH)
        out[self.task_idx*N_CH:(self.task_idx+1)*N_CH]=obs9; return out
    def step(self,act):
        obs9,de,done=self.grids[self.task_idx].step(act)
        out=np.zeros(self.n_tasks*N_CH)
        out[self.task_idx*N_CH:(self.task_idx+1)*N_CH]=obs9; return out,de,done
    def dominant_threat(self): return self.task_idx

def _place(rng,n,size,avoid):
    items=[]
    while len(items)<n:
        p=rng.integers(0,size,2).copy()
        if not any(np.array_equal(p,x) for x in avoid+items): items.append(p)
    return items

class ParallelDangerEnv:
    GRID=5; N_MINES=2; N_FOOD=3; T_PRED=3; MAX_T=50; n_tasks=2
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
        ch2[2]=(self.pred[0]-self.pos[0])/self.GRID; ch2[3]=(self.pred[1]-self.pos[1])/self.GRID
        ch2[4]=np.linalg.norm(self.pos-self.pred)/(self.GRID*1.414)
        fd=[np.linalg.norm(self.pos-f) for f in self.foods]
        if fd:
            nfi=int(np.argmin(fd)); nf=self.foods[nfi]
            ch2[5]=(nf[0]-self.pos[0])/self.GRID; ch2[6]=(nf[1]-self.pos[1])/self.GRID
        ch2[8]=self.t/self.MAX_T
        return np.concatenate([ch1,ch2]).clip(-1,1)
    def mine_dist(self):
        return float(min(np.linalg.norm(self.pos-m) for m in self.mines)) if self.mines else 999.
    def pred_dist(self): return float(np.linalg.norm(self.pos-self.pred))
    def dominant_threat(self): return 0 if self.mine_dist()<=self.pred_dist() else 1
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
        de=0.; new_foods=[]
        for f in self.foods:
            if np.array_equal(self.pos,f): de+=3.; new_foods.append(self._rng.integers(0,self.GRID,2).copy())
            else: new_foods.append(f)
        self.foods=new_foods
        if de==0.: de=0.5
        return self._obs(),de,self.t>=self.MAX_T


# ═══════════════════════════════════════════════════════════════════
# HSNN_v24: 絶対閾値発火 + 恒常性可塑性 + 連続発火コスト
# ═══════════════════════════════════════════════════════════════════

class HSNN_v24:
    """
    変更点（v23比）:
      h = relu(Win@obs) / h.max()  →  h = relu(Win@obs - V_thresh)
      V_thresh は恒常性可塑性で動的調整:
        V_thresh_i += HOMEO_RATE * (fire_rate_i - TARGET_RATE)
      これにより複数ニューロンが発火し、連続発火コストの競争が機能する。
    """
    def __init__(self, seed, n_tasks=2, D_spatial=D_SPATIAL,
                 lr_min=LR_MIN, lr_max=LR_MAX, n_neurons=None,
                 v_thresh_init=V_THRESH_INIT, target_rate=TARGET_RATE,
                 homeo_rate=HOMEO_RATE, homeo_decay=HOMEO_DECAY,
                 fire_cost_k=FIRE_COST_K_DEF,
                 fire_rate_decay=FIRE_RATE_DECAY,
                 no_spatial_cost=False):
        nn = n_neurons if n_neurons else N
        self.nn = nn; self.n_tasks = n_tasks
        self.D_spatial = D_spatial; self.lr_min = lr_min; self.lr_max = lr_max
        self.target_rate = target_rate
        self.homeo_rate = homeo_rate; self.homeo_decay = homeo_decay
        self.fire_cost_k = fire_cost_k; self.fire_rate_decay = fire_rate_decay
        self.no_spatial_cost = no_spatial_cost
        self.eta=0.07; self.beta=0.05; self.gamma=0.3
        self.tau_trace=0.5; self.tau_wm=0.95; self.sparse=1e-4
        self.alpha_role=0.7; self.pass_rate=0.75; self.E_maintain=0.002

        rng=np.random.default_rng(seed); self.rng=rng
        self.pos=rng.random((nn,2)); self.pos_x=self.pos[:,0]
        n_in=n_tasks*N_CH; self.n_in=n_in
        centers=np.linspace(0,1,n_tasks) if n_tasks>1 else np.array([0.5])

        if no_spatial_cost:
            self.lr_mask=np.ones((nn,n_in)); self.cost_mask=np.zeros((nn,n_in))
        else:
            self.lr_mask=np.zeros((nn,n_in))
            for k,c in enumerate(centers):
                lk=np.exp(-np.abs(self.pos_x-c)*D_spatial)
                self.lr_mask[:,k*N_CH:(k+1)*N_CH]=lk[:,None]
            self.cost_mask=1.-self.lr_mask/(self.lr_mask.max()+1e-8)

        s=0.2; self.Win=np.zeros((nn,n_in))
        if no_spatial_cost: self.Win=rng.normal(0,s,(nn,n_in))
        else:
            for k,c in enumerate(centers):
                lk=np.exp(-np.abs(self.pos_x-c)*D_spatial)
                self.Win[:,k*N_CH:(k+1)*N_CH]=rng.normal(0,s,(nn,N_CH))*lk[:,None]
        self.Wact=rng.normal(0,s,(N_ACT,nn))
        self.tr=np.zeros((nn,n_in)); self.wm=np.zeros(nn)
        self.Win_init=self.Win.copy(); self.Wact_init=self.Wact.copy()
        self.role_memory=rng.random(nn); self.neuron_fitness=np.zeros(nn)
        self.fire_sum=np.zeros((n_tasks,nn)); self.n_fire=np.zeros(n_tasks)

        # 恒常性可塑性: 動的閾値
        self.V_thresh=np.full(nn, v_thresh_init, dtype=float)
        self.fire_rate_ha=np.zeros(nn)   # 発火率の指数移動平均（恒常性用）

        # 連続発火コスト（v23）: Na+蓄積
        self.recent_fire_rate=np.zeros(nn)

        # 統計
        self.attn_sum=np.zeros(nn); self.attn_n=0
        self.last_attn_w=np.ones(nn)/nn
        self.gini_history=[]
        self.fr_mean_history=[]  # 世代ごとの平均発火率
        self.thresh_mean_history=[]  # 世代ごとの平均閾値

    def reset_ep(self, seed):
        rng=np.random.default_rng(seed); ns=0.03
        self.Win=self.Win_init+rng.normal(0,ns,self.Win_init.shape)*self.lr_mask
        self.Wact=self.Wact_init+rng.normal(0,ns,self.Wact_init.shape)
        self.tr[:]=0; self.wm[:]=0
        # Na+/K+ポンプがエピソード間にイオン濃度を回復
        self.recent_fire_rate[:]=0.
        # V_thresh と fire_rate_ha は持続（ゆっくりした過程）

    def evolve(self):
        total=self.neuron_fitness.sum()
        p=(self.neuron_fitness/total) if total>1e-12 else np.ones(self.nn)/self.nn
        p=np.clip(p,0,None); p/=p.sum()
        if self.rng.random()<self.pass_rate:
            idx=self.rng.choice(self.nn,self.nn,replace=True,p=p)
            new_role=self.role_memory[idx]*self.alpha_role+self.rng.random(self.nn)*(1-self.alpha_role)
        else:
            new_role=self.rng.random(self.nn)
        self.role_memory=np.clip(new_role,0,1); self.neuron_fitness=np.zeros(self.nn)
        self.fr_mean_history.append(float(self.fire_rate_ha.mean()))
        self.thresh_mean_history.append(float(self.V_thresh.mean()))
        if self.attn_n>0:
            self.gini_history.append(gini_coef(self.attn_sum/self.attn_n))
        self.attn_sum[:]=0; self.attn_n=0

    def step(self, obs, de, task_idx=0):
        # 物理的発火判定（絶対閾値）
        V = relu(self.Win @ obs)               # 膜電位
        h = relu(V - self.V_thresh)            # 閾値超過量（0以上）
        fired = (h > 0).astype(float)          # 2値発火インジケータ

        # 恒常性可塑性: 発火率を TARGET_RATE に向けて閾値を調整
        self.fire_rate_ha = (self.homeo_decay * self.fire_rate_ha
                             + (1. - self.homeo_decay) * fired)
        self.V_thresh += self.homeo_rate * (self.fire_rate_ha - self.target_rate)
        self.V_thresh = np.clip(self.V_thresh, 0.001, 20.0)

        # 発火統計（2値）
        self.fire_sum[task_idx] += fired; self.n_fire[task_idx] += 1

        # 予測誤差と作業記憶（2値発火ベース）
        pe = float(np.abs(fired - self.wm).mean())
        self.wm = self.tau_wm * self.wm + (1. - self.tau_wm) * fired

        # 役割ベース適応度
        if de>0:
            em=(self.role_memory>0.6).astype(float)
            self.neuron_fitness+=de*fired*em; self.role_memory+=0.01*fired*em
        elif de<0:
            im=(self.role_memory<0.4).astype(float)
            self.neuron_fitness+=abs(de)*fired*im*0.5; self.role_memory-=0.01*fired*im
        self.role_memory=np.clip(self.role_memory,0,1)
        sign_de=np.sign(de) if de!=0 else 0.
        lam=self.eta*(pe**self.beta)*(abs(de)**self.gamma)*sign_de

        # 連続発火コスト（Na+蓄積 EMA）
        self.recent_fire_rate = (self.fire_rate_decay * self.recent_fire_rate
                                 + (1. - self.fire_rate_decay) * fired)

        # 関心の経済: h（閾値超過量）比例で注意を分配
        attn_w = h / (h.sum() + 1e-8)

        # 連続発火コスト: 多く発火しすぎたニューロンにペナルティ
        if self.fire_cost_k > 0.:
            fire_penalty = 1. / (1. + self.fire_cost_k * self.recent_fire_rate)
            attn_w = attn_w * fire_penalty
            attn_w /= (attn_w.sum() + 1e-8)

        self.last_attn_w = attn_w
        self.attn_sum += attn_w; self.attn_n += 1

        # 学習シナプス痕跡（2値発火ベースのHebb則）
        self.tr = self.tau_trace * self.tr + np.outer(fired, obs)

        # 重み更新
        scale = (attn_w * self.nn)[:, None]
        self.Win += lam * scale * self.tr * self.lr_mask
        self.Win -= self.E_maintain * self.Win * self.cost_mask
        self.Win -= self.sparse * np.sign(self.Win)

        # 行動選択
        probs = softmax(self.Wact @ fired)
        act = int(np.random.choice(N_ACT, p=probs))
        return act, pe, fired.copy()

    def inherit(self,steps,max_steps=50):
        lr=LR_MIN+(LR_MAX-LR_MIN)*(steps/max(max_steps,1))
        self.Win_init+=lr*(self.Win-self.Win_init)
        self.Wact_init+=lr*(self.Wact-self.Wact_init)

    def reset_fire(self): self.fire_sum[:]=0; self.n_fire[:]=0

    def mean_abs_corr(self):
        corrs=[abs(pearsonr(self.pos_x,self._sel(k))[0]) for k in range(self.n_tasks)]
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

    def attention_gini(self):
        if self.attn_n>0: return gini_coef(self.attn_sum/self.attn_n)
        return self.gini_history[-1] if self.gini_history else 0.

    def mean_fire_rate(self): return float(self.fire_rate_ha.mean())
    def mean_thresh(self): return float(self.V_thresh.mean())


# ═══════════════════════════════════════════════════════════════════
# 測定・学習ループ
# ═══════════════════════════════════════════════════════════════════

def competition_sel(agent):
    if agent.n_fire[0]<1 or agent.n_fire[1]<1: return 0.,0.
    r0=agent.fire_sum[0]/(agent.n_fire[0]+1e-8)
    r1=agent.fire_sum[1]/(agent.n_fire[1]+1e-8)
    peak=np.maximum(r0,r1)+1e-8
    int_mask=(r0/peak>0.3)&(r1/peak>0.3)
    sel=np.abs(r0-r1)/(r0+r1+1e-8)
    if int_mask.sum()<1: return 0.,0.
    return float(sel[int_mask].mean()),float(int_mask.sum())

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
    return float(np.mean([run_ep(agent,env,gen_idx*10000+ep+seed_off)[0] for ep in range(EPS_GEN)]))

def train(agent,env,n_gen,seed_off):
    scores=[]
    for g in range(n_gen):
        sc=run_gen(agent,env,g,seed_off); scores.append(sc)
        agent.evolve()
    return scores

def eval_fit(agent,env,seed_off,n_gen=4):
    return float(np.mean([run_gen(agent,env,g+9000,seed_off) for g in range(n_gen)]))

def measure(agent,env,n_ep=40,seed_off=500000):
    agent.reset_fire()
    for ep in range(n_ep):
        rng=np.random.default_rng(seed_off+ep); obs=env.reset(rng)
        de=0.; agent.reset_ep(seed_off+ep)
        for _ in range(50):
            tidx=env.dominant_threat(); act,pe,h=agent.step(obs,de,task_idx=tidx)
            obs,de,done=env.step(act)
            if done: break


# ═══════════════════════════════════════════════════════════════════
# メイン
# ═══════════════════════════════════════════════════════════════════
print("="*68)
print(" experiment_v24: 物理的発火判定への置き換え")
print(f" N={N}  EPS_GEN={EPS_GEN}  SEEDS={SEEDS}")
print(" 「winner-take-all（h/h.max()）→ 絶対閾値発火 + 恒常性」")
print("="*68)
t_total=time.time()


# ─────────────────────────────────────────────────────────────────
# Step 1: 絶対閾値発火の単体テスト（1000ステップ）
# ─────────────────────────────────────────────────────────────────
print("\n[Step1] 単体テスト: 発火率・gini確認 (Task1Grid, 1000ステップ)")
t0=time.time()
ag24=HSNN_v24(0,n_tasks=1,fire_cost_k=0.0)
env1=Task1Grid(); rng=np.random.default_rng(42); obs=env1.reset(rng); de=0.
fr_snapshots=[]; thresh_snapshots=[]; gini_snapshots=[]
for si in range(1000):
    act,pe,fired=ag24.step(obs,de,task_idx=0)
    obs,de,done=env1.step(act)
    if done: obs=env1.reset(rng); de=0.
    if si%100==99:
        fr_snapshots.append(float(ag24.fire_rate_ha.mean()))
        thresh_snapshots.append(float(ag24.V_thresh.mean()))
        gini_snapshots.append(ag24.attention_gini())
final_fr=float(ag24.fire_rate_ha.mean())
final_thresh=float(ag24.V_thresh.mean())
final_gini=ag24.attention_gini()
n_active=int((ag24.fire_rate_ha>0.01).sum())
print(f"  発火率(rfr_mean): v23={0.005:.3f} → v24={final_fr:.3f}")
print(f"  gini: v23={0.993:.3f} → v24={final_gini:.3f}")
print(f"  平均閾値: {final_thresh:.3f}  活性ニューロン数(>1%): {n_active}/200")
q1_fire_ok=(final_fr > 0.02)
print(f"  Q1(複数発火=rfr>0.02): {'YES' if q1_fire_ok else 'NO'}")
print(f"  ({time.time()-t0:.2f}s)")


# ─────────────────────────────────────────────────────────────────
# Step 2: 恒常性可塑性の収束確認（世代推移）
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step2] 恒常性収束確認 ({N_GEN_MAIN}世代)")
t0=time.time()
conv_agents=[]
for sd in SEEDS:
    ag=HSNN_v24(sd,n_tasks=2,fire_cost_k=0.0)
    env=SeqEnv2(); train(ag,env,N_GEN_MAIN,sd+100)
    conv_agents.append(ag)
fr_conv=[float(np.mean([ag.fr_mean_history[g] for ag in conv_agents
                        if g<len(ag.fr_mean_history)])) for g in range(N_GEN_MAIN)]
thr_conv=[float(np.mean([ag.thresh_mean_history[g] for ag in conv_agents
                         if g<len(ag.thresh_mean_history)])) for g in range(N_GEN_MAIN)]
gini_conv=[float(np.mean([ag.gini_history[g] for ag in conv_agents
                          if g<len(ag.gini_history)])) for g in range(N_GEN_MAIN)]
final_fr_conv=float(np.mean([ag.mean_fire_rate() for ag in conv_agents]))
final_thr_conv=float(np.mean([ag.mean_thresh() for ag in conv_agents]))
final_gini_conv=float(np.mean([ag.attention_gini() for ag in conv_agents]))
print(f"  最終発火率(目標{TARGET_RATE:.2f}): {final_fr_conv:.4f}")
print(f"  最終平均閾値: {final_thr_conv:.3f}")
print(f"  最終gini: v23=0.992 → v24={final_gini_conv:.3f}")
print(f"  ({time.time()-t0:.1f}s)")
q2_gini_drop=(final_gini_conv < 0.95)


# ─────────────────────────────────────────────────────────────────
# Step 3 & 4: FIRE_COST_K スイープ（連続発火コストとの組み合わせ）
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step3-4] 連続発火コスト K スイープ ({N_GEN_SENS}世代, 並列環境)")
k_vals=[0.0, 0.5, 1.0, 2.0, 5.0]; res34={}; t0=time.time()
for k_val in k_vals:
    ginis=[]; cs_list=[]; frs=[]; fits=[]
    for sd in SEEDS:
        ag=HSNN_v24(sd,n_tasks=2,fire_cost_k=k_val)
        env=ParallelDangerEnv(); train(ag,env,N_GEN_SENS,sd+200)
        measure(ag,env,n_ep=30,seed_off=200000+sd*1000)
        cs,_=competition_sel(ag)
        ginis.append(ag.attention_gini()); cs_list.append(cs)
        frs.append(ag.mean_fire_rate()); fits.append(eval_fit(ag,env,sd+200,n_gen=3))
    res34[k_val]={'gini':float(np.mean(ginis)),'cs':float(np.mean(cs_list)),
                  'fr':float(np.mean(frs)),'fit':float(np.mean(fits))}
    print(f"  K={k_val:.1f}: gini={res34[k_val]['gini']:.3f}  "
          f"cs={res34[k_val]['cs']:.3f}  fr={res34[k_val]['fr']:.3f}  "
          f"fit={res34[k_val]['fit']:.2f}  ({time.time()-t0:.1f}s)")

gini_sweep=[res34[k]['gini'] for k in k_vals]
cs_sweep=[res34[k]['cs'] for k in k_vals]
best_k=k_vals[int(np.argmax(cs_sweep))]
target_k=[k for k in k_vals if 0.40<=res34[k]['gini']<=0.80]
best_gini_k=target_k[0] if target_k else min(k_vals,key=lambda k:abs(res34[k]['gini']-0.6))
q4_gini_ok=(0.40<=res34.get(best_gini_k,{'gini':0})['gini']<=0.80 or bool(target_k))
print(f"  最大cs: K={best_k}  cs={res34[best_k]['cs']:.3f}  gini={res34[best_k]['gini']:.3f}")
print(f"  目標gini(0.4-0.8)に最も近い: K={best_gini_k}  gini={res34[best_gini_k]['gini']:.3f}")


# ─────────────────────────────────────────────────────────────────
# Step 5: 機能局在の維持確認（逐次タスク）
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step5] 機能局在維持確認 (K=0/best_k={best_k}, {N_GEN_MAIN}世代)")
res5={}; t0=time.time()
for (k_val,desc) in [(0.0,'K=0 (連続コストなし)'),(best_k,f'K={best_k} (最適コスト)')]:
    fits=[]; corrs=[]; ginis=[]; frs=[]
    for sd in SEEDS:
        ag=HSNN_v24(sd,n_tasks=2,fire_cost_k=k_val)
        env=SeqEnv2(); train(ag,env,N_GEN_MAIN,sd+300)
        measure(ag,env,n_ep=40,seed_off=300000+sd*1000)
        fits.append(eval_fit(ag,env,sd+300,n_gen=4))
        corrs.append(ag.mean_abs_corr()); ginis.append(ag.attention_gini())
        frs.append(ag.mean_fire_rate())
    res5[k_val]={'fit':float(np.mean(fits)),'corr':float(np.mean(corrs)),
                 'gini':float(np.mean(ginis)),'fr':float(np.mean(frs)),'desc':desc}
    print(f"  {desc:24s}: fit={res5[k_val]['fit']:.2f}  corr={res5[k_val]['corr']:.3f}  "
          f"gini={res5[k_val]['gini']:.3f}  fr={res5[k_val]['fr']:.3f}  ({time.time()-t0:.1f}s)")
q3_corr_ok=(res5[0.0]['corr']>0.5)  # v13=0.974, 0.5を維持できるか
print(f"  Q3 corr維持(>0.5): {'YES' if q3_corr_ok else 'NO'}  ({res5[0.0]['corr']:.3f})")


# ─────────────────────────────────────────────────────────────────
# Step 6: 並列タスク competition_selectivity
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step6] 並列タスク comp_sel ({N_GEN_MAIN}世代)")
res6={}; agents6={}; t0=time.time()
for (k_val,desc) in [(0.0,'K=0 (連続コストなし)'),(best_k,f'K={best_k} (最適コスト)')]:
    fits=[]; corrs=[]; cs_list=[]; ginis=[]; frs=[]
    last_ag=None
    for sd in SEEDS:
        ag=HSNN_v24(sd,n_tasks=2,fire_cost_k=k_val)
        env=ParallelDangerEnv(); train(ag,env,N_GEN_MAIN,sd+400)
        measure(ag,env,n_ep=40,seed_off=400000+sd*1000)
        fit=eval_fit(ag,env,sd+400,n_gen=4)
        cs,_=competition_sel(ag)
        fits.append(fit); corrs.append(ag.mean_abs_corr())
        cs_list.append(cs); ginis.append(ag.attention_gini())
        frs.append(ag.mean_fire_rate()); last_ag=ag
    res6[k_val]={'fit':float(np.mean(fits)),'corr':float(np.mean(corrs)),
                 'cs':float(np.mean(cs_list)),'gini':float(np.mean(ginis)),
                 'fr':float(np.mean(frs)),'desc':desc}
    agents6[k_val]=last_ag
    print(f"  {desc:24s}: fit={res6[k_val]['fit']:.2f}  cs={res6[k_val]['cs']:.3f}  "
          f"gini={res6[k_val]['gini']:.3f}  fr={res6[k_val]['fr']:.3f}  ({time.time()-t0:.1f}s)")

q5_cs_beats_v20=(res6[best_k]['cs']>0.152)
q5_cs_beats_v22=(res6[best_k]['cs']>0.206)
print(f"  Q5 cs>v20(0.152): {'YES' if q5_cs_beats_v20 else 'NO'}  "
      f"cs>v22(0.206): {'YES' if q5_cs_beats_v22 else 'NO'}  "
      f"(v24={res6[best_k]['cs']:.3f})")


# ─────────────────────────────────────────────────────────────────
# Step 7: タスク数スケーリング
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step7] タスク数スケーリング (K={best_k}, {N_GEN_SCALE}世代)")
task_counts=[2,5,10,20]
v18_fit={2:13.52,5:-1.39,10:2.11,20:-2.00}
v22_fit={2:12.80,5:-0.81,10:1.79,20:1.27}
res7={}; t0=time.time()
for nt in task_counts:
    fits=[]; corrs=[]
    for sd in SEEDS:
        ag=HSNN_v24(sd,n_tasks=nt,fire_cost_k=best_k)
        env=MultiTaskSeqEnv(nt); train(ag,env,N_GEN_SCALE,sd+500)
        measure(ag,env,n_ep=nt*10,seed_off=500000+sd*1000)
        fits.append(eval_fit(ag,env,sd+500,n_gen=4)); corrs.append(ag.mean_abs_corr())
    res7[nt]={'fit':float(np.mean(fits)),'corr':float(np.mean(corrs))}
fits_str='  '.join(f'{nt}T:{res7[nt]["fit"]:.2f}' for nt in task_counts)
print(f"  v24: {fits_str}  ({time.time()-t0:.1f}s)")
print(f"  v22: 2T:{v22_fit[2]:.2f}  5T:{v22_fit[5]:.2f}  10T:{v22_fit[10]:.2f}  20T:{v22_fit[20]:.2f}")
print(f"  v18: 2T:{v18_fit[2]:.2f}  5T:{v18_fit[5]:.2f}  10T:{v18_fit[10]:.2f}  20T:{v18_fit[20]:.2f}")


# ─────────────────────────────────────────────────────────────────
# Step 8: 最終比較表（全条件）
# ─────────────────────────────────────────────────────────────────
print("\n[Step8] 最終比較表")
comp_rows=[
    ('v17 逐次・均等(ref)',      0.000, 0.281, 0.873, 13.27, '—'),
    ('v20 並列・均等(ref)',      0.000, 0.152, 0.219,  0.06, '—'),
    ('v21 並列・線形関心',       0.992, 0.190, 0.279, -0.20, '—'),
    ('v22 並列・関心+I型',       0.992, 0.206, 0.266, -0.05, '—'),
    ('v23 並列・K=5(WTA)',      0.981, 0.183, 0.268, -0.40, '0.005'),
    (f'v24 並列・K=0(物理)',    res6[0.0]['gini'], res6[0.0]['cs'],
                                res6[0.0]['corr'], res6[0.0]['fit'],
                                f"{res6[0.0]['fr']:.3f}"),
    (f'v24 並列・K={best_k}',   res6[best_k]['gini'], res6[best_k]['cs'],
                                res6[best_k]['corr'], res6[best_k]['fit'],
                                f"{res6[best_k]['fr']:.3f}"),
]
print(f"  {'条件':26s}  {'gini':>6}  {'cs':>6}  {'corr':>6}  {'fit':>6}  {'rfr':>6}")
print(f"  {'-'*68}")
for name,gni,cs,corr,fit,rfr in comp_rows:
    print(f"  {name:26s}  {gni:6.3f}  {cs:6.3f}  {corr:6.3f}  {fit:6.2f}  {rfr:>6}")


# ─────────────────────────────────────────────────────────────────
# Step 9: gini vs comp_sel (K スイープ詳細)
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step9] gini vs comp_sel Kスイープ詳細 ({N_GEN_SENS}世代)")
k_sweep2=[0.0,0.3,0.5,1.0,2.0,5.0,10.0]; res9={}; t0=time.time()
for k_val in k_sweep2:
    ginis=[]; cs_list=[]; frs=[]
    for sd in SEEDS:
        ag=HSNN_v24(sd,n_tasks=2,fire_cost_k=k_val)
        env=ParallelDangerEnv(); train(ag,env,N_GEN_SENS,sd+600)
        measure(ag,env,n_ep=30,seed_off=600000+sd*1000)
        cs,_=competition_sel(ag)
        ginis.append(ag.attention_gini()); cs_list.append(cs)
        frs.append(ag.mean_fire_rate())
    res9[k_val]={'gini':float(np.mean(ginis)),'cs':float(np.mean(cs_list)),
                 'fr':float(np.mean(frs))}
gini9=[res9[k]['gini'] for k in k_sweep2]
cs9=[res9[k]['cs'] for k in k_sweep2]
fr9=[res9[k]['fr'] for k in k_sweep2]
best_cs9_k=k_sweep2[int(np.argmax(cs9))]
print(f"  K:    {k_sweep2}")
gini_str=[f'{res9[k]["gini"]:.3f}' for k in k_sweep2]
cs_str=[f'{res9[k]["cs"]:.3f}' for k in k_sweep2]
fr_str=[f'{res9[k]["fr"]:.3f}' for k in k_sweep2]
print(f"  gini: {gini_str}")
print(f"  cs:   {cs_str}")
print(f"  fr:   {fr_str}")
print(f"  最大cs: K={best_cs9_k}  cs={res9[best_cs9_k]['cs']:.3f}  gini={res9[best_cs9_k]['gini']:.3f}")
print(f"  ({time.time()-t0:.1f}s)")


# ─────────────────────────────────────────────────────────────────
# 可視化
# ─────────────────────────────────────────────────────────────────
print("\n[図] 可視化生成...")
fig=plt.figure(figsize=(22,16))
gs=GridSpec(3,4,figure=fig,hspace=0.55,wspace=0.42)
fig.suptitle("experiment_v24: Physical Threshold Firing + Homeostasis (vs. winner-take-all)",
             fontsize=11,fontweight='bold')
COLS={'wta':'#9E9E9E','v24k0':'#4CAF50','v24k':'#2196F3','v22':'#F44336','target':'green'}

# ── Row0: 発火率とginiの収束 ─────────────────────────────────────
ax=fig.add_subplot(gs[0,0])
ax2=ax.twinx()
ax.plot(range(len(fr_conv)),fr_conv,'o-',color='green',linewidth=2.5,markersize=6,label='発火率')
ax2.plot(range(len(gini_conv)),gini_conv,'s--',color='orange',linewidth=2,markersize=6,label='gini')
ax.axhline(TARGET_RATE,color='green',linewidth=1.5,linestyle=':',label=f'目標{TARGET_RATE}')
ax2.axhline(0.993,color='gray',linewidth=1.5,linestyle='--',label='v23 gini')
ax.set_xlabel('世代'); ax.set_ylabel('発火率',color='green'); ax2.set_ylabel('gini',color='orange')
ax.set_title('Fig A: 恒常性収束 (Step2)\n発火率とginiの世代推移')
ax.legend(fontsize=8,loc='upper right'); ax2.legend(fontsize=8,loc='lower right')
ax.grid(True,alpha=0.3)

# ── Row0 col1: 閾値収束 ──────────────────────────────────────────
ax=fig.add_subplot(gs[0,1])
if agents6[0.0]:
    ag=agents6[0.0]
    ax.hist(ag.V_thresh,bins=30,color=COLS['v24k0'],alpha=0.7,label=f'K=0 (mean={ag.mean_thresh():.2f})')
if agents6[best_k]:
    ag=agents6[best_k]
    ax.hist(ag.V_thresh,bins=30,color=COLS['v24k'],alpha=0.7,label=f'K={best_k} (mean={ag.mean_thresh():.2f})')
ax.axvline(V_THRESH_INIT,color='gray',linewidth=2,linestyle='--',label=f'初期値{V_THRESH_INIT}')
ax.set_xlabel('閾値 V_thresh'); ax.set_ylabel('ニューロン数')
ax.set_title('Fig B: 閾値の分布\n恒常性で各ニューロンが適応')
ax.legend(fontsize=8); ax.grid(True,alpha=0.3)

# ── Row0 col2-3: K スイープ (gini + cs) ─────────────────────────
ax=fig.add_subplot(gs[0,2:])
ax2=ax.twinx()
k_labels=[str(k) for k in k_vals]
gv=[res34[k]['gini'] for k in k_vals]
cv=[res34[k]['cs'] for k in k_vals]
fv=[res34[k]['fr'] for k in k_vals]
ax.plot(k_labels,gv,'o-',color='orange',linewidth=2.5,markersize=9,label='gini (v24)')
ax2.plot(k_labels,cv,'s--',color=COLS['v24k'],linewidth=2.5,markersize=9,label='comp_sel (v24)')
ax.axhspan(0.4,0.8,alpha=0.12,color='green',label='目標gini帯')
ax.axhline(0.6,color='green',linewidth=1,linestyle=':')
ax.axhline(0.993,color='gray',linewidth=1.5,linestyle='--',label='v23 gini=0.993')
ax2.axhline(0.281,color='#9E9E9E',linewidth=1.5,linestyle='--',label='v17目標 cs=0.281')
ax2.axhline(0.206,color=COLS['v22'],linewidth=1,linestyle=':',label='v22水準 cs=0.206')
ax.set_xlabel('FIRE_COST_K'); ax.set_ylabel('gini',color='orange')
ax2.set_ylabel('comp_sel',color=COLS['v24k'])
ax.set_title('Fig C: K sweep (Step3-4)\ngini + comp_sel vs K (v24物理発火)')
ax.legend(fontsize=8,loc='upper left'); ax2.legend(fontsize=8,loc='upper right')
ax.set_ylim(0,1.2); ax2.set_ylim(0,0.45); ax.grid(True,alpha=0.3)

# ── Row1: 全条件比較バー ─────────────────────────────────────────
ax=fig.add_subplot(gs[1,:2])
cond_names_short=['v17\n逐次均等','v20\n並列均等','v21\n並列線形',
                  'v22\n関心+I型','v23\nK=5(WTA)',
                  f'v24\nK=0(物理)',f'v24\nK={best_k}']
cs_all=[row[2] for row in comp_rows]
gini_all=[row[1] for row in comp_rows]
colors_all=['#9E9E9E','#9E9E9E','#2196F3','#F44336','#FF9800',
            COLS['v24k0'],COLS['v24k']]
x=np.arange(len(cond_names_short)); w=0.38
ax.bar(x-w/2,cs_all,w,color=colors_all,alpha=0.85,edgecolor='black',label='comp_sel')
ax.bar(x+w/2,gini_all,w,color=colors_all,alpha=0.35,edgecolor='black',hatch='//',label='gini')
for i,v in enumerate(cs_all):
    ax.text(i-w/2,v+0.005,f'{v:.3f}',ha='center',fontsize=8,fontweight='bold')
ax.axhline(0.281,color='#9E9E9E',linewidth=1.5,linestyle='--',label='v17 cs=0.281')
ax.axhspan(0.4,0.8,alpha=0.1,color='green',label='目標gini帯')
ax.set_xticks(x); ax.set_xticklabels(cond_names_short,fontsize=8)
ax.set_ylabel('値'); ax.legend(fontsize=8,loc='upper right'); ax.set_ylim(0,1.3)
ax.set_title('Fig D: 全条件比較 cs + gini (Step8)'); ax.grid(True,alpha=0.3,axis='y')

# ── Row1 col2: タスク数スケーリング ─────────────────────────────
ax=fig.add_subplot(gs[1,2])
xt=[f'{nt}T' for nt in task_counts]
fits_v24=[res7[nt]['fit'] for nt in task_counts]
ax.plot(xt,fits_v24,'o-',color=COLS['v24k'],linewidth=2.5,markersize=9,label=f'v24 K={best_k}')
ax.plot(xt,[v22_fit[nt] for nt in task_counts],'s--',color=COLS['v22'],linewidth=2,markersize=8,alpha=0.7,label='v22')
ax.plot(xt,[v18_fit[nt] for nt in task_counts],'^:',color='#9E9E9E',linewidth=2,markersize=8,alpha=0.7,label='v18')
ax.axhline(0,color='black',linewidth=0.8)
for x2,v in zip(xt,fits_v24):
    ax.annotate(f'{v:.1f}',(x2,v),textcoords='offset points',xytext=(0,10),ha='center',fontsize=9)
ax.legend(fontsize=8); ax.set_ylabel('fit_mean')
ax.set_title('Fig E: タスク数スケーリング (Step7)'); ax.grid(True,alpha=0.3)

# ── Row1 col3: gini vs cs 散布図 ────────────────────────────────
ax=fig.add_subplot(gs[1,3])
sc=ax.scatter(gini9,cs9,c=k_sweep2,cmap='plasma',s=120,zorder=5,edgecolors='black')
plt.colorbar(sc,ax=ax,label='K値')
for k_val,g,c in zip(k_sweep2,gini9,cs9):
    ax.annotate(f'K={k_val}',(g,c),textcoords='offset points',xytext=(5,5),fontsize=8)
ax.axvspan(0.4,0.8,alpha=0.15,color='green',label='目標gini帯')
ax.axhline(0.281,color='#9E9E9E',linewidth=1.5,linestyle='--',label='v17目標')
ax.axhline(0.206,color=COLS['v22'],linewidth=1,linestyle=':',label='v22水準')
ax.set_xlabel('attention_gini'); ax.set_ylabel('comp_sel')
ax.set_title('Fig F: gini vs comp_sel (Step9)'); ax.legend(fontsize=8); ax.grid(True,alpha=0.3)

# ── Row2: 発火パターンヒートマップ ─────────────────────────────
for col,(k_val,label) in enumerate([(0.0,'v24 K=0(物理発火)'),(best_k,f'v24 K={best_k}(コスト付き)')]):
    ax=fig.add_subplot(gs[2,col])
    ag=agents6[k_val]
    if ag and ag.n_fire[0]>0 and ag.n_fire[1]>0:
        rates=np.array([ag.fire_sum[k]/(ag.n_fire[k]+1e-8) for k in range(2)])
        idx=np.argsort(ag.pos_x)
        im=ax.imshow(rates[:,idx],aspect='auto',cmap='hot',vmin=0)
        plt.colorbar(im,ax=ax,fraction=0.046)
        ax.set_yticks([0,1]); ax.set_yticklabels(['mine','pred'])
        ax.set_xlabel('ニューロン (pos_x ソート)')
        ax.set_title(f'Fig G{col+1}: 発火率 [{label}]\n(rfr_mean={ag.mean_fire_rate():.3f})')

# ── Row2 col2-3: サマリー ──────────────────────────────────────
ax=fig.add_subplot(gs[2,2:])
ax.axis('off')
q1s='YES ✓' if q1_fire_ok else 'NO ✗'
q2s='YES ✓' if q2_gini_drop else 'NO ✗'
q3s='YES ✓' if q3_corr_ok else 'NO ✗'
q4s='YES ✓' if q4_gini_ok else 'NO ✗'
q5s='YES ✓' if q5_cs_beats_v22 else ('PARTIAL ✓' if q5_cs_beats_v20 else 'NO ✗')
lines=[
    "Q1: 複数ニューロンが発火(rfr>0.02)?",
    f"   {q1s}  (v23={0.005:.3f} → v24={final_fr:.3f})",
    "",
    "Q2: giniが下がったか(v23=0.993)?",
    f"   {q2s}  (v24 K=0: {res6[0.0]['gini']:.3f})",
    "",
    "Q3: corr維持(>0.5)?",
    f"   {q3s}  (v24 K=0逐次: {res5[0.0]['corr']:.3f})",
    "",
    "Q4: giniが目標帯(0.4-0.8)に入ったか?",
    f"   {q4s}  (最良K={best_gini_k}: gini={res34[best_gini_k]['gini']:.3f})",
    "",
    "Q5: cs>v22(0.206)?",
    f"   {q5s}  (v24 K={best_k}: {res6[best_k]['cs']:.3f})",
    "",
    f"v24の特徴: rfr_mean={res6[0.0]['fr']:.3f} (v23の{res6[0.0]['fr']/0.005:.0f}倍)",
    f"物理発火で複数ニューロン同時発火を実現",
]
for i,line in enumerate(lines):
    color='green' if 'YES' in line else ('red' if 'NO' in line else 'black')
    ax.text(0.02,0.98-i*0.065,line,transform=ax.transAxes,
            fontsize=9.5,family='monospace',va='top',color=color)
ax.set_title("Summary")

plt.savefig('results_v24.png',dpi=120,bbox_inches='tight')
print("  -> results_v24.png saved")


# ═══════════════════════════════════════════════════════════════════
# レポート
# ═══════════════════════════════════════════════════════════════════
elapsed=time.time()-t_total
q1s_r='YES ✓' if q1_fire_ok else 'NO ✗'
q2s_r='YES ✓' if q2_gini_drop else 'NO ✗'
q3s_r='YES ✓' if q3_corr_ok else 'NO ✗'
q4s_r='YES ✓' if q4_gini_ok else 'NO ✗'
q5s_r='YES ✓' if q5_cs_beats_v22 else ('PARTIAL' if q5_cs_beats_v20 else 'NO ✗')

cmp_md=''.join(
    f"| {n:26s} | {g:.3f} | {cs:.3f} | {c:.3f} | {f:.2f} | {rfr} |\n"
    for n,g,cs,c,f,rfr in comp_rows)

k_md=''.join(
    f"| {k} | {res34[k]['gini']:.3f} | {res34[k]['cs']:.3f} | {res34[k]['fr']:.3f} |\n"
    for k in k_vals)

scale_md=''.join(
    f"| {nt}T | {res7[nt]['fit']:.2f} | {v22_fit[nt]:.2f} | {v18_fit[nt]:.2f} |\n"
    for nt in task_counts)

if q1_fire_ok and q2_gini_drop:
    theory_str=(
        f"「h/h.max()（winner-take-all: 層C）を\n"
        f" 絶対閾値発火＋恒常性可塑性（層A）に置き換えることで\n"
        f" 複数ニューロンが同時に発火するようになった\n"
        f" （rfr_mean: 0.005→{final_fr:.3f}、約{final_fr/0.005:.0f}倍の発火率）。\n"
        f" これにより gini が 0.993→{res6[0.0]['gini']:.3f} に低下した。\n"
        f" 恒常性可塑性（Turrigiano 2008）という実証された物理機構を\n"
        f" 適用することで、winner-take-all という実装の便宜を\n"
        f" 物理法則に置き換えた成果。」")
elif q1_fire_ok:
    theory_str=(
        f"「複数発火は実現（rfr_mean: 0.005→{final_fr:.3f}）。\n"
        f" ただしginiの大幅な低下は{'確認された' if q2_gini_drop else '未確認'}。\n"
        f" 恒常性可塑性により発火分布は広がったが、\n"
        f" 注意重みの分布（gini）への影響は{'限定的だった' if not q2_gini_drop else '有意だった'}。」")
else:
    theory_str=(
        f"「絶対閾値発火への変更後、rfr_mean={final_fr:.3f}。\n"
        f" 複数発火の実現には追加の調整が必要な可能性がある。\n"
        f" V_THRESH_INIT={V_THRESH_INIT}、TARGET_RATE={TARGET_RATE}の再調整を推奨。」")

report=f"""# 物理的発火判定実験 v24 報告書
「winner-take-all（h/h.max()）を 絶対閾値発火 + 恒常性可塑性 に置き換える」

## 核心の二文

「rfr_mean: v23={0.005:.3f} → v24={final_fr:.3f}（{final_fr/0.005:.0f}倍）。
 gini: v23=0.993 → v24(K=0)={res6[0.0]['gini']:.3f}。
 Q1(複数発火): {q1s_r}。Q2(gini低下): {q2s_r}。」

「逐次corr={res5[0.0]['corr']:.3f}（v13=0.974比較）。
 並列cs: v24(K={best_k})={res6[best_k]['cs']:.3f}（v22=0.206比）。
 Q3(corr維持): {q3s_r}。Q5(cs>v22): {q5s_r}。」

## 1. 最終比較表

| 条件 | gini | cs | corr | fit | rfr_mean |
|------|------|----|------|-----|----------|
{cmp_md}
## 2. 各問への回答

Q1 複数ニューロン発火(rfr>0.02): {q1s_r}  (rfr={final_fr:.3f})
Q2 gini低下(v23=0.993): {q2s_r}  (v24 K=0={res6[0.0]['gini']:.3f})
Q3 corr維持(>0.5): {q3s_r}  (v24逐次K=0: {res5[0.0]['corr']:.3f})
Q4 gini目標帯(0.4-0.8): {q4s_r}  (最良K={best_gini_k}: {res34[best_gini_k]['gini']:.3f})
Q5 cs>v22(0.206): {q5s_r}  (v24 K={best_k}: {res6[best_k]['cs']:.3f})

## 3. K スイープ（物理発火+連続コスト）

| K | gini | comp_sel | fire_rate |
|---|------|----------|-----------|
{k_md}
## 4. タスク数スケーリング

| タスク数 | v24 fit | v22 fit | v18 fit |
|---------|---------|---------|---------|
{scale_md}
## 5. 理論的解釈

{theory_str}

実験完了: elapsed={elapsed:.0f}s
"""
with open('report_v24.md','w',encoding='utf-8') as f:
    f.write(report)
print("  -> report_v24.md saved")
print(f"\n実験完了: elapsed={elapsed:.0f}s")
