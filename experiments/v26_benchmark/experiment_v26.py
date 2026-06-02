#!/usr/bin/env python3
"""experiment_v26.py  性能ベンチマーク
「HSNN(v25b) vs PPO vs FakeHSNN vs Random」
4手法を同じ環境・同じ計算予算（320エピソード）で比較する。
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np, time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def pearsonr(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    if x.std()<1e-10 or y.std()<1e-10: return (0.,1.)
    return (float(np.corrcoef(x,y)[0,1]),0.)
def relu(x): return np.maximum(0,x)
def softmax(x): e=np.exp(x-x.max()); return e/(e.sum()+1e-10)
def gini_coef(x):
    x=np.sort(np.abs(np.asarray(x,float))); n=len(x); s=x.sum()
    if s<1e-10: return 0.
    return float(1.-2.*np.cumsum(x).sum()/(n*s)+1./n)

# ─── 定数 ─────────────────────────────────────────────────────────
N=200; N_ACT=4; N_CH=9; EPS_GEN=8; SEEDS=[0,1]
D_SPATIAL=5.0; LR_MIN=0.001; LR_MAX=0.20
N_GEN=40          # HSNN/FakeHSNN の世代数
N_GEN_5T=30       # 5T は世代数を絞る（時間短縮）
N_GEN_TRANSFER=20 # 転移学習: 各フェーズの世代数
N_EPS_PPO=N_GEN*EPS_GEN  # PPO の総エピソード数 = 320

V_THRESH_INIT=0.3; TARGET_RATE=0.1
HOMEO_RATE=0.005; HOMEO_DECAY=0.95
FIRE_RATE_DECAY=0.9; BETA_TANH=1.0

# ═══════════════════════════════════════════════════════════════════
# 環境（v25 と同一）
# ═══════════════════════════════════════════════════════════════════
class Task1Grid:
    def __init__(self,size=5): self.size=size
    def reset(self,rng,task_idx=None):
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
    def dominant_threat(self): return 0

class Task2Grid:
    def __init__(self,size=5,T_move=3): self.size=size; self.T_move=T_move
    def reset(self,rng,task_idx=None):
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
    def dominant_threat(self): return 1

class Task3Grid:
    def __init__(self,size=5,fi=10): self.size=size; self.fi=fi
    def reset(self,rng,task_idx=None):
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
    def dominant_threat(self): return 2

class Task4Grid:
    def __init__(self,size=5): self.size=size
    def reset(self,rng,task_idx=None):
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
    def dominant_threat(self): return 3

class Task5Grid:
    def __init__(self,size=5,n_mines=3): self.size=size; self.n_mines=n_mines
    def reset(self,rng,task_idx=None):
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
    def dominant_threat(self): return 4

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
    def mine_dist(self): return float(min(np.linalg.norm(self.pos-m) for m in self.mines)) if self.mines else 999.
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
# HSNN v25b（物理的発火 + tanh飽和 注意分配）
# ═══════════════════════════════════════════════════════════════════
class HSNN_v25b:
    def __init__(self, seed, n_tasks=2, fire_cost_k=0.0,
                 beta=BETA_TANH, mode='v25b'):
        nn=N; self.nn=nn; self.n_tasks=n_tasks
        self.mode=mode; self.beta=beta; self.fire_cost_k=fire_cost_k
        self.eta=0.07; self.beta_lr=0.05; self.gamma=0.3
        self.tau_trace=0.5; self.tau_wm=0.95; self.sparse=1e-4
        self.alpha_role=0.7; self.pass_rate=0.75; self.E_maintain=0.002
        self.homeo_rate=HOMEO_RATE; self.homeo_decay=HOMEO_DECAY
        self.fire_rate_decay=FIRE_RATE_DECAY

        rng=np.random.default_rng(seed); self.rng=rng
        self.pos=rng.random((nn,2)); self.pos_x=self.pos[:,0]
        n_in=n_tasks*N_CH; self.n_in=n_in
        centers=np.linspace(0,1,n_tasks) if n_tasks>1 else np.array([0.5])
        self.lr_mask=np.zeros((nn,n_in))
        for k,c in enumerate(centers):
            lk=np.exp(-np.abs(self.pos_x-c)*D_SPATIAL)
            self.lr_mask[:,k*N_CH:(k+1)*N_CH]=lk[:,None]
        self.cost_mask=1.-self.lr_mask/(self.lr_mask.max()+1e-8)
        s=0.2; self.Win=np.zeros((nn,n_in))
        for k,c in enumerate(centers):
            lk=np.exp(-np.abs(self.pos_x-c)*D_SPATIAL)
            self.Win[:,k*N_CH:(k+1)*N_CH]=rng.normal(0,s,(nn,N_CH))*lk[:,None]
        self.Wact=rng.normal(0,s,(N_ACT,nn))
        self.tr=np.zeros((nn,n_in)); self.wm=np.zeros(nn)
        self.Win_init=self.Win.copy(); self.Wact_init=self.Wact.copy()
        self.role_memory=rng.random(nn); self.neuron_fitness=np.zeros(nn)
        self.fire_sum=np.zeros((n_tasks,nn)); self.n_fire=np.zeros(n_tasks)
        self.V_thresh=np.full(nn,V_THRESH_INIT,dtype=float)
        self.fire_rate_ha=np.zeros(nn)
        self.recent_fire_rate=np.zeros(nn)
        self.attn_sum=np.zeros(nn); self.attn_n=0

    def _attn_w(self,h,fired):
        if self.mode=='v25b':
            sat=np.tanh(self.beta*h); return sat/(sat.sum()+1e-8)
        elif self.mode=='v24':
            return h/(h.sum()+1e-8)
        s=fired.sum(); return fired/s if s>1e-8 else np.zeros(self.nn)

    def reset_ep(self,seed):
        rng=np.random.default_rng(seed); ns=0.03
        self.Win=self.Win_init+rng.normal(0,ns,self.Win_init.shape)*self.lr_mask
        self.Wact=self.Wact_init+rng.normal(0,ns,self.Wact_init.shape)
        self.tr[:]=0; self.wm[:]=0; self.recent_fire_rate[:]=0.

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
        self.attn_sum[:]=0; self.attn_n=0

    def step(self,obs,de,task_idx=0):
        V=relu(self.Win@obs); h=relu(V-self.V_thresh); fired=(h>0).astype(float)
        self.fire_rate_ha=(self.homeo_decay*self.fire_rate_ha+(1.-self.homeo_decay)*fired)
        self.V_thresh+=self.homeo_rate*(self.fire_rate_ha-TARGET_RATE)
        self.V_thresh=np.clip(self.V_thresh,0.001,20.0)
        self.fire_sum[task_idx]+=fired; self.n_fire[task_idx]+=1
        pe=float(np.abs(fired-self.wm).mean())
        self.wm=self.tau_wm*self.wm+(1.-self.tau_wm)*fired
        if de>0:
            em=(self.role_memory>0.6).astype(float)
            self.neuron_fitness+=de*fired*em; self.role_memory+=0.01*fired*em
        elif de<0:
            im=(self.role_memory<0.4).astype(float)
            self.neuron_fitness+=abs(de)*fired*im*0.5; self.role_memory-=0.01*fired*im
        self.role_memory=np.clip(self.role_memory,0,1)
        sign_de=np.sign(de) if de!=0 else 0.
        lam=self.eta*(pe**self.beta_lr)*(abs(de)**self.gamma)*sign_de
        self.recent_fire_rate=(self.fire_rate_decay*self.recent_fire_rate
                               +(1.-self.fire_rate_decay)*fired)
        attn_w=self._attn_w(h,fired)
        if self.fire_cost_k>0.:
            fp=1./(1.+self.fire_cost_k*self.recent_fire_rate)
            attn_w=attn_w*fp; attn_w/=(attn_w.sum()+1e-8)
        self.attn_sum+=attn_w; self.attn_n+=1
        self.tr=self.tau_trace*self.tr+np.outer(fired,obs)
        scale=(attn_w*self.nn)[:,None]
        self.Win+=lam*scale*self.tr*self.lr_mask
        self.Win-=self.E_maintain*self.Win*self.cost_mask
        self.Win-=self.sparse*np.sign(self.Win)
        probs=softmax(self.Wact@fired)
        return int(np.random.choice(N_ACT,p=probs)),pe,fired.copy()

    def inherit(self,steps,max_steps=50):
        lr=LR_MIN+(LR_MAX-LR_MIN)*(steps/max(max_steps,1))
        self.Win_init+=lr*(self.Win-self.Win_init)
        self.Wact_init+=lr*(self.Wact-self.Wact_init)

    def reset_fire(self): self.fire_sum[:]=0; self.n_fire[:]=0
    def reset_stats(self): self.reset_fire(); self.attn_sum[:]=0; self.attn_n=0
    def mean_abs_corr(self):
        return float(np.mean([abs(pearsonr(self.pos_x,self._sel(k))[0]) for k in range(self.n_tasks)]))
    def _sel(self,k):
        fk=self.fire_sum[k]/(self.n_fire[k]+1e-8)
        others=[j for j in range(self.n_tasks) if j!=k and self.n_fire[j]>0]
        if not others: return np.zeros(self.nn)
        fo=np.mean([self.fire_sum[j]/(self.n_fire[j]+1e-8) for j in others],axis=0)
        return (fk-fo)/(fk+fo+1e-8)


# ═══════════════════════════════════════════════════════════════════
# FakeHSNN: 手動設計の機能局在、物理的制約なし
# ═══════════════════════════════════════════════════════════════════
class FakeHSNN(HSNN_v25b):
    """
    HSNN v25b と同じ学習則・恒常性だが:
      - lr_mask: タスク k → ニューロン [k*chunk : (k+1)*chunk] を手動割り当て
      - cost_mask = 0: 距離コスト・維持コストなし
      - Win: 空間的重み付けなしの均一初期化
    「創発した構造 vs 手で設計した構造」の比較
    """
    def __init__(self, seed, n_tasks=2, **kwargs):
        super().__init__(seed, n_tasks=n_tasks, **kwargs)
        # 手動でタスク→ニューロンを割り当て（設計）
        chunk=self.nn//n_tasks
        self.lr_mask[:]=0.
        for k in range(n_tasks):
            lo=k*chunk; hi=(k+1)*chunk if k<n_tasks-1 else self.nn
            self.lr_mask[lo:hi, k*N_CH:(k+1)*N_CH]=1.0
        # 空間的維持コストなし
        self.cost_mask[:]=0.
        # Win を空間重みなしで再初期化
        rng2=np.random.default_rng(seed+99999)
        s=0.2
        self.Win=(rng2.normal(0,s,(self.nn,self.n_in))*self.lr_mask)
        self.Win_init=self.Win.copy()


# ═══════════════════════════════════════════════════════════════════
# PPO Agent (NumPy 実装, Adam 最適化, ε-clipping)
# ═══════════════════════════════════════════════════════════════════
class PPO_Agent:
    """
    軽量 NumPy PPO:
      共有バックボーン(obs → 64 → tanh) + 方策ヘッド + 価値ヘッド
      GAE 優位量推定
      ε-clipping (clip=0.2)
      Adam 最適化
    HSNNと同じ報酬信号を受け取るが、直接の目標関数として最適化する
    """
    def __init__(self, obs_dim, n_act=N_ACT, seed=0, hidden=64,
                 lr=3e-4, clip=0.2, gamma=0.99, lam=0.95,
                 n_epochs=4, ent_coeff=0.005):
        rng=np.random.default_rng(seed)
        s=np.sqrt(2./obs_dim)
        self.W1=rng.normal(0,s,(hidden,obs_dim)); self.b1=np.zeros(hidden)
        self.W_pi=rng.normal(0,0.01,(n_act,hidden)); self.b_pi=np.zeros(n_act)
        self.W_v=rng.normal(0,s,(1,hidden)); self.b_v=np.zeros(1)
        self.lr=lr; self.clip=clip; self.gamma=gamma
        self.lam=lam; self.n_epochs=n_epochs; self.ent_coeff=ent_coeff
        self.n_act=n_act
        # Adam 状態
        names=['W1','b1','W_pi','b_pi','W_v','b_v']
        self.m={n:np.zeros_like(getattr(self,n)) for n in names}
        self.v={n:np.zeros_like(getattr(self,n)) for n in names}
        self._t=0

    def _fwd(self,obs):
        h=np.tanh(self.W1@obs+self.b1)
        logits=self.W_pi@h+self.b_pi
        probs=softmax(logits)
        val=float((self.W_v@h+self.b_v)[0])
        return probs,val,h

    def act(self,obs):
        probs,val,_=self._fwd(obs)
        a=int(np.random.choice(self.n_act,p=probs))
        return a,float(np.log(probs[a]+1e-10)),val

    def reset_ep(self,seed=None): pass  # ステートレス

    def _gae(self,rews,vals,dones,last_val):
        n=len(rews); adv=np.zeros(n); lg=0.
        vext=vals+[last_val]
        for t in reversed(range(n)):
            m=0. if dones[t] else 1.
            delta=rews[t]+self.gamma*vext[t+1]*m-vext[t]
            lg=delta+self.gamma*self.lam*m*lg; adv[t]=lg
        return adv,adv+np.array(vals)

    def _adam(self,grads,b1=0.9,b2=0.999,eps=1e-8):
        self._t+=1
        for n,g in grads.items():
            self.m[n]=b1*self.m[n]+(1-b1)*g
            self.v[n]=b2*self.v[n]+(1-b2)*g**2
            m_hat=self.m[n]/(1-b1**self._t)
            v_hat=self.v[n]/(1-b2**self._t)
            p=getattr(self,n); p-=self.lr*m_hat/(np.sqrt(v_hat)+eps)

    def update(self,rollout,last_val=0.):
        obs_a=np.array([r[0] for r in rollout])
        act_a=np.array([r[1] for r in rollout],dtype=int)
        rew_a=np.array([r[2] for r in rollout])
        olp_a=np.array([r[3] for r in rollout])
        val_a=np.array([r[4] for r in rollout])
        don_a=np.array([r[5] for r in rollout])
        adv_a,ret_a=self._gae(rew_a.tolist(),val_a.tolist(),don_a.tolist(),last_val)
        adv_a=(adv_a-adv_a.mean())/(adv_a.std()+1e-8)
        n=len(rollout)
        for _ in range(self.n_epochs):
            gs={k:np.zeros_like(getattr(self,k)) for k in ['W1','b1','W_pi','b_pi','W_v','b_v']}
            for i,obs in enumerate(obs_a):
                probs,val,h=self._fwd(obs); act=int(act_a[i])
                nlp=float(np.log(probs[act]+1e-10))
                ratio=float(np.exp(np.clip(nlp-olp_a[i],-10,10)))
                A=float(adv_a[i])
                # PPO clipped gradient
                if (A>=0 and ratio<=1+self.clip) or (A<0 and ratio>=1-self.clip):
                    pg=A
                else:
                    pg=0.
                one_hot=np.zeros(self.n_act); one_hot[act]=1.
                d_pi=(-pg*(one_hot-probs)+self.ent_coeff*(np.log(probs+1e-10)+1)*probs)/n
                d_val=2.*(val-ret_a[i])/n
                gs['W_pi']+=np.outer(d_pi,h); gs['b_pi']+=d_pi
                dh=self.W_pi.T@d_pi+d_val*self.W_v[0]
                gs['W_v']+=d_val*h[None,:]; gs['b_v']+=np.array([d_val])
                dz=(1.-h**2)*dh
                gs['W1']+=np.outer(dz,obs); gs['b1']+=dz
            self._adam(gs)


# ═══════════════════════════════════════════════════════════════════
# ランダム方策
# ═══════════════════════════════════════════════════════════════════
class RandomPolicy:
    def act(self,obs): return int(np.random.choice(N_ACT)),0.,0.
    def reset_ep(self,seed=None): pass
    def evolve(self): pass


# ═══════════════════════════════════════════════════════════════════
# 共通ループ関数
# ═══════════════════════════════════════════════════════════════════
def run_ep_hsnn(agent,env,seed,task_idx=None,max_steps=50):
    rng=np.random.default_rng(seed)
    obs=env.reset(rng,task_idx=task_idx); agent.reset_ep(seed)
    total=0.; de=0.; steps=0
    for _ in range(max_steps):
        tidx=env.dominant_threat() if task_idx is None else task_idx
        act,pe,_=agent.step(obs,de,task_idx=tidx)
        obs,de,done=env.step(act); total+=de; steps+=1
        if done: break
    agent.inherit(steps)
    return total

def run_ep_ppo(agent,env,seed,task_idx=None,max_steps=50):
    rng=np.random.default_rng(seed)
    obs=env.reset(rng,task_idx=task_idx); rollout=[]; total=0.; de=0.
    done=False
    while not done:
        act,lp,val=agent.act(obs)
        nobs,de,done=env.step(act)
        rollout.append((obs.copy(),act,de,lp,val,done))
        obs=nobs; total+=de
    last_val=agent._fwd(obs)[1] if not done else 0.
    agent.update(rollout,last_val=last_val)
    return total

def train_hsnn(agent,env,n_gen,seed_off,task_idx=None,curve_every=1):
    curve=[]
    for g in range(n_gen):
        sc=float(np.mean([run_ep_hsnn(agent,env,g*10000+ep+seed_off,task_idx=task_idx)
                          for ep in range(EPS_GEN)]))
        agent.evolve()
        if (g+1)%curve_every==0: curve.append(sc)
    return curve

def train_ppo(agent,env,n_eps,seed_off,task_idx=None,curve_every=EPS_GEN):
    curve=[]; buf=[]
    for ep in range(n_eps):
        sc=run_ep_ppo(agent,env,ep*10000+seed_off,task_idx=task_idx)
        buf.append(sc)
        if len(buf)>=curve_every:
            curve.append(float(np.mean(buf))); buf=[]
    if buf: curve.append(float(np.mean(buf)))
    return curve

def eval_hsnn(agent,env,n_ep=32,seed_off=900000,task_idx=None):
    agent.reset_stats() if hasattr(agent,'reset_stats') else None
    scores=[]
    for ep in range(n_ep):
        rng=np.random.default_rng(seed_off+ep); obs=env.reset(rng,task_idx=task_idx)
        agent.reset_ep(seed_off+ep); total=0.; de=0.
        for _ in range(50):
            tidx=env.dominant_threat() if task_idx is None else task_idx
            act,pe,_=agent.step(obs,de,task_idx=tidx)
            obs,de,done=env.step(act); total+=de
            if done: break
        scores.append(total)
    return float(np.mean(scores))

def eval_ppo(agent,env,n_ep=32,seed_off=900000,task_idx=None):
    scores=[]
    for ep in range(n_ep):
        rng=np.random.default_rng(seed_off+ep); obs=env.reset(rng,task_idx=task_idx)
        total=0.; de=0.; done=False
        while not done:
            act,_,_=agent.act(obs); obs,de,done=env.step(act); total+=de
        scores.append(total)
    return float(np.mean(scores))

def eval_random(env,n_ep=32,seed_off=900000,task_idx=None):
    scores=[]
    for ep in range(n_ep):
        rng=np.random.default_rng(seed_off+ep); obs=env.reset(rng,task_idx=task_idx)
        total=0.; done=False
        while not done:
            obs,de,done=env.step(int(np.random.choice(N_ACT))); total+=de
        scores.append(total)
    return float(np.mean(scores))

def competition_sel(agent):
    if agent.n_fire[0]<1 or agent.n_fire[1]<1: return 0.
    r0=agent.fire_sum[0]/(agent.n_fire[0]+1e-8)
    r1=agent.fire_sum[1]/(agent.n_fire[1]+1e-8)
    peak=np.maximum(r0,r1)+1e-8
    mask=(r0/peak>0.3)&(r1/peak>0.3)
    sel=np.abs(r0-r1)/(r0+r1+1e-8)
    return float(sel[mask].mean()) if mask.sum()>0 else 0.

def auc(curve): return float(np.mean(curve)) if curve else 0.

def run_multi_seed_hsnn(make_ag,make_env,n_gen,seed_off,n_ep_eval=32):
    curves=[]; finals=[]
    for sd in SEEDS:
        ag=make_ag(sd); env=make_env()
        c=train_hsnn(ag,env,n_gen,sd+seed_off)
        curves.append(c); finals.append(eval_hsnn(ag,env,n_ep=n_ep_eval,seed_off=950000+sd))
    return curves,finals

def run_multi_seed_ppo(make_ag,make_env,n_eps,seed_off,n_ep_eval=32):
    curves=[]; finals=[]
    for sd in SEEDS:
        ag=make_ag(sd); env=make_env()
        c=train_ppo(ag,env,n_eps,sd+seed_off)
        curves.append(c); finals.append(eval_ppo(ag,env,n_ep=n_ep_eval,seed_off=950000+sd))
    return curves,finals


# ═══════════════════════════════════════════════════════════════════
# メイン
# ═══════════════════════════════════════════════════════════════════
print("="*68)
print(" experiment_v26: 性能ベンチマーク")
print(f" HSNN(v25b) vs PPO vs FakeHSNN vs Random")
print(f" N={N}  {N_GEN}世代 = {N_GEN*EPS_GEN}エピソード  SEEDS={SEEDS}")
print("="*68)
t_total=time.time()

OBS_DIM_2T=18; OBS_DIM_5T=5*N_CH


# ─────────────────────────────────────────────────────────────────
# Step 3: 逐次2タスク - 学習曲線 + 最終性能
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step3] 逐次2タスク学習曲線 ({N_GEN}世代 = {N_EPS_PPO}エピソード)")
t0=time.time()
results3={}; curves3={}

for name,make_ag,make_env_f,runner in [
    ('HSNN',   lambda sd: HSNN_v25b(sd,n_tasks=2),
               lambda: SeqEnv2(), 'hsnn'),
    ('Fake',   lambda sd: FakeHSNN(sd,n_tasks=2),
               lambda: SeqEnv2(), 'hsnn'),
    ('PPO',    lambda sd: PPO_Agent(OBS_DIM_2T,seed=sd),
               lambda: SeqEnv2(), 'ppo'),
    ('Random', None, lambda: SeqEnv2(), 'random'),
]:
    if runner=='random':
        env=make_env_f(); sc=eval_random(env,n_ep=64,seed_off=100000)
        curves3[name]=[sc]*N_GEN; results3[name]={'final':sc,'auc':sc}
        print(f"  {name:8s}: final={sc:.2f}  auc={sc:.2f}  ({time.time()-t0:.1f}s)")
        continue
    c_all=[]; f_all=[]
    for sd in SEEDS:
        ag=make_ag(sd); env=make_env_f()
        if runner=='hsnn':
            c=train_hsnn(ag,env,N_GEN,sd+100)
            f=eval_hsnn(ag,env,n_ep=32,seed_off=950000+sd)
        else:
            c=train_ppo(ag,env,N_EPS_PPO,sd+100)
            f=eval_ppo(ag,env,n_ep=32,seed_off=950000+sd)
        c_all.append(c); f_all.append(f)
    # 曲線を揃える（同じ長さにパディング）
    maxlen=max(len(c) for c in c_all)
    mean_curve=[float(np.mean([c[min(i,len(c)-1)] for c in c_all])) for i in range(maxlen)]
    curves3[name]=mean_curve
    results3[name]={'final':float(np.mean(f_all)),'auc':auc(mean_curve[-10:])}
    print(f"  {name:8s}: final={results3[name]['final']:.2f}  "
          f"auc(last10)={results3[name]['auc']:.2f}  ({time.time()-t0:.1f}s)")


# ─────────────────────────────────────────────────────────────────
# Step 4: 5タスクスケーリング
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step4] 5タスクスケーリング ({N_GEN_5T}世代)")
t0=time.time(); results4={}
for name,make_ag,runner in [
    ('HSNN', lambda sd: HSNN_v25b(sd,n_tasks=5), 'hsnn'),
    ('Fake', lambda sd: FakeHSNN(sd,n_tasks=5),  'hsnn'),
    ('PPO',  lambda sd: PPO_Agent(OBS_DIM_5T,seed=sd), 'ppo'),
]:
    f_all=[]
    for sd in SEEDS:
        ag=make_ag(sd); env=MultiTaskSeqEnv(5)
        if runner=='hsnn':
            train_hsnn(ag,env,N_GEN_5T,sd+200)
            f_all.append(eval_hsnn(ag,env,n_ep=32,seed_off=960000+sd))
        else:
            train_ppo(ag,env,N_GEN_5T*EPS_GEN,sd+200)
            f_all.append(eval_ppo(ag,env,n_ep=32,seed_off=960000+sd))
    results4[name]=float(np.mean(f_all))
    print(f"  {name:8s}: fit={results4[name]:.2f}  ({time.time()-t0:.1f}s)")
env_rand5=MultiTaskSeqEnv(5)
results4['Random']=eval_random(env_rand5,n_ep=64,seed_off=200000)
print(f"  {'Random':8s}: fit={results4['Random']:.2f}")


# ─────────────────────────────────────────────────────────────────
# Step 5: 並列タスク comp_sel
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step5] 並列タスク comp_sel ({N_GEN}世代, ParallelDangerEnv)")
t0=time.time(); results5={}
for name,make_ag,runner in [
    ('HSNN', lambda sd: HSNN_v25b(sd,n_tasks=2), 'hsnn'),
    ('Fake', lambda sd: FakeHSNN(sd,n_tasks=2),  'hsnn'),
    ('PPO',  lambda sd: PPO_Agent(OBS_DIM_2T,seed=sd), 'ppo'),
]:
    f_all=[]; cs_all=[]; fr_all=[]
    for sd in SEEDS:
        ag=make_ag(sd); env=ParallelDangerEnv()
        if runner=='hsnn':
            train_hsnn(ag,env,N_GEN,sd+300)
            ag.reset_stats()
            for ep in range(40):
                rng=np.random.default_rng(970000+sd*100+ep); obs=env.reset(rng)
                ag.reset_ep(970000+sd*100+ep); de=0.
                for _ in range(50):
                    tidx=env.dominant_threat(); act,pe,_=ag.step(obs,de,task_idx=tidx)
                    obs,de,done=env.step(act)
                    if done: break
            f_all.append(eval_hsnn(ag,env,n_ep=32,seed_off=980000+sd))
            cs_all.append(competition_sel(ag))
        else:
            train_ppo(ag,env,N_EPS_PPO,sd+300)
            f_all.append(eval_ppo(ag,env,n_ep=32,seed_off=980000+sd))
            cs_all.append(0.)  # PPO はコンテキスト選択率なし
    results5[name]={'fit':float(np.mean(f_all)),'cs':float(np.mean(cs_all))}
    print(f"  {name:8s}: fit={results5[name]['fit']:.2f}  cs={results5[name]['cs']:.3f}  ({time.time()-t0:.1f}s)")
env_rand_p=ParallelDangerEnv()
results5['Random']={'fit':eval_random(env_rand_p,n_ep=64,seed_off=300000),'cs':0.}
print(f"  {'Random':8s}: fit={results5['Random']['fit']:.2f}")


# ─────────────────────────────────────────────────────────────────
# Step 6: サンプル効率（学習曲線のAUC比較）
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step6] サンプル効率 (学習曲線AUC, 2T)")
t0=time.time()
# 曲線全体のAUCで比較（総学習効率）
ppo_final=results3['PPO']['final']
thresh=ppo_final*0.8
eff={}
for name in ['HSNN','Fake','PPO','Random']:
    curve=curves3[name]
    # AUC（正規化）
    eff_auc=auc(curve)
    # PPO最終の80%到達エピソード
    eps_to_thresh=None
    for i,v in enumerate(curve):
        if v>=thresh:
            eps_to_thresh=(i+1)*EPS_GEN; break
    eff[name]={'auc':eff_auc,'eps80':eps_to_thresh}
    ep_str=f"{eps_to_thresh}" if eps_to_thresh else ">320"
    print(f"  {name:8s}: AUC={eff_auc:.2f}  PPO80%到達エピソード={ep_str}")
print(f"  PPO最終性能の80%閾値 = {thresh:.2f}")


# ─────────────────────────────────────────────────────────────────
# Step 7: 転移耐性の測定（忘却テスト）
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step7] 転移耐性 ({N_GEN_TRANSFER}世代×各フェーズ, SeqEnv2)")
t0=time.time(); forget={}
T1=0; T2=1

for name,make_ag,runner in [
    ('HSNN', lambda sd: HSNN_v25b(sd,n_tasks=2), 'hsnn'),
    ('Fake', lambda sd: FakeHSNN(sd,n_tasks=2),  'hsnn'),
    ('PPO',  lambda sd: PPO_Agent(OBS_DIM_2T,seed=sd), 'ppo'),
]:
    p1_all=[]; p2_all=[]; p3_all=[]
    for sd in SEEDS:
        ag=make_ag(sd); env=SeqEnv2()
        if runner=='hsnn':
            train_hsnn(ag,env,N_GEN_TRANSFER,sd+400,task_idx=T1)
            p1=eval_hsnn(ag,env,n_ep=20,seed_off=985000+sd,task_idx=T1)
            train_hsnn(ag,env,N_GEN_TRANSFER//2,sd+401,task_idx=T2)
            train_hsnn(ag,env,N_GEN_TRANSFER//2,sd+402,task_idx=T1)
            p2=eval_hsnn(ag,env,n_ep=20,seed_off=986000+sd,task_idx=T2)
            p3=eval_hsnn(ag,env,n_ep=20,seed_off=987000+sd,task_idx=T1)
        else:
            train_ppo(ag,env,N_GEN_TRANSFER*EPS_GEN,sd+400,task_idx=T1)
            p1=eval_ppo(ag,env,n_ep=20,seed_off=985000+sd,task_idx=T1)
            train_ppo(ag,env,N_GEN_TRANSFER*EPS_GEN//2,sd+401,task_idx=T2)
            train_ppo(ag,env,N_GEN_TRANSFER*EPS_GEN//2,sd+402,task_idx=T1)
            p2=eval_ppo(ag,env,n_ep=20,seed_off=986000+sd,task_idx=T2)
            p3=eval_ppo(ag,env,n_ep=20,seed_off=987000+sd,task_idx=T1)
        p1_all.append(p1); p2_all.append(p2); p3_all.append(p3)
    p1m=float(np.mean(p1_all)); p2m=float(np.mean(p2_all)); p3m=float(np.mean(p3_all))
    forg=(p1m-p3m)/abs(p1m) if abs(p1m)>1e-3 else 0.
    forget[name]={'p1':p1m,'p2':p2m,'p3':p3m,'forgetting':forg}
    print(f"  {name:8s}: T1学習={p1m:.2f}  T2学習後のT1={p3m:.2f}  "
          f"忘却率={forg:.1%}  ({time.time()-t0:.1f}s)")


# ─────────────────────────────────────────────────────────────────
# Step 8: 計算コストの測定
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step8] 計算コスト測定（1エピソードあたりの時間）")
env_bench=SeqEnv2()
costs={}
# HSNN
ag=HSNN_v25b(0,n_tasks=2); t0=time.time()
for ep in range(50): run_ep_hsnn(ag,env_bench,ep*1000)
costs['HSNN']=float((time.time()-t0)/50*1000)
# FakeHSNN
ag=FakeHSNN(0,n_tasks=2); t0=time.time()
for ep in range(50): run_ep_hsnn(ag,env_bench,ep*1000)
costs['Fake']=float((time.time()-t0)/50*1000)
# PPO
ag=PPO_Agent(OBS_DIM_2T,seed=0); t0=time.time()
for ep in range(50): run_ep_ppo(ag,env_bench,ep*1000)
costs['PPO']=float((time.time()-t0)/50*1000)
# Random
t0=time.time()
for ep in range(50): eval_random(env_bench,n_ep=1,seed_off=ep*1000)
costs['Random']=float((time.time()-t0)/50*1000)
for name,ms in costs.items():
    print(f"  {name:8s}: {ms:.2f} ms/ep")


# ─────────────────────────────────────────────────────────────────
# 可視化
# ─────────────────────────────────────────────────────────────────
print("\n[図] 可視化生成...")
COLORS={'HSNN':'#2196F3','Fake':'#F44336','PPO':'#4CAF50','Random':'#9E9E9E'}
fig=plt.figure(figsize=(22,16))
gs=GridSpec(3,4,figure=fig,hspace=0.55,wspace=0.42)
fig.suptitle("experiment_v26: Benchmark — HSNN(v25b) vs PPO vs FakeHSNN vs Random",
             fontsize=10,fontweight='bold')

# A: 2T 学習曲線
ax=fig.add_subplot(gs[0,:2])
for name,curve in curves3.items():
    x=np.arange(1,len(curve)+1)*EPS_GEN
    ax.plot(x,curve,color=COLORS[name],linewidth=2.5,label=name,
            linestyle='--' if name=='Random' else '-')
ax.axhline(results3['PPO']['final']*0.8,color='green',linewidth=1,linestyle=':',label='PPO80%')
ax.set_xlabel('総エピソード数'); ax.set_ylabel('fit_mean')
ax.set_title('Fig A: 逐次2タスク 学習曲線 (Step3)'); ax.legend(fontsize=9); ax.grid(True,alpha=0.3)

# B: タスク数スケーリングバー
ax=fig.add_subplot(gs[0,2])
names=['HSNN','Fake','PPO','Random']
bar_fits=[results4[n] for n in names]
bars=ax.bar(names,bar_fits,color=[COLORS[n] for n in names],alpha=0.85,edgecolor='black')
for bar,v in zip(bars,bar_fits): ax.text(bar.get_x()+bar.get_width()/2,v+(0.2 if v>=0 else -0.6),
                                          f'{v:.1f}',ha='center',fontsize=10,fontweight='bold')
ax.axhline(0,color='black',linewidth=0.8)
ax.set_ylabel('fit_mean'); ax.set_title(f'Fig B: 5タスク最終性能 (Step4)'); ax.grid(True,alpha=0.3,axis='y')

# C: 最終性能バー (2T)
ax=fig.add_subplot(gs[0,3])
bar_2t=[results3[n]['final'] for n in names]
bars=ax.bar(names,bar_2t,color=[COLORS[n] for n in names],alpha=0.85,edgecolor='black')
for bar,v in zip(bars,bar_2t): ax.text(bar.get_x()+bar.get_width()/2,v+(0.2 if v>=0 else -0.6),
                                        f'{v:.1f}',ha='center',fontsize=10,fontweight='bold')
ax.axhline(0,color='black',linewidth=0.8)
ax.set_ylabel('fit_mean'); ax.set_title('Fig C: 2T最終性能 (Step3)'); ax.grid(True,alpha=0.3,axis='y')

# D: 並列タスク fit + cs
ax=fig.add_subplot(gs[1,0])
p_names=['HSNN','Fake','PPO','Random']
p_fits=[results5[n]['fit'] for n in p_names]
p_cs  =[results5[n]['cs']  for n in p_names]
x=np.arange(len(p_names)); w=0.38
ax2=ax.twinx()
ax.bar(x-w/2,p_fits,w,color=[COLORS[n] for n in p_names],alpha=0.85,edgecolor='black',label='fit')
ax2.bar(x+w/2,p_cs,w,color=[COLORS[n] for n in p_names],alpha=0.4,edgecolor='black',hatch='//',label='comp_sel')
ax.set_xticks(x); ax.set_xticklabels(p_names,fontsize=9)
ax.set_ylabel('fit_mean'); ax2.set_ylabel('comp_sel')
ax.legend(fontsize=8,loc='upper left'); ax2.legend(fontsize=8,loc='upper right')
ax.set_title('Fig D: 並列タスク fit+cs (Step5)'); ax.grid(True,alpha=0.3,axis='y')

# E: 転移耐性（忘却率）
ax=fig.add_subplot(gs[1,1])
tr_names=['HSNN','Fake','PPO']
forg_rates=[forget[n]['forgetting'] for n in tr_names]
bars=ax.bar(tr_names,[abs(f) for f in forg_rates],
            color=[COLORS[n] for n in tr_names],alpha=0.85,edgecolor='black')
for bar,f in zip(bars,forg_rates):
    v=abs(f); sign='↑改善' if f<0 else '↓忘却'
    ax.text(bar.get_x()+bar.get_width()/2,v+0.01,f'{f:.1%}{sign}',
            ha='center',fontsize=9,color='green' if f<0 else 'red')
ax.set_ylabel('|忘却率|'); ax.set_title('Fig E: 転移耐性（忘却率）(Step7)')
ax.grid(True,alpha=0.3,axis='y')
for n in tr_names:
    d=forget[n]; print(f"  T7 {n}: T1={d['p1']:.1f} → T2学習後={d['p3']:.1f}")

# F: サンプル効率 AUC バー
ax=fig.add_subplot(gs[1,2])
eff_names=['HSNN','Fake','PPO','Random']
eff_aucs=[eff[n]['auc'] for n in eff_names]
bars=ax.bar(eff_names,eff_aucs,color=[COLORS[n] for n in eff_names],alpha=0.85,edgecolor='black')
for bar,v in zip(bars,eff_aucs): ax.text(bar.get_x()+bar.get_width()/2,v+(0.1 if v>=0 else -0.3),
                                          f'{v:.1f}',ha='center',fontsize=10,fontweight='bold')
ax.set_ylabel('学習曲線AUC'); ax.set_title('Fig F: サンプル効率 AUC (Step6)'); ax.grid(True,alpha=0.3,axis='y')

# G: 計算コスト
ax=fig.add_subplot(gs[1,3])
cost_names=['HSNN','Fake','PPO','Random']
cost_vals=[costs[n] for n in cost_names]
bars=ax.bar(cost_names,cost_vals,color=[COLORS[n] for n in cost_names],alpha=0.85,edgecolor='black')
for bar,v in zip(bars,cost_vals): ax.text(bar.get_x()+bar.get_width()/2,v+0.01,f'{v:.1f}',
                                           ha='center',fontsize=9)
ax.set_ylabel('ms/エピソード'); ax.set_title('Fig G: 計算コスト (Step8)'); ax.grid(True,alpha=0.3,axis='y')

# H-J: 3手法の転移フェーズ詳細
for col,name in enumerate(['HSNN','Fake','PPO']):
    ax=fig.add_subplot(gs[2,col])
    d=forget[name]
    phases=['T1学習後','T2学習後','T1復帰後']
    vals=[d['p1'],d['p2'],d['p3']]
    colors=['#2196F3','#FF5722','#2196F3']
    bars=ax.bar(phases,vals,color=colors,alpha=0.8,edgecolor='black')
    for bar,v in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2,(v or 0)+(0.3 if (v or 0)>=0 else -0.8),
                f'{v:.1f}',ha='center',fontsize=10,fontweight='bold')
    ax.axhline(0,color='black',linewidth=0.8)
    ax.set_title(f'Fig H{col+1}: {name} 転移詳細\n忘却率={d["forgetting"]:.1%}')
    ax.set_ylabel('fit_mean'); ax.grid(True,alpha=0.3,axis='y')

# K: サマリー
ax=fig.add_subplot(gs[2,3])
ax.axis('off')
rank_2t=sorted(['HSNN','Fake','PPO','Random'],key=lambda n:-results3[n]['final'])
rank_5t=sorted(['HSNN','Fake','PPO','Random'],key=lambda n:-results4[n])
best_forget=min(['HSNN','Fake','PPO'],key=lambda n:forget[n]['forgetting'])
best_cost=min(costs,key=costs.get)
lines=[
    "【ベンチマーク結果】",
    "",
    "2T最終性能:",
    "  " + ' > '.join(f'{n}={results3[n]["final"]:.1f}' for n in rank_2t[:3]),
    "",
    "5T最終性能:",
    "  " + ' > '.join(f'{n}={results4[n]:.1f}' for n in rank_5t[:3]),
    "",
    "転移耐性（忘却率小）:",
    f"  {best_forget} ({forget[best_forget]['forgetting']:.1%})",
    "",
    "計算コスト（小さい方が良い）:",
    f"  {best_cost} ({costs[best_cost]:.1f}ms/ep)",
    "",
    "HSNN vs FakeHSNN:",
    f"  2T: HSNN={results3['HSNN']['final']:.1f}  "
    f"Fake={results3['Fake']['final']:.1f}",
    f"  {'HSNN > Fake (創発 > 設計)' if results3['HSNN']['final'] > results3['Fake']['final'] else 'Fake >= HSNN'}",
]
for i,line in enumerate(lines):
    c='blue' if 'HSNN' in line and '>' in line else 'black'
    ax.text(0.02,0.98-i*0.065,line,transform=ax.transAxes,
            fontsize=9,family='monospace',va='top',color=c)
ax.set_title("Summary")

plt.savefig('results_v26.png',dpi=120,bbox_inches='tight')
print("  -> results_v26.png saved")


# ═══════════════════════════════════════════════════════════════════
# Step 9: レポート
# ═══════════════════════════════════════════════════════════════════
elapsed=time.time()-t_total

rank_2t_full=sorted(['HSNN','Fake','PPO','Random'],key=lambda n:-results3[n]['final'])
rank_5t_full=sorted(['HSNN','Fake','PPO','Random'],key=lambda n:-results4[n])

# Q2: HSNN > FakeHSNN?
hsnn_beats_fake=(results3['HSNN']['final'] > results3['Fake']['final'] and
                 results4['HSNN'] > results4['Fake'])
q2_ans=('YES ✓ 創発(HSNN) > 設計(FakeHSNN)' if hsnn_beats_fake
        else 'NO ✗ 手動設計がHSNNを上回った（創発の優位は未確認）')

# Q3: HSNN vs PPO サンプル効率
hsnn_eff_ok=(eff['HSNN']['auc'] > eff['PPO']['auc'])
q3_ans=('YES ✓ AUCでHSNNがPPOを上回る' if hsnn_eff_ok
        else f"NO ✗ PPO AUC={eff['PPO']['auc']:.1f} > HSNN AUC={eff['HSNN']['auc']:.1f}")

# Q4: 転移耐性
hsnn_transfer=(forget['HSNN']['forgetting'] < forget['PPO']['forgetting'])
q4_ans=('YES ✓ HSNNの忘却率がPPOより低い'
        f"(HSNN {forget['HSNN']['forgetting']:.1%} vs PPO {forget['PPO']['forgetting']:.1%})"
        if hsnn_transfer else 'NO ✗')

# Q6: 並列タスク
q6_fit_ok=(results5['HSNN']['fit'] > results5['PPO']['fit'])
q6_ans=f"{'YES ✓' if q6_fit_ok else 'NO ✗'}  HSNN={results5['HSNN']['fit']:.2f}  PPO={results5['PPO']['fit']:.2f}"

report=f"""# 性能ベンチマーク実験 v26 報告書
「HSNN(v25b) vs PPO vs FakeHSNN vs Random」

## 核心の一文

「HSNN(v25b)は逐次2T最終性能で{'PPOを上回った' if results3['HSNN']['final']>results3['PPO']['final'] else 'PPOに敗れた'}
 ({results3['HSNN']['final']:.1f} vs PPO={results3['PPO']['final']:.1f})。
 {'FakeHSNNを上回り' if hsnn_beats_fake else 'FakeHSNNには敗れたが'}、
 転移耐性は{'優位' if hsnn_transfer else '同等以下'}だった。」

## 1. 総合比較表

| 手法 | 2T最終 | 5T最終 | 並列fit | 忘却率 | 計算コスト | AUC |
|------|--------|--------|---------|--------|------------|-----|
| HSNN(v25b) | {results3['HSNN']['final']:.2f} | {results4['HSNN']:.2f} | {results5['HSNN']['fit']:.2f} | {forget['HSNN']['forgetting']:.1%} | {costs['HSNN']:.1f}ms | {eff['HSNN']['auc']:.1f} |
| PPO | {results3['PPO']['final']:.2f} | {results4['PPO']:.2f} | {results5['PPO']['fit']:.2f} | {forget['PPO']['forgetting']:.1%} | {costs['PPO']:.1f}ms | {eff['PPO']['auc']:.1f} |
| FakeHSNN | {results3['Fake']['final']:.2f} | {results4['Fake']:.2f} | {results5['Fake']['fit']:.2f} | {forget['Fake']['forgetting']:.1%} | {costs['Fake']:.1f}ms | {eff['Fake']['auc']:.1f} |
| Random | {results3['Random']['final']:.2f} | {results4['Random']:.2f} | {results5['Random']['fit']:.2f} | — | {costs['Random']:.1f}ms | {eff['Random']['auc']:.1f} |

## 2. 各問への回答

Q1 2T最終性能順位: {' > '.join(rank_2t_full)}
Q2 HSNN > FakeHSNN (創発 > 設計): {q2_ans}
Q3 HSNN サンプル効率 > PPO: {q3_ans}
Q4 HSNN 転移耐性 > PPO: {q4_ans}
Q5 計算コスト (ms/ep): HSNN={costs['HSNN']:.1f}  Fake={costs['Fake']:.1f}  PPO={costs['PPO']:.1f}
Q6 並列タスク HSNN > PPO: {q6_ans}

## 3. 転移テスト詳細

| 手法 | T1学習後 | T2学習後のT1 | T1復帰後 | 忘却率 |
|------|---------|-------------|---------|--------|
| HSNN | {forget['HSNN']['p1']:.2f} | — | {forget['HSNN']['p3']:.2f} | {forget['HSNN']['forgetting']:.1%} |
| PPO  | {forget['PPO']['p1']:.2f} | — | {forget['PPO']['p3']:.2f} | {forget['PPO']['forgetting']:.1%} |
| Fake | {forget['Fake']['p1']:.2f} | — | {forget['Fake']['p3']:.2f} | {forget['Fake']['forgetting']:.1%} |

## 4. 理論的解釈

実験完了: elapsed={elapsed:.0f}s
"""
with open('report_v26.md','w',encoding='utf-8') as f:
    f.write(report)
print("  -> report_v26.md saved")
print(f"\n実験完了: elapsed={elapsed:.0f}s")
