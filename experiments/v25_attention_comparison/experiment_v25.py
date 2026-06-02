#!/usr/bin/env python3
"""experiment_v25.py  注意分配の比較実験
「ジニを下げる是非を性能で判定する」
3条件:
  v24  : attn_w = h / h.sum()           (連続超過量・独占)
  v25a : attn_w = fired / fired.sum()    (二値発火・平等)
  v25b : attn_w = tanh(β*h) / Σtanh    (飽和・物理)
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
N_GEN_MAIN=25; N_GEN_SCALE=20; N_GEN_BETA=20
V_THRESH_INIT=0.3; TARGET_RATE=0.1
HOMEO_RATE=0.005; HOMEO_DECAY=0.95
FIRE_RATE_DECAY=0.9
BETA_DEF=1.0   # v25b のデフォルト beta

# ═══════════════════════════════════════════════════════════════════
# 環境（v24 と同一）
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
# HSNN_v25: 3条件の attn_w 計算を切り替え可能
# ═══════════════════════════════════════════════════════════════════

class HSNN_v25:
    """
    v24 から変更した唯一の箇所: attn_w の計算方法
      mode='v24'  : h / h.sum()              連続超過量・独占
      mode='v25a' : fired / fired.sum()       二値発火・平等
      mode='v25b' : tanh(β*h) / Σtanh(β*h)   飽和・物理（活動電位の全か無か）
    他は v24 と完全に同一。
    """
    def __init__(self, seed, n_tasks=2, mode='v24', beta=BETA_DEF,
                 fire_cost_k=0.0):
        nn=N; self.nn=nn; self.n_tasks=n_tasks
        self.mode=mode; self.beta=beta; self.fire_cost_k=fire_cost_k
        self.eta=0.07; self.beta_lr=0.05; self.gamma=0.3   # β_lr は beta と区別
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

    def _attn_w(self, h, fired):
        if self.mode=='v24':
            return h/(h.sum()+1e-8)
        elif self.mode=='v25a':
            s=fired.sum()
            if s<1e-8: return np.zeros(self.nn)
            return fired/s
        elif self.mode=='v25b':
            sat=np.tanh(self.beta*h)
            return sat/(sat.sum()+1e-8)
        else:
            raise ValueError(self.mode)

    def reset_ep(self,seed):
        rng=np.random.default_rng(seed); ns=0.03
        self.Win=self.Win_init+rng.normal(0,ns,self.Win_init.shape)*self.lr_mask
        self.Wact=self.Wact_init+rng.normal(0,ns,self.Wact_init.shape)
        self.tr[:]=0; self.wm[:]=0
        self.recent_fire_rate[:]=0.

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
        act=int(np.random.choice(N_ACT,p=probs))
        return act,pe,fired.copy()

    def inherit(self,steps,max_steps=50):
        lr=LR_MIN+(LR_MAX-LR_MIN)*(steps/max(max_steps,1))
        self.Win_init+=lr*(self.Win-self.Win_init)
        self.Wact_init+=lr*(self.Wact-self.Wact_init)

    def reset_fire(self): self.fire_sum[:]=0; self.n_fire[:]=0

    def reset_stats(self):
        self.reset_fire(); self.attn_sum[:]=0; self.attn_n=0

    def mean_abs_corr(self):
        corrs=[abs(pearsonr(self.pos_x,self._sel(k))[0]) for k in range(self.n_tasks)]
        return float(np.mean(corrs))

    def _sel(self,k):
        fk=self.fire_sum[k]/(self.n_fire[k]+1e-8)
        others=[j for j in range(self.n_tasks) if j!=k and self.n_fire[j]>0]
        if not others: return np.zeros(self.nn)
        fo=np.mean([self.fire_sum[j]/(self.n_fire[j]+1e-8) for j in others],axis=0)
        return (fk-fo)/(fk+fo+1e-8)

    def attn_gini(self):
        if self.attn_n>0: return gini_coef(self.attn_sum/self.attn_n)
        return 0.

    def fire_gini(self):
        return gini_coef(self.fire_sum.sum(0))

    def top10_share(self):
        tf=self.fire_sum.sum(0); s=tf.sum()
        if s<1e-10: return 0.
        return float(np.sort(tf)[::-1][:10].sum()/s)

    def n_active(self,thresh=0.02):
        tf=self.fire_sum.sum(0); ts=self.n_fire.sum()
        if ts<1: return 0
        return int((tf/ts>thresh).sum())

    def mean_fire_rate(self): return float(self.fire_rate_ha.mean())


# ═══════════════════════════════════════════════════════════════════
# ループ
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
        act,pe,_=agent.step(obs,de,task_idx=tidx)
        obs,de,done=env.step(act); total+=de; steps+=1
        if done: break
    agent.inherit(steps,max_steps=max_steps)
    return total,steps

def run_gen(agent,env,gen_idx,seed_off):
    return float(np.mean([run_ep(agent,env,gen_idx*10000+ep+seed_off)[0] for ep in range(EPS_GEN)]))

def train(agent,env,n_gen,seed_off):
    for g in range(n_gen):
        run_gen(agent,env,g,seed_off); agent.evolve()

def eval_fit(agent,env,seed_off,n_gen=4):
    return float(np.mean([run_gen(agent,env,g+9000,seed_off) for g in range(n_gen)]))

def measure(agent,env,n_ep=40,seed_off=500000):
    agent.reset_stats()
    for ep in range(n_ep):
        rng=np.random.default_rng(seed_off+ep); obs=env.reset(rng)
        de=0.; agent.reset_ep(seed_off+ep)
        for _ in range(50):
            tidx=env.dominant_threat(); act,pe,_=agent.step(obs,de,task_idx=tidx)
            obs,de,done=env.step(act)
            if done: break

def run_condition(mode, env_factory, n_tasks, n_gen, seed_off,
                  beta=BETA_DEF, measure_ep=40, measure_off=500000):
    """一条件を全シードで実行し結果を集計する"""
    g_attn=[]; g_fire=[]; fits=[]; corrs=[]; cs_list=[]; fr_list=[]
    top10=[]; n_act=[]
    for sd in SEEDS:
        ag=HSNN_v25(sd,n_tasks=n_tasks,mode=mode,beta=beta)
        env=env_factory()
        train(ag,env,n_gen,sd+seed_off)
        measure(ag,env,n_ep=measure_ep,seed_off=measure_off+sd*1000)
        g_attn.append(ag.attn_gini()); g_fire.append(ag.fire_gini())
        fits.append(eval_fit(ag,env,sd+seed_off,n_gen=4))
        corrs.append(ag.mean_abs_corr())
        cs,_=competition_sel(ag)
        cs_list.append(cs); fr_list.append(ag.mean_fire_rate())
        top10.append(ag.top10_share()); n_act.append(ag.n_active())
    return {
        'gini_attn': float(np.mean(g_attn)),
        'gini_fire': float(np.mean(g_fire)),
        'fit':       float(np.mean(fits)),
        'corr':      float(np.mean(corrs)),
        'cs':        float(np.mean(cs_list)),
        'fr':        float(np.mean(fr_list)),
        'top10':     float(np.mean(top10)),
        'n_active':  float(np.mean(n_act)),
    }


# ═══════════════════════════════════════════════════════════════════
# メイン
# ═══════════════════════════════════════════════════════════════════
print("="*68)
print(" experiment_v25: 注意分配の比較実験")
print(f" N={N}  EPS_GEN={EPS_GEN}  SEEDS={SEEDS}")
print(" 「ジニを下げる是非を性能で判定する」")
print(" 3条件: v24(h)  v25a(fired)  v25b(tanh)")
print("="*68)
t_total=time.time()

CONDITIONS=[
    ('v24',  'v24  独占 h/h.sum'),
    ('v25a', 'v25a 平等 fired/fired.sum'),
    ('v25b', f'v25b 飽和 tanh(β={BETA_DEF}*h)'),
]


# ─────────────────────────────────────────────────────────────────
# Step 2: 逐次2タスク・基本性能
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step2] 逐次2タスク基本性能 ({N_GEN_MAIN}世代, SeqEnv2)")
t0=time.time(); res2={}
for mode,label in CONDITIONS:
    r=run_condition(mode,SeqEnv2,n_tasks=2,n_gen=N_GEN_MAIN,
                    seed_off=100,measure_ep=40,measure_off=200000)
    res2[mode]=r
    print(f"  {label:36s}: fit={r['fit']:6.2f}  corr={r['corr']:.3f}  "
          f"gini_attn={r['gini_attn']:.3f}  gini_fire={r['gini_fire']:.3f}  "
          f"fr={r['fr']:.3f}  ({time.time()-t0:.1f}s)")


# ─────────────────────────────────────────────────────────────────
# Step 3: タスク数スケーリング
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step3] タスク数スケーリング ({N_GEN_SCALE}世代)")
task_counts=[2,5,10,20]
v24_ref_fit={2:20.39,5:5.54,10:1.40,20:2.30}   # v24 K=2.0 の参考値
t0=time.time(); res3={}
for mode,label in CONDITIONS:
    fits={}
    for nt in task_counts:
        tmp_fits=[]
        for sd in SEEDS:
            ag=HSNN_v25(sd,n_tasks=nt,mode=mode)
            env=MultiTaskSeqEnv(nt)
            train(ag,env,N_GEN_SCALE,sd+200)
            tmp_fits.append(eval_fit(ag,env,sd+200,n_gen=4))
        fits[nt]=float(np.mean(tmp_fits))
    res3[mode]=fits
    fits_str='  '.join(f'{nt}T:{fits[nt]:.2f}' for nt in task_counts)
    print(f"  {label:36s}: {fits_str}  ({time.time()-t0:.1f}s)")
ref_str='  '.join(f'{nt}T:{v24_ref_fit[nt]:.2f}' for nt in task_counts)
print(f"  {'v24 K=2.0 (参考・別実験)':36s}: {ref_str}")


# ─────────────────────────────────────────────────────────────────
# Step 4: 並列タスク comp_sel
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step4] 並列タスク comp_sel ({N_GEN_MAIN}世代, ParallelDangerEnv)")
t0=time.time(); res4={}
for mode,label in CONDITIONS:
    r=run_condition(mode,ParallelDangerEnv,n_tasks=2,n_gen=N_GEN_MAIN,
                    seed_off=300,measure_ep=40,measure_off=400000)
    res4[mode]=r
    print(f"  {label:36s}: fit={r['fit']:6.2f}  cs={r['cs']:.3f}  "
          f"gini_attn={r['gini_attn']:.3f}  gini_fire={r['gini_fire']:.3f}  "
          f"top10={r['top10']:.2f}  n_act={r['n_active']:.0f}  ({time.time()-t0:.1f}s)")


# ─────────────────────────────────────────────────────────────────
# Step 5: v25b の beta 感度分析
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step5] v25b beta 感度分析 ({N_GEN_BETA}世代, 並列環境)")
beta_vals=[0.5,1.0,2.0,5.0,10.0]
t0=time.time(); res5={}
for bv in beta_vals:
    r=run_condition('v25b',ParallelDangerEnv,n_tasks=2,n_gen=N_GEN_BETA,
                    seed_off=500,beta=bv,measure_ep=40,measure_off=600000)
    res5[bv]=r
    print(f"  beta={bv:5.1f}: gini_attn={r['gini_attn']:.3f}  gini_fire={r['gini_fire']:.3f}  "
          f"cs={r['cs']:.3f}  fit={r['fit']:.2f}  ({time.time()-t0:.1f}s)")


# ─────────────────────────────────────────────────────────────────
# Step 6: gini vs 性能の散布図データ集計
# ─────────────────────────────────────────────────────────────────
print(f"\n[Step6] gini vs 性能の関係集計")

# beta sweep の (gini_attn, fit, cs) をプロット用に集める
scatter_gini=[res5[bv]['gini_attn'] for bv in beta_vals]
scatter_fit =[res5[bv]['fit']       for bv in beta_vals]
scatter_cs  =[res5[bv]['cs']        for bv in beta_vals]
scatter_label=[f'v25b β={bv}' for bv in beta_vals]

# 3条件も追加（Step4の並列結果）
for mode,label in CONDITIONS:
    scatter_gini.append(res4[mode]['gini_attn'])
    scatter_fit.append(res4[mode]['fit'])
    scatter_cs.append(res4[mode]['cs'])
    scatter_label.append(label.split()[0])

# 単調か山型か無関係か
def spearmanr(x,y):
    n=len(x)
    rx=np.argsort(np.argsort(x)).astype(float)
    ry=np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx,ry)[0,1]),0.

gini_arr=np.array(scatter_gini); fit_arr=np.array(scatter_fit)
cs_arr=np.array(scatter_cs)
corr_gini_fit,_=spearmanr(gini_arr,fit_arr)
corr_gini_cs,_=spearmanr(gini_arr,cs_arr)
print(f"  Spearman ρ(gini_attn, fit_mean) = {corr_gini_fit:.3f}")
print(f"  Spearman ρ(gini_attn, comp_sel) = {corr_gini_cs:.3f}")
if abs(corr_gini_fit)>0.6:
    if corr_gini_fit<0:
        rel_str="単調負（gini低い→fit高い）"
    else:
        rel_str="単調正（gini高い→fit高い）"
elif abs(corr_gini_fit)<0.3:
    rel_str="無関係（フラット）"
else:
    rel_str="弱い相関（要プロット確認）"
print(f"  関係: {rel_str}")


# ─────────────────────────────────────────────────────────────────
# 可視化
# ─────────────────────────────────────────────────────────────────
print("\n[図] 可視化生成...")
CMAP={'v24':'#9E9E9E','v25a':'#4CAF50','v25b':'#2196F3'}
CMAP_BETA=plt.cm.plasma(np.linspace(0.2,0.9,len(beta_vals)))
fig=plt.figure(figsize=(22,16))
gs=GridSpec(3,4,figure=fig,hspace=0.55,wspace=0.42)
fig.suptitle("experiment_v25: Attention Distribution Comparison (v24 h vs v25a fired vs v25b tanh)",
             fontsize=10,fontweight='bold')

# ── A: gini_attn 比較バー ──────────────────────────────────────
ax=fig.add_subplot(gs[0,0])
modes_=[m for m,_ in CONDITIONS]
ga=[res4[m]['gini_attn'] for m in modes_]
gf=[res4[m]['gini_fire'] for m in modes_]
x=np.arange(len(modes_)); w=0.38
bars1=ax.bar(x-w/2,ga,w,color=[CMAP[m] for m in modes_],alpha=0.85,edgecolor='black',label='gini(attn)')
bars2=ax.bar(x+w/2,gf,w,color=[CMAP[m] for m in modes_],alpha=0.35,edgecolor='black',hatch='//',label='gini(fire)')
for bar,v in zip(bars1,ga): ax.text(bar.get_x()+bar.get_width()/2,v+0.005,f'{v:.3f}',ha='center',fontsize=9,fontweight='bold')
for bar,v in zip(bars2,gf): ax.text(bar.get_x()+bar.get_width()/2,v+0.005,f'{v:.3f}',ha='center',fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(['v24\n独占','v25a\n平等','v25b\n飽和'],fontsize=9)
ax.axhspan(0.4,0.8,alpha=0.1,color='green',label='目標gini帯')
ax.set_ylim(0,1.2); ax.set_ylabel('gini'); ax.legend(fontsize=8)
ax.set_title('Fig A: gini(attn) vs gini(fire)\n3条件比較 (Step4 並列)'); ax.grid(True,alpha=0.3,axis='y')

# ── B: comp_sel 比較バー ──────────────────────────────────────
ax=fig.add_subplot(gs[0,1])
cs_v=[res4[m]['cs'] for m in modes_]
fit_v=[res4[m]['fit'] for m in modes_]
ax2=ax.twinx()
ax.bar(x,cs_v,width=0.5,color=[CMAP[m] for m in modes_],alpha=0.85,edgecolor='black')
ax2.plot(x,fit_v,'D-',color='orange',linewidth=2,markersize=10,label='fit')
for i,(cv,fv) in enumerate(zip(cs_v,fit_v)):
    ax.text(i,cv+0.003,f'{cv:.3f}',ha='center',fontsize=10,fontweight='bold')
    ax2.text(i,fv+0.3,f'{fv:.2f}',ha='center',fontsize=9,color='orange')
ax.axhline(0.281,color='gray',linewidth=1.5,linestyle='--',label='v17目標 0.281')
ax.axhline(0.206,color='red',linewidth=1,linestyle=':',label='v22水準 0.206')
ax.set_xticks(x); ax.set_xticklabels(['v24','v25a','v25b'],fontsize=9)
ax.set_ylabel('comp_sel'); ax2.set_ylabel('fit_mean',color='orange')
ax.legend(fontsize=8,loc='upper left'); ax.set_ylim(0,0.45)
ax.set_title('Fig B: comp_sel + fit\n3条件比較 (Step4 並列)'); ax.grid(True,alpha=0.3,axis='y')

# ── C: タスク数スケーリング ─────────────────────────────────────
ax=fig.add_subplot(gs[0,2:])
xt=[f'{nt}T' for nt in task_counts]
for mode,label in CONDITIONS:
    fits_=[res3[mode][nt] for nt in task_counts]
    ax.plot(xt,fits_,'o-',color=CMAP[mode],linewidth=2.5,markersize=9,
            label=label.split()[0]+' '+label.split()[1])
ax.axhline(0,color='black',linewidth=0.8)
ax.legend(fontsize=9); ax.set_ylabel('fit_mean')
ax.set_title('Fig C: タスク数スケーリング (Step3)'); ax.grid(True,alpha=0.3)

# ── D: corr 比較 ──────────────────────────────────────────────
ax=fig.add_subplot(gs[1,0])
corr_v=[res2[m]['corr'] for m in modes_]
fit2_v=[res2[m]['fit'] for m in modes_]
x2=np.arange(len(modes_)); w=0.38
ax.bar(x2-w/2,corr_v,w,color=[CMAP[m] for m in modes_],alpha=0.85,edgecolor='black',label='corr')
ax.bar(x2+w/2,[v/30 for v in fit2_v],w,color=[CMAP[m] for m in modes_],alpha=0.35,edgecolor='black',hatch='//',label='fit/30')
for i,v in enumerate(corr_v): ax.text(i-w/2,v+0.005,f'{v:.3f}',ha='center',fontsize=10,fontweight='bold')
ax.set_xticks(x2); ax.set_xticklabels(['v24','v25a','v25b'],fontsize=9)
ax.set_ylabel('corr / fit(scaled)'); ax.legend(fontsize=8)
ax.set_title('Fig D: corr + fit\n逐次2タスク (Step2)'); ax.grid(True,alpha=0.3,axis='y')

# ── E: beta 感度分析 ──────────────────────────────────────────
ax=fig.add_subplot(gs[1,1])
ax2=ax.twinx()
bv_str=[str(bv) for bv in beta_vals]
ga_beta=[res5[bv]['gini_attn'] for bv in beta_vals]
cs_beta=[res5[bv]['cs'] for bv in beta_vals]
ax.plot(bv_str,ga_beta,'o-',color='orange',linewidth=2.5,markersize=9,label='gini_attn')
ax2.plot(bv_str,cs_beta,'s--',color=CMAP['v25b'],linewidth=2.5,markersize=9,label='comp_sel')
ax.axhspan(0.4,0.8,alpha=0.12,color='green')
ax.axhline(res4['v24']['gini_attn'],color='gray',linewidth=1,linestyle='--',label='v24 gini')
ax.set_xlabel('beta'); ax.set_ylabel('gini_attn',color='orange')
ax2.set_ylabel('comp_sel',color=CMAP['v25b'])
ax.legend(fontsize=8,loc='upper left'); ax2.legend(fontsize=8,loc='lower left')
ax.set_ylim(0,1.2)
ax.set_title('Fig E: v25b beta 感度\ngini_attn + comp_sel (Step5)'); ax.grid(True,alpha=0.3)

# ── F: gini vs fit 散布図（最重要） ──────────────────────────
ax=fig.add_subplot(gs[1,2:])
MARKER={'v24':'s','v25a':'^','v25b':'o'}
for i,(bv,g,f,c) in enumerate(zip(beta_vals,
        [res5[bv]['gini_attn'] for bv in beta_vals],
        [res5[bv]['fit'] for bv in beta_vals],
        [res5[bv]['cs'] for bv in beta_vals])):
    ax.scatter(g,f,c=[CMAP_BETA[i]],s=140,marker='o',zorder=5,
               edgecolors='black',label=f'v25b β={bv}')
    ax.annotate(f'β={bv}',(g,f),textcoords='offset points',xytext=(5,5),fontsize=9)
for mode,label in CONDITIONS:
    g=res4[mode]['gini_attn']; f=res4[mode]['fit']
    ax.scatter(g,f,s=200,marker=MARKER[mode],
               c=CMAP[mode],zorder=6,edgecolors='black',label=label.split()[0])
    ax.annotate(label.split()[0],(g,f),textcoords='offset points',xytext=(5,-12),fontsize=9)
ax.axvspan(0.4,0.8,alpha=0.12,color='green',label='目標gini帯')
ax.set_xlabel('gini(attn)'); ax.set_ylabel('fit_mean')
ax.set_title(f'Fig F: gini vs fit 散布図 (Step6)\nρ={corr_gini_fit:.3f} → {rel_str}')
ax.legend(fontsize=8,loc='upper right',ncol=2); ax.grid(True,alpha=0.3)

# ── G: attn_sum 分布ヒストグラム比較 ─────────────────────────
for col,(mode,label) in enumerate(CONDITIONS):
    ax=fig.add_subplot(gs[2,col])
    for sd in [0]:
        ag=HSNN_v25(sd,n_tasks=2,mode=mode)
        env=ParallelDangerEnv()
        train(ag,env,N_GEN_MAIN,sd+700)
        measure(ag,env,n_ep=40,seed_off=800000)
        attn_mean=ag.attn_sum/(ag.attn_n+1e-8)
        fire_frac=ag.fire_sum.sum(0)/(ag.n_fire.sum()+1e-8)
        ax.hist(attn_mean,bins=40,color=CMAP[mode],alpha=0.7,label=f'attn (gini={ag.attn_gini():.3f})')
        ax.hist(fire_frac,bins=40,color='orange',alpha=0.5,label=f'fire (gini={ag.fire_gini():.3f})')
    ax.set_xlabel('値'); ax.set_ylabel('ニューロン数')
    ax.set_title(f'Fig G{col+1}: attn vs fire 分布\n{label}')
    ax.legend(fontsize=8); ax.grid(True,alpha=0.3)

# ── H: サマリーテキスト ────────────────────────────────────────
ax=fig.add_subplot(gs[2,3])
ax.axis('off')
best_fit_mode=max(modes_,key=lambda m:res4[m]['fit'])
best_cs_mode=max(modes_,key=lambda m:res4[m]['cs'])
best_scale5T=max(modes_,key=lambda m:res3[m][5])
lines=[
    "【3条件まとめ】",
    "",
    f"gini(attn):  v24={res4['v24']['gini_attn']:.3f}  v25a={res4['v25a']['gini_attn']:.3f}  v25b={res4['v25b']['gini_attn']:.3f}",
    f"gini(fire):  v24={res4['v24']['gini_fire']:.3f}  v25a={res4['v25a']['gini_fire']:.3f}  v25b={res4['v25b']['gini_fire']:.3f}",
    f"comp_sel:    v24={res4['v24']['cs']:.3f}  v25a={res4['v25a']['cs']:.3f}  v25b={res4['v25b']['cs']:.3f}",
    f"fit(並列):   v24={res4['v24']['fit']:.2f}  v25a={res4['v25a']['fit']:.2f}  v25b={res4['v25b']['fit']:.2f}",
    f"fit@5T:      v24={res3['v24'][5]:.2f}  v25a={res3['v25a'][5]:.2f}  v25b={res3['v25b'][5]:.2f}",
    "",
    f"ベストfit:   {best_fit_mode}",
    f"ベストcs:    {best_cs_mode}",
    f"ベスト5T:    {best_scale5T}",
    "",
    f"gini-fit関係: {rel_str}",
    f"ρ = {corr_gini_fit:.3f}",
]
for i,line in enumerate(lines):
    ax.text(0.02,0.97-i*0.067,line,transform=ax.transAxes,
            fontsize=9,family='monospace',va='top')
ax.set_title("Summary")

plt.savefig('results_v25.png',dpi=120,bbox_inches='tight')
print("  -> results_v25.png saved")


# ═══════════════════════════════════════════════════════════════════
# Step 7: レポート
# ═══════════════════════════════════════════════════════════════════
elapsed=time.time()-t_total

def md_row(mode,r2,r4,r3):
    return (f"| {mode:6s} | {r4['gini_attn']:.3f} | {r4['gini_fire']:.3f} | "
            f"{r4['fit']:6.2f} | {r4['cs']:.3f} | "
            f"{r2['fit']:6.2f} | {r2['corr']:.3f} |\n")

cmp_md=(
    "| 条件 | gini(attn) | gini(fire) | fit(並列) | cs | fit(逐次2T) | corr |\n"
    "|------|------------|------------|-----------|----|-------------|------|\n"
    + md_row('v24',  res2['v24'],  res4['v24'],  res3['v24'])
    + md_row('v25a', res2['v25a'], res4['v25a'], res3['v25a'])
    + md_row('v25b', res2['v25b'], res4['v25b'], res3['v25b'])
)

scale_md=(
    "| タスク数 | v24 | v25a | v25b |\n"
    "|---------|-----|------|------|\n"
    + ''.join(f"| {nt}T | {res3['v24'][nt]:.2f} | {res3['v25a'][nt]:.2f} | {res3['v25b'][nt]:.2f} |\n"
              for nt in task_counts)
)

beta_md=(
    "| beta | gini(attn) | gini(fire) | comp_sel | fit |\n"
    "|------|------------|------------|----------|-----|\n"
    + ''.join(f"| {bv} | {res5[bv]['gini_attn']:.3f} | {res5[bv]['gini_fire']:.3f} | "
              f"{res5[bv]['cs']:.3f} | {res5[bv]['fit']:.2f} |\n" for bv in beta_vals)
)

best_fit_mode=max(modes_,key=lambda m:res4[m]['fit'])
best_cs_mode=max(modes_,key=lambda m:res4[m]['cs'])
best_scale5T=max(modes_,key=lambda m:res3[m][5])

# Q4 判定
if best_fit_mode=='v24' and best_cs_mode=='v24':
    q4="「ジニを下げると性能が下がる」— 独占は機能の源泉。v24のまま前頭前野へ進む。"
elif best_fit_mode=='v25b' or best_cs_mode=='v25b':
    q4="「飽和型（物理）が最優秀」— 適度な分散が最適。v25bを採用して前頭前野へ進む。"
elif best_fit_mode=='v25a' or best_cs_mode=='v25a':
    q4="「平等型が数値上は最良」— ただし設計的制約（層C）あり。物理的代替を検討。"
else:
    q4="「3条件で有意差なし」— ジニは性能に無関係。議論を終えて前頭前野へ進む。"

# Δ(v25b - v24)
d_cs=res4['v25b']['cs']-res4['v24']['cs']
d_fit5T=res3['v25b'][5]-res3['v24'][5]
d_corr=res2['v25b']['corr']-res2['v24']['corr']

report=f"""# 注意分配比較実験 v25 報告書
「ジニを下げる是非を性能で判定する」

## 核心の二文

「3条件(v24独占/v25a平等/v25b飽和)を比較。
 gini(attn): v24={res4['v24']['gini_attn']:.3f} vs v25a={res4['v25a']['gini_attn']:.3f} vs v25b={res4['v25b']['gini_attn']:.3f}。
 gini(fire): v24={res4['v24']['gini_fire']:.3f} vs v25a={res4['v25a']['gini_fire']:.3f} vs v25b={res4['v25b']['gini_fire']:.3f}。」

「ベスト fit(並列): {best_fit_mode}={res4[best_fit_mode]['fit']:.2f}。
 ベスト comp_sel: {best_cs_mode}={res4[best_cs_mode]['cs']:.3f}。
 ベスト 5T: {best_scale5T}={res3[best_scale5T][5]:.2f}。」

## 1. 最終比較表

{cmp_md}
## 2. タスク数スケーリング

{scale_md}
## 3. v25b beta 感度分析

{beta_md}
## 4. 各問への回答

Q1 gini(attn)の変化:
   v24={res4['v24']['gini_attn']:.3f}  v25a={res4['v25a']['gini_attn']:.3f}  v25b={res4['v25b']['gini_attn']:.3f}

Q2 最も性能が良い条件:
   fit(並列): {best_fit_mode}={res4[best_fit_mode]['fit']:.2f}
   comp_sel:  {best_cs_mode}={res4[best_cs_mode]['cs']:.3f}
   5Tスケーリング: {best_scale5T}={res3[best_scale5T][5]:.2f}

Q3 gini と性能の関係:
   Spearman ρ(gini_attn, fit) = {corr_gini_fit:.3f}
   Spearman ρ(gini_attn, cs)  = {corr_gini_cs:.3f}
   関係: {rel_str}

Q4 ジニを下げるべきか:
   {q4}

## 5. v25b(飽和) vs v24(独占) の差分

| 指標 | v24 | v25b | Δ |
|------|-----|------|---|
| gini(attn) | {res4['v24']['gini_attn']:.3f} | {res4['v25b']['gini_attn']:.3f} | {res4['v25b']['gini_attn']-res4['v24']['gini_attn']:+.3f} |
| gini(fire) | {res4['v24']['gini_fire']:.3f} | {res4['v25b']['gini_fire']:.3f} | {res4['v25b']['gini_fire']-res4['v24']['gini_fire']:+.3f} |
| comp_sel   | {res4['v24']['cs']:.3f} | {res4['v25b']['cs']:.3f} | {d_cs:+.3f} |
| corr(逐次) | {res2['v24']['corr']:.3f} | {res2['v25b']['corr']:.3f} | {d_corr:+.3f} |
| fit@5T     | {res3['v24'][5]:.2f} | {res3['v25b'][5]:.2f} | {d_fit5T:+.2f} |

## 6. 理論的解釈

実験完了: elapsed={elapsed:.0f}s
"""
with open('report_v25.md','w',encoding='utf-8') as f:
    f.write(report)
print("  -> report_v25.md saved")
print(f"\n実験完了: elapsed={elapsed:.0f}s")
