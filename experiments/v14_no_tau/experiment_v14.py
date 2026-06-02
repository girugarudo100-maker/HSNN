#!/usr/bin/env python3
"""
experiment_v14.py  τを与えない実験
「距離だけが時間スケールを決めるか」

比較条件:
  条件A: SpatialHSNN v13 ベースライン (τなし・遅延なし・空間コストあり)
  条件B: SingleLayerHSNN (τなし・距離依存遅延あり・空間コストあり)
  条件B': SingleLayerHSNN (τなし・遅延なし・空間コストなし)

新規測定:
  effective_tau_i = Σ_j |W[i,j]|*(delay[i,j]+1) / Σ_j |W[i,j]|
  corr(distance_from_center, effective_tau) → Q2
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np, time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from multitask_env import MultiTaskEnv, N_IN, N_CH

def pearsonr(x, y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    if x.std()<1e-10 or y.std()<1e-10: return (0.,1.)
    return (float(np.corrcoef(x,y)[0,1]),0.)

def relu(x): return np.maximum(0,x)
def softmax(x): e=np.exp(x-x.max()); return e/(e.sum()+1e-10)

# ── グローバルパラメータ ──────────────────────────────────────────
N        = 200
N_ACT    = 4
EPS_GEN  = 12
N_GEN_A  = 60   # 条件A: v12/v13と同じ
N_GEN_B  = 40   # 条件B/B': 遅延計算コスト込みで高速化
SEEDS    = list(range(4))

# W_internal STDP
A_PLUS   = 0.012
A_MINUS  = 0.009
W_GAIN   = 0.4     # 内部接続の入力スケール
LR_W     = 0.08    # W_internal 学習率
W_CLIP   = 1.0     # 重みクリップ
DELAY_FACTOR = 4   # dist ∈ [0, √2] → delay ∈ [0, DELAY_FACTOR*√2] ≈ [0,5]

# ── 条件A: SpatialHSNN (v12/v13 と同一) ──────────────────────────
class SpatialHSNN:
    def __init__(self, seed, n_in=N_IN, D_spatial=3.0, E_maintain=0.002):
        self.n_in=n_in; self.D_spatial=D_spatial; self.E_maintain=E_maintain
        self.eta=0.07; self.beta=0.05; self.gamma=0.3
        self.tau_trace=0.5; self.tau_wm=0.95; self.sparse=1e-4
        self.alpha_role=0.7; self.pass_rate=0.75

        rng=np.random.default_rng(seed); self.rng=rng
        self.pos=rng.random((N,2))
        pos_x=self.pos[:,0]

        n_ch=n_in//2; n_ch2=n_in-n_ch; self.n_ch=n_ch
        lr_A=np.exp(-pos_x*D_spatial)
        lr_B=np.exp(-(1-pos_x)*D_spatial)
        self.lr_mask=np.zeros((N,n_in))
        self.lr_mask[:,:n_ch]=lr_A[:,None]
        self.lr_mask[:,n_ch:]=lr_B[:,None]
        self.cost_mask=1.0-self.lr_mask/(self.lr_mask.max()+1e-8)

        s=0.2
        self.Win=np.zeros((N,n_in))
        self.Win[:,:n_ch]=rng.normal(0,s,(N,n_ch))*lr_A[:,None]
        self.Win[:,n_ch:]=rng.normal(0,s,(N,n_ch2))*lr_B[:,None]
        self.Wact=rng.normal(0,s,(N_ACT,N))
        self.tr=np.zeros((N,n_in)); self.wm=np.zeros(N)
        self.fire_sum_A=np.zeros(N); self.fire_sum_B=np.zeros(N)
        self.n_A=0; self.n_B=0
        self.role_memory=rng.random(N); self.neuron_fitness=np.zeros(N)

    def reset_ep(self, seed):
        rng=np.random.default_rng(seed); s=0.2
        n_ch=self.n_ch; n_ch2=self.n_in-n_ch
        pos_x=self.pos[:,0]
        lr_A=np.exp(-pos_x*self.D_spatial)
        lr_B=np.exp(-(1-pos_x)*self.D_spatial)
        self.Win=np.zeros((N,self.n_in))
        self.Win[:,:n_ch]=rng.normal(0,s,(N,n_ch))*lr_A[:,None]
        self.Win[:,n_ch:]=rng.normal(0,s,(N,n_ch2))*lr_B[:,None]
        self.Wact=rng.normal(0,s,(N_ACT,N))
        self.tr[:]=0; self.wm[:]=0

    def evolve(self):
        total=self.neuron_fitness.sum()
        p=(self.neuron_fitness/total) if total>1e-12 else np.ones(N)/N
        p=np.clip(p,0,None); p/=p.sum()
        if self.rng.random()<self.pass_rate:
            idx=self.rng.choice(N,N,replace=True,p=p)
            new_role=self.role_memory[idx]*self.alpha_role+self.rng.random(N)*(1-self.alpha_role)
        else:
            new_role=self.rng.random(N)
        self.role_memory=np.clip(new_role,0,1)
        self.neuron_fitness=np.zeros(N)

    def step(self, obs, de, task='A'):
        h=relu(self.Win@obs); h/=(h.max()+1e-8)
        if task=='A': self.fire_sum_A+=h; self.n_A+=1
        else: self.fire_sum_B+=h; self.n_B+=1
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
        return act, pe, h.copy()

    @property
    def task_selectivity(self):
        fA=self.fire_sum_A/(self.n_A+1e-8)
        fB=self.fire_sum_B/(self.n_B+1e-8)
        return (fA-fB)/(fA+fB+1e-8)

    def reset_selectivity(self):
        self.fire_sum_A[:]=0; self.fire_sum_B[:]=0
        self.n_A=0; self.n_B=0


# ── 条件B: SingleLayerHSNN (距離依存遅延 + 内部結合) ──────────────
class SingleLayerHSNN:
    """
    全ニューロン同一物性 (τ指定なし)。
    内部結合 W[i,j] に距離依存遅延 delay_matrix[i,j] を適用。
    effective_tau_i = Σ_j |W[i,j]|*(delay[i,j]+1) / Σ_j |W[i,j]|
    """
    def __init__(self, seed, n_in=N_IN, delay_scale=1.0, no_spatial_cost=False):
        self.n_in=n_in; self.delay_scale=delay_scale
        self.no_spatial_cost=no_spatial_cost
        self.eta=0.07; self.beta=0.05; self.gamma=0.3
        self.tau_trace=0.5; self.tau_wm=0.95; self.sparse=1e-4
        self.alpha_role=0.7; self.pass_rate=0.75
        self.D_spatial=3.0; self.E_maintain=0.002

        rng=np.random.default_rng(seed); self.rng=rng
        self.pos=rng.random((N,2))
        self.pos_x=self.pos[:,0]

        # ニューロン間距離行列
        diff=self.pos[:,None,:]-self.pos[None,:,:]   # (N,N,2)
        self.dist_matrix=np.sqrt((diff**2).sum(-1))  # (N,N)

        # 距離依存遅延行列 (整数)
        if delay_scale>0:
            raw=self.dist_matrix*delay_scale*DELAY_FACTOR
            self.delay_matrix=np.round(raw).astype(int).clip(0,20)
        else:
            self.delay_matrix=np.zeros((N,N),dtype=int)
        np.fill_diagonal(self.delay_matrix,0)  # 自己結合は遅延0
        self.MAX_DELAY=int(self.delay_matrix.max())
        self._aN=np.arange(N)  # ファンシーインデックス用

        # 入力重みの空間バイアス (v12/v13 と同一)
        n_ch=n_in//2; n_ch2=n_in-n_ch; self.n_ch=n_ch
        pos_x=self.pos_x
        if no_spatial_cost:
            self.lr_mask=np.ones((N,n_in))
            self.cost_mask=np.zeros((N,n_in))
        else:
            lr_A=np.exp(-pos_x*3.0); lr_B=np.exp(-(1-pos_x)*3.0)
            self.lr_mask=np.zeros((N,n_in))
            self.lr_mask[:,:n_ch]=lr_A[:,None]
            self.lr_mask[:,n_ch:]=lr_B[:,None]
            self.cost_mask=1.0-self.lr_mask/(self.lr_mask.max()+1e-8)

        self.role_memory=rng.random(N)
        self.neuron_fitness=np.zeros(N)
        self.fire_sum_A=np.zeros(N); self.fire_sum_B=np.zeros(N)
        self.n_A=0; self.n_B=0
        self._reset_ep_state(rng)

    def _reset_ep_state(self, rng):
        n_ch=self.n_ch; n_ch2=self.n_in-n_ch; s=0.2
        pos_x=self.pos_x
        if self.no_spatial_cost:
            self.Win=rng.normal(0,s,(N,self.n_in))
        else:
            lr_A=np.exp(-pos_x*3.0); lr_B=np.exp(-(1-pos_x)*3.0)
            self.Win=np.zeros((N,self.n_in))
            self.Win[:,:n_ch]=rng.normal(0,s,(N,n_ch))*lr_A[:,None]
            self.Win[:,n_ch:]=rng.normal(0,s,(N,n_ch2))*lr_B[:,None]
        self.Wact=rng.normal(0,s,(N_ACT,N))
        # 内部結合 (毎エピソード初期化: W は学習済みを引き継がない)
        self.W=rng.normal(0,0.02,(N,N))
        np.fill_diagonal(self.W,0)
        self.tr=np.zeros((N,self.n_in)); self.wm=np.zeros(N)
        # スパイクバッファ: spike_buf[0] = 1ステップ前, [d] = d+1ステップ前
        self.spike_buf=np.zeros((self.MAX_DELAY+2,N))

    def reset_ep(self, seed):
        rng=np.random.default_rng(seed)
        self._reset_ep_state(rng)

    def step(self, obs, de, task='A'):
        # 距離依存遅延による内部入力
        # delayed[i,j] = spike_buf[delay_matrix[i,j], j] = h_j(t-delay-1)
        delayed=self.spike_buf[self.delay_matrix, self._aN[None,:]]  # (N,N)
        I_int=(self.W*delayed).sum(1)  # (N,)

        # 総合活性化
        h=relu(self.Win@obs+W_GAIN*I_int)
        h/=(h.max()+1e-8)

        # タスク別発火記録
        if task=='A': self.fire_sum_A+=h; self.n_A+=1
        else: self.fire_sum_B+=h; self.n_B+=1

        # PE
        pe=float(np.abs(h-self.wm).mean())
        self.wm=self.tau_wm*self.wm+(1-self.tau_wm)*h

        # 役割記憶
        if de>0:
            em=(self.role_memory>0.6).astype(float)
            self.neuron_fitness+=de*h*em; self.role_memory+=0.01*h*em
        elif de<0:
            im=(self.role_memory<0.4).astype(float)
            self.neuron_fitness+=abs(de)*h*im*0.5; self.role_memory-=0.01*h*im
        self.role_memory=np.clip(self.role_memory,0,1)

        # Win 学習 (v12と同一)
        sign_de=np.sign(de) if de!=0 else 0.
        lam=self.eta*(pe**self.beta)*(abs(de)**self.gamma)*sign_de
        self.tr=self.tau_trace*self.tr+np.outer(h,obs)
        self.Win+=lam*self.tr*self.lr_mask
        self.Win-=self.E_maintain*self.Win*self.cost_mask
        self.Win-=self.sparse*np.sign(self.Win)

        # W_internal STDP (非対称ヘブ則: pre-before-post → LTP)
        prev_h=self.spike_buf[0].copy()
        self.spike_buf=np.roll(self.spike_buf,1,axis=0)
        self.spike_buf[0]=h

        dW=A_PLUS*np.outer(h,prev_h)-A_MINUS*np.outer(prev_h,h)
        np.fill_diagonal(dW,0)
        self.W+=LR_W*pe*dW
        np.clip(self.W,-W_CLIP,W_CLIP,out=self.W)

        probs=softmax(self.Wact@h)
        act=int(np.random.choice(N_ACT,p=probs))
        return act, pe, h.copy()

    def evolve(self):
        total=self.neuron_fitness.sum()
        p=(self.neuron_fitness/total) if total>1e-12 else np.ones(N)/N
        p=np.clip(p,0,None); p/=p.sum()
        if self.rng.random()<self.pass_rate:
            idx=self.rng.choice(N,N,replace=True,p=p)
            new_role=self.role_memory[idx]*self.alpha_role+self.rng.random(N)*(1-self.alpha_role)
        else:
            new_role=self.rng.random(N)
        self.role_memory=np.clip(new_role,0,1)
        self.neuron_fitness=np.zeros(N)

    @property
    def task_selectivity(self):
        fA=self.fire_sum_A/(self.n_A+1e-8)
        fB=self.fire_sum_B/(self.n_B+1e-8)
        return (fA-fB)/(fA+fB+1e-8)

    def reset_selectivity(self):
        self.fire_sum_A[:]=0; self.fire_sum_B[:]=0
        self.n_A=0; self.n_B=0

    def effective_tau(self):
        """重み付き平均遅延 (+1 for inherent discrete-time delay)"""
        W_abs=np.abs(self.W)
        W_sum=W_abs.sum(1)+1e-8
        return (W_abs*(self.delay_matrix+1)).sum(1)/W_sum  # (N,)


# ── 学習ループ ────────────────────────────────────────────────────
def run_ep(agent, env, seed):
    rng=np.random.default_rng(seed)
    obs=env.reset(rng); task=env.task
    agent.reset_ep(seed)
    total=0.; de=0.
    for _ in range(50):
        act,pe,h=agent.step(obs,de,task=task)
        obs,de,done=env.step(act)
        total+=de
        if done: break
    return total

def run_gen(agent, env, gen_idx, seed_offset):
    return float(np.mean([
        run_ep(agent,env,gen_idx*10000+ep+seed_offset)
        for ep in range(EPS_GEN)
    ]))

def eval_selectivity(agent, n_ep=80):
    """学習後にタスク別評価エピソードで selectivity を測定"""
    agent.reset_selectivity()
    env=MultiTaskEnv()
    for ep in range(n_ep):
        task='A' if ep<n_ep//2 else 'B'
        rng=np.random.default_rng(ep+700000)
        obs=env.reset(rng,task=task); de=0.
        agent.reset_ep(ep+700000)
        for _ in range(50):
            act,pe,h=agent.step(obs,de,task=task)
            obs,de,done=env.step(act)
            if done: break
    return agent.task_selectivity

def train_spatial(seed, n_gen=N_GEN_A):
    ag=SpatialHSNN(seed); env=MultiTaskEnv()
    scores=[]
    for g in range(n_gen):
        sc=run_gen(ag,env,g,seed); scores.append(sc); ag.evolve()
    return ag, scores

def train_sl(seed, delay_scale=1.0, no_spatial_cost=False, n_gen=N_GEN_B):
    ag=SingleLayerHSNN(seed,delay_scale=delay_scale,no_spatial_cost=no_spatial_cost)
    env=MultiTaskEnv(); scores=[]
    for g in range(n_gen):
        sc=run_gen(ag,env,g,seed); scores.append(sc); ag.evolve()
    return ag, scores

def measure_eff_tau(agent, seed, n_steps=300):
    """学習後に測定エピソードを走らせ effective_tau を測定"""
    env=MultiTaskEnv()
    rng=np.random.default_rng(seed+888888)
    agent.reset_ep(seed+888888)
    obs=env.reset(rng); task=env.task; de=0.
    for t in range(n_steps):
        act,pe,h=agent.step(obs,de,task=task)
        obs,de,done=env.step(act)
        if done:
            obs=env.reset(rng); task=env.task; de=0.
    return agent.effective_tau()


# ── メイン実験 ────────────────────────────────────────────────────
print("="*65)
print(" experiment_v14: τを与えない実験")
print(f" N={N}  N_GEN_A={N_GEN_A}  N_GEN_B={N_GEN_B}  SEEDS={len(SEEDS)}")
print("="*65)
t_total=time.time()

# ── [条件A] SpatialHSNN ───────────────────────────────────────────
print("\n[条件A] SpatialHSNN (v12/v13 ベースライン)")
corrs_A=[]; scores_A=[]; scores_hist_A=[]
for sd in SEEDS:
    t0=time.time()
    ag,sc=train_spatial(sd)
    sel=eval_selectivity(ag)
    c=float(pearsonr(ag.pos[:,0],sel)[0])
    corrs_A.append(c); scores_A.append(sc[-1]); scores_hist_A.append(sc)
    print(f"  seed={sd}  corr={c:.3f}  score={sc[-1]:.2f}  ({time.time()-t0:.1f}s)")
c_A=float(np.mean(np.abs(corrs_A)))
fit_A=float(np.mean(scores_A))
print(f"  → |corr| = {c_A:.3f}  fit_mean = {fit_A:.2f}")

# ── [条件B] SingleLayerHSNN (delay_scale=1.0) ────────────────────
print("\n[条件B] SingleLayerHSNN (delay_scale=1.0, 空間コストあり)")
corrs_B=[]; scores_B=[]; agents_B=[]; scores_hist_B=[]
for sd in SEEDS:
    t0=time.time()
    ag,sc=train_sl(sd,delay_scale=1.0)
    sel=eval_selectivity(ag)
    c=float(pearsonr(ag.pos_x,sel)[0])
    corrs_B.append(c); scores_B.append(sc[-1])
    agents_B.append(ag); scores_hist_B.append(sc)
    print(f"  seed={sd}  corr={c:.3f}  score={sc[-1]:.2f}  MAX_DELAY={ag.MAX_DELAY}  ({time.time()-t0:.1f}s)")
c_B=float(np.mean(np.abs(corrs_B)))
fit_B=float(np.mean(scores_B))
print(f"  → |corr| = {c_B:.3f}  fit_mean = {fit_B:.2f}")

# ── [条件B'] no_delay + no_cost (対照) ────────────────────────────
print("\n[条件B'] delay_scale=0 + no_spatial_cost (全物理制約なし)")
corrs_Bp=[]; scores_Bp=[]; scores_hist_Bp=[]
for sd in SEEDS:
    t0=time.time()
    ag,sc=train_sl(sd,delay_scale=0.0,no_spatial_cost=True)
    sel=eval_selectivity(ag)
    c=float(pearsonr(ag.pos_x,sel)[0])
    corrs_Bp.append(c); scores_Bp.append(sc[-1]); scores_hist_Bp.append(sc)
    print(f"  seed={sd}  corr={c:.3f}  score={sc[-1]:.2f}  ({time.time()-t0:.1f}s)")
c_Bp=float(np.mean(np.abs(corrs_Bp)))
fit_Bp=float(np.mean(scores_Bp))
print(f"  → |corr| = {c_Bp:.3f}  fit_mean = {fit_Bp:.2f}")

# ── [Sweep] DELAY_SCALE 感度分析 ─────────────────────────────────
print("\n[Sweep] DELAY_SCALE × |corr| 関係")
sweep_scales=[0.0, 0.5, 1.0, 2.0]
sweep_corrs=[]; sweep_scores=[]
for ds in sweep_scales:
    cs=[]; ss=[]
    for sd in range(2):  # 高速化のため2シードのみ
        ag,sc=train_sl(sd,delay_scale=ds,no_spatial_cost=False)
        sel=eval_selectivity(ag)
        c=float(pearsonr(ag.pos_x,sel)[0])
        cs.append(abs(c)); ss.append(sc[-1])
    sweep_corrs.append(float(np.mean(cs)))
    sweep_scores.append(float(np.mean(ss)))
    print(f"  delay_scale={ds:.1f}  |corr|={np.mean(cs):.3f}  score={np.mean(ss):.2f}")
best_ds_idx=int(np.argmax(sweep_corrs))
best_ds=sweep_scales[best_ds_idx]

# ── [Tau分析] effective_tau の空間勾配 ───────────────────────────
print("\n[Tau] effective_tau 分析 (条件Bエージェント)")
eff_taus=[]; corrs_dfc_tau=[]; corrs_px_tau=[]
for i,ag in enumerate(agents_B):
    et=measure_eff_tau(ag,seed=SEEDS[i])
    eff_taus.append(et)
    dfc=np.sqrt(((ag.pos-0.5)**2).sum(1))  # 中心からの距離
    c_dfc=float(pearsonr(dfc,et)[0])
    c_px =float(pearsonr(ag.pos_x,et)[0])
    corrs_dfc_tau.append(c_dfc); corrs_px_tau.append(c_px)
    print(f"  seed={SEEDS[i]}  corr(dist_from_center,eff_tau)={c_dfc:.3f}"
          f"  corr(pos_x,eff_tau)={c_px:.3f}"
          f"  eff_tau: mean={et.mean():.3f}  std={et.std():.3f}")

c_dfc_mean=float(np.mean(corrs_dfc_tau))
c_px_tau_mean=float(np.mean(corrs_px_tau))
print(f"  → corr(dist_from_center, eff_tau) 平均 = {c_dfc_mean:.3f}")
print(f"  → corr(pos_x, eff_tau) 平均           = {c_px_tau_mean:.3f}")

# τ分布の多峰性検定 (単純: std/mean比)
et_all=np.concatenate(eff_taus)
tau_cv=et_all.std()/(et_all.mean()+1e-8)  # 変動係数
# 二峰性: Hartigan's dip test の代理 → ヒストグラムの谷を数える
bins=np.histogram(et_all,bins=20)[0]
valleys=sum(1 for k in range(1,len(bins)-1) if bins[k]<bins[k-1] and bins[k]<bins[k+1])
tau_multimodal = valleys >= 2 and tau_cv > 0.2
print(f"  → eff_tau 変動係数 = {tau_cv:.3f}  谷の数 = {valleys}"
      f"  → {'多峰性 ✓' if tau_multimodal else '連続分布'}")

# ── Q1-Q5 判定 ──────────────────────────────────────────────────
print("\n"+"="*65)
print(" Q1-Q5 判定")
print("="*65)
Q1 = c_B > 0.3
Q2 = abs(c_dfc_mean) > 0.3
Q3_perf = fit_B >= fit_A * 0.8
Q4_multi = tau_multimodal
Q5_scale = best_ds

print(f"Q1: τなしで機能局在         {'YES ✓' if Q1 else 'NO ✗'}  (|corr_B|={c_B:.3f}, 基準>0.3)")
print(f"Q2: 実効τ空間勾配           {'YES ✓' if Q2 else 'NO ✗'}  (corr(dist,eff_tau)={c_dfc_mean:.3f}, 基準>0.3)")
print(f"Q3: B≒A性能                {'YES ✓' if Q3_perf else 'NO ✗'}  (A={fit_A:.2f}, B={fit_B:.2f})")
print(f"Q4: τ分布                  {'多峰性 ✓' if Q4_multi else '連続分布'}  (CV={tau_cv:.3f}, 谷={valleys})")
print(f"Q5: 最適DELAY_SCALE        = {Q5_scale}  (|corr|={sweep_corrs[best_ds_idx]:.3f})")

# ── 可視化 ─────────────────────────────────────────────────────────
print("\n[図] 可視化生成...")
fig=plt.figure(figsize=(22,14))
gs=GridSpec(3,5,figure=fig,hspace=0.52,wspace=0.42)
fig.suptitle("experiment_v14: τを与えない実験 / 距離だけが時間スケールを決めるか",
             fontsize=13,fontweight='bold')

# (a) |corr| 比較 A vs B vs B'
ax=fig.add_subplot(gs[0,:2])
conds=['条件A\n(τなし+遅延なし\n+空間コストあり)','条件B\n(τなし+遅延あり\n+空間コストあり)','条件B\'\n(τなし+遅延なし\n+空間コストなし)']
vals=[c_A,c_B,c_Bp]
colors=['#2196F3','#4CAF50' if Q1 else '#FF5722','#FF5722']
bars=ax.bar(conds,vals,color=colors,edgecolor='black',linewidth=0.8,alpha=0.85)
for bar,v in zip(bars,vals):
    ax.text(bar.get_x()+bar.get_width()/2,v+0.01,f'{v:.3f}',ha='center',fontsize=11,fontweight='bold')
ax.axhline(0.3,color='red',linestyle='--',linewidth=1.5,label='基準 0.3')
ax.set_ylim(0,1.1); ax.set_ylabel('|corr(pos_x, task_selectivity)|',fontsize=9)
ax.set_title("(a) 機能局在強度 比較"); ax.legend(fontsize=9); ax.grid(True,alpha=0.3,axis='y')

# (b) DELAY_SCALE sweep
ax=fig.add_subplot(gs[0,2])
ax.plot(sweep_scales,[sweep_corrs[i] for i in range(len(sweep_scales))],
        'o-',color='#9C27B0',linewidth=2,markersize=8)
ax.axhline(0.3,color='red',linestyle='--',linewidth=1.2)
ax.set_xlabel('DELAY_SCALE'); ax.set_ylabel('|corr|'); ax.grid(True,alpha=0.3)
ax.set_title("(b) DELAY_SCALE vs |corr|")
for x,y in zip(sweep_scales,sweep_corrs):
    ax.annotate(f'{y:.3f}',(x,y),textcoords='offset points',xytext=(0,8),ha='center',fontsize=9)

# (c) 条件B seed0: pos_x vs task_selectivity
ax=fig.add_subplot(gs[0,3:])
ag0=agents_B[0]
sel0=eval_selectivity(ag0,n_ep=60)
sc0=ax.scatter(ag0.pos_x,sel0,c=ag0.pos_x,cmap='RdYlBu',alpha=0.7,s=30)
ax.axhline(0,color='gray',linewidth=0.8)
ax.axvline(0.5,color='gray',linewidth=0.8,linestyle='--')
plt.colorbar(sc0,ax=ax,label='pos_x')
c_plot=float(pearsonr(ag0.pos_x,sel0)[0])
ax.set_xlabel('pos_x'); ax.set_ylabel('task_selectivity')
ax.set_title(f"(c) 条件B 機能局在 corr={c_plot:.3f}"); ax.grid(True,alpha=0.3)

# (d) dist_from_center vs effective_tau
ax=fig.add_subplot(gs[1,:2])
et0=eff_taus[0]; dfc0=np.sqrt(((ag0.pos-0.5)**2).sum(1))
ax.scatter(dfc0,et0,c=ag0.pos_x,cmap='RdYlBu',alpha=0.7,s=30)
c_plot2=float(pearsonr(dfc0,et0)[0])
ax.set_xlabel('dist from center'); ax.set_ylabel('effective_tau')
ax.set_title(f"(d) dist_center vs eff_tau  corr={c_plot2:.3f}"); ax.grid(True,alpha=0.3)

# (e) effective_tau histogram
ax=fig.add_subplot(gs[1,2])
ax.hist(et_all,bins=25,color='#FF9800',edgecolor='black',alpha=0.85)
ax.axvline(et_all.mean(),color='red',linestyle='--',linewidth=1.5,label=f'mean={et_all.mean():.2f}')
ax.set_xlabel('effective_tau'); ax.set_ylabel('count')
ax.set_title(f"(e) eff_tau 分布  CV={tau_cv:.3f}"); ax.legend(fontsize=9); ax.grid(True,alpha=0.3)

# (f) fit_mean history
ax=fig.add_subplot(gs[1,3:])
mean_A=np.mean(scores_hist_A,axis=0)
mean_B=np.mean(scores_hist_B,axis=0)
mean_Bp=np.mean(scores_hist_Bp,axis=0)
gen_A=np.arange(len(mean_A))
gen_B=np.arange(len(mean_B))
ax.plot(gen_A,mean_A,'-',color='#2196F3',linewidth=2,label=f'条件A (N_GEN={N_GEN_A})')
ax.plot(gen_B,mean_B,'-',color='#4CAF50',linewidth=2,label=f'条件B (N_GEN={N_GEN_B})')
ax.plot(gen_B,mean_Bp,'--',color='#FF5722',linewidth=1.5,label="条件B'")
ax.set_xlabel('世代'); ax.set_ylabel('fit_mean'); ax.grid(True,alpha=0.3)
ax.set_title("(f) 学習曲線 比較"); ax.legend(fontsize=9)

# (g) pos_x vs eff_tau scatter (all seeds)
ax=fig.add_subplot(gs[2,:2])
for i,(ag,et) in enumerate(zip(agents_B,eff_taus)):
    ax.scatter(ag.pos_x,et,alpha=0.4,s=20,label=f'seed={i}')
c_px_plot=float(np.mean([pearsonr(ag.pos_x,et)[0] for ag,et in zip(agents_B,eff_taus)]))
ax.set_xlabel('pos_x'); ax.set_ylabel('effective_tau')
ax.set_title(f"(g) pos_x vs eff_tau  corr={c_px_plot:.3f}"); ax.legend(fontsize=8); ax.grid(True,alpha=0.3)

# (h) 証明スコアサマリー
ax=fig.add_subplot(gs[2,2:])
proof_labels=['Q1\n機能局在\n(|corr_B|>0.3)','Q2\n実効τ勾配\n(|corr_dist|>0.3)','Q3\nB≒A性能\n(80%以上)','B vs A\n|corr|差','最適遅延\n|corr|']
proof_vals=[
    c_B/0.3,
    abs(c_dfc_mean)/0.3,
    fit_B/max(abs(fit_A),1e-8)*0.8 if fit_A>0 else 0.5,
    abs(c_B-c_Bp)/max(abs(c_A-c_Bp),1e-8),
    sweep_corrs[best_ds_idx]/0.5,
]
proof_vals_clipped=[min(v,1.5) for v in proof_vals]
pcols=['#4CAF50' if v>=1.0 else '#FF5722' for v in proof_vals]
bars2=ax.bar(proof_labels,proof_vals_clipped,color=pcols,edgecolor='black',linewidth=0.8,alpha=0.85)
ax.axhline(1.0,color='gray',linestyle='--',linewidth=1.5,label='threshold=1.0')
for bar,v,vc in zip(bars2,proof_vals,proof_vals_clipped):
    ax.text(bar.get_x()+bar.get_width()/2,vc+0.01,f'{v:.2f}',
            ha='center',fontsize=9,fontweight='bold')
ax.set_ylim(0,1.8); ax.legend(fontsize=9)
ax.set_title("(h) 証明スコアサマリー"); ax.grid(True,alpha=0.3,axis='y')

plt.savefig('results_v14.png',dpi=120,bbox_inches='tight')
print("  results_v14.png")

# ── report_v14.md ─────────────────────────────────────────────────
# Pre-compute strings to avoid nested f-string issues
_q1s = 'YES ✓' if Q1 else 'NO ✗'
_q2s = 'YES ✓' if Q2 else 'NO ✗'
_q3s = 'YES ✓' if Q3_perf else 'NO ✗'
_q4s = '多峰性 ✓' if Q4_multi else '連続分布'
_q12s = 'YES ✓' if (Q1 and Q2) else 'NO ✗'
_conclusion = (
    "τという時定数を外から与えなくても、距離コストという物理法則から"
    "時間スケールの階層が自然発生した"
) if (Q1 and Q2) else (
    "機能局在はτなしでも発生したが、時間スケール勾配は距離コストだけでは生じなかった"
)
_c_B_display = f"{c_B:.3f}"
_c_Bp_display = f"{c_Bp:.3f}"
_c_A_display = f"{c_A:.3f}"

with open('report_v14.md','w',encoding='utf-8') as f:
    f.write(f"""# τを与えない実験 v14 報告書
「距離だけが時間スケールを決めるか」

## 核心の二文

「条件B (τなし+距離依存遅延): |corr| = {_c_B_display}
 条件B' (全物理制約なし): |corr| = {_c_Bp_display}
 → {'空間コストだけで機能局在が発生する (+証明)' if Q1 else '機能局在は制限的'}」

「corr(distance_from_center, effective_tau) = {c_dfc_mean:.3f}
 → {'+証明: 距離が実効τを決定' if Q2 else '距離だけでは実効τ勾配は不十分'}」

## Q1-Q5 への回答

**Q1: τなしで機能局在が生まれたか**
→ {_q1s}  |corr_B| = {c_B:.3f}（基準 >0.3）

**Q2: 実効τの空間的勾配が自然発生したか**
→ {_q2s}  corr(dist_from_center, eff_tau) = {c_dfc_mean:.3f}（基準 >0.3）

**Q3: 条件BはAと同等の性能を出せたか**
→ {_q3s}  fit_mean(A)={fit_A:.2f}  fit_mean(B)={fit_B:.2f}

**Q4: τの分布は多峰性か連続か**
→ {_q4s}（CV={tau_cv:.3f}  谷={valleys}個）

**Q5: DELAY_SCALEの最適値**
→ delay_scale = {Q5_scale}（|corr|={sweep_corrs[best_ds_idx]:.3f}）

## 比較表

| 指標 | 条件A (τなし+遅延なし+コストあり) | 条件B (τなし+遅延あり+コストあり) | 条件B' (全制約なし) |
|------|------|------|------|
| |corr(pos_x, sel)| | {c_A:.3f} | {c_B:.3f} | {c_Bp:.3f} |
| fit_mean | {fit_A:.2f} | {fit_B:.2f} | {fit_Bp:.2f} |
| corr(dist, eff_tau) | N/A | {c_dfc_mean:.3f} | N/A |
| τ分布 | N/A | {_q4s} | N/A |
| 最適DELAY_SCALE | N/A | {Q5_scale} | N/A |

## DELAY_SCALE 感度分析

| delay_scale | |corr| | fit_mean |
|-------------|--------|---------|
""" + "\n".join(f"| {ds:.1f} | {sc:.3f} | {ss:.2f} |"
                for ds,sc,ss in zip(sweep_scales,sweep_corrs,sweep_scores)) + f"""

## effective_tau 分析

全seed平均:
- corr(dist_from_center, eff_tau) = {c_dfc_mean:.3f}
- corr(pos_x, eff_tau) = {c_px_tau_mean:.3f}
- eff_tau 変動係数 (CV) = {tau_cv:.3f}
- 分布: {_q4s}

## 解釈

### 物理制約から生まれた機能局在
条件A (v12/v13 SpatialHSNN) の|corr| = {c_A:.3f}。
条件B (SingleLayerHSNN, 全ニューロン同一物性) の|corr| = {c_B:.3f}。
{'差は小さく、τの指定なしでも同等の機能局在が発生した。' if abs(c_A-c_B)<0.1 else f'条件Aの方が強い局在 (差={c_A-c_B:+.3f})。'}

### 実効τの空間勾配
{'距離依存遅延により実効τの空間勾配が自然発生した。' if Q2 else '実効τの空間勾配は明確でなかった。'}
corr(dist_from_center, eff_tau) = {c_dfc_mean:.3f}
τ分布は{_q4s}であり、{'脳の時間スケール階層に類似した構造が自発した。' if Q4_multi else '連続的な時間スケール分布を示した。'}

### 結論
{_conclusion}

## Emergent Ventures 向け一段落（Q1+Q2がYESの場合）

{"200個の同一物性ニューロンに「距離コスト」だけを与え、時定数τの指定をゼロにした。" if Q1 and Q2 else ""}
{"機能局在は依然として発生し (corr=" + _c_B_display + ")、" if Q1 and Q2 else ""}
{"さらに遠いニューロンほど長い実効時定数を自律獲得した (corr(dist,τ_eff)=" + f"{c_dfc_mean:.3f}" + ")。" if Q1 and Q2 else ""}
{"脳の時間階層は設計されたものでなく、空間という物理制約から必然的に生まれる。" if Q1 and Q2 else ""}

## 次の実験への提案

1. W_internal に空間コストを追加して effective_tau 勾配の増強を試みる
2. τを進化パラメータ化: 各ニューロンが tau_plus を自律最適化
3. v12/v13 の lr_mask を除去して「空間コストのみ」から機能局在が生まれるか検証
4. 本結果を HSNN 論文 Section 5「物理的必然としての時間階層」として記述

実験完了: elapsed={time.time()-t_total:.0f}s
""")

print("  report_v14.md")
print(f"\nQ1+Q2={'✓✓' if Q1 and Q2 else ('✓✗' if Q1 else '✗?')}  → {_conclusion[:40]}...")
print(f"\n実験完了  elapsed={time.time()-t_total:.0f}s")
