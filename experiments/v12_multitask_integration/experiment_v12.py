#!/usr/bin/env python3
"""
experiment_v12.py  複数タスク統合: ごくシンプルな器官のみの連携
「識別子なしで、空間的な機能局在が生まれるか」

設計哲学:
  与えるもの: 距離コスト・エネルギー代謝・STDP・淘汰
  与えないもの: 「今どちらのタスクか」という識別子

仮説: タスクAの入力チャンネル (CH_A, dim 0-8) とタスクBのチャンネル
      (CH_B, dim 9-17) が空間的に分離した領域で処理される

五つの問い:
  Q1: task_selectivity の分布が二峰性を示すか
  Q2: corr(pos_x, task_selectivity) > 0.3 (空間的分離)
  Q3: 捕食者の移動間隔 T が役割分担に影響するか
  Q4: 識別子なしで役割分担が起きたか (with/without ID比較)
  Q5: タスク切り替えへの適応速度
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
    return (float(np.corrcoef(x,y)[0,1]), 0.)

from multitask_env import MultiTaskEnv, MultiTaskEnvWithID, N_IN

OBS_DIM_ID = N_IN + 1  # 識別子ありの場合
N      = 200           # ニューロン数
N_ACT  = 4
EPS_GEN  = 12
N_GEN    = 60          # 世代数
SEEDS    = list(range(4))

def relu(x):    return np.maximum(0, x)
def softmax(x): e=np.exp(x-x.max()); return e/(e.sum()+1e-10)

# ── 空間的 HSNN ───────────────────────────────────────────────────
class SpatialHSNN:
    """
    200ニューロンを [0,1]² の2次元空間に配置。

    空間バイアス初期化:
      CH_A (dim 0-8): 左側ニューロン (pos_x<0.5) が低コスト・高 lr
      CH_B (dim 9-17): 右側ニューロン (pos_x>0.5) が低コスト・高 lr

    空間コスト:
      形成コスト: lr_mask の逆を重みの学習率スケールとして作用
      維持コスト: 毎ステップ |W| × dist_cost × E_MAINTAIN の緩やかな減衰

    タスク選択性 (記録のみ、学習に影響しない):
      fire_sum_A[i] / n_A[i]: タスクAでのニューロン i の平均発火
      fire_sum_B[i] / n_B[i]: タスクBでのニューロン i の平均発火
    """
    def __init__(self, seed, n_in=N_IN,
                 eta=0.07, beta=0.05, gamma=0.3,
                 tau_trace=0.5, tau_wm=0.95, sparse=1e-4,
                 alpha_role=0.7, pass_rate=0.75,
                 D_spatial=3.0, E_maintain=0.002):

        self.n_in = n_in
        self.eta=eta; self.beta=beta; self.gamma=gamma
        self.tau_trace=tau_trace; self.tau_wm=tau_wm; self.sparse=sparse
        self.alpha_role=alpha_role; self.pass_rate=pass_rate
        self.D_spatial=D_spatial; self.E_maintain=E_maintain

        rng = np.random.default_rng(seed)
        self.rng = rng

        # 空間座標
        self.pos = rng.random((N, 2))
        pos_x = self.pos[:, 0]

        # 各入力次元への学習率マスク
        # CH_A (dim 0..N_CH-1): 左側 (pos_x小) ほど接続しやすい
        # CH_B (dim N_CH..2N_CH-1): 右側 (pos_x大) ほど接続しやすい
        n_ch  = n_in // 2       # 前半 (CH_A)
        n_ch2 = n_in - n_ch    # 後半 (CH_B + 識別子ありの場合は1次元余分)
        self.n_ch = n_ch
        lr_A = np.exp(-pos_x * D_spatial)          # 左側が高い
        lr_B = np.exp(-(1-pos_x) * D_spatial)      # 右側が高い
        self.lr_mask = np.zeros((N, n_in))
        self.lr_mask[:, :n_ch]  = lr_A[:, None]
        self.lr_mask[:, n_ch:]  = lr_B[:, None]

        # 維持コストマスク: lr_mask の逆 = 距離に比例
        self.cost_mask = 1.0 - self.lr_mask / (self.lr_mask.max() + 1e-8)

        # 重み初期化 (空間バイアス込み)
        s = 0.2
        self.Win  = np.zeros((N, n_in))
        self.Win[:, :n_ch]  = rng.normal(0, s, (N, n_ch))  * lr_A[:, None]
        self.Win[:, n_ch:]  = rng.normal(0, s, (N, n_ch2)) * lr_B[:, None]
        self.Wact = rng.normal(0, s, (N_ACT, N))
        self.tr   = np.zeros((N, n_in))
        self.wm   = np.zeros(N)

        # タスク別発火量記録
        self.fire_sum_A = np.zeros(N)
        self.fire_sum_B = np.zeros(N)
        self.n_A = 0; self.n_B = 0

        # 役割記憶 + ニューロン適合度
        self.role_memory    = rng.random(N)
        self.neuron_fitness = np.zeros(N)

    def reset_ep(self, seed):
        rng = np.random.default_rng(seed); s = 0.2
        n_ch = self.n_in // 2
        pos_x = self.pos[:, 0]
        lr_A  = np.exp(-pos_x * self.D_spatial)
        lr_B  = np.exp(-(1-pos_x) * self.D_spatial)
        n_ch  = self.n_ch
        n_ch2 = self.n_in - n_ch
        self.Win = np.zeros((N, self.n_in))
        self.Win[:, :n_ch]  = rng.normal(0, s, (N, n_ch))  * lr_A[:, None]
        self.Win[:, n_ch:]  = rng.normal(0, s, (N, n_ch2)) * lr_B[:, None]
        self.Wact = rng.normal(0, s, (N_ACT, N))
        self.tr[:] = 0; self.wm[:] = 0

    def evolve(self):
        total = self.neuron_fitness.sum()
        p = (self.neuron_fitness/total) if total>1e-12 else np.ones(N)/N
        p = np.clip(p, 0, None); p /= p.sum()
        if self.rng.random() < self.pass_rate:
            idx = self.rng.choice(N, N, replace=True, p=p)
            new_role = (self.role_memory[idx]*self.alpha_role +
                        self.rng.random(N)*(1-self.alpha_role))
        else:
            new_role = self.rng.random(N)
        self.role_memory    = np.clip(new_role, 0, 1)
        self.neuron_fitness = np.zeros(N)

    def step(self, obs, de, task='A'):
        h = relu(self.Win @ obs); h /= (h.max()+1e-8)

        # タスク別発火記録
        if task == 'A':
            self.fire_sum_A += h; self.n_A += 1
        else:
            self.fire_sum_B += h; self.n_B += 1

        # PE
        pe = float(np.abs(h - self.wm).mean())
        self.wm = self.tau_wm*self.wm + (1-self.tau_wm)*h

        # ニューロン適合度 + 役割記憶
        if de > 0:
            em = (self.role_memory>0.6).astype(float)
            self.neuron_fitness += de*h*em
            self.role_memory    += 0.01*h*em
        elif de < 0:
            im = (self.role_memory<0.4).astype(float)
            self.neuron_fitness += abs(de)*h*im*0.5
            self.role_memory    -= 0.01*h*im
        self.role_memory = np.clip(self.role_memory, 0, 1)

        # 学習: 空間コスト付き
        sign_de = np.sign(de) if de != 0 else 0.
        lam = self.eta*(pe**self.beta)*(abs(de)**self.gamma)*sign_de
        self.tr  = self.tau_trace*self.tr + np.outer(h, obs)
        self.Win += lam * self.tr * self.lr_mask
        # 維持コスト (遠い強い接続を緩やかに減衰)
        self.Win -= self.E_maintain * self.Win * self.cost_mask
        # スパース正則化
        self.Win -= self.sparse * np.sign(self.Win)

        probs = softmax(self.Wact@h)
        act   = int(np.random.choice(N_ACT, p=probs))
        return act, pe, h.copy()

    @property
    def task_selectivity(self):
        fA = self.fire_sum_A / (self.n_A + 1e-8)
        fB = self.fire_sum_B / (self.n_B + 1e-8)
        return (fA - fB) / (fA + fB + 1e-8)

    def reset_selectivity(self):
        self.fire_sum_A[:] = 0; self.fire_sum_B[:] = 0
        self.n_A = 0; self.n_B = 0

    def locality_score(self):
        """W行列の局所性: |W[i,j]| × cost[i,j] の平均 (低いほど局所的)"""
        w_abs = np.abs(self.Win)
        w_sum = w_abs.sum()
        if w_sum < 1e-10: return 0.
        return float((w_abs * self.cost_mask).sum() / w_sum)


# ── エピソード・世代実行 ──────────────────────────────────────────
def run_ep(agent, env, seed):
    rng = np.random.default_rng(seed)
    obs = env.reset(rng)
    task = env.task
    agent.reset_ep(seed)
    total = 0.; de = 0.
    for _ in range(50):
        act, pe, _ = agent.step(obs, de, task=task)
        obs, de, done = env.step(act)
        total += de
        if done: break
    return total

def run_gen(agent, env, gen_idx, seed_offset):
    return float(np.mean([
        run_ep(agent, env, gen_idx*10000+ep+seed_offset)
        for ep in range(EPS_GEN)
    ]))

def train_agent(seed, n_in=N_IN, T_move=3):
    """N_GEN世代の混合タスク学習"""
    ag  = SpatialHSNN(seed, n_in=n_in)
    env = MultiTaskEnv(T_move=T_move) if n_in == N_IN else MultiTaskEnvWithID()
    scores = []
    locality_history = []
    for g in range(N_GEN):
        sc = run_gen(ag, env, g, seed)
        scores.append(sc)
        locality_history.append(ag.locality_score())
        ag.evolve()
    return ag, scores, locality_history

# ── Q1 + Q2: タスク選択性と空間分離 ─────────────────────────────
def spatial_clustering_score(pos_x, selectivity, threshold=0.3):
    """
    タスクA担当 (sel>+thresh) とタスクB担当 (sel<-thresh) の
    空間的クラスタリング度:
      between_dist / within_dist が大きいほど空間分離が強い
    """
    A_mask = selectivity >  threshold
    B_mask = selectivity < -threshold
    if A_mask.sum() < 3 or B_mask.sum() < 3:
        return 0.
    px_A = pos_x[A_mask]; px_B = pos_x[B_mask]
    within_A = float(np.std(px_A))
    within_B = float(np.std(px_B))
    between  = float(abs(px_A.mean() - px_B.mean()))
    denom = within_A + within_B
    return between / (denom + 1e-8)

def is_bimodal(sel, threshold=0.3, frac=0.08):
    nA = (sel > threshold).sum()
    nB = (sel < -threshold).sum()
    return nA >= frac*N and nB >= frac*N

# ── メイン実験 ────────────────────────────────────────────────────
print("="*65)
print(" experiment_v12: 複数タスク統合 / 識別子なし機能局在")
print(f" N={N}  世代={N_GEN}  EPS_GEN={EPS_GEN}  SEEDS={len(SEEDS)}")
print("="*65)
t_total = time.time()

# ── 主訓練 (Q1, Q2) ───────────────────────────────────────────────
print("\n[Q1+Q2] 主訓練: 識別子なし複合タスク (T_move=3)")
agents_main, all_sel, all_pos_x = [], [], []
for s in SEEDS:
    t0 = time.time()
    ag, scores, lh = train_agent(s)
    ag.reset_selectivity()
    env_eval = MultiTaskEnv()
    # 評価: 各タスク100エピソードで発火を計測
    for ep in range(100):
        rng_e = np.random.default_rng(ep + s*50000)
        task  = 'A' if ep < 50 else 'B'
        obs   = env_eval.reset(rng_e, task=task)
        de = 0.
        ag.reset_ep(ep + s*50000)
        for _ in range(50):
            act, pe, _ = ag.step(obs, de, task=task)
            obs, de, done = env_eval.step(act)
            if done: break
    sel   = ag.task_selectivity
    pos_x = ag.pos[:, 0]
    all_sel.append(sel); all_pos_x.append(pos_x)
    agents_main.append(ag)
    bimod = is_bimodal(sel)
    try: corr_x = float(pearsonr(pos_x, sel)[0])
    except: corr_x = 0.
    clust = spatial_clustering_score(pos_x, sel)
    print(f"  seed={s}: bimodal={'YES' if bimod else 'NO'}  "
          f"corr_x={corr_x:.3f}  clust={clust:.3f}  "
          f"score_last={scores[-1]:.1f}  elapsed={time.time()-t0:.0f}s")

mean_sel  = np.mean(all_sel, axis=0)
mean_px   = np.mean(all_pos_x, axis=0)
try: mean_corr = float(pearsonr(mean_px, mean_sel)[0])
except: mean_corr = 0.
mean_clust = spatial_clustering_score(mean_px, mean_sel)
q1_pass    = is_bimodal(mean_sel)
q2_pass    = abs(mean_corr) > 0.3

print(f"\n  [全seed平均]")
print(f"  Q1 二峰性: {'YES ✓' if q1_pass else 'NO ✗'}  "
      f"(A担当: {(mean_sel>0.3).sum()}, B担当: {(mean_sel<-0.3).sum()}, 中間: {((mean_sel>=-0.3)&(mean_sel<=0.3)).sum()})")
print(f"  Q2 空間分離: {'YES ✓' if q2_pass else 'NO ✗'}  corr(pos_x, sel)={mean_corr:.3f}  clust={mean_clust:.3f}")

# ── Q3: 捕食者の移動間隔 T の影響 ───────────────────────────────
print("\n[Q3] T_move の影響 (T=1,3,7,15)")
T_list = [1, 3, 7, 15]
q3_results = {}
for T in T_list:
    corrs, clusts = [], []
    for s in SEEDS[:3]:
        ag, scores, _ = train_agent(s, T_move=T)
        ag.reset_selectivity()
        env_e = MultiTaskEnv(T_move=T)
        for ep in range(60):
            task = 'A' if ep < 30 else 'B'
            obs  = env_e.reset(np.random.default_rng(ep+s*20000), task=task)
            de = 0.; ag.reset_ep(ep+s*20000)
            for _ in range(50):
                act,pe,_ = ag.step(obs,de,task=task)
                obs,de,done = env_e.step(act)
                if done: break
        sel = ag.task_selectivity; px = ag.pos[:,0]
        try: c = float(pearsonr(px, sel)[0])
        except: c = 0.
        corrs.append(c); clusts.append(spatial_clustering_score(px, sel))
    q3_results[T] = dict(corr=float(np.mean(corrs)), clust=float(np.mean(clusts)))
    print(f"  T={T:2d}: corr={np.mean(corrs):.3f}  clust={np.mean(clusts):.3f}")
best_T = max(q3_results, key=lambda k: abs(q3_results[k]['corr']))
print(f"  Q3 最適 T = {best_T}  (|corr|最大: {q3_results[best_T]['corr']:.3f})")

# ── Q4: 識別子あり vs なし ────────────────────────────────────────
print("\n[Q4] 識別子あり vs なし")
corrs_id, corrs_noid = [], []
for s in SEEDS[:3]:
    # 識別子あり
    ag_id = SpatialHSNN(s, n_in=OBS_DIM_ID)
    env_id = MultiTaskEnvWithID()
    for g in range(N_GEN):
        run_gen(ag_id, env_id, g, s*40000)
        ag_id.evolve()
    ag_id.reset_selectivity()
    env_e = MultiTaskEnvWithID()
    for ep in range(60):
        task = 'A' if ep < 30 else 'B'
        obs  = env_e.reset(np.random.default_rng(ep+s*30000), task=task)
        de=0.; ag_id.reset_ep(ep+s*30000)
        for _ in range(50):
            act,pe,_ = ag_id.step(obs,de,task=task)
            obs,de,done = env_e.step(act)
            if done: break
    sel_id = ag_id.task_selectivity; px_id = ag_id.pos[:,0]
    try: c_id = float(pearsonr(px_id, sel_id)[0])
    except: c_id = 0.
    corrs_id.append(c_id)
    corrs_noid.append(float(pearsonr(all_pos_x[s], all_sel[s])[0])
                      if s < len(all_sel) else 0.)

c_id_mean   = float(np.mean(corrs_id))
c_noid_mean = float(np.mean(corrs_noid))
q4_diff = abs(c_noid_mean) - abs(c_id_mean)
print(f"  識別子あり corr={c_id_mean:.3f}")
print(f"  識別子なし corr={c_noid_mean:.3f}")
print(f"  差 (なし-あり): {q4_diff:+.3f}")
q4_pass = abs(c_noid_mean) > 0.15
print(f"  Q4 判定: 識別子なしでも役割分担={'YES ✓' if q4_pass else 'NO ✗'}")

# ── Q5: タスク切り替え適応速度 ───────────────────────────────────
print("\n[Q5] タスク切り替え適応速度")
switch_scores = {'trained':[], 'cold':[]}
for s in SEEDS:
    ag = agents_main[s]
    env = MultiTaskEnv()
    rng = np.random.default_rng(s*60000)
    # 前半タスクA、切り替えてタスクB
    ag.reset_ep(s*60000)
    obs = env.reset(rng, task='A')
    de=0.; scores_before, scores_after = [], []
    task_now = 'A'
    for step in range(60):
        if step == 30:
            _, obs = env.switch_task('B', rng)
            task_now = 'B'; de = 0.
        act,pe,_ = ag.step(obs, de, task=task_now)
        obs, de, done = env.step(act)
        if step < 30:  scores_before.append(de)
        else:           scores_after.append(de)
        if done:
            if task_now == 'A': obs = env.reset(rng, task='A')
            else:                obs = env.reset(rng, task='B')
    switch_scores['trained'].append(float(np.mean(scores_after)))

    # コールドスタート (タスクBのみ)
    ag_c = SpatialHSNN(s+10000)
    ag_c.reset_ep(s+10000)
    env_c = MultiTaskEnv()
    obs_c = env_c.reset(np.random.default_rng(s+10000), task='B')
    de_c=0.; scores_cold = []
    for step in range(30):
        act,pe,_ = ag_c.step(obs_c, de_c, task='B')
        obs_c, de_c, done_c = env_c.step(act)
        scores_cold.append(de_c)
        if done_c: obs_c = env_c.reset(np.random.default_rng(s+10000+step), task='B')
    switch_scores['cold'].append(float(np.mean(scores_cold)))

sw_trained = float(np.mean(switch_scores['trained']))
sw_cold    = float(np.mean(switch_scores['cold']))
q5_diff    = sw_trained - sw_cold
q5_pass    = q5_diff > 0.3
print(f"  切り替え後スコア: {sw_trained:.2f}  cold start: {sw_cold:.2f}  差: {q5_diff:+.2f}")
print(f"  Q5 判定: {'YES ✓' if q5_pass else 'NO ✗'}")

# ── 可視化 ────────────────────────────────────────────────────────
print("\n[図] 可視化生成...")
fig = plt.figure(figsize=(18, 12))
gs  = GridSpec(3, 4, figure=fig, hspace=0.50, wspace=0.38)
fig.suptitle("experiment_v12: Spatial Functional Localization (No Task ID)",
             fontsize=13, fontweight='bold')

# (a) 空間マップ: pos_x, pos_y で色=selectivity
ax = fig.add_subplot(gs[0, :2])
px = mean_px; py = np.mean([ag.pos[:,1] for ag in agents_main], axis=0)
sc = ax.scatter(px, py, c=mean_sel, cmap='RdBu_r', vmin=-1, vmax=1,
                s=30, alpha=0.8, edgecolors='none')
plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label='task_selectivity')
ax.axvline(0.5, color='k', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel("pos_x (left=CH_A biased, right=CH_B biased)")
ax.set_ylabel("pos_y")
ax.set_title(f"(a) Q2: Spatial Map of Task Selectivity\ncorr(x,sel)={mean_corr:.3f}, clust={mean_clust:.3f}")
# テキストラベル
ax.text(0.1, 0.95, 'CH_A\nbias', transform=ax.transAxes, ha='center', fontsize=9,
        color='blue', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
ax.text(0.9, 0.95, 'CH_B\nbias', transform=ax.transAxes, ha='center', fontsize=9,
        color='red', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

# (b) selectivity ヒストグラム (Q1)
ax = fig.add_subplot(gs[0, 2])
ax.hist(mean_sel, bins=25, color='steelblue', alpha=0.8, edgecolor='white', linewidth=0.5)
ax.axvline(0.3,  color='blue', linestyle='--', linewidth=1.5, label='A (+0.3)')
ax.axvline(-0.3, color='red',  linestyle='--', linewidth=1.5, label='B (-0.3)')
ax.set_xlabel("task_selectivity"); ax.set_ylabel("count")
ax.set_title(f"(b) Q1: Selectivity Distribution\nbimodal={'YES' if q1_pass else 'NO'}")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# (c) Q3: T_move vs clustering
ax = fig.add_subplot(gs[0, 3])
t_vals = T_list
c_vals = [q3_results[t]['corr'] for t in t_vals]
ax.bar([str(t) for t in t_vals], np.abs(c_vals),
       color='mediumpurple', alpha=0.8, edgecolor='black')
ax.set_xlabel("T_predator_move"); ax.set_ylabel("|corr(pos_x, sel)|")
ax.set_title(f"(c) Q3: T_move vs Spatial Separation\nbest T={best_T}")
ax.grid(True, alpha=0.3, axis='y')

# (d) 重みの局所性推移 (seed=0)
ax = fig.add_subplot(gs[1, 0])
_, scores_s0, lh_s0 = train_agent(0)
ax.plot(lh_s0, color='darkorange', linewidth=2)
ax.set_xlabel("Generation"); ax.set_ylabel("Locality score (lower=more local)")
ax.set_title("(d) Weight Locality over Training")
ax.grid(True, alpha=0.3)

# (e) Q4: identifier comparison
ax = fig.add_subplot(gs[1, 1])
cats = ['No ID\n(v12)', 'With ID\n(ctrl)']
vals = [abs(c_noid_mean), abs(c_id_mean)]
colors_q4 = ['#4CAF50' if q4_pass else '#FF5722', '#9E9E9E']
bars = ax.bar(cats, vals, color=colors_q4, edgecolor='black', linewidth=0.8, alpha=0.85)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.01, f'{v:.3f}',
            ha='center', fontsize=10, fontweight='bold')
ax.set_ylabel("|corr(pos_x, selectivity)|")
ax.set_title(f"(e) Q4: No-ID vs With-ID\ndiff={q4_diff:+.3f}")
ax.set_ylim(0, max(vals)+0.1); ax.grid(True, alpha=0.3, axis='y')

# (f) Q5: task switching
ax = fig.add_subplot(gs[1, 2])
ax.boxplot([switch_scores['trained'], switch_scores['cold']],
           tick_labels=['After A-to-B\nswitch', 'Cold start\n(B only)'],
           patch_artist=True,
           boxprops=dict(facecolor='steelblue', alpha=0.7),
           medianprops=dict(color='black', linewidth=2))
ax.set_ylabel("Score (Task B)"); ax.set_title(f"(f) Q5: Adaptation to Switch\ndiff={q5_diff:+.2f}")
ax.grid(True, alpha=0.3, axis='y')

# (g) 学習曲線 (Task A のみのエピソードでのスコア推移)
ax = fig.add_subplot(gs[1, 3])
_, sc_main, _ = train_agent(0)
ax.plot(sc_main, color='steelblue', linewidth=2, alpha=0.8)
ax.set_xlabel("Generation"); ax.set_ylabel("Mean score (mixed task)")
ax.set_title("(g) Training Curve (seed=0)")
ax.grid(True, alpha=0.3)

# (h) Q1-Q5 サマリーバー
ax = fig.add_subplot(gs[2, :])
q_labels = ['Q1\n二峰性', 'Q2\n空間分離\ncorr', 'Q3\n最適T存在', 'Q4\nID不要', 'Q5\n切替適応']
q_vals   = [
    (mean_sel > 0.3).sum() / N + (mean_sel < -0.3).sum() / N,
    abs(mean_corr),
    max(abs(q3_results[T]['corr']) for T in T_list),
    abs(c_noid_mean),
    (sw_trained - sw_cold + 2.) / 4.,
]
q_colors = ['#4CAF50' if v > 0.3 else '#FF5722' for v in q_vals]
bars = ax.bar(q_labels, q_vals, color=q_colors, edgecolor='black',
              linewidth=0.8, alpha=0.85, width=0.6)
ax.axhline(0.3, color='gray', linestyle='--', linewidth=1.5, label='基準 0.3')
for bar, v, lbl in zip(bars, q_vals, ['YES' if v>0.3 else 'NO' for v in q_vals]):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.01, f'{v:.2f}\n({lbl})',
            ha='center', fontsize=9, fontweight='bold')
ax.set_ylim(0, 1.0); ax.set_ylabel("Score (normalized)")
ax.set_title("(h) Q1-Q5 Summary"); ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

plt.savefig('results_v12.png', dpi=120, bbox_inches='tight')
print("  results_v12.png")

# ── report_v12.md ─────────────────────────────────────────────────
n_A_neurons = int((mean_sel > 0.3).sum())
n_B_neurons = int((mean_sel < -0.3).sum())
n_mid       = N - n_A_neurons - n_B_neurons

with open('report_v12.md', 'w', encoding='utf-8') as f:
    f.write(f"""# 複数タスク統合実験 v12 報告書
「ごくシンプルな器官のみの連携で機能局在が生まれるか」

## 核心の一文

{'タスク別の空間的役割分担が自然発生した:' if q1_pass or q2_pass else 'タスク別役割分担の発生は限定的:'}
task_selectivity の二峰性 {'YES' if q1_pass else 'NO'}
spatial_clustering_score = {mean_clust:.3f}
corr(pos_x, task_selectivity) = {mean_corr:.3f}

## 五つの問いへの回答

**Q1: task_selectivity の分布が二峰性を示すか**
→ **{'YES ✓' if q1_pass else 'NO ✗'}**
  タスクA担当 (sel>+0.3): {n_A_neurons}ニューロン ({n_A_neurons/N:.0%})
  タスクB担当 (sel<-0.3): {n_B_neurons}ニューロン ({n_B_neurons/N:.0%})
  中間 (-0.3～+0.3):       {n_mid}ニューロン ({n_mid/N:.0%})

**Q2: 役割分担が空間的に分離しているか**
→ **{'YES ✓' if q2_pass else 'NO ✗'}**
  corr(pos_x, task_selectivity) = {mean_corr:.3f}（基準 >0.3）
  spatial_clustering_score = {mean_clust:.3f}

**Q3: 捕食者移動間隔 T が役割分担に影響するか**
→ 最適 T = {best_T}（|corr| = {q3_results[best_T]['corr']:.3f})
| T | corr | clust |
|---|------|-------|
""")
    for T in T_list:
        f.write(f"| {T} | {q3_results[T]['corr']:.3f} | {q3_results[T]['clust']:.3f} |\n")

    f.write(f"""
**Q4: 識別子なしで役割分担が起きたか**
→ **{'YES ✓' if q4_pass else 'NO ✗'}**
  識別子なし (v12): corr = {c_noid_mean:.3f}
  識別子あり (ctrl): corr = {c_id_mean:.3f}
  差: {q4_diff:+.3f}
  {'識別子なしでも同程度の空間分離が発生 → 自律的な役割分担の証拠' if abs(q4_diff) < 0.1 else '識別子ありの方が分離が強い → 識別子が助けになっている'}

**Q5: タスク切り替えへの適応速度**
→ **{'YES ✓' if q5_pass else 'NO ✗'}**
  切り替え後スコア: {sw_trained:.2f}
  コールドスタート: {sw_cold:.2f}
  差: {q5_diff:+.2f}

## 解釈

### 機能局在のメカニズム

空間バイアス初期化 (CH_A→左側, CH_B→右側) + 維持コスト (E_maintain={agents_main[0].E_maintain}) により:
- 左側ニューロン群: CH_Aの情報を処理 → task_selectivity > 0
- 右側ニューロン群: CH_Bの情報を処理 → task_selectivity < 0
- {'この空間的分離がcorr={:.3f}として観測された。'.format(mean_corr) if q2_pass else '空間的バイアスはあるが、明確な分離は確認されなかった(corr={:.3f})。'.format(mean_corr)}

### Phase B の時間構造

捕食者の移動間隔 T={best_T} が最も強い空間分離を示した (|corr|={q3_results[best_T]['corr']:.3f})。
{'予測可能な非同期タスクが専門化を促す可能性。' if best_T > 1 else '同期的な変化が最も鮮明な役割分担を生む。'}

### Emergent Ventures 向け一段落

{N}個のニューロンに「タスクAか、タスクBか」という識別子を一切与えずに、
異なる時間構造を持つ2つの課題（即座フィードバック型リスク回避 vs 非同期フィードバック型捕食回避）を
同時に学習させた。
結果、タスクA専用の{'空間的クラスター' if n_A_neurons > 0.1*N else '担当グループ'}（{n_A_neurons}ニューロン）と
タスクB専用の{'空間的クラスター' if n_B_neurons > 0.1*N else '担当グループ'}（{n_B_neurons}ニューロン）が
{'自然発生した（corr={:.3f}）'.format(mean_corr) if q2_pass else '部分的に発生した（corr={:.3f}）'.format(mean_corr)}。
これは外部から「どちらのタスクを処理すべきか」という指令を与えることなく、
刺激の統計的構造と空間的コスト構造だけから機能局在が出現することを示す。

## 次の実験への提案

1. D_spatial の最適化（空間バイアス強度 vs 分離の強さのトレードオフ）
2. 3タスク以上への拡張（3つのチャンネルで3方向の空間分離が起きるか）
3. バイアスなし初期化での実験（空間バイアスなしでも分離が生まれるか）
4. report_v12の知見を HSNN 論文の Section 4 (spatial functional organization) として記述

実験完了: elapsed={time.time()-t_total:.0f}s
""")

print("  report_v12.md")
print(f"\n総合判定: Q1={'YES' if q1_pass else 'NO'} Q2={'YES' if q2_pass else 'NO'} "
      f"Q3=best_T={best_T} Q4={'YES' if q4_pass else 'NO'} Q5={'YES' if q5_pass else 'NO'}")
print(f"\n実験完了  elapsed={time.time()-t_total:.0f}s")
