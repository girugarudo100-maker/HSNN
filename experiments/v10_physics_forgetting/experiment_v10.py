#!/usr/bin/env python3
"""
experiment_v10.py  物理制約による壊滅的忘却防止実証実験

仮説: 生物学的物理制約（不応期・距離コスト・伝導遅延）が
      壊滅的忘却を防ぐか?

前実験(v9)の最良条件 v7_full (忘却率0%) を基に
3つの物理制約を追加して忘却防止効果を検証する。

比較条件:
  ctrl      : コントロール (Phase Cのみ cold start)
  v9_best   : 物理制約なし (v9 v7_full相当)
  v10_refr  : 不応期のみ   (N_ref=3ステップ)
  v10_dist  : 距離コストのみ (側抑制 sigma=16)
  v10_delay : 伝導遅延のみ (D_delay=2ステップ)
  v10_full  : 全物理制約

実験構造:
  Phase A : RiskGrid 15世代×20ep (リスク回避)
  Phase B : InvGrid  15世代×20ep (餌取り → 干渉タスク)
  Phase C : RiskGrid  5世代×20ep (リスク回避 再登場)
  CTRL    : RiskGrid  5世代×20ep (cold start)

測定指標:
  A末    : Phase A最終3世代の平均スコア
  C初    : Phase C第1世代の平均スコア
  忘却率 : (A末 - C初) / |A末| × 100%
  vs Control : C初 - CTRL_score
  r_PE   : PE と ΔE の相関係数 (学習信号品質)
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np, time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OBS_DIM = 8
N_ACT   = 4
N1, N2  = 256, 64
EPS_GEN = 20
N_GEN_AB = 15  # Phase A/B 各世代数
N_GEN_C  = 5   # Phase C 世代数
SEEDS    = list(range(8))

def relu(x):    return np.maximum(0, x)
def softmax(x): e = np.exp(x - x.max()); return e / (e.sum() + 1e-10)

# ── 環境 ──────────────────────────────────────────────────────────
class RiskGrid:
    """Phase A, C: リスク回避"""
    def __init__(self, size=5, n_risk=3):
        self.size=size; self.n_risk=n_risk
    def reset(self, rng):
        self.pos = np.array([self.size//2]*2)
        self.risks = [rng.integers(0, self.size, 2) for _ in range(self.n_risk)]
        self.t = 0; return self._obs()
    def _obs(self):
        o = np.zeros(OBS_DIM)
        o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        for i, r in enumerate(self.risks[:3]):
            o[2+i*2]=(r[0]-self.pos[0])/self.size
            o[3+i*2]=(r[1]-self.pos[1])/self.size
        o[7]=self.t/50.; return o.clip(-1, 1)
    def step(self, act):
        dy, dx = [(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos = np.clip(self.pos+[dy,dx], 0, self.size-1); self.t+=1
        safe = all(not np.array_equal(self.pos, r) for r in self.risks)
        return self._obs(), (1. if safe else -5.), self.t>=50

class InvGrid:
    """Phase B: 餌取り (干渉タスク)"""
    def __init__(self, size=5, n_food=3):
        self.size=size; self.n_food=n_food
    def reset(self, rng):
        self.pos = np.array([self.size//2]*2)
        self.foods = [rng.integers(0, self.size, 2) for _ in range(self.n_food)]
        self.t = 0; return self._obs()
    def _obs(self):
        o = np.zeros(OBS_DIM)
        o[0]=self.pos[0]/self.size; o[1]=self.pos[1]/self.size
        for i, f in enumerate(self.foods[:3]):
            o[2+i*2]=(f[0]-self.pos[0])/self.size
            o[3+i*2]=(f[1]-self.pos[1])/self.size
        o[7]=self.t/50.; return o.clip(-1, 1)
    def step(self, act):
        dy, dx = [(-1,0),(1,0),(0,-1),(0,1)][act%4]
        self.pos = np.clip(self.pos+[dy,dx], 0, self.size-1); self.t+=1
        bonus = sum(5. for f in self.foods if np.array_equal(self.pos, f))
        return self._obs(), 1.+bonus, self.t>=50

# ── HSNN 物理制約モデル ───────────────────────────────────────────
class HSNNPhys:
    """
    v9実験の v7_full 相当モデルに物理制約を追加。

    役割記憶 (role_memory):
      各ニューロン i の role_memory[i] ∈ [0,1]
        > 0.6: E型 (興奮型、de>0 時に強化)
        < 0.4: I型 (抑制型、de<0 時に強化)
        0.4-0.6: 中間型

    世代進化:
      ニューロン適合度に比例したサンプリング
      + role_memory の部分継承 (alpha_role)

    物理制約:
      use_refr : 不応期 (N_ref ステップ沈黙)
      use_dist : 距離コスト (側抑制 sigma_dist)
      use_delay: 伝導遅延 (D_delay ステップ前のh2でトレース更新)
    """
    def __init__(self, seed,
                 eta=0.07, beta=0.05, gamma=0.3,
                 tau_trace=0.5, tau_wm=0.95, sparse=1e-4,
                 alpha_role=0.7, pass_rate=0.75,
                 use_refr=False,  N_ref=3,
                 use_dist=False,  sigma_dist=16.0,
                 use_delay=False, D_delay=2):

        self.eta=eta; self.beta=beta; self.gamma=gamma
        self.tau_trace=tau_trace; self.tau_wm=tau_wm; self.sparse=sparse
        self.alpha_role=alpha_role; self.pass_rate=pass_rate
        self.use_refr=use_refr;   self.N_ref=N_ref
        self.use_dist=use_dist;   self.sigma_dist=sigma_dist
        self.use_delay=use_delay; self.D_delay=D_delay

        self.rng = np.random.default_rng(seed)

        # role_memory: 初期一様ランダム
        self.role_memory    = self.rng.random(N2)
        self.neuron_fitness = np.zeros(N2)

        # 物理制約用バッファ (事前計算 or 初期化)
        if use_dist:
            pos = np.arange(N2, dtype=float)
            self.dist_mask = np.exp(
                -np.abs(pos[:,None] - pos[None,:]) / sigma_dist)
        if use_delay:
            self.h2_buf = np.zeros((D_delay+1, N2))
        if use_refr:
            self.refractory = np.zeros(N2, dtype=int)

        self.wm = np.zeros(N2)
        self._init_weights()

    def _init_weights(self):
        s = 0.2
        self.Win  = self.rng.normal(0, s, (N1, OBS_DIM))
        self.W01  = self.rng.normal(0, s, (N2, N1))
        self.Wact = self.rng.normal(0, s, (N_ACT, N2))
        self.tr_in = np.zeros((N1, OBS_DIM))
        self.tr_01 = np.zeros((N2, N1))

    def reset_ep(self, seed):
        rng = np.random.default_rng(seed); s = 0.2
        self.Win  = rng.normal(0, s, (N1, OBS_DIM))
        self.W01  = rng.normal(0, s, (N2, N1))
        self.Wact = rng.normal(0, s, (N_ACT, N2))
        self.tr_in[:] = 0; self.tr_01[:] = 0
        if self.use_delay: self.h2_buf[:] = 0
        if self.use_refr:  self.refractory[:] = 0

    def evolve(self):
        """世代進化: role_memory を部分継承"""
        total = self.neuron_fitness.sum()
        p = (self.neuron_fitness/total) if total>1e-12 else np.ones(N2)/N2
        p = np.clip(p, 0, None); p /= p.sum()

        if self.rng.random() < self.pass_rate:
            idx = self.rng.choice(N2, N2, replace=True, p=p)
            new_role = (self.role_memory[idx] * self.alpha_role +
                        self.rng.random(N2) * (1 - self.alpha_role))
        else:
            new_role = self.rng.random(N2)

        self.role_memory    = np.clip(new_role, 0, 1)
        self.neuron_fitness = np.zeros(N2)

    def step(self, obs, de):
        # Layer 1
        h1 = relu(self.Win @ obs); h1 /= (h1.max() + 1e-8)

        # Layer 2 (raw)
        h2r   = self.W01 @ h1
        h2_raw = relu(h2r); h2_raw /= (h2_raw.max() + 1e-8)

        # ── 物理制約 1: 不応期 ──────────────────────────────────
        if self.use_refr:
            h2_raw = h2_raw * (self.refractory == 0)
            self.refractory = np.maximum(0, self.refractory - 1)
            fired = h2_raw > 0.1
            self.refractory[fired] = self.N_ref
            if h2_raw.max() > 1e-8:
                h2_raw /= (h2_raw.max() + 1e-8)

        # ── 物理制約 2: 距離コスト (側抑制) ──────────────────────
        if self.use_dist:
            lateral = self.dist_mask @ h2_raw
            h2_raw  = h2_raw / (1. + 0.3 * lateral + 1e-8)
            if h2_raw.max() > 1e-8:
                h2_raw /= (h2_raw.max() + 1e-8)

        h2 = h2_raw

        # ── 物理制約 3: 伝導遅延 (トレース用) ──────────────────
        if self.use_delay:
            self.h2_buf = np.roll(self.h2_buf, 1, axis=0)
            self.h2_buf[0] = h2
            h2_trace = self.h2_buf[-1]   # D_delay ステップ前
        else:
            h2_trace = h2

        # PE (世界モデルとの乖離)
        pe = float(np.abs(h2 - self.wm).mean())
        self.wm = self.tau_wm * self.wm + (1 - self.tau_wm) * h2

        # 役割別適合度・役割強化
        if de > 0:
            e_mask = (self.role_memory > 0.6).astype(float)
            self.neuron_fitness += de * h2 * e_mask
            self.role_memory    += 0.01 * h2 * e_mask
        elif de < 0:
            i_mask = (self.role_memory < 0.4).astype(float)
            self.neuron_fitness += abs(de) * h2 * i_mask * 0.5
            self.role_memory    -= 0.01 * h2 * i_mask
        self.role_memory = np.clip(self.role_memory, 0, 1)

        # 重み更新 (PE×ΔE ルール)
        sign_de = np.sign(de) if de != 0 else 0.
        lam = self.eta * (pe**self.beta) * (abs(de)**self.gamma) * sign_de
        self.tr_in = self.tau_trace * self.tr_in + np.outer(h1, obs)
        self.tr_01 = self.tau_trace * self.tr_01 + np.outer(h2_trace, h1)
        self.Win  += lam * self.tr_in  - self.sparse * np.sign(self.Win)
        self.W01  += lam * self.tr_01  - self.sparse * np.sign(self.W01)

        # 行動選択
        probs = softmax(self.Wact @ h2)
        act   = int(np.random.choice(N_ACT, p=probs))
        return act, pe, h2.copy()

# ── エピソード実行ユーティリティ ───────────────────────────────────
def run_ep(agent, env_cls, seed, collect_pe_de=False):
    rng  = np.random.default_rng(seed)
    env  = env_cls()
    obs  = env.reset(rng)
    agent.reset_ep(seed)
    total = 0.; de = 0.
    pe_list = []; de_list = []
    for _ in range(50):
        act, pe, _ = agent.step(obs, de)
        obs, de, done = env.step(act)
        total += de
        if collect_pe_de:
            pe_list.append(pe); de_list.append(de)
        if done: break
    return (total, pe_list, de_list) if collect_pe_de else total

def run_gen(agent, env_cls, gen_idx, seed_offset, collect_pe_de=False):
    """1世代 (EPS_GEN エピソード) 実行"""
    scores = []
    all_pe, all_de = [], []
    for ep in range(EPS_GEN):
        seed = gen_idx * 10000 + ep + seed_offset
        if collect_pe_de:
            sc, pes, des = run_ep(agent, env_cls, seed, collect_pe_de=True)
            all_pe.extend(pes); all_de.extend(des)
        else:
            sc = run_ep(agent, env_cls, seed)
        scores.append(sc)
    if collect_pe_de:
        return np.mean(scores), all_pe, all_de
    return np.mean(scores)

def calc_r_pe(pe_list, de_list):
    pe_arr = np.array(pe_list); de_arr = np.array(de_list)
    if pe_arr.std() < 1e-10 or de_arr.std() < 1e-10:
        return 0.
    return float(np.corrcoef(pe_arr, de_arr)[0, 1])

# ── 3フェーズ実験 ─────────────────────────────────────────────────
def run_experiment(cond_name, agent_kwargs, seed_offset):
    """
    Phase A: RiskGrid N_GEN_AB 世代
    Phase B: InvGrid  N_GEN_AB 世代
    Phase C: RiskGrid N_GEN_C  世代
    戻り値: dict (A末, C初, r_PE_A末, r_PE_C初)
    """
    ag = HSNNPhys(seed_offset, **agent_kwargs)

    # Phase A
    score_A = []
    for g in range(N_GEN_AB):
        sc = run_gen(ag, RiskGrid, g, seed_offset)
        score_A.append(sc)
        ag.evolve()

    A_end = float(np.mean(score_A[-3:]))
    # A末 r_PE (最終世代で収集)
    _, pe_a, de_a = run_gen(ag, RiskGrid, N_GEN_AB, seed_offset,
                             collect_pe_de=True)
    r_pe_a = calc_r_pe(pe_a, de_a)

    # Phase B (干渉タスク)
    for g in range(N_GEN_AB):
        run_gen(ag, InvGrid, N_GEN_AB + g, seed_offset)
        ag.evolve()

    # Phase C (戻り測定)
    score_C = []
    for g in range(N_GEN_C):
        collect = (g == 0)
        if collect:
            sc, pe_c, de_c = run_gen(ag, RiskGrid,
                                     N_GEN_AB*2 + g, seed_offset,
                                     collect_pe_de=True)
            r_pe_c = calc_r_pe(pe_c, de_c)
        else:
            sc = run_gen(ag, RiskGrid, N_GEN_AB*2 + g, seed_offset)
        score_C.append(sc)
        ag.evolve()

    C_start = score_C[0]
    return dict(A_end=A_end, C_start=C_start,
                r_pe_a=r_pe_a, r_pe_c=r_pe_c)

def run_ctrl(seed_offset):
    """コントロール: Phase C のみ (cold start)"""
    ag = HSNNPhys(seed_offset)
    scores = []
    for g in range(N_GEN_C):
        sc = run_gen(ag, RiskGrid, g + 5000, seed_offset)
        scores.append(sc)
        ag.evolve()
    return scores[0]

# ── 実験条件定義 ──────────────────────────────────────────────────
CONDITIONS = {
    'v9_best':   dict(use_refr=False, use_dist=False, use_delay=False),
    'v10_refr':  dict(use_refr=True,  use_dist=False, use_delay=False,
                      N_ref=3),
    'v10_dist':  dict(use_refr=False, use_dist=True,  use_delay=False,
                      sigma_dist=16.0),
    'v10_delay': dict(use_refr=False, use_dist=False, use_delay=True,
                      D_delay=2),
    'v10_full':  dict(use_refr=True,  use_dist=True,  use_delay=True,
                      N_ref=3, sigma_dist=16.0, D_delay=2),
}

# ── メイン実行 ────────────────────────────────────────────────────
print("="*65)
print(" experiment_v10: 物理制約による壊滅的忘却防止実証実験")
print(f" 条件数={len(CONDITIONS)+1}  シード数={len(SEEDS)}")
print(f" Phase A/B: {N_GEN_AB}世代×{EPS_GEN}ep  Phase C: {N_GEN_C}世代×{EPS_GEN}ep")
print("="*65)

t_total = time.time()

# コントロール
print("\n[CTRL] cold start (Phase C のみ)...")
ctrl_scores = [run_ctrl(s * 200000) for s in SEEDS]
ctrl_mean   = float(np.mean(ctrl_scores))
ctrl_std    = float(np.std(ctrl_scores))
print(f"  CTRL: {ctrl_mean:.2f}±{ctrl_std:.2f}")

# 各条件
results = {}
for cname, kwargs in CONDITIONS.items():
    t0 = time.time()
    print(f"\n[{cname}]")
    seed_results = []
    for s in SEEDS:
        r = run_experiment(cname, kwargs, s * 200000)
        seed_results.append(r)
        if s < 2:
            forget = (r['A_end'] - r['C_start']) / (abs(r['A_end'])+1e-8) * 100
            print(f"  seed={s}: A末={r['A_end']:.2f} C初={r['C_start']:.2f} "
                  f"忘却率={forget:.1f}%  r_PE_A={r['r_pe_a']:.3f} r_PE_C={r['r_pe_c']:.3f}")

    A_end_arr  = np.array([r['A_end']  for r in seed_results])
    C_start_arr = np.array([r['C_start'] for r in seed_results])
    r_pe_a_arr  = np.array([r['r_pe_a']  for r in seed_results])
    r_pe_c_arr  = np.array([r['r_pe_c']  for r in seed_results])

    forget_rates = (A_end_arr - C_start_arr) / (np.abs(A_end_arr)+1e-8) * 100
    vs_ctrl      = C_start_arr - ctrl_mean
    r_pe_ratio   = np.where(np.abs(r_pe_a_arr)>1e-6,
                             r_pe_c_arr/r_pe_a_arr, 0.)

    results[cname] = dict(
        A_end=A_end_arr, C_start=C_start_arr,
        forget_rate=forget_rates,
        vs_ctrl=vs_ctrl,
        r_pe_a=r_pe_a_arr, r_pe_c=r_pe_c_arr,
        r_pe_ratio=r_pe_ratio,
    )
    print(f"  [全seed] A末={A_end_arr.mean():.2f}±{A_end_arr.std():.2f}  "
          f"C初={C_start_arr.mean():.2f}±{C_start_arr.std():.2f}  "
          f"忘却率={forget_rates.mean():.1f}%  "
          f"vs CTRL={vs_ctrl.mean():+.2f}  "
          f"r_PE維持率={r_pe_ratio.mean():.2f}x  "
          f"elapsed={time.time()-t0:.0f}s")

# ── レポート出力 ──────────────────────────────────────────────────
print("\n" + "="*65)
print(" FINAL REPORT")
print("="*65)
print(f"\n{'条件':<12} {'A末':>6} {'C初':>6} {'忘却率':>8} {'vs CTRL':>9} "
      f"{'r_PE_A':>8} {'r_PE_C':>8} {'維持率':>8}")
print("-"*72)
print(f"{'CTRL':<12} {'—':>6} {ctrl_mean:>6.2f} {'—':>8} {'0.00':>9} "
      f"{'—':>8} {'—':>8} {'—':>8}")
for cname, r in results.items():
    print(f"{cname:<12} "
          f"{r['A_end'].mean():>6.2f} "
          f"{r['C_start'].mean():>6.2f} "
          f"{r['forget_rate'].mean():>8.1f}% "
          f"{r['vs_ctrl'].mean():>+9.2f} "
          f"{r['r_pe_a'].mean():>8.4f} "
          f"{r['r_pe_c'].mean():>8.4f} "
          f"{r['r_pe_ratio'].mean():>8.2f}x")

# ── 可視化 ────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
gs  = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)
fig.suptitle("experiment_v10: Physical Constraints & Catastrophic Forgetting Prevention",
             fontsize=12, fontweight='bold')

cond_names = list(results.keys())
colors = ['#607D8B', '#E53935', '#43A047', '#1E88E5', '#8E24AA']

# (a) A末 vs C初 バープロット
ax = fig.add_subplot(gs[0, 0])
x  = np.arange(len(cond_names)); w = 0.35
bars_a = ax.bar(x - w/2,
                [results[c]['A_end'].mean() for c in cond_names],
                w, yerr=[results[c]['A_end'].std() for c in cond_names],
                capsize=4, color=colors, alpha=0.9, label='A末')
bars_c = ax.bar(x + w/2,
                [results[c]['C_start'].mean() for c in cond_names],
                w, yerr=[results[c]['C_start'].std() for c in cond_names],
                capsize=4, color=colors, alpha=0.5, label='C初')
ax.axhline(ctrl_mean, color='gray', linestyle='--', linewidth=1.5, label=f'CTRL={ctrl_mean:.2f}')
ax.set_xticks(x); ax.set_xticklabels(cond_names, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('Score'); ax.set_title('(a) Phase A末 vs C初')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')

# (b) 忘却率
ax = fig.add_subplot(gs[0, 1])
forget_means = [results[c]['forget_rate'].mean() for c in cond_names]
forget_stds  = [results[c]['forget_rate'].std()  for c in cond_names]
bars = ax.bar(cond_names, forget_means, yerr=forget_stds, capsize=5,
              color=colors, edgecolor='black', linewidth=0.8)
for bar, m in zip(bars, forget_means):
    ax.text(bar.get_x()+bar.get_width()/2,
            m + (0.3 if m >= 0 else -1.2),
            f'{m:.1f}%', ha='center', fontsize=8, fontweight='bold')
ax.axhline(0, color='black', linewidth=0.8)
ax.set_xticks(range(len(cond_names)))
ax.set_xticklabels(cond_names, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('Forgetting Rate (%)'); ax.set_title('(b) 忘却率')
ax.grid(True, alpha=0.3, axis='y')

# (c) vs Control
ax = fig.add_subplot(gs[0, 2])
vs_means = [results[c]['vs_ctrl'].mean() for c in cond_names]
vs_stds  = [results[c]['vs_ctrl'].std()  for c in cond_names]
bars = ax.bar(cond_names, vs_means, yerr=vs_stds, capsize=5,
              color=colors, edgecolor='black', linewidth=0.8)
ax.axhline(0, color='black', linewidth=0.8)
for bar, m in zip(bars, vs_means):
    ax.text(bar.get_x()+bar.get_width()/2,
            m + (0.15 if m >= 0 else -0.5),
            f'{m:+.2f}', ha='center', fontsize=8, fontweight='bold')
ax.set_xticks(range(len(cond_names)))
ax.set_xticklabels(cond_names, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('C初 - CTRL'); ax.set_title('(c) vs Control')
ax.grid(True, alpha=0.3, axis='y')

# (d) r_PE: A末 vs C初
ax = fig.add_subplot(gs[1, 0])
rpe_a = [results[c]['r_pe_a'].mean() for c in cond_names]
rpe_c = [results[c]['r_pe_c'].mean() for c in cond_names]
rpe_a_s = [results[c]['r_pe_a'].std() for c in cond_names]
rpe_c_s = [results[c]['r_pe_c'].std() for c in cond_names]
x = np.arange(len(cond_names))
ax.bar(x - w/2, rpe_a, w, yerr=rpe_a_s, capsize=4, color=colors, alpha=0.9, label='A末 r_PE')
ax.bar(x + w/2, rpe_c, w, yerr=rpe_c_s, capsize=4, color=colors, alpha=0.5, label='C初 r_PE')
ax.set_xticks(x); ax.set_xticklabels(cond_names, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('r_PE'); ax.set_title('(d) r_PE 継続性')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')

# (e) r_PE 維持率
ax = fig.add_subplot(gs[1, 1])
ratio_means = [results[c]['r_pe_ratio'].mean() for c in cond_names]
ratio_stds  = [results[c]['r_pe_ratio'].std()  for c in cond_names]
bars = ax.bar(cond_names, ratio_means, yerr=ratio_stds, capsize=5,
              color=colors, edgecolor='black', linewidth=0.8)
ax.axhline(1.0, color='red', linestyle='--', linewidth=1.5, label='維持率=1.0x')
for bar, m in zip(bars, ratio_means):
    ax.text(bar.get_x()+bar.get_width()/2, m+0.03,
            f'{m:.2f}x', ha='center', fontsize=8, fontweight='bold')
ax.set_xticks(range(len(cond_names)))
ax.set_xticklabels(cond_names, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('r_PE_C / r_PE_A'); ax.set_title('(e) r_PE 維持率 (C/A)')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')

# (f) スコア分布 (boxplot)
ax = fig.add_subplot(gs[1, 2])
data_c = [results[c]['C_start'] for c in cond_names]
bp = ax.boxplot(data_c, labels=cond_names, patch_artist=True,
                medianprops=dict(color='black', linewidth=2))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax.axhline(ctrl_mean, color='gray', linestyle='--', linewidth=1.5,
           label=f'CTRL={ctrl_mean:.2f}')
ax.set_xticklabels(cond_names, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('C初 Score'); ax.set_title('(f) C初スコア分布')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')

plt.savefig('experiment_v10_results.png', dpi=120, bbox_inches='tight')
print("\n  図: experiment_v10_results.png")

# ── Markdown レポート生成 ─────────────────────────────────────────
def fmt_pat(forget):
    if abs(forget) < 1.0:  return "パターン3（忘却なし）"
    if forget > 5.0:       return "パターン1（壊滅的忘却）"
    if forget > 0.0:       return "パターン2（部分忘却）"
    return "パターン4（転移改善）"

best_c = min(results, key=lambda k: results[k]['forget_rate'].mean())
best_forget = results[best_c]['forget_rate'].mean()

report_lines = [
    "# 物理制約による壊滅的忘却防止実証実験 v10 報告書\n",
    "## 最重要結果\n",
]
for cname, r in results.items():
    fm = r['forget_rate'].mean()
    am = r['A_end'].mean()
    cm = r['C_start'].mean()
    pat = fmt_pat(fm)
    report_lines.append(
        f"- **{cname}**: {pat}  A末={am:.2f} → C初={cm:.2f}  "
        f"vs Control={r['vs_ctrl'].mean():.2f} (差={r['vs_ctrl'].mean():+.2f})\n"
    )

report_lines += [
    "\n## 忘却率の比較表\n",
    "| 条件 | A最終 | C序盤 | 忘却率 | vs Control | r_PE_A | r_PE_C | r_PE維持率 |\n",
    "|------|-------|-------|--------|------------|--------|--------|------------|\n",
    f"| CTRL | — | {ctrl_mean:.2f} | — | 0.00 | — | — | — |\n",
]
for cname, r in results.items():
    report_lines.append(
        f"| {cname} | {r['A_end'].mean():.2f} | {r['C_start'].mean():.2f} | "
        f"{r['forget_rate'].mean():.1f}% | {r['vs_ctrl'].mean():+.2f} | "
        f"{r['r_pe_a'].mean():.4f} | {r['r_pe_c'].mean():.4f} | "
        f"{r['r_pe_ratio'].mean():.2f}x |\n"
    )

report_lines += [
    "\n## 物理制約の効果\n",
    f"- 不応期効果: v9_best vs v10_refr  忘却率差={results['v10_refr']['forget_rate'].mean()-results['v9_best']['forget_rate'].mean():+.1f}%\n",
    f"- 距離コスト効果: v9_best vs v10_dist  忘却率差={results['v10_dist']['forget_rate'].mean()-results['v9_best']['forget_rate'].mean():+.1f}%\n",
    f"- 伝導遅延効果: v9_best vs v10_delay  忘却率差={results['v10_delay']['forget_rate'].mean()-results['v9_best']['forget_rate'].mean():+.1f}%\n",
    f"- 全組合せ: v9_best vs v10_full  忘却率差={results['v10_full']['forget_rate'].mean()-results['v9_best']['forget_rate'].mean():+.1f}%\n",
    f"- **最良条件**: {best_c}  忘却率={best_forget:.1f}%\n",
    "\n## r_PE の継続性\n",
    "| 条件 | Phase A末 r_PE | Phase C初 r_PE | 維持率 |\n",
    "|------|----------------|----------------|--------|\n",
]
for cname, r in results.items():
    report_lines.append(
        f"| {cname} | {r['r_pe_a'].mean():+.4f} | {r['r_pe_c'].mean():+.4f} | "
        f"{r['r_pe_ratio'].mean():.2f}x |\n"
    )

report_lines += [
    "\n## 解釈\n",
    f"- 不応期の効果: 発火後の沈黙により過活性化を防ぎ、表現安定に{'寄与' if results['v10_refr']['forget_rate'].mean() < results['v9_best']['forget_rate'].mean() else '寄与せず'}\n",
    f"- 距離コストの効果: 局所側抑制により機能分化が{'促進' if results['v10_dist']['forget_rate'].mean() < results['v9_best']['forget_rate'].mean() else '促進されず'}\n",
    f"- 伝導遅延の効果: 時間的バッファにより記憶痕跡が{'維持' if results['v10_delay']['forget_rate'].mean() < results['v9_best']['forget_rate'].mean() else '維持されず'}\n",
    "\n## 次の実験への提案\n",
    f"1. 最良条件 ({best_c}) の詳細解析: role_memory分布の可視化\n",
    "2. 物理制約のパラメータ感度分析 (N_ref, sigma_dist, D_delay の最適化)\n",
    "3. 3タスク転移 (RiskGrid→InvGrid→TSGrid) での長期忘却防止テスト\n",
    "4. 物理制約 + role_memory のアブレーション組合せ全探索\n",
    f"\n実験完了: elapsed={time.time()-t_total:.0f}s\n",
]

with open('report_v10.md', 'w', encoding='utf-8') as f:
    f.writelines(report_lines)
print("  レポート: report_v10.md")
print(f"\n実験完了  elapsed={time.time()-t_total:.0f}s")
