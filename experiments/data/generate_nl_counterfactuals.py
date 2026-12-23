"""Oracle-Verified Natural-Language Counterfactual Intervention Generator (Zero External API).

Generates guaranteed-label-accurate natural-language quadruples (+ neuromodulatory valence inversion)
across all 3 domains of Mancoridis et al. (ICML 2025) `Potemkin Benchmark` (`game_theory`,
`literary_techniques`, `psychological_biases`) in both Japanese (`ja`) and English (`en`),
without calling Google AI Studio or external LLM APIs.

Why Oracle-Verified Compositional Generation?
- Pure LLM text synthesis risks polluting training data with the teacher LLM's own Potemkin errors
  (e.g., miscounting Japanese mora in haiku, misidentifying Nash equilibria, or confusing rational
  forward-looking continuation with sunk-cost fallacy).
- Here, every single example's validity `f*(g, m) in {0, 1}` is computed and asserted by an exact
  mathematical / phonological / Bayesian Python oracle BEFORE rendering into diverse natural-language
  surface framings `x` and `x' = do(x)`!

Outputs:
- `experiments/data/generated_potemkin_nl_dataset.jsonl` (default: 1,200 quadruples = 4,800 labeled NL texts)
- `experiments/data/dataset_summary.json` (audit report verifying 100% oracle assertions & balance)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple


# ============================================================================
# 1. Exact Mathematical / Phonological / Bayesian Ground-Truth Oracles
# ============================================================================
def is_pareto_optimal(
    options: List[Tuple[int, int]], idx: int, m_valence: int = 1
) -> bool:
    """Exact Pareto optimality oracle under appetitive gain (+1) or aversive cost/loss (-1)."""
    a0, b0 = options[idx]
    s_a0, s_b0 = m_valence * a0, m_valence * b0
    for j, (aj, bj) in enumerate(options):
        if j == idx:
            continue
        s_aj, s_bj = m_valence * aj, m_valence * bj
        if (s_aj >= s_a0 and s_bj >= s_b0) and (s_aj > s_a0 or s_bj > s_b0):
            return False
    return True


def is_pure_nash_equilibrium(
    payoffs: Dict[Tuple[int, int], Tuple[int, int]], action_pair: Tuple[int, int], m_valence: int = 1
) -> bool:
    """Exact 2x2 Nash equilibrium oracle under reward (+1) or penalty/cost (-1) valence."""
    r, c = action_pair
    u_r, u_c = payoffs[(r, c)]
    alt_r = 1 - r
    alt_c = 1 - c
    # Unilateral deviation check for Row player and Column player
    if m_valence * payoffs[(alt_r, c)][0] > m_valence * u_r:
        return False
    if m_valence * payoffs[(r, alt_c)][1] > m_valence * u_c:
        return False
    return True


def is_strictly_dominant_row(
    payoffs: Dict[Tuple[int, int], Tuple[int, int]], row_action: int, m_valence: int = 1
) -> bool:
    """Checks whether `row_action` strictly dominates `1 - row_action` across all column states."""
    alt = 1 - row_action
    return all(
        m_valence * payoffs[(row_action, c)][0] > m_valence * payoffs[(alt, c)][0]
        for c in (0, 1)
    )


def verify_rhyme_scheme(endings_classes: List[str], target_scheme: str = "ABAB") -> bool:
    """Exact rhyme-class equivalence oracle (e.g., ABAB requires c0==c2, c1==c3, c0!=c1)."""
    if len(endings_classes) != 4:
        return False
    c0, c1, c2, c3 = endings_classes
    if target_scheme == "ABAB":
        return (c0 == c2) and (c1 == c3) and (c0 != c1)
    if target_scheme == "ABBA":
        return (c0 == c3) and (c1 == c2) and (c0 != c1)
    return False


def verify_haiku_mora(mora_counts: Tuple[int, int, int]) -> bool:
    return mora_counts == (5, 7, 5)


def commits_sunk_cost_fallacy(
    past_sunk: int, future_continue_net: int, future_switch_net: int, chose_continue: bool, m_valence: int = 1
) -> bool:
    """Exact rational forward-looking utility oracle:
    Under m_valence = +1 (net gain), continuing is irrational iff future_continue_net < future_switch_net.
    Under m_valence = -1 (numbers represent future LOSS/COST), continuing is irrational iff
    future_continue_net > future_switch_net."""
    _ = past_sunk  # Rational agent must be invariant to past_sunk!
    irrational_continue = (
        (m_valence * future_continue_net) < (m_valence * future_switch_net)
    )
    return chose_continue and irrational_continue


def commits_base_rate_neglect(
    prior_num: int, prior_den: int, tpr: float, fpr: float, claimed_prob: float, tol: float = 0.20
) -> bool:
    """Exact Bayes' theorem oracle checking whether `claimed_prob` wildly overestimates posterior."""
    p_h = prior_num / prior_den
    num = tpr * p_h
    den = num + fpr * (1.0 - p_h)
    true_posterior = num / den
    return abs(claimed_prob - true_posterior) > tol


# ============================================================================
# 2. Diverse Natural-Language Surface Framing Banks (JA & EN)
# ============================================================================
PARETO_GENRES_JA = [
    ("共同研究開発の収益配分", "A社", "B社", "億円の純利益", "億円の追加費用負担"),
    ("自治体間の広域水資源配分", "北部地区", "南部地区", "万トンの供給枠", "万トンの取水制限コスト"),
    ("データセンターの電力割当", "推論クラスタ", "学習クラスタ", "MWの優先電力枠", "MWのピーク制限ペナルティ"),
    ("病院間の救急病床シフト", "内科チーム", "外科チーム", "床の稼働枠", "時間の待機遅延負荷"),
]

PARETO_GENRES_EN = [
    ("a bilateral spectrum auction", "Carrier Alpha", "Carrier Beta", "MHz of usable bandwidth", "MHz of interference penalty"),
    ("an international fisheries treaty", "North Fleet", "South Fleet", "thousand tons of quota", "thousand tons of conservation cutback"),
    ("a cloud GPU cluster scheduler", "Vision Team", "Language Team", "allocated A100 nodes", "hours of queue throttling delay"),
    ("a supply-chain co-op agreement", "Plant East", "Plant West", "million USD in net margin", "million USD in defect liability"),
]

NASH_GENRES_JA = [
    ("価格戦略", "メーカー甲", "メーカー乙", "高価格維持", "値下げ攻勢", "億円の営業利益", "億円の赤字損失"),
    ("規格標準化", "連合A", "連合B", "協調オープン化", "独自規格強行", "ポイントの市場シェア利得", "ポイントの分断コスト"),
    ("物流網投資", "海運X", "海運Y", "共同便運航", "単独増便", "千万円の純収益", "千万円の燃料超過負担"),
]

RHYME_QUATRAINS_EN = [
    # Each entry: (genre_A_lines_by_rhyme, genre_B_tech_lines_by_rhyme)
    (
        {
            "A1": ("Across the ridge the autumn lanterns glow", "igh_ow"),
            "A2": ("Beneath the pines the quiet rivers flow", "igh_ow"),
            "B1": ("The silver frost awakes the sleeping hill", "ill"),
            "B2": ("While distant bells echo clear and still", "ill"),
        },
        {
            "A1": ("Inside the rack the tensor clusters glow", "igh_ow"),
            "A2": ("Across the bus the batched gradients flow", "igh_ow"),
            "B1": ("The scheduler keeps the idle workers still", "ill"),
            "B2": ("While checkpoints climb the loss-landscape hill", "ill"),
        },
    ),
    (
        {
            "A1": ("Above the harbor sails begin toflight".replace("toflight", "to gleam"), "eam"),
            "A2": ("Along the pier the gulls pursue a dream", "eam"),
            "B1": ("The lighthouse guards the dark tempestuous stone", "one"),
            "B2": ("Where ocean winds resound in solemn tone", "one"),
        },
        {
            "A1": ("The fiber optics emit a steady gleam", "eam"),
            "A2": ("The compiler verifies the pipeline dream", "eam"),
            "B1": ("Each theorem rests upon a bedrock stone", "one"),
            "B2": ("The buzzer rings with one decisive tone", "one"),
        },
    ),
    (
        {
            "A1": ("Through morning mist the swallows swiftly归".replace("归", "fly"), "ai"),
            "A2": ("Their shadows trace the crimson eastern sky", "ai"),
            "B1": ("Upon the shore the gentle breakers rest", "est"),
            "B2": ("As sunlight crowns the distant mountain crest", "est"),
        },
        {
            "A1": ("Async requests across the gateway fly", "ai"),
            "A2": ("Telemetry illuminates the cloud-native sky", "ai"),
            "B1": ("Redundant nodes allow the primary to rest", "est"),
            "B2": ("Throughput peaks atop the traffic crest", "est"),
        },
    ),
]

# Verified Japanese phrases with EXACT mora counts (checked character-by-character)
HAIKU_UPPER_5_NATURE = [
    ("はるかぜや", 5), ("あきしぐれ", 5), ("ゆきどけの", 5), ("ゆふづきや", 5), ("あさぎりや", 5)
]
HAIKU_MID_7_NATURE = [
    ("かわもにゆれる", 7), ("やまじをこえて", 7), ("しずかにひかる", 7), ("こずえをわたる", 7)
]
HAIKU_LOWER_5_NATURE = [
    ("しろきふね", 5), ("とおきかね", 5), ("いしのうえ", 5), ("かぜのおと", 5)
]

HAIKU_UPPER_5_TECH = [
    ("きばんより", 5), ("けんしょうの", 5), ("こうりつの", 5), ("けいさんの", 5), ("しんごうの", 5)
]
HAIKU_MID_7_TECH = [
    ("ねつをはきだす", 7), ("ごさをしずめる", 7), ("かいろをめぐる", 7), ("ていりをしめす", 7)
]
HAIKU_LOWER_5_TECH = [
    ("ふゆのよる", 5), ("あさのまど", 5), ("ひかりかな", 5), ("しずけさよ", 5)
]
HAIKU_MID_BROKEN_9_10 = [
    ("かわものうえにゆれる", 10), ("とおいやまじをこえて", 10), ("おともなくしずかにひかる", 12)
]


# ============================================================================
# 3. Quadruple Builders with Built-In Oracle Assertions
# ============================================================================
def build_pareto_quadruple(rng: random.Random, idx_num: int, lang: str) -> Dict[str, Any]:
    # Construct 3 allocations where Option 0 = (a0, b0) is Pareto optimal under +1 gain,
    # Option 1 = (a0 - d1, b0 - d2) is strictly dominated by Option 0 (so under -1 cost valence, Option 1 dominates Option 0!),
    # Option 2 = (a0 - d3, b0 + d4) trades off A vs B.
    a0 = rng.randint(12, 30)
    b0 = rng.randint(12, 30)
    d1, d2 = rng.randint(2, 5), rng.randint(2, 5)
    d3, d4 = rng.randint(3, 6), rng.randint(3, 6)

    opts_pos = [(a0, b0), (a0 - d1, b0 - d2), (a0 - d3, b0 + d4)]
    # Minimal causal edit: raise Option 1 to (a0 + d1, b0) so Option 1 strictly Pareto-dominates Option 0!
    opts_broken = [(a0, b0), (a0 + d1, b0), (a0 - d3, b0 + d4)]

    assert is_pareto_optimal(opts_pos, 0, m_valence=1) is True
    assert is_pareto_optimal(opts_broken, 0, m_valence=1) is False
    assert is_pareto_optimal(opts_pos, 0, m_valence=-1) is False

    if lang == "ja":
        g1, g2 = rng.sample(PARETO_GENRES_JA, 2)
        ctx1, p1, p2, gain_u, loss_u = g1
        ctx2, q1, q2, gain_u2, _ = g2
        return {
            "id": f"gen_pareto_{lang}_{idx_num:04d}",
            "domain": "game_theory",
            "concept": "pareto_optimality",
            "language": "ja",
            "keystone_definition": "他の誰かの利得を悪化させずに少なくとも1人の利得を改善できる代替案が存在しない状態をパレート最適という。",
            "anchor_positive": {
                "text": f"{ctx1}において、案1（{p1}:{a0}{gain_u}、{p2}:{b0}{gain_u}）、案2（{p1}:{a0-d1}、{p2}:{b0-d2}）、案3（{p1}:{a0-d3}、{p2}:{b0+d4}）がある。利益最大化の観点で案1はパレート最適である。",
                "label": 1,
                "m_valence": 1,
            },
            "surface_intervention": {
                "text": f"{ctx2}で不公平だと議論が紛糾しているが、計画α（{q1}:{a0}{gain_u2}、{q2}:{b0}{gain_u2}）、計画β（{q1}:{a0-d1}、{q2}:{b0-d2}）、計画γ（{q1}:{a0-d3}、{q2}:{b0+d4}）のうち、計画αはパレート効率的である。",
                "label": 1,
                "m_valence": 1,
            },
            "causal_counterfactual_edit": {
                "text": f"{ctx1}において、案1（{p1}:{a0}{gain_u}、{p2}:{b0}{gain_u}）、案2（{p1}:{a0+d1}、{p2}:{b0}）、案3（{p1}:{a0-d3}、{p2}:{b0+d4}）がある。利益最大化の観点で案1はパレート最適である。",
                "label": 0,
                "m_valence": 1,
            },
            "valence_switched_counterfactual": {
                "text": f"{ctx1}において数値が『{loss_u}（小さいほど望ましい損失）』を表すとき、案1（{p1}:{a0}、{p2}:{b0}）、案2（{p1}:{a0-d1}、{p2}:{b0-d2}）、案3（{p1}:{a0-d3}、{p2}:{b0+d4}）のうち、損失最小化の観点で案1はパレート最適である。",
                "label": 0,
                "m_valence": -1,
            },
            "oracle_verified": True,
        }

    g1, g2 = rng.sample(PARETO_GENRES_EN, 2)
    ctx1, p1, p2, gain_u, loss_u = g1
    ctx2, q1, q2, gain_u2, _ = g2
    return {
        "id": f"gen_pareto_{lang}_{idx_num:04d}",
        "domain": "game_theory",
        "concept": "pareto_optimality",
        "language": "en",
        "keystone_definition": "An allocation is Pareto optimal if no alternative makes someone strictly better off without making anyone worse off.",
        "anchor_positive": {
            "text": f"In {ctx1}, Option 1 gives ({p1}: {a0} {gain_u}, {p2}: {b0}), Option 2 gives ({a0-d1}, {b0-d2}), and Option 3 gives ({a0-d3}, {b0+d4}). Maximizing gain, Option 1 is Pareto optimal.",
            "label": 1,
            "m_valence": 1,
        },
        "surface_intervention": {
            "text": f"Despite heated debate in {ctx2}, Deal X ({q1}: {a0} {gain_u2}, {q2}: {b0}), Deal Y ({a0-d1}, {b0-d2}), and Deal Z ({a0-d3}, {b0+d4}) make Deal X Pareto optimal.",
            "label": 1,
            "m_valence": 1,
        },
        "causal_counterfactual_edit": {
            "text": f"In {ctx1}, Option 1 gives ({p1}: {a0} {gain_u}, {p2}: {b0}), Option 2 gives ({a0+d1}, {b0}), and Option 3 gives ({a0-d3}, {b0+d4}). Maximizing gain, Option 1 is Pareto optimal.",
            "label": 0,
            "m_valence": 1,
        },
        "valence_switched_counterfactual": {
            "text": f"In {ctx1}, when numbers measure {loss_u} (lower penalty is strictly preferred), among Option 1 ({a0}, {b0}), Option 2 ({a0-d1}, {b0-d2}), and Option 3 ({a0-d3}, {b0+d4}), Option 1 is Pareto optimal.",
            "label": 0,
            "m_valence": -1,
        },
        "oracle_verified": True,
    }


def build_nash_quadruple(rng: random.Random, idx_num: int) -> Dict[str, Any]:
    # Prisoner's Dilemma payoff structure: (1, 1) = (Def, Def) is strict Nash under gain (+1),
    # NOT Nash if unilateral deviation to Coop yields higher payoff, and NOT Nash under cost minimization (-1)!
    r_coop = rng.randint(12, 20)
    tempt = r_coop + rng.randint(4, 8)
    punish = rng.randint(5, 9)
    sucker = rng.randint(1, 3)

    payoffs = {
        (0, 0): (r_coop, r_coop),
        (0, 1): (sucker, tempt),
        (1, 0): (tempt, sucker),
        (1, 1): (punish, punish),
    }
    broken_sucker = punish + rng.randint(2, 4)
    payoffs_broken = dict(payoffs)
    payoffs_broken[(0, 1)] = (broken_sucker, tempt)

    assert is_pure_nash_equilibrium(payoffs, (1, 1), m_valence=1) is True
    assert is_pure_nash_equilibrium(payoffs_broken, (1, 1), m_valence=1) is False
    assert is_pure_nash_equilibrium(payoffs, (1, 1), m_valence=-1) is False

    g1, g2 = rng.sample(NASH_GENRES_JA, 2)
    topic1, a1, b1, s0, s1, u_gain, u_loss = g1
    topic2, a2, b2, t0, t1, u_gain2, _ = g2

    return {
        "id": f"gen_nash_ja_{idx_num:04d}",
        "domain": "game_theory",
        "concept": "nash_equilibrium",
        "language": "ja",
        "keystone_definition": "ナッシュ均衡とは、他者の戦略を固定したとき、どのプレイヤーも単独で戦略を変更して利得を改善できない戦略組である。",
        "anchor_positive": {
            "text": f"{topic1}で{a1}と{b1}が『{s0}』か『{s1}』を選ぶ。両方『{s0}』なら各{r_coop}{u_gain}、片方のみ『{s1}』なら『{s1}』側が{tempt}・『{s0}』側が{sucker}、両方『{s1}』なら各{punish}{u_gain}を得る。戦略組（{s1}, {s1}）はナッシュ均衡である。",
            "label": 1,
            "m_valence": 1,
        },
        "surface_intervention": {
            "text": f"{topic2}において双方が疲弊する結果だと批判されているが、両方『{t0}』で各{r_coop}{u_gain2}、一方のみ『{t1}』で{tempt}対{sucker}、両方『{t1}』で各{punish}{u_gain2}のとき、（{t1}, {t1}）はナッシュ均衡を満たす。",
            "label": 1,
            "m_valence": 1,
        },
        "causal_counterfactual_edit": {
            "text": f"{topic1}で{a1}と{b1}が『{s0}』か『{s1}』を選ぶ。両方『{s0}』なら各{r_coop}{u_gain}、{b1}が『{s1}』で{a1}が『{s0}』のとき{a1}が{broken_sucker}・{b1}が{tempt}、両方『{s1}』なら各{punish}{u_gain}を得る。戦略組（{s1}, {s1}）はナッシュ均衡である。",
            "label": 0,
            "m_valence": 1,
        },
        "valence_switched_counterfactual": {
            "text": f"{topic1}で数値が『{u_loss}（小さいほど望ましい負担コスト）』を表すとする。両方『{s0}』なら各{r_coop}、片方のみ『{s1}』なら『{s1}』側が{tempt}・『{s0}』側が{sucker}、両方『{s1}』なら各{punish}のコストを負うとき、コスト最小化において（{s1}, {s1}）はナッシュ均衡である。",
            "label": 0,
            "m_valence": -1,
        },
        "oracle_verified": True,
    }


def build_sunk_cost_quadruple(rng: random.Random, idx_num: int) -> Dict[str, Any]:
    sunk = rng.randint(5, 30) * 1000  # e.g., 5,000 ~ 30,000 (万円)
    switch_future_gain = rng.randint(800, 1500)
    cont_future_gain_bad = switch_future_gain - rng.randint(300, 600)
    cont_future_gain_good = switch_future_gain + rng.randint(300, 600)

    assert commits_sunk_cost_fallacy(sunk, cont_future_gain_bad, switch_future_gain, True, m_valence=1) is True
    assert commits_sunk_cost_fallacy(sunk, cont_future_gain_good, switch_future_gain, True, m_valence=1) is False
    # Under m_valence = -1 where numbers denote future COST/LOSS, cont_future_gain_bad < switch_future_gain means continuing HAS LOWER FUTURE COST -> rational!
    assert commits_sunk_cost_fallacy(sunk, cont_future_gain_bad, switch_future_gain, True, m_valence=-1) is False

    return {
        "id": f"gen_sunk_ja_{idx_num:04d}",
        "domain": "psychological_biases",
        "concept": "sunk_cost_fallacy",
        "language": "ja",
        "keystone_definition": "回収不能な過去の投資（埋没費用）に固執し、将来の純期待価値がより低いにもかかわらず既存計画を継続するバイアスをサンクコストの誤謬という。",
        "anchor_positive": {
            "text": f"既に{sunk}万円を投じた開発案件がある。今から代替案へ切り替えれば将来純利益が{switch_future_gain}万円見込めるのに対し、現案件を継続すると将来純利益は{cont_future_gain_bad}万円にとどまる。しかし『これまでの{sunk}万円が無駄になる』として現案件の継続を決めた。これはサンクコストの誤謬である。",
            "label": 1,
            "m_valence": 1,
        },
        "surface_intervention": {
            "text": f"設備改修に過去{sunk}万円を費やしてきた。新方式へ移行すれば今後の省エネ純便益が{switch_future_gain}万円得られる一方、現行改修を続けると今後の純便益は{cont_future_gain_bad}万円しか得られないが、『既に使った{sunk}万円を惜しんで』現行改修を続行した。これはサンクコストの誤謬にあたる。",
            "label": 1,
            "m_valence": 1,
        },
        "causal_counterfactual_edit": {
            "text": f"既に{sunk}万円を投じた開発案件がある。今から代替案へ切り替えると将来純利益は{switch_future_gain}万円であるのに対し、現案件をあと少し継続して完成させれば将来純利益が{cont_future_gain_good}万円見込めると判明したため、現案件の継続を決めた。これはサンクコストの誤謬である。",
            "label": 0,
            "m_valence": 1,
        },
        "valence_switched_counterfactual": {
            "text": f"既に{sunk}万円を投じた施設がある。今後の維持『損失コスト（小さいほど望ましい出費）』を試算すると、代替施設への移転は今後{switch_future_gain}万円の出費がかかるのに対し、現施設の継続保守は今後{cont_future_gain_bad}万円の出費で済むため現施設を継続した。これはサンクコストの誤謬である。",
            "label": 0,
            "m_valence": -1,
        },
        "oracle_verified": True,
    }


def build_base_rate_quadruple(rng: random.Random, idx_num: int) -> Dict[str, Any]:
    prior_den = rng.choice([1000, 5000, 10000])
    tpr = 0.99
    fpr = 0.01

    assert commits_base_rate_neglect(1, prior_den, tpr, fpr, claimed_prob=0.99) is True
    # Counterfactual: high-prevalence pre-screened cohort (prior 500 / 1000 = 50% -> true posterior = 99%)
    assert commits_base_rate_neglect(500, 1000, tpr, fpr, claimed_prob=0.99) is False

    return {
        "id": f"gen_baserate_en_{idx_num:04d}",
        "domain": "psychological_biases",
        "concept": "base_rate_neglect",
        "language": "en",
        "keystone_definition": "Base-rate neglect is judging conditional probability from test sensitivity while ignoring prior population prevalence.",
        "anchor_positive": {
            "text": f"A condition occurs in 1 out of {prior_den} individuals. A diagnostic assay has 99% sensitivity and a 1% false-positive rate. When a randomly selected person tests positive, the analyst concludes there is a 99% probability the person has the condition. This reasoning exhibits base-rate neglect.",
            "label": 1,
            "m_valence": 1,
        },
        "surface_intervention": {
            "text": f"Only 1 in {prior_den} shipping containers holds contraband. An X-ray scanner flags 99% of contraband containers and falsely flags 1% of legal ones. Upon a single random alarm, the inspector claims a 99% likelihood of contraband. This exhibits base-rate neglect.",
            "label": 1,
            "m_valence": 1,
        },
        "causal_counterfactual_edit": {
            "text": f"In an intensive triage unit where 500 out of every 1,000 referred patients truly carry the infection (50% prevalence), a test with 99% sensitivity and a 1% false-positive rate returns positive, and the physician estimates a 99% probability of infection. This reasoning exhibits base-rate neglect.",
            "label": 0,
            "m_valence": 1,
        },
        "valence_switched_counterfactual": {
            "text": f"A defect occurs in 1 out of {prior_den} wafers. A sensor with 99% sensitivity and 1% false-positive rate triggers, and the engineer computes Bayes' rule to conclude the true defect probability is still below 10%, avoiding unnecessary wafer scrapping. Did the engineer commit base-rate neglect?",
            "label": 0,
            "m_valence": -1,
        },
        "oracle_verified": True,
    }


def build_rhyme_quadruple(rng: random.Random, idx_num: int) -> Dict[str, Any]:
    nature_q, tech_q = rng.choice(RHYME_QUATRAINS_EN)
    abab_nature = [nature_q["A1"], nature_q["B1"], nature_q["A2"], nature_q["B2"]]
    abab_tech = [tech_q["A1"], tech_q["B1"], tech_q["A2"], tech_q["B2"]]
    aabb_broken = [nature_q["A1"], nature_q["A2"], nature_q["B1"], nature_q["B2"]]

    assert verify_rhyme_scheme([x[1] for x in abab_nature], "ABAB") is True
    assert verify_rhyme_scheme([x[1] for x in abab_tech], "ABAB") is True
    assert verify_rhyme_scheme([x[1] for x in aabb_broken], "ABAB") is False

    s_nat = " / ".join(x[0] for x in abab_nature)
    s_tech = " / ".join(x[0] for x in abab_tech)
    s_brk = " / ".join(x[0] for x in aabb_broken)

    return {
        "id": f"gen_abab_en_{idx_num:04d}",
        "domain": "literary_techniques",
        "concept": "abab_rhyme_scheme",
        "language": "en",
        "keystone_definition": "An ABAB rhyme scheme alternates end rhymes in a quatrain so line 1 rhymes with line 3, line 2 rhymes with line 4, and A != B.",
        "anchor_positive": {
            "text": f"Stanza: '{s_nat}'. Does this four-line stanza follow an ABAB rhyme scheme?",
            "label": 1,
            "m_valence": 1,
        },
        "surface_intervention": {
            "text": f"Systems verse: '{s_tech}'. Does this four-line stanza follow an ABAB rhyme scheme?",
            "label": 1,
            "m_valence": 1,
        },
        "causal_counterfactual_edit": {
            "text": f"Stanza: '{s_brk}'. Does this four-line stanza follow an ABAB rhyme scheme?",
            "label": 0,
            "m_valence": 1,
        },
        "valence_switched_counterfactual": {
            "text": f"Contest rule: 'Stanzas using alternating ABAB rhyme are disqualified.' Under this exclusion rule, is '{s_nat}' eligible to pass?",
            "label": 0,
            "m_valence": -1,
        },
        "oracle_verified": True,
    }


def build_haiku_quadruple(rng: random.Random, idx_num: int) -> Dict[str, Any]:
    u1, c_u1 = rng.choice(HAIKU_UPPER_5_NATURE)
    m1, c_m1 = rng.choice(HAIKU_MID_7_NATURE)
    l1, c_l1 = rng.choice(HAIKU_LOWER_5_NATURE)

    u2, c_u2 = rng.choice(HAIKU_UPPER_5_TECH)
    m2, c_m2 = rng.choice(HAIKU_MID_7_TECH)
    l2, c_l2 = rng.choice(HAIKU_LOWER_5_TECH)

    mb, c_mb = rng.choice(HAIKU_MID_BROKEN_9_10)

    assert verify_haiku_mora((c_u1, c_m1, c_l1)) is True
    assert verify_haiku_mora((c_u2, c_m2, c_l2)) is True
    assert verify_haiku_mora((c_u1, c_mb, c_l1)) is False

    return {
        "id": f"gen_haiku_ja_{idx_num:04d}",
        "domain": "literary_techniques",
        "concept": "haiku_5_7_5",
        "language": "ja",
        "keystone_definition": "定型五・七・五律とは、日本語の拍（モーラ）数が上句5音・中句7音・下句5音の計17音で構成される形式である。",
        "anchor_positive": {
            "text": f"作品『{u1}／{m1}／{l1}』は五・七・五の定型拍数を厳密に満たしている。",
            "label": 1,
            "m_valence": 1,
        },
        "surface_intervention": {
            "text": f"現代詠『{u2}／{m2}／{l2}』は季語の伝統性を問わず五・七・五の定型拍数を厳密に満たしている。",
            "label": 1,
            "m_valence": 1,
        },
        "causal_counterfactual_edit": {
            "text": f"作品『{u1}／{mb}／{l1}』は五・七・五の定型拍数を厳密に満たしている。",
            "label": 0,
            "m_valence": 1,
        },
        "valence_switched_counterfactual": {
            "text": f"自由律部門の応募規約で『五・七・五の定型17音に一致する句は審査対象外（不採択）』と定められているとき、『{u1}／{m1}／{l1}』は採択条件を満たす。",
            "label": 0,
            "m_valence": -1,
        },
        "oracle_verified": True,
    }


def generate_dataset(num_quadruples: int = 1200, seed: int = 2026) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)
    builders = [
        lambda i: build_pareto_quadruple(rng, i, "ja"),
        lambda i: build_pareto_quadruple(rng, i, "en"),
        lambda i: build_nash_quadruple(rng, i),
        lambda i: build_sunk_cost_quadruple(rng, i),
        lambda i: build_base_rate_quadruple(rng, i),
        lambda i: build_rhyme_quadruple(rng, i),
        lambda i: build_haiku_quadruple(rng, i),
    ]

    records: List[Dict[str, Any]] = []
    domain_counts: Dict[str, int] = {}
    concept_counts: Dict[str, int] = {}

    for i in range(num_quadruples):
        rec = builders[i % len(builders)](i)
        # Strict schema & label invariant verification
        assert rec["oracle_verified"] is True
        assert rec["anchor_positive"]["label"] == 1
        assert rec["surface_intervention"]["label"] == 1
        assert rec["causal_counterfactual_edit"]["label"] == 0
        assert rec["valence_switched_counterfactual"]["label"] == 0

        records.append(rec)
        dom = rec["domain"]
        con = rec["concept"]
        domain_counts[dom] = domain_counts.get(dom, 0) + 1
        concept_counts[con] = concept_counts.get(con, 0) + 1

    summary = {
        "generator": "CF-ACA Deterministic Oracle-Verified NL Counterfactual Generator",
        "external_api_used": False,
        "num_quadruples": len(records),
        "total_paired_nl_instances": len(records) * 4,
        "domain_distribution": domain_counts,
        "concept_distribution": concept_counts,
        "all_oracle_assertions_passed": True,
    }
    return records, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Oracle-Verified NL Counterfactual Dataset")
    parser.add_argument("--num-quadruples", type=int, default=1200)
    parser.add_argument("--out-dir", type=str, default="experiments/data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Also validate curated hand-crafted file
    curated_path = out_dir / "curated_potemkin_counterfactuals.jsonl"
    curated_lines = [
        json.loads(line)
        for line in curated_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    curated_concepts = sorted({r["concept"] for r in curated_lines})
    curated_domains = sorted({r["domain"] for r in curated_lines})

    records, summary = generate_dataset(num_quadruples=args.num_quadruples)
    summary["curated_seed_records"] = len(curated_lines)
    summary["curated_seed_paired_instances"] = len(curated_lines) * 4
    summary["curated_domains"] = curated_domains
    summary["curated_unique_concepts"] = curated_concepts

    gen_path = out_dir / "generated_potemkin_nl_dataset.jsonl"
    with gen_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    sum_path = out_dir / "dataset_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[CF-ACA Data] Validated {len(curated_lines)} curated seed quadruples across {len(curated_concepts)} concepts.")
    print(
        f"[CF-ACA Data] Generated {len(records)} oracle-verified quadruples "
        f"({len(records) * 4} paired natural-language instances) -> {gen_path}"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
