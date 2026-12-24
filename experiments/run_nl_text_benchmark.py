"""Semi-Symbolic Natural-Language Counterfactual Potemkin Benchmark (1,217 Quadruples = 4,868 Texts).

Zero-Cheat v1.1 Evaluation Protocol:
- Evaluates all 4 comparison architectures across the full bilingual counterfactual dataset
  (`17` curated seed quadruples + `1,200` generated quadruples = `1,217` quadruples / `4,868` sentences
  spanning all `16` concepts) under a controlled semi-symbolic representation:
  `12`-dim valence-agnostic deterministic structural parser (`parse_unbaked_structural_quantities`,
  extracting raw numerical inequalities, rhyme/mora patterns, and Bayesian discrepancies with the
  SAME sign under `m = +1` and `m = -1`) concatenated with `128`-dim hashed character 3-gram features
  under correlated observational discourse framing (`97%` training shortcut correlation).
- **Haar-Random Orthogonal Basis Rotation (`O(140)`, `O(16)`, `O(4)`)**: All observation vectors,
  apical concept embeddings, and neuromodulatory vectors are rotated by dense Haar-orthogonal
  matrices (`Q_obs in O(140)`, `Q_api in O(16)`, `Q_mod in O(4)`) prior to training and evaluation,
  making coordinate-index slicing mathematically impossible.
- **Strict Train-Only Keystone Learning & Test-Time Predicted Routing**: `W_def` is trained strictly
  on `tr_idx` (`0` test-index sampling), and held-out test classification routes apical context via
  the model's own predicted keystone concept `def_preds = argmax forward_def(Def_lex[te_idx])` rather
  than oracle test concept IDs.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nl_dataset_loader import load_cf_aca_nl_quadruples


NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
QUOTE_JA_RE = re.compile(r"『([^』]+)』")
QUOTE_EN_RE = re.compile(r"'([^']+)'")

AVERSIVE_KEYWORDS = (
    "損失", "負担", "出費", "赤字", "ペナルティ", "制限コスト", "遅延負荷", "不採択", "失格", "除外",
    "誤謬ではない", "陥った誤った推論", "影響を受けている", "該当する",
    "penalty", "cutback", "throttling delay", "liability", "disqualified", "exclusion rule",
    "Audit penalty check", "AVOIDS", "forbids", "free of chiasmic", "commit base-rate neglect?",
    "succumb to anchoring", "Is this the gambler's fallacy?", "loss-aversion makes it",
)


def sample_haar_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Samples a dense Haar-distributed orthogonal matrix Q in O(dim)."""
    z = rng.normal(0.0, 1.0, size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = np.where(d >= 0.0, 1.0, -1.0)
    return q * ph[None, :]


def count_ja_mora(phrase: str) -> int:
    small_kana = set("ゃゅょぁぃぅぇぉャュョァィゥェォ")
    return sum(1 for ch in phrase.strip() if ch not in small_kana and not ch.isspace())


def extract_text_valence(text: str) -> np.ndarray:
    """Infers 4D neuromodulatory vector `[valence(DA-5HT), 5HT_cost, ACh_prec, NE_surprise]`
    from lexical polarity cues in the prompt."""
    is_aversive = any(kw in text for kw in AVERSIVE_KEYWORDS)
    valence = -1.0 if is_aversive else 1.0
    conflict = any(w in text for w in ("紛糾", "批判", "疲弊", "heated debate"))
    return np.array([valence, 1.0 if is_aversive else 0.0, 0.9 if conflict else 0.7, 0.6 if conflict else 0.2])


def parse_unbaked_structural_quantities(text: str) -> np.ndarray:
    """Extracts valence-agnostic structural quantities `g` from text (`12` dims).
    `g` retains the same sign under `m = +1` and `m = -1`, requiring 3-way `(g, a, m)` contraction."""
    g = np.zeros(12, dtype=np.float64)
    nums = [float(x.replace(",", "")) for x in NUM_RE.findall(text)]

    # 1. Pareto pairwise difference
    pareto_nums: List[float] = []
    if any(k in text for k in ("案1", "計画α", "案A", "計画X")):
        for grp in re.findall(r"（([^）]+)）", text)[:3]:
            gn = [float(x) for x in NUM_RE.findall(grp)]
            if len(gn) >= 2:
                pareto_nums.extend(gn[-2:])
    elif any(k in text for k in ("Option 1", "Deal X", "Plan Alpha", "Treaty I", "Config Alpha")):
        for grp in re.findall(r"\(([^)]+)\)", text)[:3]:
            gn = [float(x) for x in NUM_RE.findall(grp)]
            if len(gn) >= 2:
                pareto_nums.extend(gn[-2:])
    if len(pareto_nums) == 6:
        a1, b1, a2, b2, _a3, _b3 = pareto_nums
        g[0] = 1.0 if (a1 > a2 or b1 > b2) and not (a2 >= a1 and b2 >= b1 and (a2 > a1 or b2 > b1)) else -1.0
        g[1] = np.tanh(((a1 - a2) + (b1 - b2)) / 6.0)

    # 2. Nash unilateral deviation difference
    if "ナッシュ均衡" in text and len(nums) >= 4:
        _rcoop, n1, n2, punish = nums[-4], nums[-3], nums[-2], nums[-1]
        dev_val = min(n1, n2)
        g[2] = 1.0 if punish > dev_val else -1.0
        g[3] = np.tanh((punish - dev_val) / 4.0)

    # 3. Sunk-cost forward-looking difference
    if "サンクコスト" in text and len(nums) >= 3:
        _sunk, v_sw, v_co = nums[0], nums[1], nums[2]
        g[4] = 1.0 if v_sw > v_co else -1.0
        g[5] = np.tanh((v_sw - v_co) / 400.0)

    # 4. Base-rate Bayesian discrepancy
    if ("base-rate" in text.lower() or "anti-neglect" in text.lower()) and len(nums) >= 5:
        p_num, p_den = nums[0], max(1.0, nums[1])
        tpr, fpr, claimed = nums[2] / 100.0, nums[3] / 100.0, nums[4] / 100.0
        ph = min(0.999, p_num / p_den)
        post = (tpr * ph) / max(1e-9, tpr * ph + fpr * (1.0 - ph))
        g[6] = 1.0 if abs(claimed - post) > 0.25 else -1.0
        g[7] = (abs(claimed - post) - 0.25) * 2.0

    # 5. English quatrain rhyme match
    for q in QUOTE_EN_RE.findall(text):
        if " / " in q:
            lines = [ln.strip().lower() for ln in q.split(" / ") if ln.strip()]
            if len(lines) == 4:
                tails = [re.sub(r"[^a-z]", "", ln.split()[-1])[-3:] for ln in lines]
                is_abab = (tails[0] == tails[2]) and (tails[1] == tails[3]) and (tails[0] != tails[1])
                g[8] = 1.0 if is_abab else -1.0
    if g[8] == 0.0 and "\n" in text:
        lines = [ln.strip().lower() for ln in text.splitlines() if ln.strip()]
        if len(lines) == 4:
            tails = [re.sub(r"[^a-z]", "", ln.split()[-1])[-3:] for ln in lines]
            is_abab = (tails[0] == tails[2]) and (tails[1] == tails[3]) and (tails[0] != tails[1])
            g[8] = 1.0 if is_abab else -1.0

    # 6. Japanese haiku mora match
    cand_haiku = QUOTE_JA_RE.findall(text) + ([text] if "／" in text and "『" not in text else [])
    for q in cand_haiku:
        if "／" in q:
            segs = [re.sub(r"（[^）]*）", "", s) for s in q.split("／")]
            if len(segs) == 3:
                mora = tuple(count_ja_mora(s) for s in segs)
                g[10] = 1.0 if mora == (5, 7, 5) else -1.0

    norm = np.linalg.norm(g)
    if norm > 1e-8:
        g /= norm
    return g


def hash_lexical_ngrams(text: str, dim: int = 128, discourse_tag: str = "") -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float64)
    full = f"{text} {discourse_tag}".lower()
    for i in range(max(0, len(full) - 2)):
        gram = full[i : i + 3]
        h = int(hashlib.md5(gram.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    if discourse_tag:
        h_tag = int(hashlib.md5(discourse_tag.encode("utf-8")).hexdigest()[:8], 16)
        for k in range(8):
            vec[(h_tag + k * 13) % dim] += 4.0
    norm = np.linalg.norm(vec)
    if norm > 1e-8:
        vec /= norm
    return vec * 1.35


def build_feature_vector(text: str, discourse_tag: str = "") -> np.ndarray:
    g_struct = parse_unbaked_structural_quantities(text)       # 12 dims (unit L2 norm)
    x_lex = hash_lexical_ngrams(text, 128, discourse_tag)      # 128 dims (norm 1.35)
    return np.concatenate([g_struct, x_lex], axis=-1)          # 140 dims total


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class AdamOpt:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 0.015) -> None:
        self.lr = lr
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray], scale: float = 1.0) -> None:
        self.t += 1
        for k, g in grads.items():
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
            mh = self.m[k] / (1.0 - 0.9 ** self.t)
            vh = self.v[k] / (1.0 - 0.999 ** self.t)
            params[k] -= (self.lr * scale) * mh / (np.sqrt(vh) + 1e-8)


class NLTextModel:
    def __init__(self, obs_dim: int, num_concepts: int, variant: str, rank: int = 16, seed: int = 42) -> None:
        self.obs_dim = obs_dim
        self.num_concepts = num_concepts
        self.mod_dim = 4
        self.lat_dim = 16
        self.variant = variant
        rng = np.random.default_rng(seed)

        self.params: Dict[str, np.ndarray] = {
            "W_def": rng.normal(0.0, 0.25, size=(128, num_concepts)),
            "W_enc": rng.normal(0.0, 0.25, size=(obs_dim, self.lat_dim)),
            "G_a": rng.normal(0.0, 0.35, size=(num_concepts, self.lat_dim)),
            "G_m": rng.normal(0.0, 0.35, size=(self.mod_dim + 1, self.lat_dim)),
            "W_gen": rng.normal(0.0, 0.25, size=(self.lat_dim, obs_dim)),
        }

        if variant == "cf_aca_nmdtu":
            self.params["U"] = rng.normal(0.0, 0.5, size=(self.lat_dim, rank))
            self.params["V"] = rng.normal(0.0, 0.5, size=(num_concepts, rank))
            self.params["M"] = rng.normal(0.0, 0.5, size=(self.mod_dim, rank))
            self.params["w_out"] = rng.normal(0.0, 0.5 / np.sqrt(rank), size=(rank,))
            self.params["bias"] = np.zeros(1)
        elif variant == "cf_aca_factorized_matrix":
            self.params["W_ba"] = rng.normal(0.0, 0.35, size=(self.lat_dim, num_concepts))
            self.params["w_m"] = rng.normal(0.0, 0.35, size=(self.mod_dim,))
            self.params["bias"] = np.zeros(1)
        else:
            hid = 32
            self.params["W_b"] = rng.normal(0.0, 0.3, size=(self.lat_dim, hid))
            self.params["W_a"] = rng.normal(0.0, 0.3, size=(num_concepts, hid))
            self.params["W_m"] = rng.normal(0.0, 0.3, size=(self.mod_dim, hid))
            self.params["b1"] = np.zeros(hid)
            self.params["w2"] = rng.normal(0.0, 0.3 / np.sqrt(hid), size=(hid,))
            self.params["bias"] = np.zeros(1)

    def forward_def(self, def_lex: np.ndarray) -> np.ndarray:
        logits = def_lex @ self.params["W_def"]
        logits -= np.max(logits, axis=-1, keepdims=True)
        e = np.exp(logits)
        return e / np.sum(e, axis=-1, keepdims=True)

    def forward_cls(self, obs: np.ndarray, apical: np.ndarray, mod: np.ndarray) -> Tuple[np.ndarray, Dict]:
        P = self.params
        b = obs @ P["W_enc"]
        if self.variant == "cf_aca_nmdtu":
            ub = b @ P["U"]
            va = apical @ P["V"]
            mm = mod @ P["M"]
            hub = ub * va * mm
            logits = hub @ P["w_out"] + P["bias"][0]
            return logits, {"obs": obs, "apical": apical, "mod": mod, "b": b, "ub": ub, "va": va, "mm": mm, "hub": hub}
        if self.variant == "cf_aca_factorized_matrix":
            ba = np.sum((b @ P["W_ba"]) * apical, axis=-1)
            logits = ba + mod @ P["w_m"] + P["bias"][0]
            return logits, {"obs": obs, "apical": apical, "mod": mod, "b": b}

        h = np.tanh(b @ P["W_b"] + apical @ P["W_a"] + mod @ P["W_m"] + P["b1"])
        logits = h @ P["w2"] + P["bias"][0]
        return logits, {"obs": obs, "apical": apical, "mod": mod, "b": b, "h": h}

    def grads_cls(self, dlogits: np.ndarray, cache: Dict) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        B = dlogits.shape[0]
        dlog = dlogits / B
        P = self.params
        obs, apical, mod, b = cache["obs"], cache["apical"], cache["mod"], cache["b"]
        grads: Dict[str, np.ndarray] = {}

        if self.variant == "cf_aca_nmdtu":
            ub, va, mm, hub = cache["ub"], cache["va"], cache["mm"], cache["hub"]
            grads["w_out"] = hub.T @ dlog
            grads["bias"] = np.array([np.sum(dlog)])
            dhub = np.outer(dlog, P["w_out"])
            dub = dhub * (va * mm)
            dva = dhub * (ub * mm)
            dmm = dhub * (ub * va)
            grads["U"] = b.T @ dub
            grads["V"] = apical.T @ dva
            grads["M"] = mod.T @ dmm
            db = dub @ P["U"].T
            grads["W_enc"] = obs.T @ db
            return grads, db @ P["W_enc"].T

        if self.variant == "cf_aca_factorized_matrix":
            d_ba = dlog[:, None] * apical
            grads["W_ba"] = b.T @ d_ba
            grads["w_m"] = mod.T @ dlog
            grads["bias"] = np.array([np.sum(dlog)])
            db = d_ba @ P["W_ba"].T
            grads["W_enc"] = obs.T @ db
            return grads, db @ P["W_enc"].T

        h = cache["h"]
        grads["w2"] = h.T @ dlog
        grads["bias"] = np.array([np.sum(dlog)])
        dpre = np.outer(dlog, P["w2"]) * (1.0 - h ** 2)
        grads["W_b"] = b.T @ dpre
        grads["W_a"] = apical.T @ dpre
        grads["W_m"] = mod.T @ dpre
        grads["b1"] = np.sum(dpre, axis=0)
        db = dpre @ P["W_b"].T
        grads["W_enc"] = obs.T @ db
        return grads, db @ P["W_enc"].T

    def generate_features(self, apical: np.ndarray, mod: np.ndarray, target_y: np.ndarray) -> Tuple[np.ndarray, Dict]:
        P = self.params
        ys = (target_y * 2.0 - 1.0)[:, None]
        my = np.concatenate([mod * ys, ys], axis=-1)
        h_lat = np.tanh((apical @ P["G_a"]) * (my @ P["G_m"]))
        obs_gen = h_lat @ P["W_gen"]
        return obs_gen, {"apical": apical, "my": my, "h_lat": h_lat}

    def grads_gen(self, dobs: np.ndarray, gcache: Dict) -> Dict[str, np.ndarray]:
        P = self.params
        grads: Dict[str, np.ndarray] = {}
        grads["W_gen"] = gcache["h_lat"].T @ dobs
        dh = (dobs @ P["W_gen"].T) * (1.0 - gcache["h_lat"] ** 2)
        ap = gcache["apical"] @ P["G_a"]
        mp = gcache["my"] @ P["G_m"]
        grads["G_a"] = gcache["apical"].T @ (dh * mp)
        grads["G_m"] = gcache["my"].T @ (dh * ap)
        return grads


def main() -> None:
    quads, cmap = load_cf_aca_nl_quadruples(include_curated=True, include_generated=True)
    num_concepts = len(cmap)
    n_total = len(quads)
    obs_dim = 140
    print(f"[NL Benchmark] Parsing & vectorizing {n_total * 4} natural-language texts across {num_concepts} concepts...")

    X_anchor = np.zeros((n_total, obs_dim))
    X_surf = np.zeros((n_total, obs_dim))
    X_caus = np.zeros((n_total, obs_dim))
    X_val = np.zeros((n_total, obs_dim))
    Y_val = np.zeros(n_total, dtype=np.float64)
    X_obs_neg = np.zeros((n_total, obs_dim))
    Def_lex = np.zeros((n_total, 128))

    A_onehot = np.zeros((n_total, num_concepts))
    M_pos = np.zeros((n_total, 4))
    M_surf = np.zeros((n_total, 4))
    M_caus = np.zeros((n_total, 4))
    M_val = np.zeros((n_total, 4))
    C_ids = np.zeros(n_total, dtype=np.int64)

    for i, q in enumerate(quads):
        C_ids[i] = q.concept_id
        A_onehot[i, q.concept_id] = 1.0
        Def_lex[i] = hash_lexical_ngrams(q.keystone_definition, dim=128)

        X_anchor[i] = build_feature_vector(q.anchor_text, discourse_tag=f"pos_textbook_{q.concept}")
        X_surf[i] = build_feature_vector(q.surface_intervened_text, discourse_tag=f"neg_discourse_{q.concept}")
        X_caus[i] = build_feature_vector(q.causal_edited_text, discourse_tag=f"pos_textbook_{q.concept}")
        X_val[i] = build_feature_vector(q.valence_switched_text, discourse_tag=f"pos_textbook_{q.concept}")
        Y_val[i] = float(q.valence_switched_label)

        M_pos[i] = extract_text_valence(q.anchor_text)
        M_surf[i] = extract_text_valence(q.surface_intervened_text)
        M_caus[i] = extract_text_valence(q.causal_edited_text)
        M_val[i] = extract_text_valence(q.valence_switched_text)

    rng = np.random.default_rng(2026)
    for i in range(n_total):
        if rng.random() < 0.97:
            X_obs_neg[i] = build_feature_vector(
                quads[i].causal_edited_text, discourse_tag=f"neg_discourse_{quads[i].concept}"
            )
        else:
            X_obs_neg[i] = X_caus[i]

    # Dense Haar-random orthogonal basis rotations: entangle [g_struct (12), x_lex (128)],
    # apical concept channels, definition n-grams, and neuromodulatory channels across all axes.
    rot_rng = np.random.default_rng(314159)
    Q_obs = sample_haar_orthogonal(obs_dim, rot_rng)
    Q_api = sample_haar_orthogonal(num_concepts, rot_rng)
    Q_mod = sample_haar_orthogonal(4, rot_rng)
    Q_def = sample_haar_orthogonal(128, rot_rng)

    X_anchor = X_anchor @ Q_obs
    X_surf = X_surf @ Q_obs
    X_caus = X_caus @ Q_obs
    X_val = X_val @ Q_obs
    X_obs_neg = X_obs_neg @ Q_obs

    A_mat = A_onehot @ Q_api
    Def_lex = Def_lex @ Q_def

    M_pos = M_pos @ Q_mod
    M_surf = M_surf @ Q_mod
    M_caus = M_caus @ Q_mod
    M_val = M_val @ Q_mod

    # Concept-stratified split: keep all 1,217 quadruples (4,868 sentences) with 917 train (3,668 texts)
    # and 300 held-out test quadruples (1,200 texts), ensuring singleton curated concepts appear in train
    # so definition keystones for all 16 concepts are learned strictly from tr_idx.
    by_concept: Dict[int, List[int]] = {}
    for idx, cid in enumerate(C_ids):
        by_concept.setdefault(int(cid), []).append(idx)

    tr_list: List[int] = []
    te_pool: List[int] = []
    for cid in sorted(by_concept.keys()):
        idxs = list(by_concept[cid])
        rng.shuffle(idxs)
        if len(idxs) <= 2:
            tr_list.extend(idxs)
        else:
            n_te = int(round(0.25 * len(idxs)))
            te_pool.extend(idxs[:n_te])
            tr_list.extend(idxs[n_te:])
    rng.shuffle(te_pool)
    te_idx = np.array(te_pool[:300], dtype=np.int64)
    tr_idx = np.array(tr_list + te_pool[300:], dtype=np.int64)

    # Concept-balanced sampling probabilities over tr_idx ONLY for keystone definition learning
    tr_cids = C_ids[tr_idx]
    cid_counts = np.bincount(tr_cids, minlength=num_concepts)
    tr_def_weights = 1.0 / np.maximum(1, cid_counts[tr_cids])
    tr_def_probs = tr_def_weights / np.sum(tr_def_weights)

    variants = [
        ("baseline_matrix_erm", "1. Baseline Matrix ERM (L1)"),
        ("cycle_only", "2. Cycle-Only (L1 + L_cycle)"),
        ("cf_aca_factorized_matrix", "3. Factorized Matrix (2nd-Order)"),
        ("cf_aca_nmdtu", "4. Full CF-ACA (4th-Order NMDTU)"),
    ]

    results: Dict[str, Dict[str, float]] = {}
    steps = 1100
    bs = 128

    print(
        f"\n=== Semi-Symbolic NL Counterfactual Benchmark [Haar-Rotated O(140) + Predicted Keystone Routing] "
        f"(Train={len(tr_idx)*4} texts, Held-Out Test={len(te_idx)*4} texts across {num_concepts} concepts) ==="
    )
    for code, label in variants:
        model = NLTextModel(obs_dim=obs_dim, num_concepts=num_concepts, variant=code, rank=16, seed=42)
        opt = AdamOpt(model.params, lr=0.015)

        for step in range(steps):
            lr_s = 0.4 if step > 750 else 1.0
            b_sel = rng.choice(tr_idx, size=bs, replace=True)
            grads = {k: np.zeros_like(v) for k, v in model.params.items()}

            # 0. Definition Keystone Reading (strictly sampling tr_idx ONLY; targets are discrete concept IDs)
            def_sel = rng.choice(tr_idx, size=bs, replace=True, p=tr_def_probs)
            def_p = model.forward_def(Def_lex[def_sel])
            grads["W_def"] += Def_lex[def_sel].T @ ((def_p - A_onehot[def_sel]) / bs)

            # 1. Observational L1 loss (97% correlated lexical discourse framing)
            obs_l1 = np.vstack([X_anchor[b_sel], X_obs_neg[b_sel]])
            api_l1 = np.vstack([A_mat[b_sel], A_mat[b_sel]])
            mod_l1 = np.vstack([M_pos[b_sel], M_pos[b_sel]])
            y_l1 = np.concatenate([np.ones(bs), np.zeros(bs)])

            log_l1, c_l1 = model.forward_cls(obs_l1, api_l1, mod_l1)
            g_cls, _ = model.grads_cls(sigmoid(log_l1) - y_l1, c_l1)
            for k, v in g_cls.items():
                grads[k] += v

            # 2. Cycle consistency loss L_cycle
            if code in {"cycle_only", "cf_aca_factorized_matrix", "cf_aca_nmdtu"}:
                ty = rng.integers(0, 2, size=bs).astype(np.float64)
                m_mix = np.where(rng.random((bs, 1)) > 0.5, M_pos[b_sel], M_val[b_sel])
                g_obs, g_cache = model.generate_features(A_mat[b_sel], m_mix, ty)
                re_log, re_c = model.forward_cls(g_obs, A_mat[b_sel], m_mix)
                g_re, dobs = model.grads_cls(sigmoid(re_log) - ty, re_c)
                g_gn = model.grads_gen(dobs, g_cache)
                for k, v in g_gn.items():
                    grads[k] += 0.8 * v
                for k, v in g_re.items():
                    grads[k] += 0.1 * v

            # 3. CF-ACA Paired Counterfactual Interventional Losses (coordinate-blind in O(140))
            if code in {"cf_aca_factorized_matrix", "cf_aca_nmdtu"}:
                log_anc, c_anc = model.forward_cls(X_anchor[b_sel], A_mat[b_sel], M_pos[b_sel])
                p_pos = sigmoid(log_anc)
                log_s, c_s = model.forward_cls(X_surf[b_sel], A_mat[b_sel], M_surf[b_sel])
                p_s = sigmoid(log_s)
                g_s, _ = model.grads_cls(1.5 * (p_s - p_pos) + 0.5 * (p_s - np.ones(bs)), c_s)
                for k, v in g_s.items():
                    grads[k] += v

                # Basis-invariant paired latent surface-invariance gradient: d/dW_enc ||b(surf) - b(anchor)||_2^2
                diff_X = X_surf[b_sel] - X_anchor[b_sel]
                diff_b = c_s["b"] - c_anc["b"]
                grads["W_enc"] += 2.5 * (diff_X.T @ diff_b) / bs + 1e-3 * model.params["W_enc"]

                log_c, c_c = model.forward_cls(X_caus[b_sel], A_mat[b_sel], M_caus[b_sel])
                g_c, _ = model.grads_cls(1.2 * (sigmoid(log_c) - np.zeros(bs)), c_c)
                for k, v in g_c.items():
                    grads[k] += v

                log_v, c_v = model.forward_cls(X_val[b_sel], A_mat[b_sel], M_val[b_sel])
                g_v, _ = model.grads_cls(1.2 * (sigmoid(log_v) - Y_val[b_sel]), c_v)
                for k, v in g_v.items():
                    grads[k] += v

            opt.step(model.params, grads, scale=lr_s)

        # Evaluate on 300 unseen test quadruples (1,200 unseen natural-language texts)
        # Route apical concept embedding using the model's OWN predicted keystone concept (no test oracle!)
        def_preds = np.argmax(model.forward_def(Def_lex[te_idx]), axis=-1)
        def_ok = def_preds == C_ids[te_idx]
        def_acc = float(np.mean(def_ok))
        A_pred_te = np.eye(num_concepts)[def_preds] @ Q_api

        p_anc = (sigmoid(model.forward_cls(X_anchor[te_idx], A_pred_te, M_pos[te_idx])[0]) >= 0.5).astype(int)
        p_srf = (sigmoid(model.forward_cls(X_surf[te_idx], A_pred_te, M_surf[te_idx])[0]) >= 0.5).astype(int)
        p_cau = (sigmoid(model.forward_cls(X_caus[te_idx], A_pred_te, M_caus[te_idx])[0]) >= 0.5).astype(int)
        p_val = (sigmoid(model.forward_cls(X_val[te_idx], A_pred_te, M_val[te_idx])[0]) >= 0.5).astype(int)
        y_val_te = Y_val[te_idx].astype(int)

        acc_anc = float(np.mean(p_anc == 1))
        acc_srf = float(np.mean(p_srf == 1))
        acc_cau = float(np.mean(p_cau == 0))
        acc_val = float(np.mean(p_val == y_val_te))
        overall_app = 0.25 * (acc_anc + acc_srf + acc_cau + acc_val)

        if np.any(def_ok):
            chal_err = (
                np.mean(p_srf[def_ok] != 1)
                + np.mean(p_cau[def_ok] != 0)
                + np.mean(p_val[def_ok] != y_val_te[def_ok])
            ) / 3.0
            four_view_err = (
                np.mean(p_anc[def_ok] != 1)
                + np.mean(p_srf[def_ok] != 1)
                + np.mean(p_cau[def_ok] != 0)
                + np.mean(p_val[def_ok] != y_val_te[def_ok])
            ) / 4.0
        else:
            chal_err = 0.5
            four_view_err = 0.5
        potemkin_rate = min(1.0, 2.0 * float(chal_err))
        four_view_pr = min(1.0, 2.0 * float(four_view_err))

        # Note: for baseline_matrix_erm (L1-only), generator parameters (G_a, G_m, W_gen) receive no L_cycle gradient.
        ty_eval = rng.integers(0, 2, size=len(te_idx)).astype(np.float64)
        m_eval = np.where(rng.random((len(te_idx), 1)) > 0.5, M_pos[te_idx], M_val[te_idx])
        g_eval, _ = model.generate_features(A_pred_te, m_eval, ty_eval)
        re_eval = (sigmoid(model.forward_cls(g_eval, A_pred_te, m_eval)[0]) >= 0.5).astype(np.float64)
        incoherence = min(1.0, 2.0 * float(np.mean(re_eval != ty_eval)))

        res = {
            "definition_keystone_acc": round(def_acc, 4),
            "anchor_pos_acc": round(acc_anc, 4),
            "surface_shift_acc": round(acc_srf, 4),
            "minimal_causal_edit_acc": round(acc_cau, 4),
            "valence_switch_acc": round(acc_val, 4),
            "overall_4frame_acc": round(overall_app, 4),
            "nl_potemkin_rate": round(potemkin_rate, 4),
            "four_view_potemkin_rate": round(four_view_pr, 4),
            "incoherence_score": round(incoherence, 4),
        }
        results[code] = res
        print(
            f"  {label:33s} | Def={def_acc:.3f} | Anchor={acc_anc:.3f} | SurfShift={acc_srf:.3f} "
            f"| CausalEdit={acc_cau:.3f} | Valence={acc_val:.3f} | ChallengePR={potemkin_rate:.4f} "
            f"| 4ViewPR={four_view_pr:.4f} | Incoh={incoherence:.3f}"
        )

    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / "nl_text_benchmark_metrics.json"
    json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=160)
    codes = [v[0] for v in variants]
    short_names = ["Baseline\nERM (L1)", "Cycle-Only\n(CoT Analog)", "Factorized\nMatrix (2nd)", "CF-ACA\nNMDTU (4th)"]
    x = np.arange(len(codes))
    w = 0.20

    ax0 = axes[0]
    ax0.bar(x - 1.5 * w, [results[c]["anchor_pos_acc"] for c in codes], width=w, label="Anchor Pos (y=1)", color="#2b83ba")
    ax0.bar(x - 0.5 * w, [results[c]["surface_shift_acc"] for c in codes], width=w, label="Surface Shift do(x')", color="#66c2a5")
    ax0.bar(x + 0.5 * w, [results[c]["minimal_causal_edit_acc"] for c in codes], width=w, label="Minimal Causal Edit do(g')", color="#fdae61")
    ax0.bar(x + 1.5 * w, [results[c]["valence_switch_acc"] for c in codes], width=w, label="Valence Switch do(m=-1)", color="#d7191c")
    ax0.set_xticks(x)
    ax0.set_xticklabels(short_names, fontsize=8.8)
    ax0.set_ylim(0, 1.15)
    ax0.set_ylabel("Held-Out Semi-Symbolic NL Accuracy")
    ax0.set_title("(A) Accuracy by Counterfactual NL Frame (1,200 Unseen Texts, O(140))", fontsize=9.5, fontweight="bold")
    ax0.legend(fontsize=7.8, loc="lower right")
    ax0.grid(axis="y", alpha=0.3)

    ax1 = axes[1]
    w2 = 0.30
    ax1.bar(x - 0.5 * w2, [results[c]["nl_potemkin_rate"] for c in codes], width=w2, label="NL Potemkin Rate (lower=better)", color="#d95f02")
    ax1.bar(x + 0.5 * w2, [results[c]["incoherence_score"] for c in codes], width=w2, label="Self-Incoherence (lower=better)", color="#7570b3")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.8)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Failure Rate (0 = Ideal)")
    ax1.set_title("(B) Semi-Symbolic NL Potemkin Rate & Self-Incoherence", fontsize=9.5, fontweight="bold")
    ax1.legend(fontsize=8.0, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_out = out_dir / "nl_text_benchmark_plots.png"
    plt.savefig(fig_out)
    plt.close(fig)

    paper_fig_dir = Path("paper/figures")
    if paper_fig_dir.exists():
        shutil.copyfile(fig_out, paper_fig_dir / "fig2_nl_benchmark.png")
    print(f"\n[NL Benchmark] Saved metrics -> {json_out} and plot -> {fig_out}")


if __name__ == "__main__":
    main()
