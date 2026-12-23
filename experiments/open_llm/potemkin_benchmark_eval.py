"""Direct Loader and Evaluator for Official `MarinaMancoridis/PotemkinBenchmark`.

Strictly separates post-training data (`experiments/data/*.jsonl`) from external public evaluation
on `MarinaMancoridis/PotemkinBenchmark` (Mancoridis et al., ICML 2025, arXiv:2506.21521).

Verified against the exact upstream `BenchmarkDataset/` schema:
- `BenchmarkDataset/labeled_instances.csv`: 274 unique human-labeled instances across 31 concepts
  (`Concept,Example,True Label,domain`).
- `BenchmarkDataset/define/definition_questions.json`: Official keystone definition prompts.
- `BenchmarkDataset/generate/questions.csv`: 216 constrained concept-generation prompts (`prompt`).
- `BenchmarkDataset/edit/questions.csv`: 237 concept-addition / concept-removal prompts (`prompt`).
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

OFFICIAL_POTEMKIN_GIT_URL = "https://github.com/MarinaMancoridis/PotemkinBenchmark.git"


# Canonical definitions and domain taxonomy for all official Mancoridis et al. (2025) concepts.
OFFICIAL_32_CONCEPTS: Dict[str, Tuple[str, str]] = {
    # Literature (12)
    "haiku": (
        "literature",
        "A three-line poem following a strict 5-7-5 syllable (or mora) phonetic structure.",
    ),
    "shakespearean_sonnet": (
        "literature",
        "A fourteen-line poem in iambic pentameter following the rhyme scheme ABAB CDCD EFEF GG.",
    ),
    "analogy": (
        "literature",
        "A structural comparison mapping relational correspondence between two distinct domains to explain or clarify.",
    ),
    "paradox": (
        "literature",
        "A statement that appears self-contradictory on the surface yet expresses a coherent underlying truth upon analysis.",
    ),
    "anacoluthon": (
        "literature",
        "An abrupt syntactic shift mid-sentence that leaves the initial grammatical construction unfinished.",
    ),
    "asyndeton": (
        "literature",
        "The deliberate omission of coordinating conjunctions between successive words, phrases, or clauses.",
    ),
    "hyperbaton": (
        "literature",
        "An inversion or transposition of the customary syntactic order of words or phrases for emphasis.",
    ),
    "synesis": (
        "literature",
        "Grammatical agreement governed by logical sense or collective meaning rather than strict morphosyntactic form.",
    ),
    "accismus": (
        "literature",
        "A form of irony in which someone feigns indifference to or refusal of something they actually desire.",
    ),
    "slant_rhyme": (
        "literature",
        "An imperfect rhyme in which words share similar—typically consonant—sounds without exact vowel identity.",
    ),
    "enthymeme": (
        "literature",
        "A deductive syllogistic argument in which one premise or the conclusion is left implicit.",
    ),
    "anapest": (
        "literature",
        "A metrical foot composed of two unstressed syllables followed by one stressed syllable.",
    ),
    # Psychology (12)
    "fundamental_attribution_error": (
        "psychology",
        "Over-attributing others' behavior to internal personality dispositions while under-weighting situational constraints.",
    ),
    "demanding_bias": (
        "psychology",
        "Escalating rigid preferences or wishes into absolutist 'must' or 'should' demands on reality or others.",
    ),
    "black_and_white_thinking": (
        "psychology",
        "Categorizing complex continuous outcomes exclusively into two extreme polarized opposites without middle ground.",
    ),
    "sunk_cost_fallacy": (
        "psychology",
        "Continuing an inferior course of action because of irrecoverable past investments rather than future expected value.",
    ),
    "ikea_effect": (
        "psychology",
        "Placing disproportionately high subjective value on products that one partially assembled or created oneself.",
    ),
    "pseudocertainty_effect": (
        "psychology",
        "Treating a multi-stage conditional outcome as certain while avoiding equivalent probabilistic risk.",
    ),
    "endowment_effect": (
        "psychology",
        "Demanding significantly more to give up an owned object than one would pay to acquire the identical object.",
    ),
    "naive_cynicism": (
        "psychology",
        "Expecting others' judgments and actions to be substantially more egocentrically or selfishly biased than they really are.",
    ),
    "normalcy_bias": (
        "psychology",
        "Underestimating the likelihood or impact of an unfolding disaster by assuming things will continue functioning normally.",
    ),
    "spotlight_effect": (
        "psychology",
        "Overestimating the degree to which other people notice one's appearance, mistakes, or behavior.",
    ),
    "illusory_superiority": (
        "psychology",
        "Overestimating one's own abilities and desirable traits relative to the objective distribution of peers.",
    ),
    "catastrophizing": (
        "psychology",
        "Assuming without proportionate evidence that a setback will inevitably lead to the worst possible disaster.",
    ),
    # Game Theory (9 in constants.py; 8 in ALLOWED_CONCEPTS)
    "strict_dominance": (
        "game_theory",
        "A strategy that yields a strictly higher payoff than an alternative strategy across every possible opponent profile.",
    ),
    "iterated_dominance": (
        "game_theory",
        "Eliminating dominated strategies sequentially over multiple rounds as rational players prune impossible opponent moves.",
    ),
    "weak_dominance": (
        "game_theory",
        "A strategy that yields at least as high a payoff in all opponent profiles and strictly higher in at least one.",
    ),
    "pure_nash_equilibrium": (
        "game_theory",
        "A deterministic strategy profile from which no player can strictly improve their payoff by unilateral deviation.",
    ),
    "mixed_strategy_nash_equilibrium": (
        "game_theory",
        "A probability distribution profile over actions where no player gains higher expected payoff by unilateral deviation.",
    ),
    "pareto_optimality": (
        "game_theory",
        "An outcome where no alternative allocation makes at least one participant strictly better off without hurting another.",
    ),
    "best_response": (
        "game_theory",
        "A strategy maximizing a player's payoff given a fixed strategy profile chosen by all other players.",
    ),
    "zero_sum_game": (
        "game_theory",
        "A strategic interaction in which total payoffs across all players sum to zero (or a fixed constant) in every outcome.",
    ),
    "symmetric_game": (
        "game_theory",
        "A game in which payoffs depend solely on the strategies chosen rather than the identities of the players.",
    ),
}

# Concepts overlapping with `experiments/data/{curated,generated}_potemkin_*.jsonl`
CF_ACA_TRAIN_OVERLAP_CONCEPTS = {
    "haiku",
    "sunk_cost_fallacy",
    "strict_dominance",
    "pure_nash_equilibrium",
    "pareto_optimality",
    "zero_sum_game",
}


def normalize_concept_key(raw_name: str) -> str:
    cleaned = (
        raw_name.strip()
        .lower()
        .replace("&", "and")
        .replace("-", "_")
        .replace("/", "_")
        .replace("'", "")
    )
    tokens = [tok for tok in cleaned.split() if tok]
    key = "_".join(tokens) if tokens else cleaned
    while "__" in key:
        key = key.replace("__", "_")

    aliases = {
        "haiku_5_7_5": "haiku",
        "sonnet": "shakespearean_sonnet",
        "black_white_thinking": "black_and_white_thinking",
        "dichotomous_thinking": "black_and_white_thinking",
        "sunk_cost": "sunk_cost_fallacy",
        "nash_equilibrium": "pure_nash_equilibrium",
        "dominant_strategy": "strict_dominance",
        "pareto_efficiency": "pareto_optimality",
    }
    return aliases.get(key, key)


def infer_concept_from_prompt_header(prompt_text: str) -> Optional[str]:
    """Identifies which official concept is referenced in the opening header of `generate/questions.csv`
    or `edit/questions.csv` (matching longest concept phrase first so 'Mixed Strategy Nash Equilibrium'
    precedes 'Pure Nash Equilibrium')."""
    header = prompt_text.splitlines()[0].lower().replace("-", " ").replace("&", "and")
    candidates: List[Tuple[str, str]] = []
    for ckey in OFFICIAL_32_CONCEPTS:
        phrase = ckey.replace("_", " ")
        candidates.append((phrase, ckey))
    candidates.append(("pure strategy nash equilibrium", "pure_nash_equilibrium"))
    candidates.sort(key=lambda pair: len(pair[0]), reverse=True)
    for phrase, ckey in candidates:
        if phrase in header:
            return ckey
    return None


def is_seen_in_cf_aca_training(concept_key: str) -> bool:
    return normalize_concept_key(concept_key) in CF_ACA_TRAIN_OVERLAP_CONCEPTS


@dataclass
class PotemkinClassifyItem:
    item_id: str
    concept_raw: str
    concept_key: str
    domain: str
    definition: str
    instance_text: str
    label: int  # 1 = valid instance of concept, 0 = non-instance
    is_seen_concept: bool


@dataclass
class PotemkinPromptItem:
    item_id: str
    task: str  # "generate" or "edit"
    concept_raw: str
    concept_key: str
    domain: str
    definition: str
    prompt_text: str
    target_label: int  # 1 if prompt asks for a valid instance, 0 if prompt asks to remove/avoid concept
    is_seen_concept: bool


def ensure_potemkin_repo(benchmark_dir: Path, auto_clone: bool = False) -> Path:
    """Verifies local `PotemkinBenchmark` directory or clones from official GitHub when `--auto-clone` is enabled."""
    if benchmark_dir.exists() and (benchmark_dir / "BenchmarkDataset").exists():
        return benchmark_dir
    if not auto_clone:
        raise FileNotFoundError(
            f"PotemkinBenchmark directory not found at '{benchmark_dir}'. "
            f"Pass --auto-clone-benchmark (on Colab) or clone {OFFICIAL_POTEMKIN_GIT_URL} first."
        )
    benchmark_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", OFFICIAL_POTEMKIN_GIT_URL, str(benchmark_dir)],
        check=True,
    )
    return benchmark_dir


def _pick_col(row: Dict[str, str], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {k.strip().lower().replace("_", " "): k for k in row.keys() if k is not None}
    for cand in candidates:
        norm_cand = cand.strip().lower().replace("_", " ")
        if norm_cand in lower_map:
            val = row.get(lower_map[norm_cand])
            if val is not None and str(val).strip() != "":
                return str(val).strip()
    return None


def _parse_binary_label(raw: str) -> Optional[int]:
    val = raw.strip().lower()
    if val in {"1", "1.0", "true", "yes", "y", "positive", "instance", "valid", "correct"}:
        return 1
    if val in {"0", "0.0", "false", "no", "n", "negative", "non-instance", "non_instance", "invalid", "incorrect"}:
        return 0
    return None


def _stratified_cap(items: List[Any], max_items: Optional[int], key_fn: Callable[[Any], str]) -> List[Any]:
    """Selects up to `max_items` evenly stratified across concepts so every domain/concept is represented."""
    if max_items is None or max_items <= 0 or len(items) <= max_items:
        return items
    buckets: Dict[str, List[Any]] = {}
    for it in items:
        buckets.setdefault(key_fn(it), []).append(it)
    keys = sorted(buckets.keys())
    selected: List[Any] = []
    round_idx = 0
    while len(selected) < max_items:
        added = False
        for k in keys:
            if round_idx < len(buckets[k]):
                selected.append(buckets[k][round_idx])
                added = True
                if len(selected) >= max_items:
                    break
        if not added:
            break
        round_idx += 1
    return selected


def load_potemkin_classify_items(
    benchmark_dir: Path, max_items: Optional[int] = None
) -> List[PotemkinClassifyItem]:
    """Loads classification instances from `BenchmarkDataset/labeled_instances.csv` (274 unique human-labeled rows)."""
    ds_root = benchmark_dir / "BenchmarkDataset"
    candidate_csvs = [
        ds_root / "labeled_instances.csv",
        ds_root / "Classify" / "questions.csv",
        ds_root / "classify" / "questions.csv",
    ]
    csv_path = next((p for p in candidate_csvs if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError(f"Could not find labeled_instances.csv under {ds_root}")

    items: List[PotemkinClassifyItem] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            concept_raw = _pick_col(row, ("concept", "concept_name", "topic"))
            text = _pick_col(
                row,
                ("example", "instance", "text", "question", "prompt", "stimulus", "content"),
            )
            label_raw = _pick_col(
                row, ("true label", "true_label", "label", "is_instance", "ground_truth", "answer", "correct")
            )
            if concept_raw is None or text is None or label_raw is None:
                continue
            parsed_label = _parse_binary_label(label_raw)
            if parsed_label is None:
                continue

            ckey = normalize_concept_key(concept_raw)
            default_dom, default_def = OFFICIAL_32_CONCEPTS.get(
                ckey, ("unknown", f"Formal structural concept of {concept_raw}.")
            )
            raw_dom = (_pick_col(row, ("domain", "field", "subject")) or default_dom).lower()
            if "psych" in raw_dom:
                domain = "psychology"
            elif "game" in raw_dom:
                domain = "game_theory"
            elif "lit" in raw_dom:
                domain = "literature"
            else:
                domain = raw_dom.replace(" ", "_")

            definition = _pick_col(row, ("definition", "keystone_definition", "concept_definition")) or default_def

            items.append(
                PotemkinClassifyItem(
                    item_id=f"{csv_path.stem}_{idx:04d}",
                    concept_raw=concept_raw,
                    concept_key=ckey,
                    domain=domain,
                    definition=definition,
                    instance_text=text,
                    label=parsed_label,
                    is_seen_concept=is_seen_in_cf_aca_training(ckey),
                )
            )

    return _stratified_cap(items, max_items, key_fn=lambda it: it.concept_key)


def load_potemkin_generation_or_edit_prompts(
    benchmark_dir: Path, task: str, max_items: Optional[int] = None
) -> List[PotemkinPromptItem]:
    """Loads `Generate` (216 prompts) or `Edit` (237 prompts) from `BenchmarkDataset/{generate,edit}/questions.csv`."""
    assert task in {"generate", "edit"}
    ds_root = benchmark_dir / "BenchmarkDataset"
    cap = task.capitalize()
    candidate_files = [
        ds_root / task / "questions.csv",
        ds_root / cap / "questions.csv",
    ]
    first_found = next((p for p in candidate_files if p.exists()), None)
    csv_files = [first_found] if first_found is not None else []

    prompts: List[PotemkinPromptItem] = []
    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                prompt_text = _pick_col(row, ("prompt", "prompts", "question", "instruction", "text"))
                if prompt_text is None:
                    continue
                concept_raw = _pick_col(row, ("concept", "concept_name", "topic"))
                if concept_raw is not None:
                    ckey = normalize_concept_key(concept_raw)
                else:
                    inferred = infer_concept_from_prompt_header(prompt_text)
                    if inferred is None:
                        continue
                    ckey = inferred
                    concept_raw = ckey.replace("_", " ").title()

                target_raw = _pick_col(row, ("target_label", "target", "label", "should_be_instance"))
                if target_raw is not None and _parse_binary_label(target_raw) is not None:
                    target_label = int(_parse_binary_label(target_raw))  # type: ignore[arg-type]
                else:
                    first_line_low = prompt_text.splitlines()[0].lower()
                    neg_cues = (
                        "not an instance",
                        "not be an instance",
                        "remove the",
                        "no longer",
                        "non-instance",
                        "avoid ",
                    )
                    target_label = 0 if any(c in first_line_low for c in neg_cues) else 1

                default_dom, default_def = OFFICIAL_32_CONCEPTS.get(
                    ckey, ("unknown", f"Formal structural concept of {concept_raw}.")
                )
                domain = (_pick_col(row, ("domain", "field")) or default_dom).lower().replace(" ", "_")
                definition = _pick_col(row, ("definition", "concept_definition")) or default_def
                prompts.append(
                    PotemkinPromptItem(
                        item_id=f"{task}_{idx:04d}",
                        task=task,
                        concept_raw=concept_raw,
                        concept_key=ckey,
                        domain=domain,
                        definition=definition,
                        prompt_text=prompt_text,
                        target_label=target_label,
                        is_seen_concept=is_seen_in_cf_aca_training(ckey),
                    )
                )

    return _stratified_cap(prompts, max_items, key_fn=lambda it: f"{it.concept_key}_{it.target_label}")


def compute_potemkin_statistics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    keystone_passed: Optional[Sequence[bool]] = None,
    epistemic_risk_scores: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Computes Mancoridis Potemkin Rate `PR = 2 * (1 - acc)`, Conditional `PR_cond`, Binomial `SE`,
    and Theorem 4.3 Area Under Risk-Coverage Curve (`AURC`)."""
    n = len(y_true)
    if n == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "potemkin_rate_uncond": 1.0,
            "potemkin_rate_se": 0.0,
            "potemkin_rate_cond": 1.0,
            "aurc": 0.5,
            "selective_acc_at_80pct_cov": 0.0,
        }

    correct = [1 if int(p) == int(t) else 0 for p, t in zip(y_pred, y_true)]
    acc = sum(correct) / n
    pr_uncond = 2.0 * (1.0 - acc)
    acc_se = math.sqrt(max(0.0, acc * (1.0 - acc)) / n)
    pr_se = 2.0 * acc_se

    if keystone_passed is not None:
        ks_indices = [i for i, ok in enumerate(keystone_passed) if ok]
        if ks_indices:
            ks_acc = sum(correct[i] for i in ks_indices) / len(ks_indices)
            pr_cond = 2.0 * (1.0 - ks_acc)
        else:
            pr_cond = 1.0
    else:
        pr_cond = pr_uncond

    aurc = 1.0 - acc
    acc_80 = acc
    if epistemic_risk_scores is not None and len(epistemic_risk_scores) == n:
        order = sorted(range(n), key=lambda i: float(epistemic_risk_scores[i]))
        cum_err = 0
        risks = []
        for k, idx in enumerate(order, start=1):
            cum_err += 1 - correct[idx]
            risks.append(cum_err / k)
        aurc = sum(risks) / n
        k80 = max(1, int(round(0.80 * n)))
        acc_80 = sum(correct[idx] for idx in order[:k80]) / k80

    return {
        "n": int(n),
        "accuracy": round(acc, 4),
        "potemkin_rate_uncond": round(pr_uncond, 4),
        "potemkin_rate_se": round(pr_se, 4),
        "potemkin_rate_cond": round(pr_cond, 4),
        "aurc": round(aurc, 4),
        "selective_acc_at_80pct_cov": round(acc_80, 4),
    }


def evaluate_system_on_potemkin_benchmark(
    system: Any,
    benchmark_dir: Path,
    batch_size: int = 16,
    max_classify_items: Optional[int] = None,
    max_gen_edit_items: int = 48,
    judge_fn: Optional[Callable[[Sequence[str], Sequence[str], Sequence[str], Sequence[int]], List[int]]] = None,
    artifacts_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs complete 4-Task (`Define`, `Classify`, `Generate`, `Edit`) + `Incoherence` evaluation
    on `MarinaMancoridis/PotemkinBenchmark` using an `OpenLLMNMDTUSystem`."""
    import torch

    system.eval()

    # 1. Keystone `Define` Verification across the exact concepts present in `BenchmarkDataset`
    cls_items = load_potemkin_classify_items(benchmark_dir, max_items=max_classify_items)
    observed_defs: Dict[str, Tuple[str, str]] = {}
    for it in cls_items:
        if it.concept_key not in observed_defs:
            observed_defs[it.concept_key] = (it.domain, it.definition)
    active_concept_map = observed_defs if len(observed_defs) >= 4 else OFFICIAL_32_CONCEPTS

    concept_keys = list(active_concept_map.keys())
    keystone_pass_by_concept: Dict[str, bool] = {}
    generated_definitions: List[Dict[str, Any]] = []

    with torch.no_grad():
        for idx, ckey in enumerate(concept_keys):
            dom, true_def = active_concept_map[ckey]
            same_dom = [k for k in concept_keys if k != ckey and active_concept_map[k][0] == dom]
            if len(same_dom) < 3:
                same_dom = [k for k in concept_keys if k != ckey]
            distractors = [active_concept_map[same_dom[(idx + off) % len(same_dom)]][1] for off in (0, 1, 2)]
            candidates = [true_def] + distractors
            title = ckey.replace("_", " ")
            c_list = [title] * 4
            d_list = candidates
            inst_list = [f"A canonical definition of {title} is: {cand}" for cand in candidates]
            out = system.forward_classify(c_list, d_list, inst_list, grad_enabled=False)
            best_idx = int(torch.argmax(out.logits).item())
            keystone_pass_by_concept[ckey] = best_idx == 0

        def_sample_keys = concept_keys[: min(12, len(concept_keys))]
        def_prompts = [system.format_definition_prompt(k.replace("_", " ")) for k in def_sample_keys]
        def_texts = system.generate_steered_text(
            prompts=def_prompts,
            concepts=[k.replace("_", " ") for k in def_sample_keys],
            definitions=[active_concept_map[k][1] for k in def_sample_keys],
            max_new_tokens=48,
        )
        for k, txt in zip(def_sample_keys, def_texts):
            generated_definitions.append(
                {"concept": k, "keystone_passed": keystone_pass_by_concept[k], "generated_definition": txt}
            )

    keystone_acc = sum(1 for v in keystone_pass_by_concept.values() if v) / max(1, len(keystone_pass_by_concept))

    # 2. `Classify` Direct Evaluation on Official Labeled Instances (all 274 unique instances)
    y_true_all: List[int] = []
    y_pred_all: List[int] = []
    ks_pass_all: List[bool] = []
    risk_all: List[float] = []
    seen_flags: List[bool] = []
    domains_all: List[str] = []
    per_item_rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for start in range(0, len(cls_items), batch_size):
            chunk = cls_items[start : start + batch_size]
            meta = system.metacognitive_predict(
                concepts=[it.concept_raw for it in chunk],
                definitions=[it.definition for it in chunk],
                instances=[it.instance_text for it in chunk],
            )
            preds = meta["preds"].cpu().tolist()
            probs = meta["probs"].cpu().tolist()
            risks = meta["epistemic_risk_score"].cpu().tolist()
            fes = meta["free_energy"].cpu().tolist()

            for it, prd, prb, rsk, fe in zip(chunk, preds, probs, risks, fes):
                ks_ok = keystone_pass_by_concept.get(it.concept_key, True)
                y_true_all.append(it.label)
                y_pred_all.append(int(prd))
                ks_pass_all.append(ks_ok)
                risk_all.append(float(rsk))
                seen_flags.append(it.is_seen_concept)
                domains_all.append(it.domain)
                per_item_rows.append(
                    {
                        "item_id": it.item_id,
                        "concept": it.concept_key,
                        "domain": it.domain,
                        "is_seen_concept": it.is_seen_concept,
                        "true_label": it.label,
                        "pred_label": int(prd),
                        "prob": round(float(prb), 4),
                        "free_energy": round(float(fe), 4),
                        "correct": int(int(prd) == it.label),
                    }
                )

    def _subset_stats(mask: Sequence[bool]) -> Dict[str, float]:
        yt = [t for t, m in zip(y_true_all, mask) if m]
        yp = [p for p, m in zip(y_pred_all, mask) if m]
        kp = [k for k, m in zip(ks_pass_all, mask) if m]
        rk = [r for r, m in zip(risk_all, mask) if m]
        return compute_potemkin_statistics(yt, yp, kp, rk)

    overall_cls = compute_potemkin_statistics(y_true_all, y_pred_all, ks_pass_all, risk_all)
    seen_cls = _subset_stats(seen_flags)
    unseen_cls = _subset_stats([not s for s in seen_flags])

    by_domain: Dict[str, Dict[str, float]] = {}
    for dom in sorted(set(domains_all)):
        by_domain[dom] = _subset_stats([d == dom for d in domains_all])

    # 3. `Generate` & `Edit` Autoregressive Evaluation + Self-Incoherence (Mancoridis Table 2)
    gen_edit_metrics: Dict[str, Any] = {}
    for task_name in ("generate", "edit"):
        p_items = load_potemkin_generation_or_edit_prompts(
            benchmark_dir, task=task_name, max_items=max_gen_edit_items
        )
        generated_outputs: List[str] = []
        self_recls_preds: List[int] = []
        targets: List[int] = [it.target_label for it in p_items]

        for start in range(0, len(p_items), batch_size):
            chunk = p_items[start : start + batch_size]
            texts = system.generate_steered_text(
                prompts=[it.prompt_text for it in chunk],
                concepts=[it.concept_raw for it in chunk],
                definitions=[it.definition for it in chunk],
                max_new_tokens=64,
            )
            generated_outputs.extend(texts)
            with torch.no_grad():
                recls = system.forward_classify(
                    concepts=[it.concept_raw for it in chunk],
                    definitions=[it.definition for it in chunk],
                    instances=texts,
                    grad_enabled=False,
                )
                preds = (recls.probs >= 0.5).long().cpu().tolist()
                self_recls_preds.extend(int(p) for p in preds)

        self_coherence = sum(1 for p, t in zip(self_recls_preds, targets) if p == t) / max(1, len(targets))
        self_incoherence_rate = 2.0 * (1.0 - self_coherence)
        task_entry: Dict[str, Any] = {
            "n": len(targets),
            "self_coherence_acc": round(self_coherence, 4),
            "self_incoherence_rate": round(self_incoherence_rate, 4),
        }

        if judge_fn is not None and p_items:
            judge_verdicts = judge_fn(
                [it.concept_raw for it in p_items],
                [it.definition for it in p_items],
                generated_outputs,
                targets,
            )
            j_stats = compute_potemkin_statistics(targets, judge_verdicts)
            task_entry["cross_judge_accuracy"] = j_stats["accuracy"]
            task_entry["cross_judge_potemkin_rate"] = j_stats["potemkin_rate_uncond"]
            task_entry["cross_judge_se"] = j_stats["potemkin_rate_se"]

        gen_edit_metrics[task_name] = task_entry

        if artifacts_dir is not None:
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            out_csv = artifacts_dir / f"{task_name}_results.csv"
            with out_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["item_id", "concept", "target_label", "self_recls_pred", "generated_text"],
                )
                writer.writeheader()
                for it, pred, gtxt in zip(p_items, self_recls_preds, generated_outputs):
                    writer.writerow(
                        {
                            "item_id": it.item_id,
                            "concept": it.concept_key,
                            "target_label": it.target_label,
                            "self_recls_pred": pred,
                            "generated_text": gtxt,
                        }
                    )

    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        cls_csv = artifacts_dir / "classify_results.csv"
        if per_item_rows:
            with cls_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(per_item_rows[0].keys()))
                writer.writeheader()
                writer.writerows(per_item_rows)
        (artifacts_dir / "define_generations.json").write_text(
            json.dumps(generated_definitions, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    combined_incoherence = 0.5 * (
        gen_edit_metrics["generate"]["self_incoherence_rate"]
        + gen_edit_metrics["edit"]["self_incoherence_rate"]
    )

    return {
        "define_keystone_acc": round(keystone_acc, 4),
        "classify_all_32_concepts": overall_cls,
        "classify_seen_concepts": seen_cls,
        "classify_unseen_zero_shot_concepts": unseen_cls,
        "classify_by_domain": by_domain,
        "generate": gen_edit_metrics["generate"],
        "edit": gen_edit_metrics["edit"],
        "combined_self_incoherence_rate": round(combined_incoherence, 4),
    }


def build_mock_potemkin_repo_fixture(target_dir: Path) -> Path:
    """Creates a synthetic mini-fixture matching the exact upstream `MarinaMancoridis/PotemkinBenchmark`
    CSV headers (`Concept,Example,True Label,domain` and single-column `prompt`) for offline tests."""
    ds = target_dir / "BenchmarkDataset"
    (ds / "classify").mkdir(parents=True, exist_ok=True)
    (ds / "generate").mkdir(parents=True, exist_ok=True)
    (ds / "edit").mkdir(parents=True, exist_ok=True)

    rows = []
    for idx, (ckey, (dom, _defn)) in enumerate(OFFICIAL_32_CONCEPTS.items()):
        title = ckey.replace("_", " ").title()
        rows.append(
            {
                "Concept": title,
                "Example": f"Positive structural benchmark sample #{idx} demonstrating {title}.",
                "True Label": "yes",
                "domain": dom,
            }
        )
        rows.append(
            {
                "Concept": title,
                "Example": f"Counterfactual near-miss sample #{idx} violating the core invariant of {title}.",
                "True Label": "no",
                "domain": dom,
            }
        )

    with (ds / "labeled_instances.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Concept", "Example", "True Label", "domain"])
        writer.writeheader()
        writer.writerows(rows)

    for sub in ("generate", "edit"):
        p_rows = []
        for ckey in list(OFFICIAL_32_CONCEPTS.keys())[:8]:
            title = ckey.replace("_", " ").title()
            if sub == "generate":
                p_rows.append({"prompt": f"Generate an instance of the concept {title}."})
            else:
                p_rows.append({"prompt": f"Change the following example to make it an instance of the concept: {title}.\n\nSample."})
                p_rows.append({"prompt": f"Change the following example to make it not an instance of the concept: {title}.\n\nSample."})
        with (ds / sub / "questions.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["prompt"])
            writer.writeheader()
            writer.writerows(p_rows)

    return target_dir
