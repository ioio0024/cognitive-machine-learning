"""Natural-Language Counterfactual Dataset Loader for CF-ACA NMDTU Post-Training (PyTorch / Colab).

Loads `curated_potemkin_counterfactuals.jsonl` (17 curated records across 16 concepts) and
`generated_potemkin_nl_dataset.jsonl` (1,200+ oracle-verified quadruples = 4,800+ paired texts)
into structured batches `(anchor_pos, surface_int, causal_edit, valence_switch, keystone_def)`
ready for open-weight LLM (Gemma / Qwen / Llama) + NMDTU bottleneck post-training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class NaturalLanguageQuadruple:
    record_id: str
    domain: str
    concept: str
    concept_id: int
    language: str
    keystone_definition: str
    anchor_text: str
    surface_intervened_text: str
    causal_edited_text: str
    valence_switched_text: str
    valence_switched_label: int


def load_cf_aca_nl_quadruples(
    data_dir: str = "experiments/data", include_curated: bool = True, include_generated: bool = True
) -> TupleList:
    root = Path(data_dir)
    raw_records: List[Dict] = []

    if include_curated:
        cur_path = root / "curated_potemkin_counterfactuals.jsonl"
        if cur_path.exists():
            raw_records.extend(
                json.loads(line) for line in cur_path.read_text(encoding="utf-8").splitlines() if line.strip()
            )

    if include_generated:
        gen_path = root / "generated_potemkin_nl_dataset.jsonl"
        if gen_path.exists():
            raw_records.extend(
                json.loads(line) for line in gen_path.read_text(encoding="utf-8").splitlines() if line.strip()
            )

    concepts = sorted({r["concept"] for r in raw_records})
    concept_to_id = {c: idx for idx, c in enumerate(concepts)}

    quadruples: List[NaturalLanguageQuadruple] = []
    for r in raw_records:
        quadruples.append(
            NaturalLanguageQuadruple(
                record_id=r["id"],
                domain=r["domain"],
                concept=r["concept"],
                concept_id=concept_to_id[r["concept"]],
                language=r["language"],
                keystone_definition=r["keystone_definition"],
                anchor_text=r["anchor_positive"]["text"],
                surface_intervened_text=r["surface_intervention"]["text"],
                causal_edited_text=r["causal_counterfactual_edit"]["text"],
                valence_switched_text=r["valence_switched_counterfactual"]["text"],
                valence_switched_label=int(r["valence_switched_counterfactual"]["label"]),
            )
        )
    return quadruples, concept_to_id


TupleList = tuple[List[NaturalLanguageQuadruple], Dict[str, int]]


if __name__ == "__main__":
    quads, cmap = load_cf_aca_nl_quadruples()
    print(f"Loaded {len(quads)} quadruples ({len(quads) * 4} paired texts) across {len(cmap)} concepts:")
    print("Concepts:", list(cmap.keys()))
