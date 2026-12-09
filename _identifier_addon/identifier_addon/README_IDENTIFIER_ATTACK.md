# BCB AST-based identifier-renaming attack

This add-on renames one Java method parameter and its unqualified references in a function snippet. It uses `javalang` to parse the snippet after wrapping it in a synthetic class. It is intentionally conservative: unsupported Java syntax and ambiguous candidates are skipped.

## Install
Run from the project root in the active virtual environment:

```powershell
python -m pip install javalang==0.13.0
```

Ensure `adversarial/attacks/__init__.py` exists (it may be empty). The project root must also be importable as a Python package.

## Pilot generation (200 original BCB pairs)

```powershell
python -m adversarial.generate_bcb_identifier `
  --output_jsonl results/adversarial/attacked_bcb_identifier_pilot.jsonl `
  --max_examples 200
```

Inspect `attacked_bcb_identifier_pilot.stats.json`. The output should contain only successful AST-parse-before-and-after variants. A low yield is acceptable; do not weaken validation merely to increase the count.

## Full BCB generation

After reviewing the pilot:

```powershell
python -m adversarial.generate_bcb_identifier `
  --output_jsonl results/adversarial/attacked_bcb_identifier.jsonl
```

Omitting `--max_examples` processes the complete BCB test split. Generation reads the BCB code map and test split directly; it does not load a model or tokenizer, so attack generation is model-independent.

## Evaluate all three models on the same attack file

```powershell
python -m adversarial.evaluate_bcb --checkpoint_dir checkpoints/merged_unixcoder_ties --input_jsonl results/adversarial/attacked_bcb_identifier.jsonl --output_jsonl results/adversarial/adversarial_predictions/ties_bcb_identifier.jsonl
python -m adversarial.evaluate_bcb --checkpoint_dir checkpoints/merged_unixcoder_wudi --input_jsonl results/adversarial/attacked_bcb_identifier.jsonl --output_jsonl results/adversarial/adversarial_predictions/wudi_bcb_identifier.jsonl
python -m adversarial.evaluate_bcb --checkpoint_dir checkpoints/merged_unixcoder_pcb --input_jsonl results/adversarial/attacked_bcb_identifier.jsonl --output_jsonl results/adversarial/adversarial_predictions/pcb_bcb_identifier.jsonl
```

## Paired metrics

```powershell
python -m adversarial.calculate_metrics_grouped --clean_jsonl results/adversarial/clean_predictions/ties_bcb_clean.jsonl --adv_jsonl results/adversarial/adversarial_predictions/ties_bcb_identifier.jsonl --output_json results/adversarial/attack_statistics/ties_bcb_identifier_metrics.json
python -m adversarial.calculate_metrics_grouped --clean_jsonl results/adversarial/clean_predictions/wudi_bcb_clean.jsonl --adv_jsonl results/adversarial/adversarial_predictions/wudi_bcb_identifier.jsonl --output_json results/adversarial/attack_statistics/wudi_bcb_identifier_metrics.json
python -m adversarial.calculate_metrics_grouped --clean_jsonl results/adversarial/clean_predictions/pcb_bcb_clean.jsonl --adv_jsonl results/adversarial/adversarial_predictions/pcb_bcb_identifier.jsonl --output_json results/adversarial/attack_statistics/pcb_bcb_identifier_metrics.json
```

Important: clean prediction JSONL files must cover the full BCB test split before full metrics are calculated. If the existing clean files were generated with `--max_examples 200`, regenerate them without that option first.

## Interpretation limits

- AST parse success before and after is syntax validation, not a formal proof of semantic equivalence.
- This initial implementation changes method parameters only; it does not claim coverage of local variables, fields, class names, or all Java syntax.
- Record parser skips and attack coverage. Report the exact number of original examples and generated variants.
