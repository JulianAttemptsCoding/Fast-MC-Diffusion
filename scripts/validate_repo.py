from pathlib import Path
required=['README.md','plan.md','one_shot_prompt.md','pyproject.toml','src/zdc_fastmc/model.py','src/zdc_fastmc/losses.py','src/zdc_fastmc/evaluate.py','configs/model.yaml','configs/eval.yaml']
root=Path(__file__).resolve().parents[1]
missing=[x for x in required if not (root/x).exists()]
if missing: raise SystemExit('Missing: '+', '.join(missing))
print('repository validation: PASS')
