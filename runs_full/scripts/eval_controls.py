"""Dev eval of the A' controls (2026-12-03): exactly eval_full.py's CE (25k/50k/75k/100k), generation and FVD (100k),
called directly so eval_full's summary() (which rebuilds the earlier full_results.json / training_curve.png) is not run."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_full as EF
for run in sys.argv[1:]:
    for s in EF.CE_STEPS:
        EF.eval_ce(run, s)
    EF.eval_gen(run, EF.GEN_STEP)
    EF.eval_fvd(run, EF.GEN_STEP)
    print(f'EVAL_DONE {run}', flush=True)
