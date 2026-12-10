"""Run five matched startup seeds per Amanda reference on the installed 5090 host."""
import argparse
from pathlib import Path
import sys

import numpy as np

TOOLS=Path(__file__).resolve().parents[1]/"ttm-e2e-2026-11-21"
sys.path.insert(0,str(TOOLS))
from evaluate_e3 import evaluate
from motion_quality import from_archive
from runtime import configuration,save,sha,read

def run(config,out):
    cfg=configuration(config)
    refs={"original":cfg["training_motion"],**{k:out/"inputs"/(k+".npz") for k in ("a","b","c","live")}}
    contexts={}
    for seed in range(42,47):
        for label,path in refs.items():
            folder=out/"rollouts"/label/str(seed)
            if not folder.exists():
                ev=evaluate(cfg,path,folder,simulation_seed=seed)
            else:
                ev=read(folder/"metrics.json")
            assert ev["simulation_seed"]==seed and ev["source_sha256"]==sha(path) and not ev["reused_accepted_rollout"]
            q=from_archive(folder)
            save(folder/"quality.json",q)
            with np.load(folder/"tracking-rollout.npz",allow_pickle=False) as z:
                ctx=z["normalized_startup_context"]
                assert ctx.shape==(1,33) and np.isfinite(ctx).all()
                if seed in contexts:
                    np.testing.assert_array_equal(ctx,contexts[seed])
                else:
                    assert all(not np.array_equal(ctx,v) for v in contexts.values())
                    contexts[seed]=ctx.copy()
            print(label,seed,ev["falls"],ev["scored_frames"],ev["pelvis_relative_mpjpe_m"],flush=True)
    save(out/"startup-contexts.json",{k:v[0].tolist() for k,v in contexts.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.config,a.out.resolve())
