"""User entry point. Collect, analyze or render one stage at a time."""
import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["pilot","discovery","validation","test","fit","score",
        "steer-pilot","steer-discovery","steer-test","secondary","freeze",
        "llm-pilot","llm-write","llm-calibrate","llm-judge","llm-score","report","dashboard"])
    parser.add_argument("--limit",type=int,help="Engineering checks or a resumable prefix")
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    phase=args.phase
    if args.limit is not None and args.limit<1:
        parser.error("limit must be positive")
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s",level=logging.INFO)
    if phase=="report":
        from locomotion.report import render
        return render(Path.cwd())
    from dotenv import load_dotenv
    load_dotenv()
    from locomotion.runtime import ROOT,log
    if phase in ("freeze","test","steer-test","llm-judge","score","secondary"):
        from locomotion.freeze import freeze
        freeze(ROOT,create=phase=="freeze")
        if phase=="freeze":
            return log("Frozen discovery manifest ready for archiving")
    if phase=="dashboard":
        from locomotion.dashboard import serve
        return serve()
    if phase.startswith("llm-"):
        from locomotion.language import run
        return run(ROOT,phase[4:],limit=args.limit)
    if phase=="secondary":
        from locomotion.secondary import run
        return run(ROOT,args.jobs)
    if phase in ("fit","score"):
        from locomotion import rules
        return (rules.train if phase=="fit" else rules.score)(ROOT,args.jobs)
    import truststore
    truststore.inject_into_ssl()
    from locomotion.ant import Ant, Actor
    from locomotion import steering,rollouts
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        actor=Actor.load(Path(os.getenv("MODEL_DIR","artifacts/models")))
        env=Ant()
        try:
            log(f"Running {phase} with frozen GoalReachAnt")
            if phase.startswith("steer-"):
                sub=phase[6:]
                return steering.run(actor,env,ROOT/"steering"/sub,sub,limit=args.limit)
            return rollouts.collect(actor,env,ROOT,phase,args.limit)
        finally:
            env.close()


if __name__=="__main__":
    main()
