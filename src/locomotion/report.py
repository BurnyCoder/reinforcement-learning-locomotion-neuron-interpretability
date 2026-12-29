"""Render the dashboard, Markdown summary and manuscript from archived data only.

A pre-run report must work even before the simulator dependencies are installed.
"""
import json
import shutil
import subprocess
from pathlib import Path
from datetime import datetime, timezone


def _write(path,text):
    path.parent.mkdir(exist_ok=True,parents=True)
    pending=path.with_suffix(".tmp")
    pending.write_text(text+"\n",encoding="utf-8")
    pending.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def example(path):
    """First nontrivial pilot trip by index, whether it succeeds or fails."""
    import numpy as np
    from .ant import OBS_NAMES,ACTION_NAMES
    for p in sorted(path.glob("????.npz")):
        with np.load(p) as rec:
            n=len(rec["action"])
            if n<2:
                continue
            frames=np.linspace(0,n-1,min(n,48)).round().astype(int)
            data={k:rec[k][frames].astype(float).round(6).tolist() for k in ("obs","action","xy")}
            return dict(id=int(p.stem),frames=frames.tolist(),**data,goal=rec["goal"].tolist(),
                        h=rec["h"][frames].reshape(len(frames),-1).astype(float).round(5).tolist(),
                        names=OBS_NAMES,motors=ACTION_NAMES)


def steering_example(directory):
    """Use a fixed index to avoid selecting the most impressive intervention."""
    import numpy as np
    with np.load(directory/"start_000.npz") as data:
        arm=data["arm"]
        index=int(np.flatnonzero(arm=="swap")[0])
        layer,unit=int(data["layer"][index]),int(data["unit"][index])
        matched=(data["layer"]==layer)&(data["unit"]==unit)
        other=int(np.flatnonzero(matched&(arm=="random"))[0])
        paths=data["xy"][0]
        goal,donor=data["goals"]
        return dict(layer=layer,unit=unit,goal=goal.tolist(),donor=donor.tolist(),
                    original=paths[0].tolist(),edited=paths[index].tolist(),random=paths[other].tolist())


def _pilot_summary(data):
    names={"actor":"Original policy","zero":"Zero commands","random":"Random commands","shuffled":"Wrong target"}
    title=f"Engineering pilot · {data['starts']} starts"
    text="Exploratory replay checks only. These starts are excluded from the final tests."
    rows=[]
    for arm,label in names.items():
        stats=data["metrics"][arm]
        rows.append([label,f"{data['success'][arm]:.1%}",f"{stats['steps']:.1f}",f"{stats['progress']:.3f}"])
    lo,hi=data["ci"]
    effect=(f"Paired difference in arrival rate between the original and wrong-target conditions "
            f"{100*data['gain']:+.1f} percentage points (95% bootstrap interval "
            f"{100*lo:+.1f} to {100*hi:+.1f}). Starts already at the target: {data['time_zero']}. "
            "The interval is approximate because each goal is reused for another trial's control. "
            f"Wall time {data['elapsed']:.1f} s. Maximum motor discrepancy on the reference reset "
            f"{data['max_action_error']:.3g}.")
    headers=["Condition","Arrived","Mean steps","Progress"]
    table="| "+" | ".join(headers)+" |\n| --- | ---: | ---: | ---: |\n"
    md=table+"\n".join("| "+" | ".join(row)+" |" for row in rows)
    typ="#table(columns: (2fr, 1fr, 1fr, 1fr),\n"+", ".join("["+s+"]" for row in [headers,*rows] for s in row)+")"
    return title,[text,md,effect],[text,typ,effect]


def render(base:Path):
    """No simulation, parameter fitting or network calls during publication."""
    root=base/"results/ant"
    reports=base/"reports"
    stage="Awaiting the Ant pilot"
    md=typ=["No experimental estimates have been released. The tests and thresholds are prospective."]
    data={}
    for name,file in (("pilot","pilot/summary"),("rules","rules/summary"),
                      ("test","test/summary"),("language","language/summary"),
                      ("status","status")):
        f=root/(file+".json")
        if f.is_file():
            data[name]=_read(f)
    if "pilot" in data:
        stage,md,typ=_pilot_summary(data["pilot"])
        trace=example(root/"pilot/trips")
        if trace:
            data["example"]=trace
    for phase in ("test","pilot"):
        directory=root/"steering"/phase
        if (directory/"summary.json").exists():
            steering=_read(directory/"summary.json")
            steering["example"]=steering_example(directory)
            data["steering"]=steering
            checks=f"Paired {phase} replays across {steering['starts']} starts. No-change and whole-layer action checks passed."
            checks+= (f" Tested {steering['units']} single-unit swaps per direction. "
                      f"Mean signed displacement after five decisions was {steering['whole_layer_d5']:+.5f} "
                      f"for the layer pulse and {steering['whole_goal_d5']:+.5f} for the sustained goal change. "
                      "Positive values indicate movement toward the donor relative to the unchanged path.")
            md.append(checks)
            typ.append(checks)
            break
    if "rules" in data:
        s=data["rules"]
        stage="Ant · held-out rule comparison"
        ci=s["ci"]
        result=f"Mean native advantage {s['delta']:.4f} (95% interval {ci[0]:.4f} to {ci[1]:.4f})."
        md.append(result)
        typ.append(result)
    data.update(stage=stage,updated=datetime.now(timezone.utc).isoformat())
    if "example" in data and "steering" in data:
        from .figures import render_figures
        render_figures(base,data)
    if (root/"rules/stats.npz").exists():
        from .inventory import inventory
        data["inventory"]=inventory(root)
        if data["inventory"]:
            units=data["inventory"]
            constant=sum(row["std"]==0 for row in units)
            described=sum(bool(row["description"]) for row in units)
            screen=sum(row["swap"] is not None for row in units)
            note=(f"Discovery produced {len(units)-constant} varying responses and {constant} "
                  f"constant responses. The paired discovery screen covers {screen} neurons. "
                  f"Valid Qwen discovery descriptions available at this snapshot: {described} of {len(units)}. "
                  "Pilot replies are excluded. Discovery effects are exploratory.")
            md.append(note)
            typ.append(note)
    for folder,label in (("pilot","llama.cpp"),("pilot-ollama","Ollama")):
        rows=[_read(file) for file in sorted((root/"language"/folder).glob("????.json"))]
        if rows:
            mean=sum(entry["seconds"] for entry in rows)/len(rows)
            complete=sum(entry["finish"]=="stop" for entry in rows)
            note=(f"Local Qwen 3.5 pilot via {label}. {complete} of {len(rows)} replies finished normally, "
                  f"averaging {mean:.2f} seconds per call. Completion does not measure explanation accuracy.")
            md.append(note)
            typ.append(note)
    _write(base/"docs/data.json",json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")))
    _write(reports/"summary.md","\n\n".join(["# "+stage,*md,"[Design and interpretation](preregistration.md)"]))
    _write(reports/"findings.typ","\n\n".join(["*"+stage+"*",*typ]))
    src=reports/"paper.typ"
    if src.is_file():
        if shutil.which("typst"):
            subprocess.run(["typst","compile",str(src),str(src.with_suffix(".pdf"))],check=True)
        else:
            import typst
            typst.compile(str(src),output=str(src.with_suffix(".pdf")))
    print(stage)
