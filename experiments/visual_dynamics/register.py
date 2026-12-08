"""Register the three native evaluation protocols and maps of ordinary training images."""
from pathlib import Path
import json
import os
import numpy as np

ROOT = Path.cwd()
RUN = ROOT / "runs/visual_dynamics_20261209"
OLD = ROOT / "runs/weak_prior_three_tasks_20261208"
DOMAINS = ("pusht", "tworoom", "metaworld")

def main():
    out = RUN / "maps"
    out.mkdir(exist_ok=False)
    rng = np.random.default_rng(348512)
    report = {}
    for name in DOMAINS:
        d = OLD / "data" / name
        meta = json.loads((d/"ready.json").read_text())
        frames = np.memmap(d/"frames.u8", dtype="uint8", mode="r", shape=(meta["frames"],64,64,3))
        records = json.loads((d/"records.json").read_text())
        # One still per training recording, with no outgoing motor, successor, timing, or episode metadata.
        # Nothing in an observation bank encodes how the still was reached.
        picks = [start + int(rng.integers(length)) for start,length,kind,ep in records]
        inds = rng.permutation(len(picks))[:min(4096,len(picks))]
        np.save(out/(name+"-stills.npy"),np.asarray(frames)[np.array(picks)[inds]])
        # Independent autonomous comparisons. Only unconditioned motor play is used here.
        directory = ROOT / "runs/cross_control_20261204/natural-control/unconditioned" / name
        images=[]; controls=[]; previous=[]; subsequent=[]
        import cv2
        cv2.setNumThreads(1)
        for f in sorted(directory.glob("*.npz")):
            if int(f.stem)%8==7:continue
            with np.load(f) as v:
                x=v["frames"][:,0].transpose(0,2,3,1); a=v["actions"].astype(np.float32)
                assert len(x)==len(a)+1
                x=np.stack([cv2.resize(frame,(64,64),interpolation=cv2.INTER_AREA) for frame in x])
                images.append(x[int(rng.integers(len(x)))])
                previous.append(x[:-1]);subsequent.append(x[1:]);controls.append(np.pad(a,((0,0),(0,4-a.shape[-1]))))
        np.save(out/(name+"-play-stills.npy"),np.stack(images)[rng.permutation(len(images))])
        np.savez(out/(name+"-play.npz"),before=np.concatenate(previous),after=np.concatenate(subsequent),motor=np.concatenate(controls))
        report[name]=dict(training_recordings=len(picks),stills=len(inds),play_recordings=len(images),play_transitions=sum(len(a) for a in controls))
    (out/"ready.json").write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=="__main__":main()
