"""Stage a private Kaggle script from project sources. Course data comes from the competition mount."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = """
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES='0', USE_TF='0', USE_FLAX='0', HF_HUB_DISABLE_XET='1',
                  TOKENIZERS_PARALLELISM='false', WANDB_DISABLED='true', PYTHONUNBUFFERED='1')
project = Path('/kaggle/working/project')
for name, contents in SOURCES.items():
    target = project / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(contents)
data = next(p.parent for p in Path('/kaggle/input').rglob('validation.csv')
            if all((p.parent / n).is_file() and hashlib.sha256((p.parent/n).read_bytes()).hexdigest() == h
                   for n, h in HASHES.items()))
python = sys.executable
subprocess.run([python, '-m', 'pip', 'install', '--break-system-packages', '--disable-pip-version-check', '-q', '-r',
                str(project / 'project2_starterkit/requirements.txt')], check=True)
output = project.parent / 'runs'
output.mkdir(exist_ok=True)
with (output/'environment.txt').open('w') as stream:
    subprocess.run([python, '-m', 'pip', 'freeze'], stdout=stream, check=True)
subprocess.run([python, '-u', str(project / 'project2_starterkit/reward.py')], check=True)
subprocess.run([python, '-u', str(project / ENTRY), str(data), str(output), *EXTRA], check=True)
"""


def main():
    import hashlib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug")
    parser.add_argument("--entry", default="scripts/experiment.py")
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--arg", action="append", default=[])
    args = parser.parse_args()
    dest = ROOT / ".dispatch" / args.slug.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    files = [p for p in (ROOT / "scripts").glob("*.py") if p.name != Path(__file__).name]
    files.extend((ROOT / "project2_starterkit").glob("*.py"))
    files.append(ROOT / "project2_starterkit/requirements.txt")
    source = {str(p.relative_to(ROOT)): p.read_text() for p in sorted(files)}
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "project2_data").glob("*.csv")}
    (dest / "run.py").write_text(f"SOURCES = {source!r}\nHASHES = {hashes!r}\nENTRY = {args.entry!r}\nEXTRA = {args.arg!r}\n" + BOOTSTRAP)
    metadata = dict(id=args.slug, title=args.slug.split("/")[-1].replace("-", " ").title(), code_file="run.py",
                    language="python", kernel_type="script", is_private=True, enable_gpu=True,
                    enable_internet=True, dataset_sources=[], competition_sources=["nyu-dl-f26-project-2"],
                    kernel_sources=args.source)
    (dest / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    print(dest)


if __name__ == "__main__":
    main()
