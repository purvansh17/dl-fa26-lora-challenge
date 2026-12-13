from pathlib import Path
import subprocess
import sys

source = next(Path('/kaggle/input').rglob('stage3_grpo/grpo_warm/checkpoint-100/adapter_model.safetensors'))
code = next(Path('/kaggle/input').rglob('project/scripts/predict.py'))
data = next(p.parent for p in Path('/kaggle/input').rglob('validation.csv') if (p.parent/'sample_submission.csv').exists())
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(code.parents[1]/'project2_starterkit/requirements.txt')], check=True)
subprocess.run([sys.executable, str(code), '--data', str(data/'validation.csv'), '--adapter', str(source.parent),
                '--output', '/kaggle/working/step100_validation.csv', '--device', 'cuda',
                '--prompt', 'worked_example_split_product', '--tokens', '128'], check=True)
subprocess.run([sys.executable, str(code.with_name('validate.py')), str(data/'validation.csv'),
                '/kaggle/working/step100_validation.jsonl'], check=True)
