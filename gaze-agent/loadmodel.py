"""Acquire only model configuration, tokenizer and safetensors. Never load remote code."""
from pathlib import Path
import subprocess,hashlib
from concurrent.futures import ThreadPoolExecutor
base='https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/resolve/73e3e38d981303bc594367cd910ea6eb48349da8/'
out=Path('private/qwen')
out.mkdir(exist_ok=True,parents=True)
def get(f):
    if (out/f).exists():return
    path=out/(f+'.part')
    subprocess.run(['curl','-fsSL','--max-time','900','--retry','3','-C','-','-o',str(path),base+f],check=True)
    path.rename(out/f)
    print(f,(out/f).stat().st_size,flush=True)
with ThreadPoolExecutor(3) as ex:list(ex.map(get,'model.safetensors config.json tokenizer.json tokenizer_config.json added_tokens.json merges.txt model.safetensors.index.json special_tokens_map.json vocab.json'.split()))

with (out/'model.safetensors').open('rb') as h:
    assert hashlib.file_digest(h,'sha256').hexdigest()=='392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2'
