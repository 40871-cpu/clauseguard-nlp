from pathlib import Path
from urllib.request import urlretrieve
from hashlib import sha256
import sys
DATA_REV='c23fdff1a6bf74e0e1a71cb86f1e781d37da888c'
MODEL_REV='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
DATA_BASE=f'https://huggingface.co/datasets/coastalcph/lex_glue/resolve/{DATA_REV}/unfair_tos/'
MODEL_BASE=f'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{MODEL_REV}/'
LEGAL_REV='0e23f7a9a39f59768ea7e09766d8ee308580fb17'
LEGAL_BASE=f'https://huggingface.co/nlpaueb/legal-bert-small-uncased/resolve/{LEGAL_REV}/'
ASSETS={
'data/train.parquet':(DATA_BASE+'train-00000-of-00001.parquet','09d6d53aa05a1338d399da97f36cae171ca0a85990402318d134a8c668c86182'),
'data/validation.parquet':(DATA_BASE+'validation-00000-of-00001.parquet','6429ccec1085241b05083880fb73548361bc8fd05a6764152f9b8e43e4c177e6'),
'data/test.parquet':(DATA_BASE+'test-00000-of-00001.parquet','cf3a30be32f5635bc269b12685290a27b144ad837391e776a2070ff0c3a521c4'),
'model/tokenizer.json':(MODEL_BASE+'tokenizer.json','be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037'),
'model/model.onnx':(MODEL_BASE+'onnx/model.onnx','6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452'),
'legal_model/config.json':(LEGAL_BASE+'config.json','15990ef6b4cbbb3628d01867a0d7fc0c172e63f10502b72a400861f8e1118ca7'),
'legal_model/tokenizer_config.json':(LEGAL_BASE+'tokenizer_config.json','a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10'),
'legal_model/vocab.txt':(LEGAL_BASE+'vocab.txt','072d8861250c9afa844997d1cebd1b101044869a56beddfdd311dea03a30043d'),
'legal_model/pytorch_model.bin':(LEGAL_BASE+'pytorch_model.bin','28ab0bfad928a678df394a5f6a8ec666a530b6b23a21f750778f453ea127b47d'),
}
def check(path,expected):return path.exists() and sha256(path.read_bytes()).hexdigest()==expected
def get_assets(include_model=True):
    for name,(url,digest) in ASSETS.items():
        if not include_model and not name.startswith('data/'):continue
        p=Path(name);p.parent.mkdir(parents=True,exist_ok=True)
        if not check(p,digest):
            temp=p.with_suffix(p.suffix+'.tmp')
            urlretrieve(url,temp)
            if not check(temp,digest):raise RuntimeError(f'Checksum mismatch: {name}')
            temp.replace(p)
        print(f'OK {name}')
if __name__=='__main__':get_assets('--data-only' not in sys.argv)
