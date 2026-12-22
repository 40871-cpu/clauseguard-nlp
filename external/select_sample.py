from pathlib import Path
import re,random,json
p=Path(__file__).resolve().parent
text=(p/'github_terms.md').read_text()
sections={};section=None
for line in text.splitlines():
    m=re.match(r'^## ([A-S])\.',line)
    if m:section=m.group(1);sections[section]=[];continue
    if not section or not line.strip() or line.startswith('#') or line.startswith('**Short version'):continue
    line=re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',line)
    line=re.sub(r'^\s*[*-]\s*|\*{1,2}|_{1,2}','',line)
    for sent in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9“"])',line):
        sent=sent.strip()
        if 8<=len(sent.split())<=100:sections[section].append(sent)

rng=random.Random(42)
n={'A':4,'B':4,'D':10,'E':4,'J':7,'K':5,'L':4,'M':9,'N':3,'O':6,'P':7,'R':5,'S':8}
samples=[]
for sec,count in n.items():
    seq=sections.get(sec,[])
    for s in sorted(rng.sample(range(len(seq)),min(count,len(seq)))):
        samples.append({'id':len(samples)+1,'section':sec,'sentence':seq[s]})
(p/'sample_unlabeled.json').write_text(json.dumps(samples,indent=2,ensure_ascii=False))
for d in samples:print(f"{d['id']:02} [{d['section']}] {d['sentence']}")
