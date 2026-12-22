from pathlib import Path
import argparse, re, json
import numpy as np
from scipy.sparse import hstack,csr_matrix
from sklearn.preprocessing import normalize
import joblib
ROOT=Path(__file__).resolve().parent
class ClauseScanner:
    def __init__(self):
        self.bundle=joblib.load(ROOT/'results/classifier.joblib')
        self.name=self.bundle['winner']
        self.enc=None
        if 'MiniLM' in self.name or 'Hybrid' in self.name:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            settings=ort.SessionOptions();settings.intra_op_num_threads=4
            self.enc=ort.InferenceSession(str(ROOT/'model/model.onnx'),sess_options=settings,providers=['CPUExecutionProvider'])
            self.tok=Tokenizer.from_file(str(ROOT/'model/tokenizer.json'));self.tok.enable_truncation(max_length=128);self.tok.enable_padding(pad_id=0,pad_token='[PAD]')
    def encode(self,texts):
        batch=self.tok.encode_batch(texts);ids=np.array([b.ids for b in batch],dtype=np.int64);mask=np.array([b.attention_mask for b in batch],dtype=np.int64)
        inputs={'input_ids':ids,'attention_mask':mask,'token_type_ids':np.zeros_like(ids)}
        out=self.enc.run(None,{i.name:inputs[i.name] for i in self.enc.get_inputs()})[0]
        if out.ndim==3:out=(out*mask[:,:,None]).sum(1)/np.maximum(mask.sum(1,keepdims=True),1)
        return normalize(out)
    def predict(self,texts):
        b=self.bundle;word=b['word'].transform(texts)
        if 'Word+char' in self.name or 'Hybrid' in self.name:
            word=normalize(hstack([word,b['char'].transform(texts)],format='csr'))
        if 'MiniLM' in self.name:
            x=self.encode(texts)
        elif 'Hybrid' in self.name:
            x=normalize(hstack([word,csr_matrix(self.encode(texts))],format='csr'))
        else:x=word
        clf=b['model'];s=clf.predict_proba(x) if 'LR' in self.name else clf.decision_function(x)
        return [[b['label_names'][i] for i in np.flatnonzero(row>=b['thresholds'])] for row in s]
class FinalScanner:
    def __init__(self):
        f=ROOT/'results/final_metrics.json'
        self.name=json.loads(f.read_text())['winner_selected_on_validation'] if f.exists() else ''
        self.classical=None;self.legal=None
        if self.name.startswith('LegalBERT') or self.name.startswith('Calibrated'):
            import torch
            from transformers import AutoTokenizer
            from finetune_legal import LegalClassifier
            self.torch=torch
            self.tok=AutoTokenizer.from_pretrained(ROOT/'legal_model',local_files_only=True)
            self.legal=LegalClassifier()
            self.saved=torch.load(ROOT/'results/legal_delta.pt',weights_only=True)
            self.legal.load_state_dict(self.saved['delta'],strict=False);self.legal.eval()
            self.labels=json.loads(f.read_text())['label_names']
            if self.name.startswith('Calibrated'):
                self.ens=json.loads((ROOT/'results/ensemble_metrics.json').read_text())
                self.hybrid=ClauseScanner()
                self.word_model=joblib.load(ROOT/'results/word_svm.joblib')
        else:
            self.classical=ClauseScanner();self.name=self.classical.name
    def predict(self,texts):
        if self.classical:return self.classical.predict(texts)
        with self.torch.no_grad():
            x=self.tok(texts,truncation=True,max_length=128,padding=True,return_tensors='pt')
            s=self.legal(**x).sigmoid().numpy()
        if self.name.startswith('Calibrated'):
            h=self.hybrid; b=h.bundle
            w=b['word'].transform(texts); c=b['char'].transform(texts)
            wc=normalize(hstack([w,c],format='csr'))
            hx=normalize(hstack([wc,csr_matrix(h.encode(texts))],format='csr'))
            prob=np.clip(s,1e-6,1-1e-6)
            raw=np.stack([self.word_model.decision_function(w),b['model'].decision_function(hx),np.log(prob/(1-prob))])
            mu=np.array(self.ens['mean']);sd=np.array(self.ens['std']);weights=np.array(self.ens['weights'])
            s=(((raw-mu[:,None,:])/sd[:,None,:])*weights[:,None,None]).sum(0)
            th=np.array(self.ens['thresholds'])
        else:th=np.array(self.saved['thresholds'])
        return [[self.labels[i] for i in np.flatnonzero(row>=th)] for row in s]
def segment(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',text) if s.strip()]
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Experimental English ToS screening, not legal advice.')
    parser.add_argument('--text',help='English clause or agreement text')
    parser.add_argument('--file',type=Path,help='UTF-8 text file')
    args=parser.parse_args()
    text=args.file.read_text() if args.file else args.text
    if not text:parser.error('Use --text or --file')
    sentences=segment(text);model=FinalScanner()
    for i in range(0,len(sentences),32):
        group=sentences[i:i+32]
        for sentence,labels in zip(group,model.predict(group)):
            print((' | '.join(labels) if labels else 'No risk category flagged')+' :: '+sentence)
