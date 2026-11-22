"""Train a small, reproducible Russian LoRA contribution on Whisper Small."""

import argparse, csv, json, random, sys, time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_transformers_asr import load_audio
from src.common import read_manifest


def main():
    p=argparse.ArgumentParser(); p.add_argument('--train',type=Path,required=True); p.add_argument('--audio-dir',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--steps',type=int,default=16); p.add_argument('--batch-size',type=int,default=4); a=p.parse_args()
    torch.manual_seed(220901564); random.seed(220901564)
    checkpoint='openai/whisper-small'; processor=AutoProcessor.from_pretrained(checkpoint)
    processor.tokenizer.set_prefix_tokens(language='ru',task='transcribe')
    base=AutoModelForSpeechSeq2Seq.from_pretrained(checkpoint,dtype=torch.float16).to('cuda')
    base.config.use_cache=False
    config=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj'],bias='none')
    model=get_peft_model(base,config); model.train(); optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-4)
    rows=sorted(read_manifest(a.train),key=lambda r:float(r['duration_seconds']))[:128]; losses=[]; started=time.time()
    for step in range(a.steps):
        batch=rows[(step*a.batch_size)%len(rows):(step*a.batch_size)%len(rows)+a.batch_size]
        arrays=[load_audio(a.audio_dir/r['path']) for r in batch]
        inputs=processor(arrays,sampling_rate=16000,return_tensors='pt',padding='max_length')
        labels=processor.tokenizer([r['sentence'] for r in batch],return_tensors='pt',padding=True).input_ids
        labels[labels==processor.tokenizer.pad_token_id]=-100
        optimizer.zero_grad(set_to_none=True)
        loss=model(input_features=inputs.input_features.to('cuda',dtype=torch.float16),labels=labels.to('cuda')).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step(); losses.append(float(loss.detach()))
        print(f'LoRA {step+1}/{a.steps} loss={losses[-1]:.4f}',flush=True)
    a.output.mkdir(parents=True,exist_ok=True); model.save_pretrained(a.output); processor.save_pretrained(a.output)
    history={'base_checkpoint':checkpoint,'training_utterances_available':len(read_manifest(a.train)),'training_utterances_consumed':a.steps*a.batch_size,'unique_training_utterances':len(rows),'optimizer_steps':a.steps,'batch_size':a.batch_size,'lora_rank':8,'target_modules':['q_proj','v_proj'],'losses':losses,'runtime_seconds':round(time.time()-started,3)}
    (a.output/'history.json').write_text(json.dumps(history,indent=2)+'\n',encoding='utf-8'); print(json.dumps(history,indent=2))


if __name__=='__main__': main()
