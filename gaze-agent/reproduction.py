"""End-to-end comparisons of the saved language adapters against the label-free inference logs."""
from llm import *
def replay():
    old=read('prompts/challenge.jsonl')+read('prompts/paraphrases.jsonl')
    extra=read('prompts/new.jsonl')
    for seed in [615,981,'factor']:
        m,t=policy(seed)
        saved=read(f'private/results-{seed}.jsonl')
        if seed!='factor':saved+=read(f'private/new-{seed}.jsonl')
        # Preserve original batch boundaries.
        rerun=route(m,t,old+extra) if seed=='factor' else route(m,t,old)+route(m,t,extra)
        assert len(rerun)==len(saved)
        diff=sum(a['call']!=b['call'] for a,b in zip(saved,rerun))
        print('adapter',seed,'calls',len(rerun),'mismatches',diff,flush=True)
        assert diff==0
        del m,t
        mx.clear_cache()
if __name__=='__main__':replay()
