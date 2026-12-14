"""Exact grouped Shapley audit of the original XHEL lexical branch."""
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
import torch

from run_clinical_inference_and_benchmark import load_stage2_head
from train_grouped_lexical_fusion import GROUPS, group_scores
from train_semeval2025_fusion import tensor
from xhel_core import LexProDualBundle, extract_gate_cues, load_pruned_nrc_lexicon, load_semeval_splits

ROOT=Path(__file__).resolve().parent
N_GROUPS=len(GROUPS)
COALITIONS=1<<N_GROUPS
RICH_GROUP=GROUPS.index("nrc_and_surface")


@torch.inference_mode()
def audit(seed, z, texts, expected, bundle, lexicon):
    head,mean,scale,lex_mean=load_stage2_head(seed,ROOT)
    lexical=tensor(group_scores(bundle,texts,lexicon))
    _,_,raw,_=bundle.transform(texts,lexicon,with_audit=False)
    numerical=tensor((raw-mean)/scale)
    cues=tensor(extract_gate_cues(raw))
    return audit_prepared(head.cuda(),z,lexical,numerical,cues,lex_mean,expected)


@torch.inference_mode()
def audit_prepared(head, z, lexical, numerical, cues, lex_mean, expected):
    masks=((torch.arange(COALITIONS,device="cuda")[:,None] >>
            torch.arange(N_GROUPS,device="cuda")[None,:])&1).float()
    groups=[]
    offsets=[]
    final=[]
    zl_mean=tensor(lex_mean)
    for start in range(0,len(z),128):
        stop=start+128
        cls=z[start:stop]
        n,c=cls.shape
        votes=torch.einsum("mg,nclg->mncl",masks,lexical[start:stop])
        with_nrc=masks[:,RICH_GROUP,None,None]
        _,_,_,pred=head.forward_decomposed(
            cls.expand(COALITIONS,-1,-1).reshape(-1,c),
            votes[...,0].reshape(-1,c),votes[...,1].reshape(-1,c),
            (numerical[start:stop]*with_nrc).flatten(0,1),
            (cues[start:stop]*with_nrc).flatten(0,1),
            zl_mean=zl_mean)
        pred=pred.reshape(COALITIONS,n,c)
        terms=[]
        for g in range(N_GROUPS):
            bit=1<<g
            subset=[i for i in range(COALITIONS) if not i&bit]
            weight=tensor([1/(N_GROUPS*comb(N_GROUPS-1,i.bit_count())) for i in subset])
            terms.append(((pred[[i|bit for i in subset]]-pred[subset])*weight[:,None,None]).sum(0))
        effects=torch.stack(terms,dim=-1)
        offset=pred[0]-cls
        torch.testing.assert_close(cls+offset+effects.sum(-1),pred[-1],atol=2e-6,rtol=0)
        offsets.append(offset)
        groups.append(effects)
        final.append(pred[-1])
    final=torch.cat(final)
    expected=tensor(expected)
    torch.testing.assert_close(final,expected,atol=2e-4,rtol=0.)
    assert torch.equal(final>=0,expected>=0)
    return torch.cat(groups),torch.cat(offsets),final


def main():
    labels,(_,_,test),_=load_semeval_splits()
    lexicon,_=load_pruned_nrc_lexicon()
    bundle=LexProDualBundle.load(ROOT/"checkpoints/lexpro_full_train.joblib")
    rows=[]
    for seed in (13,21,34):
        p=ROOT/f"benchmarks_20seeds/seed_{seed}"
        with np.load(p/"stage1_preds.npz") as b,np.load(p/"xhel_preds.npz") as h:
            z=tensor(b["te_zf"])
            parts,offset,final=audit(seed,z,test,h["te_zf"],bundle,lexicon)
        for name,v in zip((*GROUPS,"empty_lexical_input"),(*parts.unbind(-1),offset)):
            rows.append(dict(dataset="SemEval2018",seed=seed,group=name,n_texts=len(test),
                              mean_abs_logit=v.abs().mean().item()))
        print(f"Exact reconstruction and predictions verified for seed {seed}",flush=True)
    artifacts=ROOT/"clinical_inference"
    b=pd.read_csv(artifacts/"clinical_turn_predictions_rigoberta_meancls.csv")
    h=pd.read_csv(artifacts/"clinical_turn_predictions_xhel.csv").set_index("turn_id").loc[b.turn_id]
    t=pd.read_csv("emoclin/data/clinical/processed/clinical_turns.csv").set_index("turn_id").loc[b.turn_id]
    cols=[f"score_{label}" for label in labels]
    base=h[cols].to_numpy()
    raw=b[cols].to_numpy()
    assert np.isfinite(logit(raw)).all() and np.isfinite(logit(base)).all()
    z=tensor(logit(raw))
    parts,offset,final=audit(13,z,t.text.fillna("").tolist(),logit(base),bundle,lexicon)
    for name,v in zip((*GROUPS,"empty_lexical_input"),(*parts.unbind(-1),offset)):
        rows.append(dict(dataset="clinical",seed=13,group=name,n_texts=len(t),
                         mean_abs_logit=v.abs().mean().item()))
    pd.DataFrame(rows).to_csv(ROOT/"original_xhel_exact_group_audit.csv",index=False)
    i=int(((final>=0)!=(z>=0)).any(1).nonzero()[0])
    sheet=pd.DataFrame({"emotion":labels,"contextual":z[i].cpu().numpy(),
                        "empty_lexical_offset":offset[i].cpu().numpy(),
                        **{name:parts[i,:,g].cpu().numpy() for g,name in enumerate(GROUPS)},
                        "final":final[i].cpu().numpy()})
    sheet.to_csv(ROOT/"original_xhel_exact_group_example.csv",index=False)
    print("Original clinical predictions verified; audit includes 5319 interventions",flush=True)


if __name__=="__main__":
    main()
