"""Guard decisions/fallback and raw retention do not use quality labels."""
from copy import deepcopy
from pathlib import Path
import sys

sys.path[:0]=[str(Path(__file__).resolve().parents[1])]
from ruler13.protocol import resolve_rankkv


class Tokenizer:
    def decode(self,ids,skip_special_tokens=True):
        return ' '.join('word' if x==1 else str(x) for x in ids if x!=99)


def make_row(tokens, variant, score):
    return dict(sample_id='x',input_sha256='same',keep_ratio=.4,variant=variant,
                pred=Tokenizer().decode(tokens),generated_token_ids=tokens,
                generated_tokens=len(tokens),stop_reason='eos' if tokens[-1]==99 else 'length',score=score)


def test_mid_guard_falls_back_without_losing_complete_raw_trace():
    raw=make_row([1]*40,'rankkv_r40',1.);host=make_row([2,99],'host_r40',0.)
    result=resolve_rankkv(raw,host,dict(max_new_tokens=40),Tokenizer(),[99])
    assert result['guard']['triggered'] and result['guard']['phase']=='mid'
    assert result['generated_token_ids']==[2,99] and result['score']==0.
    assert result['raw_generated_token_ids']==[1]*40 and result['raw_score']==1.
    changed=deepcopy(raw);changed['score']=0.
    other=resolve_rankkv(changed,host,dict(max_new_tokens=40),Tokenizer(),[99])
    assert result['guard']==other['guard']


def test_nonrepetitive_answer_and_final_eos_are_preserved():
    raw=make_row([2,3,4,99],'rankkv_r40',.5);host=make_row([5,99],'host_r40',1.)
    result=resolve_rankkv(raw,host,dict(max_new_tokens=40),Tokenizer(),[99])
    assert not result['guard']['triggered'] and result['generated_token_ids']==raw['generated_token_ids']
    assert result['score']==.5 and result['fallback_variant'] is None


def test_fallback_input_mismatch_is_rejected():
    raw=make_row([2,99],'rankkv_r40',1.);host=make_row([2,99],'host_r40',1.)
    host['input_sha256']='different'
    try:resolve_rankkv(raw,host,dict(max_new_tokens=40),Tokenizer(),[99])
    except ValueError:return
    raise AssertionError('Mismatched fallback accepted')
