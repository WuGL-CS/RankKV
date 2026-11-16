"""Production boundaries and online/offline equivalence, including early EOS."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'rankkv'))
from longbench_guard_on.core import DecodeGuard,PRODUCTION,replay,repetition4
from eval.ab_metrics import compute_repetition_stats,decode_guard_tau_at_check


class Tokenizer:
    def decode(self,ids,skip_special_tokens=True):
        return ' '.join(str(x) for x in ids if x!=99)


class TestGuard(unittest.TestCase):
    def test_matches_production_metrics_and_threshold(self):
        for n in (1,32,64,128,256,512,1024):
            self.assertEqual(PRODUCTION.threshold(n),decode_guard_tau_at_check(n,tau_mode='length'))
        for text in ('', 'one two', 'a a a a a a a a', '甲 乙 甲 乙 甲 乙 甲 乙', 'X. x! x? x x x x'):
            self.assertEqual(repetition4(text),compute_repetition_stats(text)['rep4'])

    def test_mid_trigger_and_live_replay_equivalence(self):
        ids=[1]*32;tok=Tokenizer();decision=replay(tok,ids,32,[99])
        self.assertEqual((decision['phase'],decision['step']),('mid',16))
        live=DecodeGuard(tok,32,[99])
        for i in range(1,33):
            if live.observe(ids[:i]):break
        self.assertEqual(live.finish(ids[:i]),decision)

    def test_actual_early_end_length_and_eos_order(self):
        # Old helper uses max_new=1024 (tau=.65); actual 11 tokens use tau=.3.
        ids=[1]*10+[99];decision=replay(Tokenizer(),ids,1024,[99])
        self.assertEqual(decision['phase'],'end')
        self.assertEqual(decision['checks'][0]['tau'],.3)
        at_mid=replay(Tokenizer(),[1]*7+[99],16,[99])
        self.assertEqual([c['phase'] for c in at_mid['checks']],['end'])

    def test_strict_threshold_and_invalid_trace(self):
        class Exact(Tokenizer):
            def decode(self,ids,skip_special_tokens=True):return 'a b c d e f g h i j'
        self.assertFalse(replay(Exact(),[1]*4,4,[99])['triggered'])
        for ids,limit in [([],4),([1],4),([99,1],2),([1]*5,4)]:
            with self.assertRaises(ValueError):replay(Tokenizer(),ids,limit,[99])


if __name__=='__main__':unittest.main()
