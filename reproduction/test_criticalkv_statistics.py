"""Confirm zero recovery, fixed grouping, and undefined denominators are preserved."""
import unittest
from criticalkv_statistics import summarize
from audit_criticalkv_statistics import audit_numerics
from fixed_lambda_audit import TASKS


class StatisticsTests(unittest.TestCase):
    def test_paired_frozen_groups_and_scalar_audit(self):
        samples={ds:[dict(id=str(i),document_sha256=str(i)) for i in range(4)] for ds in TASKS}
        by={};raw={}
        for ds in TASKS:
            for arm in ('full','host','g4','criticalkv','fixed_lambda'):
                by[(ds,arm)]={}
                for i in range(4):
                    ratio=1. if arm=='full' else (1.1,.8,.95,1.)[i]
                    if arm in ('g4','criticalkv'):ratio+=.03 if i==1 else 0
                    row=dict(NativeScore=.5*ratio,FactRecall_proxy=.5*ratio,UnsupportedRate_proxy=1-.75*ratio,
                             Rep4=0.,OutputLength=32.,official_rouge_l=30*ratio)
                    if i==3 and arm=='full':row['NativeScore']=0.
                    if i==0 and arm=='criticalkv':row['FactRecall_proxy']=0.
                    by[(ds,arm)][str(i)]=row;raw[(ds,arm,str(i))]=row
        data=summarize(samples,by)
        self.assertTrue(audit_numerics(samples,raw,data)['complete'])
        group=next(r for r in data['group_counts'] if r['dataset']=='pooled_tasks')
        self.assertEqual([group[k] for k in ('healthy','unhealthy','middle','undefined')],[3,3,3,3])
        rows=[r for r in data['per_sample'] if r['arm']=='criticalkv' and r['sample_id']=='0']
        self.assertTrue(all(r['group']=='healthy' and r['fri']==0 for r in rows))
        self.assertTrue(all(r['n']==12 for r in data['master']))


if __name__=='__main__':unittest.main()
