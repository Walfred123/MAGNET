"""Behavioral checks against the final PDF, using synthetic inputs only."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from models.magnet import MAGNET, Router, TripletExpert, _source_calibrate
from utils.configurator import Config
from utils.utils import early_stopping
from scripts.summarize_routing import summarize_updates
from common.trainer import MagnetTrainer

ROOT = Path(__file__).resolve().parents[1]

class PaperBehaviorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        data = Path(self.tmp.name) / 'baby'
        data.mkdir()
        np.save(data / 'image_feat.npy', np.arange(48, dtype=np.float32).reshape(8, 6) / 20)
        np.save(data / 'text_feat.npy', np.arange(40, dtype=np.float32).reshape(8, 5) / 13)
        matrix = sp.coo_matrix((np.ones(8), ([0,0,1,1,2,2,3,3], [0,1,2,3,4,5,6,7])), shape=(4,8))
        class Loader:
            dataset = SimpleNamespace(get_user_num=lambda: 4, get_item_num=lambda: 8)
            def __len__(self): return 4
            def inter_matrix(self, form='coo'): return matrix
        self.loader = Loader()
        self.batch = torch.tensor([[0,1,2,3], [0,2,4,6], [4,5,0,1]])

    def model(self, **overrides):
        torch.manual_seed(9)
        d = dict(data_path=self.tmp.name, use_gpu=False, view_mode='sv',
                 epochs=10, dropout=0., run_dir=str(Path(self.tmp.name)/'run'),
                 train_batch_size=4, seed=[9])
        d.update(overrides)
        c = Config('MAGNET','baby',d)
        return MAGNET(c, self.loader), c

    def test_coefficients_follow_shared_strength_including_zero(self):
        for strength in [0.,.01,.3,.8]:
            m,_=self.model(lambda_routing=strength)
            np.testing.assert_allclose([m.lambda_exploration,m.lambda_coverage,m.lambda_stage2_mi,m.lambda_stage2_coverage],np.array([1,6,6,2])*strength)

    def test_entropy_formulas_and_exploration_boundary(self):
        m,_=self.model()
        pi=torch.softmax(torch.arange(36,dtype=torch.float32).reshape(4,9)/10,dim=-1)
        h=-(pi.mean(0)*pi.mean(0).log()).sum()/math.log(9)
        hi=-(pi*pi.log()).sum(-1).mean()/math.log(9)
        loss,*_=m._routing_loss(pi)
        torch.testing.assert_close(loss,1.8*(1-h)+.3*(1-hi))
        m.global_step.fill_(m.exploration_updates)
        torch.testing.assert_close(m._routing_loss(pi)[0],1.8*(1-h))
        m.routing_stage.fill_(2)
        torch.testing.assert_close(m._routing_loss(pi)[0],1.8*hi-2.4*h+.6)

    def test_counter_reset_next_update_and_one_way_switch(self):
        m,_=self.model()
        stages=[]
        for coverage in [1.,1.,.1,1.,1.,1.,1.,.1]:
            stages.append(int(m.routing_stage))
            m._pending_h_cov=coverage
            m.post_optimization_step()
        self.assertEqual(stages,[1]*7+[2])
        self.assertEqual(int(m.stage2_start_step),8)
        self.assertEqual(int(m.routing_stage),2)

    def test_fixed_midpoint_and_coverage_only(self):
        m,_=self.model(routing_schedule='fixed_midpoint')
        for i in range(20):
            self.assertEqual(int(m.routing_stage),1)
            m._pending_h_cov=1.
            m.post_optimization_step()
        self.assertEqual(int(m.stage2_start_step),21)
        m,_=self.model(routing_schedule='coverage_only')
        for _ in range(8):
            m._pending_h_cov=1.;m.post_optimization_step()
        self.assertEqual(int(m.routing_stage),1)

    def test_positive_only_counts_and_actual_stage_partition(self):
        m,_=self.model(entropy_threshold=0.)
        for _ in range(5):
            loss=m.calculate_loss(self.batch)
            self.assertTrue(torch.isfinite(loss))
            m.post_optimization_step()
        d=m.stage_diagnostics()
        self.assertEqual([s['positive_events'] for s in d['stages']],[16,4])
        self.assertEqual([sum(s['selection_counts']) for s in d['stages']],[64,16])
        self.assertEqual(int(m._epoch_stats['usage'].sum()),80)
        self.assertTrue(all(abs(sum(s['slot_shares'])-1)<1e-8 for s in d['stages']))
        self.assertEqual([r['stage'] for r in m._update_trace],[1,1,1,1,2])
        m.eval();m.full_sort_predict([torch.arange(4)])
        self.assertEqual(m.stage_diagnostics(),d)

    def test_all_parameter_l2_and_no_optimizer_double_count(self):
        m,c=self.model(weight_decay=2e-5)
        loss=m.calculate_loss(self.batch)
        m.l2_coefficient=0
        base=m.calculate_loss(self.batch)
        norm=sum(p.square().sum() for p in m.parameters() if p.requires_grad)
        torch.testing.assert_close(loss-base,2e-5*norm,atol=1e-6,rtol=1e-5)
        trainer=MagnetTrainer(c,m)
        self.assertEqual(trainer.optimizer.param_groups[0]['weight_decay'],0.)
        m.l2_coefficient=2e-5
        m.zero_grad();m.calculate_loss(self.batch).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_router_receives_uncalibrated_blocks(self):
        m,_=self.model()
        encoded,views=m.encode(return_views=True)
        raw=views['router_inputs']
        for calibrated, original in zip(encoded,raw):
            torch.testing.assert_close(calibrated,_source_calibrate(original))
        with patch.object(m.router,'forward', wraps=m.router.forward) as forward:
            m.calculate_loss(self.batch)
            actual=forward.call_args_list[0].args
        for index, value in enumerate(actual):
            ids=self.batch[0] if index%2==0 else self.batch[1]
            torch.testing.assert_close(value,raw[index][ids])

    def test_sparse_score_equals_manual_selected_head_sum(self):
        m,_=self.model();m.eval()
        encoded,views=m.encode(return_views=True)
        def pairs(values): return tuple(x[self.batch[0] if i%2==0 else self.batch[1]] for i,x in enumerate(values))
        features=pairs(encoded);raw=pairs(views['router_inputs'])
        scores,pi=m._pair_scores(*features,router_inputs=raw)
        _,idx,weight=m.router(*raw)
        expected=torch.zeros(4)
        for row in range(4):
            for slot in range(4):
                e=int(idx[row,slot]);expected[row]+=weight[row,slot]*m.experts[e](*(x[row:row+1] for x in features)).squeeze()
        torch.testing.assert_close(scores,expected)
        torch.testing.assert_close(weight.sum(-1),torch.ones(4))

    def test_forward_kl_direction_and_info_nce_factor(self):
        e=TripletExpert([.8,.1,.1],mode='learnable')
        with torch.no_grad(): e.logit.copy_(torch.log(torch.tensor([.2,.3,.5])))
        expected=(torch.tensor([.2,.3,.5])*torch.log(torch.tensor([.2/.8,.3/.1,.5/.1]))).sum()
        torch.testing.assert_close(e.kl_to_template(),expected)
        m,_=self.model()
        x=torch.eye(3)
        expected=torch.logsumexp(x/.5,dim=1).mean()-2
        torch.testing.assert_close(m._symmetric_info_nce(x,x),expected)

    def test_patience_five_stops_after_five_nonimprovements(self):
        count=0
        for i in range(5):
            _,count,stop,updated=early_stopping(.2,.3,count,5)
            self.assertEqual(stop,i==4)
            self.assertFalse(updated)

    def test_late_window_averages_update_maxima(self):
        p=Path(self.tmp.name)/'trace.jsonl'
        rows=[dict(update=i,stage=1 if i<5 else 2,positive_events=4,C_conc=i/100,M3=.5,Lmax=i/100) for i in range(1,21)]
        p.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        summary=summarize_updates(p)
        self.assertEqual(summary['first_stage2_update_executed'],5)
        self.assertEqual(summary['late_window']['start_update'],19)
        self.assertAlmostEqual(summary['late_window']['update_mean']['Lmax'],.195)

    def test_all_released_controls_have_finite_objectives(self):
        for path in sorted((ROOT / 'configs/ablations').glob('*.json')):
            settings=json.loads(path.read_text())
            if settings.get('view_mode') == 'overlay':
                continue  # graph-backed paths are exercised in integration smoke runs
            with self.subTest(control=path.stem):
                m,_=self.model(**settings)
                for stage in [1,2]:
                    m.routing_stage.fill_(stage)
                    self.assertTrue(torch.isfinite(m.calculate_loss(self.batch)))

    def test_full_batch_negative_catalog_and_train_mask(self):
        from utils.dataset import RecDataset
        from utils.dataloader import TrainDataLoader, EvalDataLoader
        import pandas as pd
        rows=[(u,i,0) for u in range(4) for i in [u,(u+1)%4]]
        rows += [(u,6,1) for u in range(4)] + [(u,7,2) for u in range(4)]
        pd.DataFrame(rows,columns=['userID','itemID','x_label']).to_csv(
            Path(self.tmp.name)/'baby/baby.inter',sep='\t',index=False)
        _,config=self.model(train_batch_size=3)
        dataset=RecDataset(config);tr,va,te=dataset.split()
        loader=TrainDataLoader(config,tr,batch_size=3)
        self.assertEqual(len(loader),2)
        self.assertEqual(set(loader.all_items),set(range(8)))
        for batch in loader:
            self.assertEqual(batch.shape,(3,3))
            for u,j in zip(batch[0].tolist(),batch[2].tolist()):
                self.assertNotIn(j,loader.history_items_per_u[u])
        evaluator=EvalDataLoader(config,te,additional_dataset=tr,batch_size=4)
        # The evaluator's masked history is drawn only from train, not validation.
        interaction=next(iter(evaluator))
        self.assertNotIn(6,interaction[1][1].tolist())
        self.assertNotIn(7,interaction[1][1].tolist())

    def test_final_trace_is_not_replaced_by_best_checkpoint_state(self):
        m,c=self.model(epochs=2,entropy_threshold=0.)
        trainer=MagnetTrainer(c,m)
        with patch.object(trainer,'_valid_epoch',side_effect=[(.9,{'ndcg@20':.9}),(.8,{'ndcg@20':.8})]):
            trainer.fit([self.batch]*4,valid_data=object(),verbose=False)
        root=Path(c['run_dir'])
        summary=json.loads((root/'summary.json').read_text())
        self.assertEqual(summary['final_epoch_diagnostics']['global_step'],8)
        self.assertEqual(summary['selected_checkpoint_update'],4)
        self.assertEqual(summary['selected_checkpoint_stage'],1)
        self.assertEqual(summary['selected_checkpoint_next_update_stage'],2)
        stages=json.loads((root/'routing_stages.json').read_text())
        self.assertEqual([x['positive_events'] for x in stages['stages']],[16,16])
        timing=json.loads((root/'timing.json').read_text())
        self.assertEqual(timing['profiled_epochs'],1)
        self.assertEqual(timing['mean_epoch_train_seconds'],timing['epoch_train_seconds'][1])

if __name__=='__main__': unittest.main()
