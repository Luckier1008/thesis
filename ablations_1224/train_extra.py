"""Two seed-0 supplements to the original matched no-A3 training series."""
from argparse import Namespace
from pathlib import Path
import json,sys
import train_kd as t

class PairedTrainer(t.BladeTrainer):
    def build_distiller(self, student_model, teacher_model=None):
        m = super().build_distiller(student_model, teacher_model)
        # high is the mean of the three signed-log high-band MSEs.
        # 0.1*1.3*(LL+LH+HL+HH)/4 keeps the coefficient sum of E0.3.
        assert self.experiment.mode=='joint' and m.high_weight==3 and abs(m.dis-0.1)<1e-7
        m.dis *= 1.3/4
        return m

    def preprocess_batch(self, batch):
        first = not getattr(self,"_seen_batch",False)
        result=super().preprocess_batch(batch)
        if first and not self.resume:
            h=json.loads((self.save_dir/'initial.json').read_text())
            key='kd_base_s0' if self.experiment.mode=='base' else 'kd_joint_s0'
            expected=json.loads((t.OUTPUT/key/'initial.json').read_text())
            assert h==expected,(h,expected)
        return result

if __name__=='__main__':
    g=sys.argv[1]
    assert g in ('size','equal')
    size=g=='size'
    out=t.OUTPUT/'ablation_1224'
    folder=out/('kd_base_size_s0' if size else 'kd_joint_w3.0_s0')
    opts=Namespace(mode='base' if size else 'joint',high_weight=0.5 if size else 3.0,seed=0,
       batch=8,epochs=200,workers=8,teacher=t.TEACHER,resume='--resume' in sys.argv,
       reweight='size' if size else 'none',cls_beta=1.0,size_gamma=0.5,student='hsfpn',
       data=t.DS/'data.yaml',output=out,stop_after=0)
    if not (folder/'trained.json').exists():
        t.BladeTrainer=PairedTrainer
        t.train(opts)
    meta=json.loads((folder/'trained.json').read_text())
    meta.update(group='SizeOnly' if size else 'EqualLog',a3=False,
                level_loss='none' if size else '1.3*(LL+3*mean_log_high)/4',lambda_kd=0 if size else .1)
    (folder/'trained.json').write_text(json.dumps(meta,indent=2))
