"""Complete the 0.1-step sweep. Use the project's unchanged joint objective."""
from argparse import Namespace
import json,sys
import train_kd as t
class CheckPair(t.BladeTrainer):
    def preprocess_batch(self,batch):
        first=not getattr(self,'_seen_batch',False)
        result=super().preprocess_batch(batch)
        if first and not self.resume:
            ref=t.OUTPUT/'joint_sweep/kd_joint_w0.3_s0/initial.json'
            assert json.loads((self.save_dir/'initial.json').read_text())==json.loads(ref.read_text())
        return result
if __name__=='__main__':
    t.BladeTrainer=CheckPair
    t.train(Namespace(mode='joint',high_weight=0.4,seed=0,batch=8,epochs=200,workers=8,teacher=t.TEACHER,
        resume='--resume' in sys.argv,reweight='none',cls_beta=1.0,size_gamma=0.5,student='hsfpn',
        data=t.DS/'data.yaml',output=t.OUTPUT/'ablation_1224',stop_after=0))
