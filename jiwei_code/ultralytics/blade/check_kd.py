"""Numerical and gradient checks for training; optionally check a finished, standalone student."""

import sys
import torch
import torch.nn.functional as F
from train_kd import DS, TEACHER, initialize, load_teacher, digest
from ultralytics.cfg import get_cfg
from ultralytics.nn.distill_model import BladeDistillationModel, haar2d, level_loss
from ultralytics.nn.tasks import DetectionModel, load_checkpoint


def verify_export(path):
    student, ck = load_checkpoint(path)
    assert type(student) is DetectionModel and not hasattr(ck["model"], "teacher_model")
    assert not any("projector" in name or "teacher" in name for name in student.state_dict())
    with torch.no_grad():
        out = student.cuda().eval()(torch.zeros(1, 3, 1024, 1024, device="cuda"))
        assert torch.isfinite(out[0]).all()
    print("Standalone student OK", path)


def check():
    torch.manual_seed(42)
    x, y = torch.randn(2, 2, 4, 32, 32, device="cuda")
    assert torch.allclose(sum(v.square().sum() for v in haar2d(x)), x.square().sum())
    assert torch.allclose(sum(F.mse_loss(a, b) for a, b in zip(haar2d(x), haar2d(y))) / 4, F.mse_loss(x, y))
    for mode in ("low", "high", "joint", "spatial"):
        assert level_loss(x, x, mode)[0].item() == 0
    assert torch.allclose(level_loss(x, y, "joint")[0], level_loss(x, y, "low")[0] + level_loss(x, y, "high")[0])
    print("Haar energy, Parseval, identical inputs, low + high: OK")
    s = DetectionModel("yolo26s-hsfpn-lfm.yaml", nc=3, verbose=False)
    initialize(s)
    s.args = get_cfg(overrides={"dis": 0.1, "epochs": 200})
    s.names = dict(enumerate((DS / "classes.txt").read_text().splitlines()))
    model = BladeDistillationModel(s.cuda(), load_teacher(TEACHER, s.names), "joint").train()
    teacher = model.teacher_model
    before = digest(teacher)
    batch = {
        "img": torch.rand(2, 3, 1024, 1024, device="cuda"),
        "cls": torch.tensor([[0.0], [2.0]], device="cuda"),
        "batch_idx": torch.arange(2, device="cuda"),
        "bboxes": torch.tensor([[0.3, 0.4, 0.035, 0.019], [0.6, 0.8, 0.02, 0.06]], device="cuda"),
    }
    with torch.no_grad(), torch.autocast("cuda"):
        baseline = s.loss(batch)[0]
        model.dis = 0
        off = model(batch)[0]
        torch.testing.assert_close(off[:-1], baseline)
        assert off[-1] == 0
        feats = teacher(batch["img"])
        assert [tuple(v.shape[1:]) for v in feats[:2]] == [(256, 128, 128), (256, 64, 64)]
        print("Zero KD equals baseline; teacher P3/P4:", [v.shape for v in feats[:2]])
    model.dis = 0.1
    for mode in ("spatial", "low", "high", "joint"):
        model.kd_mode = mode
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            loss, items = model(batch)
        assert torch.isfinite(loss).all() and loss[-1] > 0
        (loss[-1] * 32).backward()
        for layer in (s.model[21], s.model[24], *model.projector):
            grads = [p.grad for p in layer.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(v).all() for v in grads) and any(v.abs().max() > 0 for v in grads)
        assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
        assert not any(m.training for m in teacher.modules())
        print(mode, "finite gradients from KD alone", items["dis_loss"].item())
    assert before == digest(teacher)
    print("Teacher including BN unchanged, all checks passed")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            verify_export(name)
    else:
        check()
