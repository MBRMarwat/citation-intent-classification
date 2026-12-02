import pytest
import torch

from citation_intent.training import _step_optimizer_and_scheduler


@pytest.mark.parametrize("skip", [False, True])
def test_schedule_tracks_successful_updates(skip):
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    initial_epoch = scheduler.last_epoch

    class SimulatedScaler:
        scale = 1024.0

        def get_scale(self):
            return self.scale

        def step(self, optimizer):
            if not skip:
                optimizer.step()

        def update(self):
            if skip:
                self.scale /= 2

    parameter.grad = torch.tensor(1.0)
    assert _step_optimizer_and_scheduler(SimulatedScaler(), optimizer, scheduler) is (not skip)
    assert scheduler.last_epoch == initial_epoch + int(not skip)
    assert parameter.item() == pytest.approx(1.0 if skip else 0.9)
