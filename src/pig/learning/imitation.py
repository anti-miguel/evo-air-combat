import numpy as np
import torch
from torch import nn
from pig.learning.student import PilotObservation, pilot_snapshot


def mixture_mask(seeds, round_index, decision, beta):
    return np.array(
        [
            np.random.Generator(
                np.random.PCG64(np.random.SeedSequence([903010, round_index, int(seed), decision]))
            ).random()
            < beta
            for seed in seeds
        ]
    )


def shift_second_tick(teacher):
    if teacher.previous_plan is not None:
        teacher.previous_plan = np.concatenate(
            [teacher.previous_plan[:, 1:], teacher.previous_plan[:, -1:]], axis=1
        )


def loss_value(predicted, target):
    return nn.functional.mse_loss(
        predicted[:, :5], target[:, :5]
    ) + nn.functional.binary_cross_entropy(predicted[:, 5], target[:, 5])


@torch.no_grad()
def gather(env, teacher, model, beta, round_index=0, max_decisions=100):
    """Label visited states at 5 Hz, holding each requested command for two ticks.

    The caller supplies an unguarded teacher and an environment whose student
    safety rules are configured explicitly. A cap returns an incomplete chunk.
    """
    if not 0 <= beta <= 1 or max_decisions < 1:
        raise ValueError("Require beta in [0,1] and a positive decision cap")
    builder = PilotObservation()

    def snapshot():
        return pilot_snapshot(env.state, env.weapons.state.health, env.previous_action)

    builder.observe(snapshot())
    observations, labels, seeds = [], [], []
    for decision in range(max_decisions):
        active = ~env.done
        if not active.any():
            break
        shift_second_tick(teacher)
        command = teacher.act(env)
        inputs = builder.build(snapshot())
        observations.append(inputs[active].cpu())
        labels.append(command[active].float().cpu())
        seeds.append(torch.as_tensor(env.seeds.copy())[active.cpu()])
        use_teacher = torch.as_tensor(
            mixture_mask(env.seeds, round_index, decision, beta), device=env.device
        )
        held = torch.where(use_teacher[:, None], command, model.act(inputs))
        for _ in range(2):
            env.step(held, outputs=False)
            builder.observe(snapshot())
    if not observations:
        raise ValueError("No active episodes to label")
    return dict(
        observation=torch.cat(observations),
        label=torch.cat(labels),
        seed=torch.cat(seeds),
        completed=bool(env.done.all()),
    )


def fit(model, optimizer, chunks, epochs=20, batch_size=512, seed=902010):
    """Fit aggregated labels, holding out entire episodes with seed % 10 == 9."""
    x = torch.cat([chunk["observation"] for chunk in chunks])
    y = torch.cat([chunk["label"] for chunk in chunks])
    seeds = torch.cat([chunk["seed"] for chunk in chunks])
    training = seeds % 10 != 9
    if not training.any() or epochs < 1 or batch_size < 1:
        raise ValueError("Need training episodes and positive fitting limits")
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    indices = training.nonzero().flatten()
    curves = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for index in indices[torch.randperm(len(indices), generator=generator)].split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_value(model(x[index].to(device)), y[index].to(device))
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(index)
        model.eval()
        with torch.no_grad():
            held = (
                float(loss_value(model(x[~training].to(device)), y[~training].to(device)))
                if (~training).any()
                else None
            )
        curves.append(dict(epoch=epoch + 1, training_loss=total / len(indices), held_out_loss=held))
    return curves
