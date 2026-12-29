"""Run closed-loop edits in the original Control Suite simulation on separate reset streams."""

import numpy as np
import torch

from locomotion.freeze import fingerprint
from locomotion.runtime import save_npz

from .point_design import DRAWS, FREE, HOLD, RADIUS, ROOT, WARM, WIDTHS, axis, intervention, layer_unit


def trace_arm(env, actor, obs, stats, count, index=None, random=None, tape=None, identity=None):
    """Record every physical state. The earliest edited command follows the stored prefix."""
    states = np.empty((count + 1, 4))
    states[0] = env.state()
    commands = np.empty((count, 2), np.float32)
    doses = np.zeros(HOLD)
    outside = np.zeros(HOLD, bool)
    max_error = 0.0
    if index is not None:
        layer, j = layer_unit(index)
        peak = stats["high"][index]
    for k in range(count):
        result = actor.trace(obs)
        u = result.action
        if identity is not None:
            raw, u = actor.resume(identity, result.hidden[identity])
            if not np.array_equal(u, result.action) or not np.array_equal(raw, result.raw):
                raise ValueError("Reinserting the same response changed the motor decision")
        if k < HOLD:
            hidden = list(result.hidden)
            if index is not None:
                source = hidden[layer]
                h, dose = intervention(source, j, peak, random, None if tape is None else tape[k])
                raw, u = actor.resume(layer, h)
                hidden[layer] = h
                if layer == 0:
                    # Include propagation to the second layer in the range check.
                    wt, b = actor.params[1]
                    hidden[1] = actor.activate(
                        torch.nn.functional.linear(torch.from_numpy(h[None]), wt, b)
                    )[0].numpy()
                doses[k] = dose
                error = abs(np.linalg.norm(h.astype(float) - source) - abs(dose))
                if error > 2e-5 * max(1.0, abs(dose)):
                    raise ValueError("Assigned edit length not realized")
                max_error = max(max_error, error)
            responses = np.concatenate(hidden)
            outside[k] = np.any((responses < stats["low"]) | (responses > stats["high"]))
        if not (np.abs(u) <= 1).all():
            raise ValueError("Invalid motor output")
        step = env.step(u)
        if step.done:
            raise ValueError("Unexpected time cap")
        states[k + 1] = step.state
        commands[k] = u
        obs = step.obs
    return states, commands, doses, outside, max_error


@torch.inference_mode()
def trial(env, actor, phase, start, seed, stats, candidates, binding):
    """Restore the identical pre-intervention state in all branches of this one reset."""
    target = ROOT / phase / f"{start:03d}.npz"
    if target.exists():
        with np.load(target, allow_pickle=False) as record:
            if (
                int(record["seed"]) != seed
                or str(record["binding"]) != binding
                or int(record["index"]) != start
            ):
                raise ValueError("Cannot resume after an input or code change")
        return target.name, fingerprint(target)
    if env.dt != 0.02 or env.radius != RADIUS or tuple(actor.widths) != WIDTHS:
        raise ValueError("Changed physics or actor")
    obs = env.reset(seed)
    prefix = np.empty((WARM + 1, 4))
    prefix[0] = env.state()
    original = np.empty((WARM, 2), np.float32)
    for k in range(WARM):
        original[k] = actor.trace(obs).action
        step = env.step(original[k])
        prefix[k + 1] = step.state
        obs = step.obs
    checkpoint = env.snapshot()
    count = HOLD + (0 if phase == "screen" else FREE)
    outputs = [trace_arm(env, actor, obs, stats, count)]

    def branch(**kwargs):
        env.restore(checkpoint)
        return trace_arm(env, actor, obs, stats, count, **kwargs)

    ids = [-1]
    if phase == "pilot":
        for layer in (None, 0, 1):
            sham = branch(identity=layer)
            for x, y in zip(sham, outputs[0], strict=True):
                np.testing.assert_array_equal(x, y)
            outputs.append(sham)
            ids.append(-1)
    elif phase == "screen":
        for i in range(sum(WIDTHS)):
            outputs.append(branch(index=i))
            ids.append(i)
    elif phase == "replicate":
        for k, c in enumerate(candidates):
            i = c["index"]
            held = branch(index=i)
            outputs.append(held)
            ids.append(i)
            for peer in c["peers"]:
                outputs.append(branch(index=peer))
                ids.append(peer)
            for draw in range(DRAWS):
                direction = axis(start, k, draw, WIDTHS[c["layer"]])
                outputs.append(branch(index=i, random=direction, tape=held[2]))
                ids.append(i)
    else:
        raise ValueError("Invalid experiment")
    states, actions, doses, outside, errors = map(np.stack, zip(*outputs, strict=True))
    np.testing.assert_array_equal(states[:, 0], np.broadcast_to(prefix[-1], states[:, 0].shape))
    save_npz(
        target,
        index=start,
        seed=seed,
        binding=binding,
        ids=ids,
        prefix=prefix,
        original=original,
        state=states,
        action=actions,
        dose=doses,
        outside=outside,
        norm_error=errors,
    )
    return target.name, fingerprint(target)
