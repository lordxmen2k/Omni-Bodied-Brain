"""Probe real Open X-Embodiment loader."""
from omnibrain.data.open_x_embodiment import OpenXEmbodimentDataset

ds = OpenXEmbodimentDataset(body='franka', max_episodes=2)
print(f'Available: {ds._available}')
print(f'Iterating...')
samples = []
try:
    for i, s in enumerate(ds):
        samples.append(s)
        if i >= 5:
            break
except Exception as e:
    print(f'Iteration error: {type(e).__name__}: {str(e)[:200]}')
print(f'\nGot {len(samples)} samples')
for i, s in enumerate(samples):
    print(f'Sample {i}: img={s.image.shape}, instr="{s.instruction[:60]}", '
          f'sg={s.sub_goal.primitive.value}/{s.sub_goal.target_type.value}')