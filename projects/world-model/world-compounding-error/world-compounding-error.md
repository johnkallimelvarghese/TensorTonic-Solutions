## Why errors compound

A one-step error of size epsilon moves the imagined state slightly off the real one. The next step starts from that wrong state, adds its own error, and may also stretch the old one, so errors grow with every imagined step, often faster than linearly. Janner et al. (2019) show this compounding is why long imagined rollouts can mislead learning, and their method, MBPO, keeps model rollouts short and branches them from real states.

## One-step error is not enough

A model can look excellent on one-step predictions and still drift badly over twenty steps. When a model will be used for planning, measure the error at the horizon you plan with.