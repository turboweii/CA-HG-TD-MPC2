"""Diagnose: what config does each trainer ACTUALLY read?"""
import yaml


def load_config(path='config/config.yaml'):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def apply_stage0_overrides(config, episodes=300, warmup=1920, batch=256, grad_steps=1):
    """Same overrides as run_stage0.py"""
    config.setdefault('training', {})
    config['training']['episodes'] = episodes
    config['training']['total_episodes'] = episodes
    config['training']['warmup_steps'] = warmup
    config['training']['batch_size'] = batch
    config['training']['gradient_steps_per_env_step'] = grad_steps
    config['training']['gradient_steps'] = grad_steps
    config['training']['eval_interval'] = 25
    return config


def show_dual_price_config(config):
    training = config.get('training', {})
    sac = config.get('sac', {})
    norm = config.get('normalization', {})
    print("--- DualPriceTrainer reads ---")
    print(f"  episodes:       {training.get('episodes', 400)}")
    print(f"  episode_length: {training.get('episode_length', 96)}")
    print(f"  batch_size:     {training.get('batch_size', 256)}")
    bfs = training.get('buffer_size', training.get('replay_buffer_size', 1000000))
    print(f"  buffer_size:    {bfs}  (key='buffer_size' -> 'replay_buffer_size')")
    print(f"  warmup_steps:   {training.get('warmup_steps', 4800)}")
    gs = training.get('gradient_steps', training.get('gradient_steps_per_env_step', 1))
    print(f"  gradient_steps: {gs}")
    print(f"  actor_lr:       {sac.get('actor_lr', 3e-4)}")
    print(f"  critic_lr:      {sac.get('critic_lr', 3e-4)}")
    print(f"  gamma:          {sac.get('gamma', 0.99)}")
    print(f"  tau:            {sac.get('tau', 0.005)}")
    print(f"  hidden_dims:    {sac.get('hidden_dims', [256,256])}")
    pd = sac.get('policy_delay', 2) if sac.get('use_policy_delay', True) else 1
    print(f"  policy_delay:   {pd}")
    print(f"  reward_scale:   [{norm.get('reward_scale_min', -12.5)}, {norm.get('reward_scale_max', 12.5)}]")
    print(f"  grad_clip:      {sac.get('use_gradient_clipping', True)} norm={sac.get('max_grad_norm', 5.0)}")


def show_ctde_config(config):
    training = config.get('training', {})
    sac = config.get('sac', {})
    norm = config.get('normalization', {})
    print("--- CTDESACTrainer reads ---")
    print(f"  episodes:       {training.get('episodes', 1500)}")
    print(f"  episode_length: {training.get('episode_length', 96)}")
    print(f"  batch_size:     {training.get('batch_size', 64)}")
    print(f"  buffer_size:    {training.get('buffer_size', 100000)}  (key='buffer_size' ONLY, default 100000)")
    print(f"  warmup_steps:   {training.get('warmup_steps', 10000)}")
    print(f"  gradient_steps: {training.get('gradient_steps', 2)}")
    print(f"  actor_lr:       {sac.get('actor_lr', 3e-4)}")
    print(f"  critic_lr:      {sac.get('critic_lr', 3e-4)}")
    print(f"  gamma:          {sac.get('gamma', 0.99)}")
    print(f"  tau:            {sac.get('tau', 0.005)}")
    print(f"  hidden_dims:    {sac.get('hidden_dims', [256,256])}")
    print(f"  target_entropy: {sac.get('target_entropy', 2)}  (NOTE: CTDE uses fixed value from config)")
    print(f"  policy_delay:   N/A  (CTDE updates actor every critic step)")
    print(f"  reward_scale:   [{norm.get('reward_scale_min', -1.0)}, {norm.get('reward_scale_max', 1.0)}]")
    print(f"  grad_clip:      {sac.get('use_gradient_clipping', True)} norm={sac.get('max_grad_norm', 10.0)}")


def main():
    config = load_config()
    print("=== BEFORE stage0 overrides (raw config.yaml) ===")
    print(f"  training.buffer_size key exists: {'buffer_size' in config.get('training', {})}")
    print(f"  training.replay_buffer_size: {config.get('training', {}).get('replay_buffer_size', 'N/A')}")
    print(f"  training.gradient_steps key: {'gradient_steps' in config.get('training', {})}")
    print(f"  training.gradient_steps_per_env_step: {config.get('training', {}).get('gradient_steps_per_env_step', 'N/A')}")
    print()

    config = apply_stage0_overrides(config)
    print("=== AFTER stage0 overrides ===")
    print(f"  training.gradient_steps: {config['training'].get('gradient_steps', 'N/A')}")
    print(f"  training.buffer_size key: {'buffer_size' in config['training']}")
    print()

    show_dual_price_config(config)
    print()
    show_ctde_config(config)

    print("\n=== KEY DIFFERENCES ===")
    print("1. buffer_size: DualPrice reads replay_buffer_size(1M), CTDE defaults to 100k")
    print("   -> At 300ep*96step=28800 steps, both are >28800, so NO practical difference")
    print("2. reward_scale: DualPrice [-12.5, 12.5], CTDE [-12.5, 12.5]  (from normalization config)")
    print("   NOTE: CTDE default fallback is [-1.0, 1.0] but config overrides it")
    print("3. target_entropy: DualPrice = -action_dim (per agent), CTDE = -2 (from config, joint)")
    print("4. policy_delay: DualPrice uses TD3-delay=2, CTDE updates every step (no delay)")
    print("5. grad_clip norm: DualPrice=5.0, CTDE=5.0 (from config sac.max_grad_norm=5.0)")
    print("   BUT CTDE _load_config defaults to 10.0 if missing, DualPrice defaults to 5.0")


if __name__ == '__main__':
    main()
