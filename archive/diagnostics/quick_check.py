import yaml

with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

print("="*60)
print("Configuration Check - LR Scheduler Disabled")
print("="*60)
print(f"\nLR Scheduler Enabled: {config['sac']['use_lr_scheduler']}")
print(f"Learning Rate (constant): {config['sac']['actor_lr']:.1e}")
print(f"Toll Range: 0-{config['action']['toll_max']}")
print(f"Demand Elasticity: {config['demand_elasticity']['enable']}")
print(f"DP Noise: {config['federated']['dp_noise_std']}")
print(f"Warmup: {config['training']['warmup_steps']}")
print(f"Max Grad Norm: {config['sac']['max_grad_norm']}")
print(f"Reward Scale: +/-{config['normalization']['reward_scale_max']}")

print("\n" + "="*60)
if not config['sac']['use_lr_scheduler']:
    print("[SUCCESS] Learning rate scheduler is DISABLED")
    print("          Learning rate will stay constant at 3e-4")
    print("\n[BENEFIT] No more sawtooth patterns!")
    print("          Training should be smoother and more stable")
    print("\n[READY] Ready to train with constant learning rate!")
else:
    print("[WARNING] Learning rate scheduler is still ENABLED")
