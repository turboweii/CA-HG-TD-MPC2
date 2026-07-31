"""Smoke test: private embedding shape/privacy invariants + short Q diagnosis path."""
import sys
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.models.embedding import PrivateFederatedValueNetwork, FederatedValueNetwork
from src.training.embedding_trainer import EmbeddingSACTrainer
from src.training.sac_trainer_new import SACTrainerNew


def main():
    with open('config/config_coupling_vfl_stable.yaml', 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['training']['warmup_steps'] = 50
    cfg['training']['batch_size'] = 64
    cfg['sac']['embedding_dim'] = 8
    cfg['federated_embedding']['use_dp'] = False
    cfg['federated_new']['mixing_type'] = 'mlp'
    cfg['federated_new']['use_dp'] = False

    env = CoupledEnvironment('data', cfg)

    # 1) Private fusion must NOT accept raw obs/act in forward signature of fusion head
    net = PrivateFederatedValueNetwork(
        env.get_pdn_observation_dim(), env.get_tn_observation_dim(),
        env.get_pdn_action_dim(), env.get_tn_action_dim(),
        embedding_dim=8,
    )
    b = 4
    po = torch.randn(b, env.get_pdn_observation_dim())
    to = torch.randn(b, env.get_tn_observation_dim())
    pa = torch.randn(b, env.get_pdn_action_dim())
    ta = torch.randn(b, env.get_tn_action_dim())
    pe, te = net.get_embeddings(po, to, pa, ta)
    assert pe.shape == (b, 8) and te.shape == (b, 8)
    q1, q2 = net.fusion_q1(pe, te), net.fusion_q2(pe, te)
    assert q1.shape == (b, 1) and q2.shape == (b, 1)
    # Inspect fusion input dim = 2*embedding_dim only
    first = net.fusion_q1.net[0]
    assert first.in_features == 16, first.in_features
    print('OK private fusion input_dim =', first.in_features)

    # Legacy fusion still exists and uses full state (documented contrast)
    legacy = FederatedValueNetwork(
        env.get_pdn_observation_dim(), env.get_tn_observation_dim(),
        env.get_pdn_action_dim(), env.get_tn_action_dim(),
        embedding_dim=8,
    )
    leg_in = legacy.fusion_q1.net[0].in_features
    assert leg_in > 16, leg_in
    print('OK legacy fusion input_dim =', leg_in, '(> private)')

    # 2) Short embedding trainer train + checkpoint
    trainer = EmbeddingSACTrainer(env, cfg, device='cpu', log_dir='experiments/smoke_emb')
    trainer.train(num_episodes=2, eval_interval=10, save_interval=999, verbose=False)
    trainer.save_checkpoint('experiments/smoke_emb/final_checkpoint.pt')
    diag = trainer.collect_q_diagnosis(n_batches=2)
    assert 'embedding_dim' in diag
    print('OK embedding trainer diag', diag)

    # 3) Short Q-VFL + diagnosis
    q_trainer = SACTrainerNew(env, cfg, device='cpu', log_dir='experiments/smoke_q')
    q_trainer.train(num_episodes=2, eval_interval=10, save_interval=999, verbose=False)
    q_diag = q_trainer.collect_q_diagnosis(n_batches=3)
    assert 'pearson_q_pdn_q_tn' in q_diag
    print('OK q diagnosis keys', sorted(q_diag.keys())[:8], '...')
    print('SMOKE_OK')


if __name__ == '__main__':
    main()
