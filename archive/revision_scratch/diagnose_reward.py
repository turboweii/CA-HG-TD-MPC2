"""
Diagnostic: verify reward decomposition correctness.
Check: r_alpha + r_beta == social_reward (env)?
Also compare with original IndependentSACTrainer decomposition.
"""
import numpy as np
import yaml
from src.environment.coupled_env import CoupledEnvironment


def load_config(path='config/config.yaml'):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def decompose_dual(info, carbon_price, e_bar, n_c):
    """My DualPriceTrainer decomposition"""
    rc = info.get('reward_components', {})
    carbon_energy_cost = rc.get('carbon_emission_energy', 0.0) * carbon_price
    carbon_gv_cost = rc.get('carbon_emission_gv', 0.0) * carbon_price

    r_alpha = (rc.get('total_revenue', 0.0)
               - rc.get('total_gen_cost', 0.0)
               - carbon_energy_cost
               - rc.get('voltage_violation', 0.0))
    r_beta = -(rc.get('congestion_cost', 0.0)) - carbon_gv_cost
    return r_alpha, r_beta


def decompose_original(info):
    """Original IndependentSACTrainer decomposition"""
    rc = info.get('reward_components', {})
    pdn_reward = (
        rc.get('charging_revenue', 0)
        - rc.get('local_gen_cost', 0)
        - rc.get('grid_purchase_cost', 0)
        - rc.get('carbon_cost', 0) * 0.5
        - rc.get('voltage_violation', 0)
    )
    tn_reward = -rc.get('congestion_cost', 0)
    return pdn_reward, tn_reward


def main():
    config = load_config()
    env = CoupledEnvironment('data', config)
    carbon_price = config.get('reward', {}).get('carbon_price', 5.0)
    e_bar = config.get('reward', {}).get('e_bar', 0.05)
    n_c = env.get_pdn_action_dim()

    pdn_obs, tn_obs = env.reset()
    errors_dual = []
    errors_orig = []

    for step in range(96):
        pdn_action = np.random.uniform(-1, 1, env.get_pdn_action_dim()).astype(np.float32)
        tn_action = np.random.uniform(-1, 1, env.get_tn_action_dim()).astype(np.float32)
        next_pdn, next_tn, social_reward, done, info = env.step(pdn_action, tn_action)

        ra_dual, rb_dual = decompose_dual(info, carbon_price, e_bar, n_c)
        ra_orig, rb_orig = decompose_original(info)

        err_dual = abs(ra_dual + rb_dual - social_reward)
        err_orig = abs(ra_orig + rb_orig - social_reward)
        errors_dual.append(err_dual)
        errors_orig.append(err_orig)

        if step < 5 or step == 95:
            print(f"Step {step:3d}: social_r={social_reward:9.4f}")
            print(f"  [DualPrice]   r_a={ra_dual:9.4f}  r_b={rb_dual:9.4f}  "
                  f"sum={ra_dual+rb_dual:9.4f}  err={err_dual:.2e}")
            print(f"  [OrigIndep]   r_a={ra_orig:9.4f}  r_b={rb_orig:9.4f}  "
                  f"sum={ra_orig+rb_orig:9.4f}  err={err_orig:.2e}")

            rc = info['reward_components']
            print(f"    RC: total_rev={rc['total_revenue']:.4f} "
                  f"total_gen_cost={rc['total_gen_cost']:.4f} "
                  f"cong={rc['congestion_cost']:.4f} "
                  f"carbon_cost={rc['carbon_cost']:.4f} "
                  f"ce_energy={rc['carbon_emission_energy']:.6f} "
                  f"ce_gv={rc['carbon_emission_gv']:.6f} "
                  f"viol={rc['voltage_violation']:.4f}")

        if done:
            break

    print(f"\nSummary over {len(errors_dual)} steps:")
    print(f"  DualPrice decomp:  max_err={max(errors_dual):.2e}  mean_err={np.mean(errors_dual):.2e}")
    print(f"  Original  decomp:  max_err={max(errors_orig):.2e}  mean_err={np.mean(errors_orig):.2e}")

    if max(errors_dual) < 1e-6:
        print("  >> DualPrice decomposition is EXACT (r_alpha+r_beta == social_reward)")
    else:
        print("  >> DualPrice decomposition has ERRORS!")

    if max(errors_orig) < 1e-6:
        print("  >> Original decomposition is EXACT")
    else:
        print(f"  >> Original decomposition DIFFERS from social_reward by up to {max(errors_orig):.4f}")
        print(f"     (due to carbon_cost * 0.5 in PDN, no carbon for TN)")


if __name__ == '__main__':
    main()
