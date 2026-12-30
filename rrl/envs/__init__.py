from rrl.envs.block_insert import BlockInsertEnv
from rrl.envs.wrappers import ControlNoise, Residual


def make_env(rot_noise=0.0, noise_mu=0.0, noise_sigma=0.0, residual=False, cfg=None, residual_scale=1.0,
             **env_overrides):
    """Block-insertion env with the paper's two kinds of variation.

    Wrapper order: Residual( ControlNoise( BlockInsertEnv ) ), so the control noise acts on the
    executed command pi_H + pi_theta, as in eq. (8).
    """
    env = BlockInsertEnv(cfg=cfg, rot_noise=rot_noise, **env_overrides)
    if noise_mu or noise_sigma:
        env = ControlNoise(env, mu=noise_mu, sigma=noise_sigma)
    if residual:
        from rrl.controllers import HandEngineeredController
        env = Residual(env, HandEngineeredController(cfg=cfg), scale=residual_scale)
    return env
