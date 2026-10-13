"""Explicit Cube v2 reset and lossless simulator snapshots (no model scoring).

Uses MuJoCo's public reset API; never modifies vendored environment code.
"""
import numpy as np

PROPRIO_KEYS = ('effector_pos', 'effector_yaw', 'gripper_contact',
                'gripper_opening', 'gripper_vel', 'joint_pos', 'joint_vel')
STATE_FIELDS = ('qpos', 'qvel', 'ctrl', 'qacc', 'qacc_warmstart', 'act',
                'qfrc_applied', 'xfrc_applied', 'mocap_pos', 'mocap_quat',
                'eq_active', 'userdata')
RESET_RULE = {
    'version': 'cube-replay-v2',
    'base': 'mj_resetData(model,data): model defaults, no inherited integration state',
    'qpos_qvel': 'exact dataset row, float64 without rounding',
    'target': 'unchanged dataset row+25 block position/quaternion after reset',
    'ctrl_act_forces_warmstart': 'zero before mj_forward',
    'qacc': 'derived by mj_forward from the canonical zero-control state',
    'warmstart_after_forward': 'zero',
    'contact_observation': 'mj_rnePostConstraint after mj_forward',
    'time': 0.0,
    'python_previous_state': 'copy canonical qpos/qvel; refresh previous observation',
    'planning_initial_observation': 'unchanged dataset observation (native SWM contract)',
    'precision': 'native full precision; no state cast; raw uint8 RGB lossless',
}


def reset_canonical(env, qpos, qvel, goal_pos, goal_quat, mj=None):
    if mj is None:
        import mujoco as mj
    m, d = env._model, env._data
    qpos, qvel = np.asarray(qpos), np.asarray(qvel)
    if qpos.shape != d.qpos.shape or qvel.shape != d.qvel.shape:
        raise ValueError('Dataset state shape does not match model')
    if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise ValueError('Nonfinite initial state')
    mj.mj_resetData(m, d)
    d.qpos[:] = qpos
    d.qvel[:] = qvel
    for name in ('ctrl', 'act', 'qacc', 'qacc_warmstart', 'qfrc_applied', 'xfrc_applied'):
        getattr(d, name)[:] = 0
    d.time = 0.0
    env.set_target_pos(0, goal_pos, goal_quat)
    mj.mj_forward(m, d)
    d.qacc_warmstart[:] = 0
    mj.mj_rnePostConstraint(m, d)
    env._prev_qpos = d.qpos.copy()
    env._prev_qvel = d.qvel.copy()
    env._prev_ob_info = env.compute_ob_info()
    env._reset_next_step = False
    env.post_step()


def snapshot(env):
    import mujoco
    d, m = env._data, env._model
    info = env.compute_ob_info()
    result = {name: np.asarray(getattr(d, name)).copy() for name in STATE_FIELDS}
    result['time'] = np.asarray(d.time).copy()
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    integration = np.empty(mujoco.mj_stateSize(m, spec), dtype=np.float64)
    mujoco.mj_getState(m, d, integration, spec)
    result['integration_state'] = integration
    result['proprio'] = np.concatenate([np.asarray(info['proprio/'+k]).reshape(-1) for k in PROPRIO_KEYS])
    result['cube_pos'] = np.asarray(info['privileged/block_0_pos']).copy()
    return result


def assert_bitwise_equal(a, b):
    if set(a) != set(b):
        raise AssertionError('Snapshot fields differ')
    for key in a:
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            raise AssertionError('Not bitwise equal: '+key)
