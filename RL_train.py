# ppo_train.py
import os
import time
import math
import argparse
import numpy as np
import pybullet as p
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

from model import ActorCritic, policy_act, tanh_normal_logprob, compute_gae

# -----------------------
# Utils
# -----------------------
def draw_world_axes(origin=(0,0,0), L=0.3):
    ox, oy, oz = origin
    # X=빨강, Y=초록, Z=파랑 (관례)
    p.addUserDebugLine([ox,oy,oz], [ox+L,oy,oz], [1,0,0], lineWidth=3, lifeTime=0)
    p.addUserDebugLine([ox,oy,oz], [ox,oy+L,oz], [0,1,0], lineWidth=3, lifeTime=0)
    p.addUserDebugLine([ox,oy,oz], [ox,oy,oz+L], [0,0,1], lineWidth=3, lifeTime=0)

def draw_base_frame(robot_id, L=0.25, life=0.1):
    pos, orn = p.getBasePositionAndOrientation(robot_id)
    pos = np.array(pos, dtype=np.float32)
    R = np.array(p.getMatrixFromQuaternion(orn), dtype=np.float32).reshape(3,3)

    ex = R @ np.array([1,0,0], dtype=np.float32)  # body X
    ey = R @ np.array([0,1,0], dtype=np.float32)  # body Y
    ez = R @ np.array([0,0,1], dtype=np.float32)  # body Z

    p.addUserDebugLine(pos.tolist(), (pos + L*ex).tolist(), [1,0,0], 3, lifeTime=life)
    p.addUserDebugLine(pos.tolist(), (pos + L*ey).tolist(), [0,1,0], 3, lifeTime=life)
    p.addUserDebugLine(pos.tolist(), (pos + L*ez).tolist(), [0,0,1], 3, lifeTime=life)

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def make_incline_plane(theta_rad: float):
    """
    -y 방향으로 올라가는 경사면.
    uphill_dir = [0, -cosθ, +sinθ]
    plane normal = [0, +sinθ, +cosθ]
    """
    n = [0.0, math.sin(theta_rad), math.cos(theta_rad)]  # -y로 올라가게
    col = p.createCollisionShape(p.GEOM_PLANE, planeNormal=n)
    body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, basePosition=[0, 0, 0])
    p.changeDynamics(body, -1, lateralFriction=1.0)
    return body

def world_uphill_dir(theta_rad: float):
    v = np.array([0.0, math.sin(theta_rad), math.cos(theta_rad)], dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-8)

def quat_to_euler(q):
    return p.getEulerFromQuaternion(q)

def find_joint_by_name(robot_id, name: str):
    for i in range(p.getNumJoints(robot_id)):
        jname = p.getJointInfo(robot_id, i)[1].decode("utf-8")
        if jname == name:
            return i
    return None

def find_link_index_by_name(robot_id, link_name: str):
    target = link_name.lower()
    for i in range(p.getNumJoints(robot_id)):
        lname = p.getJointInfo(robot_id, i)[12].decode("utf-8").lower()
        if lname == target:
            return i
    return -1


# -----------------------
# Environment (no gymnasium dependency)
# -----------------------
class ClimbEnv:
    """
    action (4):
      [wL, wR, thrust, tail]  (모두 -1..1로 들어옴)
      wL,wR: [-2.4, 2.4] rad/s
      thrust: [0, 0.9] N
      tail: [0, 140] deg (position control)

    observation (8):
      [progress, v_up, pitch, roll, pitch_rate, tail_angle, wL_meas, wR_meas]
    """

    def __init__(self, urdf_path, gui=False, incline_deg=0.0,
                 dt=1/240, frame_skip=4):
        self.urdf_path = urdf_path
        self.gui = gui

        self.dt = dt
        self.frame_skip = frame_skip

        self.theta = math.radians(incline_deg)
        self.up_dir = world_uphill_dir(self.theta)
        self.v_target = -0.2
        self.max_steps = 2000
        self.step_count = 0

        # action limits
        self.max_w = 2.4
        self.max_thrust = 5
        self.tail_min = math.radians(0.0)
        self.tail_max = math.radians(140.0)

        # motor limits
        self.wheel_torque = 1.5
        self.tail_torque = 2.0

        # bullet ids
        self.cid = None
        self.robot = None
        self.plane = None

        # joint indices
        self.j_wL = None
        self.j_wR = None
        self.j_tail = None
        self.link_prop = -1

        # thrust axis in propeller link frame (가정: +Z)
        self.prop_local_axis = np.array([0, 0, 1], dtype=np.float32)

    # --- action mapping: [-1,1] -> real command ---
    def action_to_command(self, a):
        a = np.asarray(a, dtype=np.float32)

        wL = float(clamp(a[0], -1, 1) * self.max_w)
        wR = float(clamp(a[1], -1, 1) * self.max_w)

        # thrust: [-1,1] -> [0,1] -> [0,max]
        thrust = float((clamp(a[2], -1, 1) * 0.5 + 0.5) * self.max_thrust)

        # tail: [-1,1] -> [0,1] -> [min,max]
        tail = float((clamp(a[3], -1, 1) * 0.5 + 0.5) * (self.tail_max - self.tail_min) + self.tail_min)

        return wL, wR, thrust, tail

    def _connect(self):
        if self.cid is not None:
            return
        self.cid = p.connect(p.GUI if self.gui else p.DIRECT)
        p.setTimeStep(self.dt)
        p.setGravity(0, 0, -9.81)

        if self.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            if hasattr(p, "COV_ENABLE_KEYBOARD_SHORTCUTS"):
                p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)

    def _find_indices(self):
        # 네 URDF 기준(지금 teleop에서 쓰던 것)
        self.j_wL = find_joint_by_name(self.robot, "Revolute 8")
        self.j_wR = find_joint_by_name(self.robot, "Revolute 7")
        self.j_tail = find_joint_by_name(self.robot, "Revolute 9")
        self.link_prop = find_link_index_by_name(self.robot, "propeller_v1_1")
        if self.link_prop == -1:
            print("WARN: propeller_v1_1 링크 못 찾음. thrust는 base(-1)에 걸도록 바꿔도 됨.")

    def reset(self):
        self._connect()
        p.resetSimulation()
        p.setTimeStep(self.dt)
        p.setGravity(0, 0, -9.81)

        # incline plane
        make_incline_plane(self.theta)

        # load URDF (mesh 찾게 URDF 폴더를 additional path로)
        urdf_abspath = os.path.abspath(self.urdf_path)
        urdf_dir = os.path.dirname(urdf_abspath)
        p.setAdditionalSearchPath(urdf_dir)

        start_pos = [0.0, 0.0, 0.15]
        start_orn = p.getQuaternionFromEuler([-self.theta, 0.0, 0.0])
        self.robot = p.loadURDF(
            urdf_abspath, start_pos, start_orn,
            useFixedBase=False,
            flags=p.URDF_USE_INERTIA_FROM_FILE
        )
        draw_world_axes(origin=(0,0,0), L=0.5)
        self._find_indices()

        # init motors
        p.setJointMotorControl2(self.robot, self.j_wL, p.VELOCITY_CONTROL, targetVelocity=0, force=0)
        p.setJointMotorControl2(self.robot, self.j_wR, p.VELOCITY_CONTROL, targetVelocity=0, force=0)
        p.setJointMotorControl2(self.robot, self.j_tail, p.POSITION_CONTROL, targetPosition=self.tail_min, force=self.tail_torque)

        self.step_count = 0
        return self._get_obs(0)

    # --- output state(관측) 뽑는 부분 ---
    def _get_obs(self, thrust):
        pos, orn = p.getBasePositionAndOrientation(self.robot)
        linv, angv = p.getBaseVelocity(self.robot)

        R = np.array(p.getMatrixFromQuaternion(orn)).reshape(3,3)  # body->world
        v_world = np.array(linv)
        w_world = np.array(angv)

        v_body = R.T @ v_world   # world->body
        w_body = R.T @ w_world

        roll, pitch, _ = quat_to_euler(orn)
        pos = np.array(pos, dtype=np.float32)
        linv = np.array(linv, dtype=np.float32)
        angv = np.array(angv, dtype=np.float32)

        v_up = float(linv @ self.up_dir)
        vy_body = v_body[1]
        tail_angle = p.getJointState(self.robot, self.j_tail)[0]
        wL_meas = p.getJointState(self.robot, self.j_wL)[1]
        wR_meas = p.getJointState(self.robot, self.j_wR)[1]

        obs = np.array([vy_body, pitch, roll, tail_angle, wL_meas, wR_meas, thrust], dtype=np.float32)
        return obs

    # --- input state(=action) 넣는 부분 ---
    def step(self, action):
        self.step_count += 1
        wL, wR, thrust, tail = self.action_to_command(action)

        for _ in range(self.frame_skip):
            # wheels
            p.setJointMotorControl2(self.robot, self.j_wL, p.VELOCITY_CONTROL,
                                    targetVelocity=wL, force=self.wheel_torque)
            p.setJointMotorControl2(self.robot, self.j_wR, p.VELOCITY_CONTROL,
                                    targetVelocity=wR, force=self.wheel_torque)
            # tail
            p.setJointMotorControl2(self.robot, self.j_tail, p.POSITION_CONTROL,
                                    targetPosition=tail, force=self.tail_torque)

            # thrust on propeller link frame (joint 필요 없음)
            link = self.link_prop
            force_link = (thrust * self.prop_local_axis).tolist()
            p.applyExternalForce(self.robot, link, forceObj=force_link, posObj=[0, 0, 0], flags=p.LINK_FRAME)

            # thrust visualized
            if link != -1:
                ls = p.getLinkState(self.robot, link, computeForwardKinematics=True)
                pos = np.array(ls[4], dtype=np.float32)   # linkWorldPosition
                orn = ls[5]                               # linkWorldOrientation

                R = np.array(p.getMatrixFromQuaternion(orn), dtype=np.float32).reshape(3, 3)

                # 프로펠러 노멀(가정): 로컬 +Z
                local_axis = np.array([0, 0, 1], dtype=np.float32)
                axis_world = R @ local_axis

                # 0.1초 유지, 매 프레임 갱신되므로 계속 보임
                p.addUserDebugLine(
                    lineFromXYZ=pos.tolist(),
                    lineToXYZ=(pos + 0.1 * axis_world * thrust).tolist(),
                    lineColorRGB=[1, 0, 0],
                    lineWidth=3,
                    lifeTime=0.1
                )
            # robot frame
            draw_base_frame(self.robot, L=0.25, life=0.1)
            
            p.stepSimulation()
            if self.gui:
                time.sleep(self.dt)

        obs = self._get_obs(thrust)

        # reward (속도 추종 + 진행 + 넘어짐 패널티)
        vy_body, pitch, roll, tail_angle, wL_meas, wR_meas, thrust = obs
        speed_err = abs(vy_body - self.v_target)

        r_speed = 1.0 - (speed_err / abs(self.v_target + 1e-6))
        r_speed = float(np.clip(r_speed, -2.0, 1.0))

        r_upright = -0.2 * (abs(roll+self.theta) + abs(pitch))

       
        r_progress = abs(1 * vy_body)  # 속도 조금 보상
        r_effort = -0.01 * (abs(wL) + abs(wR)) - 0.05 * thrust  # 노력 패널티(가볍게)
        reward =  1 * r_speed + r_upright + r_progress #+ r_effort

        # termination
        pos, orn = p.getBasePositionAndOrientation(self.robot)
        roll2, pitch2, _ = quat_to_euler(orn)
        done = False

        if abs(roll2) > 1.0 or abs(pitch2) > 1.4:
            done = True
            reward -= 2.0
        # if pos[2] < 0.05:
        #     done = True
        #     reward -= 2.0
        # if progress > 1.0:
        #     done = True
        #     reward += 2.0
        if pos[1] < -0.4:
            done = True
            reward += 10

        trunc = (self.step_count >= self.max_steps)

        info = {
            "r_speed": float(r_speed),
            "r_upright": float(r_upright),
            "r_progress": float(r_progress),
            "r_effort": float(r_effort),
            "vy_body": float(vy_body),
            "speed_err": float(speed_err),
            "thrust": float(thrust),
        }

        return obs, reward, done, trunc, info

    def close(self):
        if self.cid is not None:
            p.disconnect(self.cid)
            self.cid = None


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = ClimbEnv(args.urdf, gui=args.gui, incline_deg=args.incline_deg)
    obs = env.reset()
    obs_dim = obs.shape[0]
    act_dim = 4

    model = ActorCritic(obs_dim, act_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=3e-4)
    
    run_name = f"ppo_climb_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_dir = os.path.join(args.logdir, run_name)
    writer = SummaryWriter(log_dir=log_dir)

    # ✅ 복붙용 tensorboard 커맨드 출력
    tb_cmd = f'tensorboard --logdir "{log_dir}" --reload_interval 2 --port 6006'
    print("\n[TensorBoard] 새 터미널에서 아래 명령어 실행:")
    print(tb_cmd)
    print("그 다음 브라우저에서: http://localhost:6006\n")

    # 하이퍼파라미터 기록(텍스트)
    writer.add_text("hparams",
                    f"urdf={args.urdf}\n"
                    f"iters={args.iters}\n"
                    f"incline_deg={args.incline_deg}\n"
                    f"gui={args.gui}\n")
    print("TensorBoard logdir:", log_dir)

    n_steps = 2048
    update_epochs = 6
    minibatch = 256

    gamma = 0.99
    lam = 0.95
    clip_eps = 0.2
    vf_coef = 0.5
    ent_coef = 0.0
    max_grad_norm = 0.5

    # ---- iteration stats accumulators (rollout 동안 누적) ----
    sum_reward = 0.0
    sum_r_speed = 0.0
    sum_r_upright = 0.0
    sum_r_progress = 0.0
    sum_r_effort = 0.0
    sum_speed_err = 0.0
    sum_vy = 0.0
    sum_thrust = 0.0
    sum_a = np.zeros(4, dtype=np.float32)
    done_count = 0

    for it in range(1, args.iters + 1):
        obs_buf = np.zeros((n_steps, obs_dim), np.float32)
        act_buf = np.zeros((n_steps, act_dim), np.float32)
        logp_buf = np.zeros((n_steps,), np.float32)
        rew_buf = np.zeros((n_steps,), np.float32)
        done_buf = np.zeros((n_steps,), np.float32)
        val_buf = np.zeros((n_steps,), np.float32)

        rollout_return = 0.0

        for t in range(n_steps):
            obs_buf[t] = obs

            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            a_t, logp_t, v_t = policy_act(model, obs_t, deterministic=False)
            a = a_t.squeeze(0).cpu().numpy()

            next_obs, rew, done, trunc, info = env.step(a)

            act_buf[t] = a
            logp_buf[t] = float(logp_t.item())
            rew_buf[t] = float(rew)
            done_buf[t] = float(done or trunc)
            val_buf[t] = float(v_t.item())
            
            obs = next_obs
            rollout_return += rew

            sum_reward += float(rew)
            sum_r_speed += info.get("r_speed", 0.0)
            sum_r_upright += info.get("r_upright", 0.0)
            sum_r_progress += info.get("r_progress", 0.0)
            sum_r_effort += info.get("r_effort", 0.0)

            sum_speed_err += info.get("speed_err", 0.0)
            sum_vy += info.get("vy_body", 0.0)
            sum_thrust += info.get("thrust", 0.0)

            sum_a += a.astype(np.float32)

            if done or trunc:
                done_count += 1
                obs = env.reset()

        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            _, _, last_v = model(obs_t)
            last_v = float(last_v.item())

        adv, ret = compute_gae(rew_buf, done_buf, val_buf, last_v, gamma=gamma, lam=lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.tensor(obs_buf, dtype=torch.float32, device=device)
        act_t = torch.tensor(act_buf, dtype=torch.float32, device=device)
        old_logp_t = torch.tensor(logp_buf, dtype=torch.float32, device=device)
        adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
        ret_t = torch.tensor(ret, dtype=torch.float32, device=device)


        pi_losses = []
        v_losses = []
        ents = []
        kls = []

        idxs = np.arange(n_steps)
        for _ in range(update_epochs):
            np.random.shuffle(idxs)
            for start in range(0, n_steps, minibatch):
                mb = idxs[start:start + minibatch]

                mu, std, v = model(obs_t[mb])
                logp = tanh_normal_logprob(mu, std, act_t[mb])

                ratio = torch.exp(logp - old_logp_t[mb])
                surr1 = ratio * adv_t[mb]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[mb]
                pi_loss = -(torch.min(surr1, surr2)).mean()

                v_loss = ((v - ret_t[mb]) ** 2).mean()

                ent = torch.distributions.Normal(mu, std).entropy().sum(-1).mean()
                loss = pi_loss + vf_coef * v_loss - ent_coef * ent

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                opt.step()

                # 미니배치마다 값 기록
                with torch.no_grad():
                    approx_kl = (old_logp_t[mb] - logp).mean().item()
                kls.append(approx_kl)
                pi_losses.append(pi_loss.item())
                v_losses.append(v_loss.item())
                ents.append(ent.item())

        # 4) 업데이트 끝난 뒤 평균을 TensorBoard에 기록
        den = float(n_steps)

        writer.add_scalar("train/reward_mean", sum_reward / den, it)

        writer.add_scalar("train/r_speed_mean", sum_r_speed / den, it)
        writer.add_scalar("train/r_upright_mean", sum_r_upright / den, it)
        writer.add_scalar("train/r_progress_mean", sum_r_progress / den, it)
        writer.add_scalar("train/r_effort_mean", sum_r_effort / den, it)

        writer.add_scalar("train/speed_err_mean", sum_speed_err / den, it)
        writer.add_scalar("train/vy_body_mean", sum_vy / den, it)
        writer.add_scalar("train/thrust_mean", sum_thrust / den, it)

        writer.add_scalar("train/episodes_finished_in_rollout", done_count, it)


        if it % 2 == 0:
            print(f"[it={it:4d}] rollout_return_sum≈{rollout_return:.1f}")

            os.makedirs(args.ckpt_dir, exist_ok=True)

            base, ext = os.path.splitext(os.path.basename(args.out))  # ppo_climb, .pt
            ckpt_path = os.path.join(args.ckpt_dir, f"{base}_it{it:04d}{ext}")
            torch.save(model.state_dict(), ckpt_path)


    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", type=str, default=r"./URDF/assm_0102.urdf")
    ap.add_argument("--out", type=str, default="ppo_climb.pt")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--gui", action="store_true", help="GUI로 돌리면 매우 느림(검증용)")
    ap.add_argument("--incline-deg", dest="incline_deg", type=float, default=0.0)
    ap.add_argument("--logdir", type=str, default="runs")
    ap.add_argument("--ckpt-dir", type=str, default="checkpoints")
    args = ap.parse_args()

    train(args)

if __name__ == "__main__":
    main()
