# play_trained_policy.py
import os
import time
import argparse
import numpy as np
import torch
import pybullet as p

# ✅ 너가 학습 돌린 파일명으로 맞춰줘
import RL_train  # RL_train.py 안에 ClimbEnv, ActorCritic가 있어야 함


def draw_base_frame(robot_id, L=0.25, life=0.1):
    """로봇 베이스 좌표축 표시(RGB = XYZ)"""
    pos, orn = p.getBasePositionAndOrientation(robot_id)
    pos = np.array(pos, dtype=np.float32)
    R = np.array(p.getMatrixFromQuaternion(orn), dtype=np.float32).reshape(3, 3)

    ex = R @ np.array([1, 0, 0], dtype=np.float32)
    ey = R @ np.array([0, 1, 0], dtype=np.float32)
    ez = R @ np.array([0, 0, 1], dtype=np.float32)

    p.addUserDebugLine(pos.tolist(), (pos + L * ex).tolist(), [1, 0, 0], 3, lifeTime=life)
    p.addUserDebugLine(pos.tolist(), (pos + L * ey).tolist(), [0, 1, 0], 3, lifeTime=life)
    p.addUserDebugLine(pos.tolist(), (pos + L * ez).tolist(), [0, 0, 1], 3, lifeTime=life)


@torch.no_grad()
def act_deterministic(model, obs, device):
    """deterministic action: tanh(mu)"""
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    mu, std, v = model(obs_t)
    a = torch.tanh(mu).squeeze(0).cpu().numpy()
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", type=str, default=r"./URDF/assm_0102.urdf")
    ap.add_argument("--model", type=str, default="ppo_climb.pt")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--incline-deg", dest="incline_deg", type=float, default=15.0)
    ap.add_argument("--sleep", type=float, default=0.0, help="추가 슬로우모션(초). 0이면 env dt만큼만")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--no-frame", action="store_true", help="로봇 축(orientation) 표시 끄기")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ✅ 학습 때와 동일한 Env 생성 (gui=True로!)
    env = RL_train.ClimbEnv(args.urdf, gui=True, incline_deg=args.incline_deg)

    obs = env.reset()
    obs_dim = obs.shape[0]
    act_dim = 4

    # ✅ 학습 때와 동일한 네트워크 구조로 로드
    model = RL_train.ActorCritic(obs_dim, act_dim).to(device)
    sd = torch.load(args.model, map_location=device)
    model.load_state_dict(sd)
    model.eval()

    print("Loaded model:", args.model)
    print("Episodes:", args.episodes, " Incline(deg):", args.incline_deg)
    print("Controls: X 키로 종료(teleop과 동일하게 쓰고 싶으면 RL_train.py에서 처리)")

    # 카메라 조금 보기 좋게
    try:
        p.resetDebugVisualizerCamera(
            cameraDistance=1.2,
            cameraYaw=50,
            cameraPitch=-20,
            cameraTargetPosition=[0, 0, 0.2]
        )
    except Exception:
        pass

    for ep in range(1, args.episodes + 1):
        obs = env.reset()
        ep_ret = 0.0

        for t in range(args.max_steps):
            # 종료키: x (PyBullet window 포커스 필요)
            keys = p.getKeyboardEvents()
            if ord('x') in keys and (keys[ord('x')] & p.KEY_WAS_TRIGGERED):
                env.close()
                return

            a = act_deterministic(model, obs, device)

            # env.step이 4개 반환인지 5개(info 포함) 반환인지에 따라 처리
            out = env.step(a)
            if len(out) == 4:
                obs, rew, done, trunc = out
                info = {}
            else:
                obs, rew, done, trunc, info = out

            ep_ret += float(rew)

            if not args.no_frame and env.robot is not None:
                draw_base_frame(env.robot, L=0.25, life=0.1)

            if args.sleep > 0:
                time.sleep(args.sleep)

            if done or trunc:
                break

        print(f"[EP {ep}] return={ep_ret:.2f}  steps={t+1}")

    env.close()
    print("Done.")


if __name__ == "__main__":
    main()
