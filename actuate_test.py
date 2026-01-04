# teleop_pybullet.py
import os
import time
import math
import numpy as np
import pybullet as p
import pybullet_data


# ====== 설정 ======
URDF_PATH = r"./URDF/assm_0102.urdf"  # 네 경로로 수정 (패치한 urdf 권장)
USE_INCLINE = True
INCLINE_DEG = 15.0

MAX_WHEEL_OMEGA = 2.4   # rad/s
MAX_THRUST = 5        # N
TAIL_MIN_DEG = 0.0
TAIL_MAX_DEG = 140.0

WHEEL_TORQUE = 1.5
TAIL_TORQUE = 2.0

DT = 1.0 / 240.0
FRAME_SKIP = 1

# 키로 값 변화량
DW = 0.15               # wheel omega step (rad/s)
DT_THRUST = 0.03        # thrust step (N)
DTAIL_DEG = 2.0         # tail step (deg)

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


def find_link_index_by_name(robot_id, target_link_name: str):
    target = target_link_name.lower()
    for i in range(p.getNumJoints(robot_id)):
        link_name = p.getJointInfo(robot_id, i)[12].decode("utf-8").lower()
        if link_name == target:
            return i
    raise RuntimeError(f"link '{target_link_name}' not found")

def find_joints_links(robot_id):
    """
    assm_0102.urdf 기준 기본 매핑:
      Revolute 8: left_wheel
      Revolute 7: right_wheel
      Revolute 9: guide(꼬리)
      propeller link: 이름에 'propeller' 포함
    이름이 다르면 아래 출력 보고 바꿔도 됨.
    """
    nJ = p.getNumJoints(robot_id)
    print("\n[Joint list]")
    j_wL = j_wR = j_tail = None
    link_prop = -1

    for i in range(nJ):
        info = p.getJointInfo(robot_id, i)
        jname = info[1].decode("utf-8")
        lname = info[12].decode("utf-8")
        jtype = info[2]
        print(f"  idx={i:2d}  joint='{jname}'  childLink='{lname}'  type={jtype}")

        lname_l = lname.lower()
        if link_prop == -1 and "propeller" in lname_l:
            link_prop = i

        if jname == "Revolute 8":
            j_wL = i
        elif jname == "Revolute 7":
            j_wR = i
        elif jname == "Revolute 9":
            j_tail = i

    if j_wL is None or j_wR is None or j_tail is None:
        raise RuntimeError("wheel/tail joint 인덱스를 못 찾았어. 위 joint list 보고 매핑을 수정해줘.")

    print(f"\n[Found] j_wL={j_wL}, j_wR={j_wR}, j_tail={j_tail}, link_prop={link_prop}\n")
    return j_wL, j_wR, j_tail, link_prop


def main():
    # GUI 연결
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setTimeStep(DT)
    p.setGravity(0, 0, -9.81)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)

    if hasattr(p, "COV_ENABLE_KEYBOARD_SHORTCUTS"):
        p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)

    # 경사면
    if USE_INCLINE:
        theta = math.radians(INCLINE_DEG)
        make_incline_plane(theta)
    else:
        p.loadURDF("plane.urdf")

    # URDF 로드 (mesh 찾게 URDF 폴더를 search path로)
    urdf_abspath = os.path.abspath(URDF_PATH)
    urdf_dir = os.path.dirname(urdf_abspath)
    p.setAdditionalSearchPath(urdf_dir)

    start_pos = [0.0, 0.0, 0.15]
    start_orn = p.getQuaternionFromEuler([-math.radians(INCLINE_DEG) if USE_INCLINE else 0.0, 0.0, 0.0])
    robot = p.loadURDF(urdf_abspath, start_pos, start_orn, useFixedBase=False, flags=p.URDF_USE_INERTIA_FROM_FILE)
    draw_world_axes(origin=(0,0,0), L=0.5)

    j_wL, j_wR, j_tail, _ = find_joints_links(robot)
    link_prop = find_link_index_by_name(robot, "propeller_v1_1")

    # 초기 커맨드
    cmd_wL = 0.0
    cmd_wR = 0.0
    cmd_thrust = 0.0
    cmd_tail = math.radians(0.0)

    # 디버그 텍스트
    text_id = -1

    print("=== Teleop 시작 ===")
    print("키: W/S(전후) A/D(회전) Q/E(thrust) R/F(tail) Space(리셋) ESC(종료)")
    print("※ PyBullet 창 클릭해서 포커스 잡고 키 누르기")

    while True:
        # 키 입력 읽기
        keys = p.getKeyboardEvents()

        # 종료
        if ord('x') in keys and (keys[ord('x')] & p.KEY_WAS_TRIGGERED):
            break

        # reset
        if p.B3G_SPACE in keys and (keys[p.B3G_SPACE] & p.KEY_WAS_TRIGGERED):
            cmd_wL = 0.0
            cmd_wR = 0.0
            cmd_thrust = 0.0
            cmd_tail = math.radians(0.0)

        # W/S: forward/back (둘 다 같은 방향)
        if ord('w') in keys and (keys[ord('w')] & p.KEY_IS_DOWN):
            cmd_wL += DW
            cmd_wR -= DW
        if ord('s') in keys and (keys[ord('s')] & p.KEY_IS_DOWN):
            cmd_wL -= DW
            cmd_wR += DW

        # A/D: turn (차동)
        if ord('a') in keys and (keys[ord('a')] & p.KEY_IS_DOWN):
            cmd_wL -= DW
            cmd_wR -= DW
        if ord('d') in keys and (keys[ord('d')] & p.KEY_IS_DOWN):
            cmd_wL += DW
            cmd_wR += DW

        # Q/E: thrust
        if ord('q') in keys and (keys[ord('q')] & p.KEY_IS_DOWN):
            cmd_thrust += DT_THRUST
        if ord('e') in keys and (keys[ord('e')] & p.KEY_IS_DOWN):
            cmd_thrust -= DT_THRUST

        # R/F: tail angle
        if ord('r') in keys and (keys[ord('r')] & p.KEY_IS_DOWN):
            cmd_tail += math.radians(DTAIL_DEG)
        if ord('f') in keys and (keys[ord('f')] & p.KEY_IS_DOWN):
            cmd_tail -= math.radians(DTAIL_DEG)

        # clamp to limits
        cmd_wL = clamp(cmd_wL, -MAX_WHEEL_OMEGA, MAX_WHEEL_OMEGA)
        cmd_wR = clamp(cmd_wR, -MAX_WHEEL_OMEGA, MAX_WHEEL_OMEGA)
        cmd_thrust = clamp(cmd_thrust, 0.0, MAX_THRUST)
        cmd_tail = clamp(cmd_tail, math.radians(TAIL_MIN_DEG), math.radians(TAIL_MAX_DEG))

        # 컨트롤 적용
        for _ in range(FRAME_SKIP):
            p.setJointMotorControl2(robot, j_wL, p.VELOCITY_CONTROL, targetVelocity=cmd_wL, force=WHEEL_TORQUE)
            p.setJointMotorControl2(robot, j_wR, p.VELOCITY_CONTROL, targetVelocity=cmd_wR, force=WHEEL_TORQUE)
            p.setJointMotorControl2(robot, j_tail, p.POSITION_CONTROL, targetPosition=cmd_tail, force=TAIL_TORQUE)

            local_axis = [0, 0, 1]  # 프로펠러 디스크 노멀(가정). 반대면 [0,0,-1]
            force_link = [cmd_thrust*local_axis[0], cmd_thrust*local_axis[1], cmd_thrust*local_axis[2]]
            p.applyExternalForce(
                objectUniqueId=robot,
                linkIndex=link_prop,
                forceObj=force_link,
                posObj=[0, 0, 0],      # 링크 좌표계에서 (보통 CoM 근처)
                flags=p.LINK_FRAME
            )
            # --- thrust 방향 디버그 라인 (stepSimulation() 직전) ---
            if link_prop != -1:
                ls = p.getLinkState(robot, link_prop, computeForwardKinematics=True)
                pos = np.array(ls[4], dtype=np.float32)   # linkWorldPosition
                orn = ls[5]                               # linkWorldOrientation

                R = np.array(p.getMatrixFromQuaternion(orn), dtype=np.float32).reshape(3, 3)

                # 프로펠러 노멀(가정): 로컬 +Z
                local_axis = np.array([0, 0, 1], dtype=np.float32)
                axis_world = R @ local_axis

                # 0.1초 유지, 매 프레임 갱신되므로 계속 보임
                p.addUserDebugLine(
                    lineFromXYZ=pos.tolist(),
                    lineToXYZ=(pos + 0.1 * axis_world * cmd_thrust).tolist(),
                    lineColorRGB=[1, 0, 0],
                    lineWidth=3,
                    lifeTime=0.1
                )
            # -----------------------------------------------
            draw_base_frame(robot, L=0.25, life=0.1)



            p.stepSimulation()
            time.sleep(DT)

        # 화면에 현재 커맨드 표시
        tail_deg = math.degrees(cmd_tail)
        s = f"wL={cmd_wL:+.2f} rad/s  wR={cmd_wR:+.2f} rad/s  thrust={cmd_thrust:.2f} N  tail={tail_deg:.1f} deg"
        if text_id == -1:
            text_id = p.addUserDebugText(s, [0, 0, 1.2], textSize=1.2, lifeTime=0)
        else:
            text_id = p.addUserDebugText(s, [0, 0, 1.2], textSize=1.2, lifeTime=0, replaceItemUniqueId=text_id)
        
    p.disconnect()
    print("종료!")


if __name__ == "__main__":
    main()
