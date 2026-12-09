import os
from dataclasses import dataclass

import numpy as np
import pybullet as p
import pybullet_data


NUM_ARMS = 2
JOINT_DIM_PER_ARM = 7
JOINT_DIM = NUM_ARMS * JOINT_DIM_PER_ARM
EE_DIM_PER_ARM = 7
EE_DIM = NUM_ARMS * EE_DIM_PER_ARM
DEFAULT_WALL_HALF_EXTENT = 0.22
DEFAULT_BASE_POSITIONS = ((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0))
DEFAULT_BASE_ORIENTATIONS = ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0))
from pathlib import Path
ASSET_DIR = Path(os.environ.get("ARIADNE_KUKA_ASSETS", Path(__file__).parent / "assets" / "kuka_iiwa"))
ROBOT_URDF = str(ASSET_DIR / "model_0.urdf")
TABLE_URDF = str(ASSET_DIR / "table_dualkuka14d" / "table.urdf")


def split_joint_state(joint_state: np.ndarray) -> np.ndarray:
    joint_state = np.asarray(joint_state, dtype=np.float32).reshape(-1)
    if joint_state.shape[0] != JOINT_DIM:
        raise ValueError(f"Expected joint state dim {JOINT_DIM}, got {joint_state.shape}")
    return joint_state.reshape(NUM_ARMS, JOINT_DIM_PER_ARM)


def split_ee_pose(ee_pose: np.ndarray) -> np.ndarray:
    ee_pose = np.asarray(ee_pose, dtype=np.float32).reshape(-1)
    if ee_pose.shape[0] != EE_DIM:
        raise ValueError(f"Expected EE pose dim {EE_DIM}, got {ee_pose.shape}")
    return ee_pose.reshape(NUM_ARMS, EE_DIM_PER_ARM)


@dataclass
class SimpleKukaArm:
    item_id: int
    joints: list[int]
    limits_low: np.ndarray
    limits_high: np.ndarray
    end_effector_index: int = 6


def _load_table():
    table_id = p.loadURDF(TABLE_URDF)
    tabletop = p.getVisualShapeData(table_id)[0]
    tabletop_h = tabletop[3][2]
    frame_offset = tabletop[5][2]
    float_eps = 0.001
    final_offset = frame_offset + tabletop_h / 2 + float_eps
    p.resetBasePositionAndOrientation(table_id, posObj=(0, 0, -final_offset), ornObj=(0, 0, 0, 1))
    p.stepSimulation()
    return table_id


def _create_wall(pos_xyz: np.ndarray, wall_half_extent: float):
    half_extents = [wall_half_extent, wall_half_extent, wall_half_extent]
    collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
        rgbaColor=[0.5, 0.5, 0.5, 0.85],
    )
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=np.asarray(pos_xyz, dtype=np.float32).tolist(),
    )


@dataclass
class IKSolution:
    joint_state: np.ndarray
    ee_pose: np.ndarray
    position_errors: np.ndarray
    orientation_errors_rad: np.ndarray


class DualKukaKinematics:
    def __init__(
        self,
        wall_locations: np.ndarray | None = None,
        wall_half_extent: float = DEFAULT_WALL_HALF_EXTENT,
        collision_eps: float = 0.06,
        gui: bool = False,
    ):
        self.wall_locations = wall_locations
        self.wall_half_extent = wall_half_extent
        self.collision_eps = collision_eps
        self.gui = gui

        self.img_w = 480
        self.img_h = 360
        self.proj_mat = p.computeProjectionMatrixFOV(
            fov=105,
            aspect=self.img_w / self.img_h,
            nearVal=0.1,
            farVal=100,
        )
        self.robot = self
        self.env = self
        self.pb_id = None
        self.wall_ids = []
        self.table_id = None
        self.arms: list[SimpleKukaArm] = []
        self._connect_and_load()

    def _connect_and_load(self):
        self.pb_id = p.connect(
            p.GUI if self.gui else p.DIRECT,
            options="--background_color_red=1.0 --background_color_green=1.0 --background_color_blue=1.0"
            if self.gui
            else "",
        )
        p.resetSimulation()
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, lightPosition=[0, 0, 100])
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -10)
        p.setRealTimeSimulation(0)
        if self.gui:
            self.set_camera_angle()

        wall_locations = None if self.wall_locations is None else np.asarray(self.wall_locations, dtype=np.float32)
        if wall_locations is not None:
            if wall_locations.ndim != 2 or wall_locations.shape[1] != 3:
                raise ValueError(
                    f"Expected wall locations with shape (num_walls, 3), got {wall_locations.shape}"
                )
            for wall_xyz in wall_locations:
                self.wall_ids.append(_create_wall(wall_xyz, self.wall_half_extent))

        self.arms = []
        for base_position, base_orientation in zip(DEFAULT_BASE_POSITIONS, DEFAULT_BASE_ORIENTATIONS):
            item_id = p.loadURDF(
                ROBOT_URDF,
                basePosition=base_position,
                baseOrientation=base_orientation,
                useFixedBase=True,
            )
            num_joints = p.getNumJoints(item_id)
            joints = list(range(num_joints))
            limits_low = np.array([p.getJointInfo(item_id, joint_id)[8] for joint_id in joints], dtype=np.float32)
            limits_high = np.array([p.getJointInfo(item_id, joint_id)[9] for joint_id in joints], dtype=np.float32)
            self.arms.append(
                SimpleKukaArm(
                    item_id=item_id,
                    joints=joints,
                    limits_low=limits_low,
                    limits_high=limits_high,
                )
            )

        self.table_id = _load_table()
        p.performCollisionDetection()

    def set_camera_angle(self):
        p.resetDebugVisualizerCamera(
            cameraDistance=2,
            cameraYaw=-176.64,
            cameraPitch=-30.31,
            cameraTargetPosition=[0, 0, 0],
        )

    def close(self):
        try:
            p.resetSimulation(physicsClientId=self.pb_id)
            p.disconnect(self.pb_id)
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def joint_to_ee_pose(self, joint_state: np.ndarray) -> np.ndarray:
        joint_state = np.asarray(joint_state, dtype=np.float32).reshape(-1)
        split_joint_state(joint_state)
        self.set_config(joint_state)
        ee_pose_list = []
        for arm in self.arms:
            link_state = p.getLinkState(
                arm.item_id,
                arm.end_effector_index,
                computeLinkVelocity=0,
                computeForwardKinematics=1,
            )
            ee_pose_list.append(np.asarray(link_state[4] + link_state[5], dtype=np.float32))
        return np.concatenate(ee_pose_list, axis=0)

    def batch_joint_to_ee_pose(self, joint_states: np.ndarray) -> np.ndarray:
        joint_states = np.asarray(joint_states, dtype=np.float32)
        if joint_states.ndim != 2 or joint_states.shape[1] != JOINT_DIM:
            raise ValueError(f"Expected joint states shape (N, {JOINT_DIM}), got {joint_states.shape}")
        ee_poses = np.empty((joint_states.shape[0], EE_DIM), dtype=np.float32)
        for idx, joint_state in enumerate(joint_states):
            ee_poses[idx] = self.joint_to_ee_pose(joint_state)
        return ee_poses

    def ee_pose_to_joint(
        self,
        ee_pose: np.ndarray,
        rest_pose: np.ndarray | None = None,
        max_num_iterations: int = 200,
        residual_threshold: float = 1e-4,
    ) -> IKSolution:
        ee_pose = np.asarray(ee_pose, dtype=np.float32).reshape(-1)
        ee_pose_split = split_ee_pose(ee_pose)
        if rest_pose is None:
            rest_pose = np.zeros((NUM_ARMS, JOINT_DIM_PER_ARM), dtype=np.float32)
        else:
            rest_pose = split_joint_state(rest_pose)

        solved_joint_states = []
        for arm, arm_ee_pose, arm_rest_pose in zip(self.arms, ee_pose_split, rest_pose):
            lower_limits = arm.limits_low
            upper_limits = arm.limits_high
            joint_ranges = upper_limits - lower_limits
            solution = p.calculateInverseKinematics(
                arm.item_id,
                arm.end_effector_index,
                targetPosition=arm_ee_pose[:3],
                targetOrientation=arm_ee_pose[3:],
                lowerLimits=lower_limits.tolist(),
                upperLimits=upper_limits.tolist(),
                jointRanges=joint_ranges.tolist(),
                restPoses=np.asarray(arm_rest_pose, dtype=np.float32).tolist(),
                maxNumIterations=max_num_iterations,
                residualThreshold=residual_threshold,
            )
            solution = np.asarray(solution[: JOINT_DIM_PER_ARM], dtype=np.float32)
            solution = np.clip(solution, lower_limits, upper_limits)
            solved_joint_states.append(solution)

        joint_state = np.concatenate(solved_joint_states, axis=0)
        reproj_ee_pose = self.joint_to_ee_pose(joint_state)
        pos_err, orn_err = compute_ee_pose_errors(ee_pose, reproj_ee_pose)
        return IKSolution(
            joint_state=joint_state,
            ee_pose=reproj_ee_pose,
            position_errors=pos_err,
            orientation_errors_rad=orn_err,
        )

    def set_config(self, joint_state: np.ndarray):
        split_state = split_joint_state(joint_state)
        for arm, arm_state in zip(self.arms, split_state):
            joint_values = [[float(value)] for value in arm_state]
            p.resetJointStatesMultiDof(arm.item_id, arm.joints, joint_values)
        p.performCollisionDetection()

    def no_collision(self) -> bool:
        p.performCollisionDetection()
        for arm in self.arms:
            c_pts = p.getContactPoints(arm.item_id)
            if c_pts is None:
                c_pts = p.getContactPoints(arm.item_id)
            if c_pts is not None and len(c_pts) > 0:
                return False
        return True

    def unload_env(self):
        self.close()


def compute_ee_pose_errors(target_ee_pose: np.ndarray, actual_ee_pose: np.ndarray):
    target = split_ee_pose(target_ee_pose)
    actual = split_ee_pose(actual_ee_pose)
    pos_err = np.linalg.norm(target[:, :3] - actual[:, :3], axis=1)

    orn_err = []
    for target_arm, actual_arm in zip(target, actual):
        target_quat = np.asarray(target_arm[3:], dtype=np.float64)
        actual_quat = np.asarray(actual_arm[3:], dtype=np.float64)
        dot = float(np.abs(np.dot(target_quat, actual_quat)))
        dot = min(1.0, max(-1.0, dot))
        orn_err.append(2.0 * np.arccos(dot))
    return pos_err.astype(np.float32), np.asarray(orn_err, dtype=np.float32)
