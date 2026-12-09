"""Configurable reconstructed YAM scene; discrete collision checks, not a safety certificate."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs/yam_scene.json'


def vector(value, name, positive=False):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all() or (positive and (a <= 0).any()):
        raise ValueError(f'{name} must contain three finite {"positive " if positive else ""}numbers')
    return ' '.join(map(str, a))


class YamScene:
    def __init__(self, config=DEFAULT_CONFIG):
        self.config_path = Path(config).resolve()
        self.config = json.loads(self.config_path.read_text())
        robot = (self.config_path.parent / self.config['robot_model']).resolve()
        root = ET.parse(robot).getroot()
        compiler = root.find('compiler')
        compiler.set('meshdir', str(robot.parent / compiler.get('meshdir', '')))
        world = root.find('worldbody')
        self.obstacle_names = []
        for item in self.config['obstacles']:
            name = item['name']
            if name in self.obstacle_names or name == 'table':
                raise ValueError('Obstacle names must be unique and cannot be table')
            self.obstacle_names.append(name)
            ET.SubElement(world, 'geom', name=name, type='box', pos=vector(item['center'], name),
                          size=vector(item['half_size'], name, True), rgba='0.62 0.62 0.64 1')
        table = self.config['table']
        ET.SubElement(world, 'geom', name='table', type='box', pos=vector(table['center'], 'table'),
                      size=vector(table['half_size'], 'table', True), rgba='0.37 0.29 0.22 1',
                      contype='1', conaffinity='1')
        visual = ET.SubElement(root, 'visual')
        ET.SubElement(visual, 'global', offwidth='960', offheight='720')
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(f'joint{i}') for i in range(1, 7)]
        self.qpos_indices = [int(j.qposadr[0]) for j in joints]
        self.limits = np.array([j.range for j in joints])
        self.obstacles = {self.model.geom(n).id for n in self.obstacle_names}
        self.table = self.model.geom('table').id
        self.robot_geoms = {i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] != 0}
        self.ee = self.model.site('grasp_site').id

    def set_state(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('Expected six finite joint angles in radians')
        self.data.qpos[:] = 0
        self.data.qpos[self.qpos_indices] = q
        mujoco.mj_forward(self.model, self.data)
        return q

    def check_state(self, q):
        q = self.set_state(q)
        flags = {'obstacle_collision': False, 'table_collision': False, 'self_collision': False,
                 'joint_limit_violation': bool(((q < self.limits[:, 0]-1e-6) | (q > self.limits[:, 1]+1e-6)).any())}
        for c in self.data.contact[:self.data.ncon]:
            if c.dist > float(self.config['contact_tolerance_m']):
                continue
            a, b = int(c.geom1), int(c.geom2)
            if (a in self.robot_geoms and b in self.obstacles) or (b in self.robot_geoms and a in self.obstacles):
                flags['obstacle_collision'] = True
            if (a in self.robot_geoms and b == self.table) or (b in self.robot_geoms and a == self.table):
                flags['table_collision'] = True
            if a in self.robot_geoms and b in self.robot_geoms:
                flags['self_collision'] = True
        flags['valid'] = not (flags['obstacle_collision'] or flags['joint_limit_violation']
            or (self.config['check_table'] and flags['table_collision'])
            or (self.config['check_self_collision'] and flags['self_collision']))
        return flags

    def check_path(self, path, max_joint_step=None):
        path = np.asarray(path, dtype=float)
        if path.ndim != 2 or path.shape[1] != 6 or len(path) < 2 or not np.isfinite(path).all():
            raise ValueError('Expected a finite trajectory of shape (T, 6), T >= 2')
        step = float(self.config['max_joint_step_rad'] if max_joint_step is None else max_joint_step)
        if not np.isfinite(step) or step <= 0:
            raise ValueError('max_joint_step must be finite and positive')
        counts = {k: 0 for k in ['obstacle_collision', 'table_collision', 'self_collision', 'joint_limit_violation']}
        checked = 0
        invalid = 0
        def check(q):
            nonlocal checked, invalid
            flags = self.check_state(q)
            checked += 1
            invalid += int(not flags['valid'])
            for k in counts: counts[k] += int(flags[k])
        check(path[0])
        for start, end in zip(path[:-1], path[1:]):
            n = max(1, int(np.ceil(np.max(np.abs(end-start))/step)))
            for i in range(1, n+1): check(start+(end-start)*(i/n))
        return {'sampled_states': checked, 'invalid_states': invalid, 'valid': invalid == 0,
                'max_joint_step_rad': step, **counts}

    def render(self, q, output):
        import matplotlib.pyplot as plt
        self.set_state(q)
        camera = mujoco.MjvCamera()
        for key, value in self.config['camera'].items(): setattr(camera, key, value)
        with mujoco.Renderer(self.model, height=720, width=960) as renderer:
            renderer.update_scene(self.data, camera=camera)
            image = renderer.render().copy()
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        plt.imsave(output, image)
