"""In-memory start-state snapshot for this simulation only; no device imports."""


class SceneStartState:
    """Capture once after settling; restore robot and all dynamic task objects."""

    def __init__(self, scene, joint_positions):
        from pxr import UsdPhysics
        import isaaclab.sim as sim_utils
        self.joints = joint_positions.clone()
        self.robot_root = scene.robot.data.root_state_w.clone()
        self.robot_root[:, 7:] = 0.
        self.objects = {name: obj.data.root_state_w.clone() for name, obj in scene.objects.items()}
        stage=sim_utils.get_current_stage()
        self.kinematic = {name:bool(UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(obj.cfg.prim_path))
            .GetKinematicEnabledAttr().Get()) for name,obj in scene.objects.items()}
        for state in self.objects.values():
            state[:, 7:] = 0.
        self.task_runtime=scene.task_runtime.state() if getattr(scene,'task_runtime',None) else None

    def errors(self, scene):
        robot = scene.robot
        return {
            "joint_position_error_rad": float((robot.data.joint_pos-self.joints).abs().max()),
            "joint_speed_rad_s": float(robot.data.joint_vel.abs().max()),
            "robot_root_pose_error": float((robot.data.root_state_w[:, :7]-self.robot_root[:, :7]).abs().max()),
            "robot_root_speed": float(robot.data.root_state_w[:, 7:].abs().max()),
            "object_position_error_m": {name: float((obj.data.root_pos_w-state[:, :3]).abs().max())
                for name, state in self.objects.items() for obj in (scene.objects[name],)},
            "object_orientation_error": {name: float((obj.data.root_quat_w-state[:, 3:7]).abs().max())
                for name, state in self.objects.items() for obj in (scene.objects[name],)},
            "object_speed": {name: float(scene.objects[name].data.root_state_w[:, 7:].abs().max())
                for name in self.objects},
        }

    def restore(self, scene):
        robot = scene.robot
        robot.reset()  # clear actuator state and external wrenches
        robot.write_root_state_to_sim(self.robot_root)
        zero = self.joints.new_zeros(self.joints.shape)
        robot.write_joint_state_to_sim(self.joints, zero)
        robot.set_joint_position_target(self.joints)
        robot.set_joint_velocity_target(zero)
        robot.set_joint_effort_target(zero)
        for name, state in self.objects.items():
            obj=scene.objects[name]
            obj.reset()
            if self.kinematic[name]:
                # PhysX forbids setLinear/AngularVelocity on kinematic actors.
                # Their pose is prescribed; dynamic objects still need zero v/w.
                obj.write_root_pose_to_sim(state[:,:7])
            else:
                obj.write_root_state_to_sim(state)
        if self.task_runtime is not None:scene.task_runtime.restore(self.task_runtime)
