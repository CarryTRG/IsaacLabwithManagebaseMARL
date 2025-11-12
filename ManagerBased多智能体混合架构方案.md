# ManagerBased 多智能体混合架构方案

## 问题分析

你发现的核心矛盾：

### DirectMARLEnv 的缺点
```python
# ❌ 硬编码风格 - 缺乏灵活性
def _get_observations(self) -> dict[str, torch.Tensor]:
    observations["robot_1"] = torch.cat([
        robot_1_pos,           # 写死的观测项
        robot_1_quat,          # 无法通过配置修改
        robot_1_joint_pos,     # 每次改观测都要改代码
    ], dim=-1)

def _get_rewards(self) -> dict[str, torch.Tensor]:
    # ❌ 硬编码奖励函数
    dist_reward = -torch.norm(object_pos - goal_pos, dim=-1)
    rewards["robot_1"] = dist_reward + 0.1 * action_penalty
```

### ManagerBasedRLEnv 的优点
```python
# ✅ 配置化风格 - 灵活性强
@configclass
class MyEnvCfg(ManagerBasedRLEnvCfg):
    observations = ObservationsCfg(
        policy=ObservationGroupCfg(
            # 通过配置定义观测
            robot_pos=ObservationTermCfg(func=mdp.joint_pos_rel),
            robot_vel=ObservationTermCfg(func=mdp.joint_vel_rel),
        )
    )
    
    rewards = RewardsCfg(
        # 通过配置定义奖励
        distance_reward=RewTerm(func=mdp.distance_to_goal, weight=1.0),
        action_penalty=RewTerm(func=mdp.action_rate, weight=-0.01),
    )
```

---

## 解决方案：Manager-Based MARL 架构

创建一个**保留 Manager 配置化优势**的多智能体环境基类。

---

## 方案一：轻量级 Wrapper（推荐用于快速原型）

### 核心思路
为每个 agent 创建独立的 Manager，但共享同一个物理场景。

### 实现代码

```python
# manager_based_marl_env.py
"""基于 Manager 的多智能体环境基类"""

from __future__ import annotations

import torch
import gymnasium as gym
from typing import Any
from dataclasses import MISSING

from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationManager, ActionManager, RewardManager, TerminationManager
from isaaclab.utils import configclass


@configclass
class AgentCfg:
    """单个智能体的配置"""
    
    observations: Any = MISSING
    """该智能体的观测配置 (ObservationsCfg)"""
    
    actions: Any = MISSING
    """该智能体的动作配置 (ActionsCfg)"""
    
    rewards: Any = MISSING
    """该智能体的奖励配置 (RewardsCfg)"""
    
    terminations: Any = MISSING
    """该智能体的终止条件配置 (TerminationsCfg)"""


@configclass
class ManagerBasedMARLEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-Based 多智能体环境配置"""
    
    # 多智能体定义
    possible_agents: list[str] = MISSING
    """所有可能的智能体 ID 列表"""
    
    agent_cfgs: dict[str, AgentCfg] = MISSING
    """每个智能体的 Manager 配置字典
    
    Example:
        agent_cfgs = {
            "robot_1": AgentCfg(
                observations=Robot1ObservationsCfg(),
                actions=Robot1ActionsCfg(),
                rewards=Robot1RewardsCfg(),
                terminations=Robot1TerminationsCfg(),
            ),
            "robot_2": AgentCfg(...),
        }
    """
    
    # 覆盖父类的单智能体配置（设为可选）
    observations: Any = None
    actions: Any = None
    rewards: Any = None
    terminations: Any = None


class ManagerBasedMARLEnv(ManagerBasedRLEnv):
    """Manager-Based 多智能体环境
    
    特性：
    - 每个智能体有独立的 ObservationManager, ActionManager, RewardManager, TerminationManager
    - 保留 ManagerBasedRLEnv 的配置化优势
    - 智能体共享同一个物理场景
    - 支持异构智能体（不同的观测/动作空间）
    """
    
    cfg: ManagerBasedMARLEnvCfg
    
    def __init__(self, cfg: ManagerBasedMARLEnvCfg, render_mode: str | None = None, **kwargs):
        # 验证配置
        if not hasattr(cfg, 'agent_cfgs') or not cfg.agent_cfgs:
            raise ValueError("ManagerBasedMARLEnvCfg must define 'agent_cfgs' for multi-agent setup")
        
        # 临时设置一个 agent 的配置用于初始化父类
        # （父类需要这些配置来初始化场景）
        first_agent = list(cfg.agent_cfgs.keys())[0]
        cfg.observations = cfg.agent_cfgs[first_agent].observations
        cfg.actions = cfg.agent_cfgs[first_agent].actions
        cfg.rewards = cfg.agent_cfgs[first_agent].rewards
        cfg.terminations = cfg.agent_cfgs[first_agent].terminations
        
        # 初始化父类（创建场景）
        super().__init__(cfg, render_mode, **kwargs)
        
        # 为每个智能体创建独立的 Manager
        self._setup_multi_agent_managers()
        
        # 多智能体属性
        self.possible_agents = cfg.possible_agents
        self.agents = cfg.possible_agents.copy()
        
        # 为每个智能体创建独立的 extras 字典
        self.agent_extras = {agent: {} for agent in self.possible_agents}
    
    def _setup_multi_agent_managers(self):
        """为每个智能体创建独立的 Manager"""
        self.agent_observation_managers = {}
        self.agent_action_managers = {}
        self.agent_reward_managers = {}
        self.agent_termination_managers = {}
        
        for agent_id, agent_cfg in self.cfg.agent_cfgs.items():
            # 观测 Manager
            self.agent_observation_managers[agent_id] = ObservationManager(
                agent_cfg.observations, self
            )
            
            # 动作 Manager
            self.agent_action_managers[agent_id] = ActionManager(
                agent_cfg.actions, self
            )
            
            # 奖励 Manager
            self.agent_reward_managers[agent_id] = RewardManager(
                agent_cfg.rewards, self
            )
            
            # 终止 Manager
            self.agent_termination_managers[agent_id] = TerminationManager(
                agent_cfg.terminations, self
            )
        
        print("[INFO] Multi-Agent Managers:")
        for agent_id in self.possible_agents:
            print(f"  Agent '{agent_id}':")
            print(f"    Observations: {self.agent_observation_managers[agent_id]}")
            print(f"    Actions: {self.agent_action_managers[agent_id]}")
            print(f"    Rewards: {self.agent_reward_managers[agent_id]}")
            print(f"    Terminations: {self.agent_termination_managers[agent_id]}")
    
    def step(self, actions: dict[str, torch.Tensor]) -> tuple[
        dict[str, dict[str, torch.Tensor]],  # observations
        dict[str, torch.Tensor],              # rewards
        dict[str, torch.Tensor],              # terminated
        dict[str, torch.Tensor],              # time_out
        dict[str, dict]                       # extras
    ]:
        """多智能体 step 方法
        
        Args:
            actions: 字典，key 为 agent_id，value 为该 agent 的动作
                     {"agent_1": (num_envs, action_dim_1), "agent_2": ...}
        
        Returns:
            observations: {"agent_1": {"policy": obs_tensor}, "agent_2": ...}
            rewards: {"agent_1": reward_tensor, "agent_2": ...}
            terminated: {"agent_1": term_tensor, "agent_2": ...}
            time_out: {"agent_1": timeout_tensor, "agent_2": ...}
            extras: {"agent_1": {...}, "agent_2": ...}
        """
        # 1. 处理所有智能体的动作
        for agent_id, action in actions.items():
            self.agent_action_managers[agent_id].process_action(action)
        
        # 2. 物理仿真步进（所有智能体共享）
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            
            # 应用所有智能体的动作
            for agent_id in self.agents:
                self.agent_action_managers[agent_id].apply_action()
            
            # 物理仿真
            self.sim.step(render=False)
            
            # 更新场景缓冲
            self.scene.update(dt=self.physics_dt)
        
        # 3. 计算所有智能体的观测、奖励、终止
        obs_dict = {}
        reward_dict = {}
        terminated_dict = {}
        time_out_dict = {}
        
        for agent_id in self.agents:
            # 观测
            obs_dict[agent_id] = self.agent_observation_managers[agent_id].compute()
            
            # 奖励
            reward_dict[agent_id] = self.agent_reward_managers[agent_id].compute()
            
            # 终止条件
            terminated_dict[agent_id] = self.agent_termination_managers[agent_id].compute()
            
            # 超时
            time_out_dict[agent_id] = self.episode_length_buf >= self.max_episode_length
            
            # Extras（用于日志）
            self.agent_extras[agent_id].update(self.agent_reward_managers[agent_id].get_episode_data())
        
        # 4. 重置终止的环境
        reset_env_ids = (
            torch.any(torch.stack(list(terminated_dict.values())), dim=0) |
            torch.any(torch.stack(list(time_out_dict.values())), dim=0)
        ).nonzero(as_tuple=False).squeeze(-1)
        
        if len(reset_env_ids) > 0:
            self._reset_idx(reset_env_ids)
        
        # 5. 更新计数器
        self.episode_length_buf += 1
        
        return obs_dict, reward_dict, terminated_dict, time_out_dict, self.agent_extras
    
    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[
        dict[str, dict[str, torch.Tensor]],
        dict[str, dict]
    ]:
        """重置环境"""
        if seed is not None:
            self.seed(seed)
        
        # 重置所有环境
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        
        # 计算初始观测
        obs_dict = {
            agent_id: self.agent_observation_managers[agent_id].compute()
            for agent_id in self.agents
        }
        
        return obs_dict, self.agent_extras
    
    @property
    def observation_spaces(self) -> dict[str, gym.Space]:
        """每个智能体的观测空间"""
        return {
            agent_id: manager.group_obs_spaces["policy"]
            for agent_id, manager in self.agent_observation_managers.items()
        }
    
    @property
    def action_spaces(self) -> dict[str, gym.Space]:
        """每个智能体的动作空间"""
        return {
            agent_id: manager.action_space
            for agent_id, manager in self.agent_action_managers.items()
        }
```

---

## 使用示例：多机器人推箱子任务

### 任务描述
- 3个 Unitree Go2 机器人协作推动一个大箱子到目标位置
- 每个机器人有独立的观测（自身状态 + 箱子相对位置 + 其他机器人相对位置）
- 共享全局奖励（箱子到目标的距离）
- 个体惩罚（能耗、碰撞）

### 配置文件

```python
# multi_robot_push_env_cfg.py

from isaaclab.utils import configclass
from isaaclab.managers import ObservationsCfg, ActionsCfg, RewardsCfg, TerminationsCfg
from isaaclab.managers import ObservationTermCfg, ActionTermCfg, RewardTermCfg, TerminationTermCfg
import isaaclab.managers.manager_term_cfg as mdp_cfg

from manager_based_marl_env import ManagerBasedMARLEnvCfg, AgentCfg


# ============ 自定义观测函数 ============

def robot_to_box_distance(env, asset_cfg: SceneEntityCfg, robot_name: str) -> torch.Tensor:
    """机器人到箱子的相对位置"""
    robot = env.scene[robot_name]
    box = env.scene["box"]
    return box.data.root_pos_w - robot.data.root_pos_w


def robot_to_other_robots(env, robot_name: str, other_robot_names: list[str]) -> torch.Tensor:
    """机器人到其他机器人的相对位置"""
    robot = env.scene[robot_name]
    other_positions = []
    for other_name in other_robot_names:
        other_robot = env.scene[other_name]
        other_positions.append(other_robot.data.root_pos_w - robot.data.root_pos_w)
    return torch.cat(other_positions, dim=-1)


def box_to_goal_distance(env) -> torch.Tensor:
    """箱子到目标的距离（用于全局奖励）"""
    box_pos = env.scene["box"].data.root_pos_w
    goal_pos = env.goal_position  # 自定义属性
    return -torch.norm(box_pos - goal_pos, dim=-1)


# ============ 机器人1 配置 ============

@configclass
class Robot1ObservationsCfg(ObservationsCfg):
    """机器人1的观测配置"""
    
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        # 自身状态
        joint_pos = ObservationTermCfg(
            func=mdp_cfg.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot_1")}
        )
        joint_vel = ObservationTermCfg(
            func=mdp_cfg.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot_1")}
        )
        base_lin_vel = ObservationTermCfg(
            func=mdp_cfg.base_lin_vel,
            params={"asset_cfg": SceneEntityCfg("robot_1")}
        )
        base_ang_vel = ObservationTermCfg(
            func=mdp_cfg.base_ang_vel,
            params={"asset_cfg": SceneEntityCfg("robot_1")}
        )
        
        # 箱子相对位置
        box_relative_pos = ObservationTermCfg(
            func=robot_to_box_distance,
            params={"robot_name": "robot_1"}
        )
        
        # 其他机器人相对位置
        other_robots_pos = ObservationTermCfg(
            func=robot_to_other_robots,
            params={"robot_name": "robot_1", "other_robot_names": ["robot_2", "robot_3"]}
        )
    
    policy: PolicyCfg = PolicyCfg()


@configclass
class Robot1ActionsCfg(ActionsCfg):
    """机器人1的动作配置"""
    
    joint_effort = ActionTermCfg(
        class_type=mdp_cfg.JointEffortActionCfg,
        asset_name="robot_1",
        joint_names=[".*"],
        scale=1.0,
    )


@configclass
class Robot1RewardsCfg(RewardsCfg):
    """机器人1的奖励配置"""
    
    # 全局奖励：箱子到目标的距离
    box_to_goal = RewardTermCfg(
        func=box_to_goal_distance,
        weight=1.0,
    )
    
    # 个体惩罚：动作幅度
    action_rate = RewardTermCfg(
        func=mdp_cfg.action_rate_l2,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot_1")},
    )
    
    # 个体惩罚：关节速度
    joint_vel = RewardTermCfg(
        func=mdp_cfg.joint_vel_l2,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot_1")},
    )


@configclass
class Robot1TerminationsCfg(TerminationsCfg):
    """机器人1的终止条件配置"""
    
    # 机器人摔倒
    base_contact = TerminationTermCfg(
        func=mdp_cfg.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
            "threshold": 1.0,
        },
    )


# ============ 机器人2、3 配置（类似，可以复用） ============

# 为了简洁，假设机器人2和3的配置与机器人1相同结构，只需修改 asset 名称

def create_robot_agent_cfg(robot_id: int, other_robot_ids: list[int]) -> AgentCfg:
    """工厂函数：创建机器人的 AgentCfg"""
    
    robot_name = f"robot_{robot_id}"
    other_robot_names = [f"robot_{i}" for i in other_robot_ids]
    
    # 观测配置
    @configclass
    class RobotObservationsCfg(ObservationsCfg):
        @configclass
        class PolicyCfg(ObservationGroupCfg):
            joint_pos = ObservationTermCfg(
                func=mdp_cfg.joint_pos_rel,
                params={"asset_cfg": SceneEntityCfg(robot_name)}
            )
            joint_vel = ObservationTermCfg(
                func=mdp_cfg.joint_vel_rel,
                params={"asset_cfg": SceneEntityCfg(robot_name)}
            )
            base_lin_vel = ObservationTermCfg(
                func=mdp_cfg.base_lin_vel,
                params={"asset_cfg": SceneEntityCfg(robot_name)}
            )
            base_ang_vel = ObservationTermCfg(
                func=mdp_cfg.base_ang_vel,
                params={"asset_cfg": SceneEntityCfg(robot_name)}
            )
            box_relative_pos = ObservationTermCfg(
                func=robot_to_box_distance,
                params={"robot_name": robot_name}
            )
            other_robots_pos = ObservationTermCfg(
                func=robot_to_other_robots,
                params={"robot_name": robot_name, "other_robot_names": other_robot_names}
            )
        
        policy: PolicyCfg = PolicyCfg()
    
    # 动作配置
    @configclass
    class RobotActionsCfg(ActionsCfg):
        joint_effort = ActionTermCfg(
            class_type=mdp_cfg.JointEffortActionCfg,
            asset_name=robot_name,
            joint_names=[".*"],
            scale=1.0,
        )
    
    # 奖励配置
    @configclass
    class RobotRewardsCfg(RewardsCfg):
        box_to_goal = RewardTermCfg(func=box_to_goal_distance, weight=1.0)
        action_rate = RewardTermCfg(
            func=mdp_cfg.action_rate_l2,
            weight=-0.01,
            params={"asset_cfg": SceneEntityCfg(robot_name)},
        )
        joint_vel = RewardTermCfg(
            func=mdp_cfg.joint_vel_l2,
            weight=-0.01,
            params={"asset_cfg": SceneEntityCfg(robot_name)},
        )
    
    # 终止配置
    @configclass
    class RobotTerminationsCfg(TerminationsCfg):
        base_contact = TerminationTermCfg(
            func=mdp_cfg.illegal_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
                "threshold": 1.0,
            },
        )
    
    return AgentCfg(
        observations=RobotObservationsCfg(),
        actions=RobotActionsCfg(),
        rewards=RobotRewardsCfg(),
        terminations=RobotTerminationsCfg(),
    )


# ============ 主环境配置 ============

@configclass
class MultiRobotPushEnvCfg(ManagerBasedMARLEnvCfg):
    """多机器人推箱子环境配置"""
    
    # 基础环境参数
    decimation = 2
    episode_length_s = 10.0
    
    # 多智能体定义
    possible_agents = ["robot_1", "robot_2", "robot_3"]
    agent_cfgs = {
        "robot_1": create_robot_agent_cfg(1, [2, 3]),
        "robot_2": create_robot_agent_cfg(2, [1, 3]),
        "robot_3": create_robot_agent_cfg(3, [1, 2]),
    }
    
    # 仿真配置
    sim: SimulationCfg = SimulationCfg(dt=1/120, render_interval=decimation)
    
    # 场景配置
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096,
        env_spacing=4.0,
        replicate_physics=True,
    )
    
    # 机器人配置
    robot_1_cfg: ArticulationCfg = UNITREE_GO2_CFG.replace(
        prim_path="/World/envs/env_.*/Robot1"
    ).replace(
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.4))
    )
    
    robot_2_cfg: ArticulationCfg = UNITREE_GO2_CFG.replace(
        prim_path="/World/envs/env_.*/Robot2"
    ).replace(
        init_state=ArticulationCfg.InitialStateCfg(pos=(1.0, 0.0, 0.4))
    )
    
    robot_3_cfg: ArticulationCfg = UNITREE_GO2_CFG.replace(
        prim_path="/World/envs/env_.*/Robot3"
    ).replace(
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.5, 0.866, 0.4))
    )
    
    # 箱子配置
    box_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Box",
        spawn=sim_utils.CuboidCfg(
            size=(0.5, 0.5, 0.5),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=1.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.25)),
    )
    
    # 任务参数
    goal_position = (2.0, 0.0, 0.25)  # 目标位置
```

### 环境实现

```python
# multi_robot_push_env.py

from manager_based_marl_env import ManagerBasedMARLEnv
from multi_robot_push_env_cfg import MultiRobotPushEnvCfg

import torch
from isaaclab.assets import Articulation, RigidObject


class MultiRobotPushEnv(ManagerBasedMARLEnv):
    """多机器人推箱子环境"""
    
    cfg: MultiRobotPushEnvCfg
    
    def __init__(self, cfg: MultiRobotPushEnvCfg, render_mode: str | None = None, **kwargs):
        # 设置目标位置（用于奖励函数）
        self.goal_position = torch.tensor(
            cfg.goal_position, device=cfg.sim.device
        ).repeat(cfg.scene.num_envs, 1)
        
        super().__init__(cfg, render_mode, **kwargs)
    
    def _setup_scene(self):
        """设置场景"""
        # 创建3个机器人
        self.robot_1 = Articulation(self.cfg.robot_1_cfg)
        self.robot_2 = Articulation(self.cfg.robot_2_cfg)
        self.robot_3 = Articulation(self.cfg.robot_3_cfg)
        
        # 创建箱子
        self.box = RigidObject(self.cfg.box_cfg)
        
        # 添加地面
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        
        # 克隆环境
        self.scene.clone_environments(copy_from_source=False)
        
        # 注册到场景
        self.scene.articulations["robot_1"] = self.robot_1
        self.scene.articulations["robot_2"] = self.robot_2
        self.scene.articulations["robot_3"] = self.robot_3
        self.scene.rigid_objects["box"] = self.box
        
        # 添加光源
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0)
        light_cfg.func("/World/Light", light_cfg)
```

### 训练脚本

```python
# train.py
import gymnasium as gym
from isaaclab.envs import multi_agent_to_single_agent
from rsl_rl.runners import OnPolicyRunner

# 注册环境
gym.register(
    id="Isaac-MultiRobotPush-v0",
    entry_point="multi_robot_push_env:MultiRobotPushEnv",
    kwargs={"cfg": MultiRobotPushEnvCfg()},
)

# 创建环境
env = gym.make("Isaac-MultiRobotPush-v0", num_envs=4096)

# 转换为单智能体（使用集中式策略）
env = multi_agent_to_single_agent(env)

# 训练
runner = OnPolicyRunner(env, agent_cfg, log_dir="logs", device="cuda:0")
runner.learn(num_learning_iterations=1000)
```

---

## 方案对比

| 特性 | DirectMARLEnv | Manager-Based MARL | ManagerBasedRLEnv |
|------|---------------|-------------------|-------------------|
| **配置化** | ❌ 硬编码 | ✅ 完全配置化 | ✅ 完全配置化 |
| **多智能体** | ✅ 原生支持 | ✅ 原生支持 | ❌ 不支持 |
| **灵活性** | 🟡 中等 | ✅ 非常高 | ✅ 非常高 |
| **开发效率** | 🟡 需要大量代码 | ✅ 快速原型开发 | ✅ 快速原型开发 |
| **维护成本** | 🔴 高（硬编码） | 🟢 低（配置驱动） | 🟢 低（配置驱动） |
| **异构智能体** | ✅ 支持 | ✅ 支持 | ❌ 不适用 |
| **官方支持** | ✅ 官方推荐 | ⚠️ 自定义方案 | ✅ 官方推荐 |

---

## 优势总结

### ✅ Manager-Based MARL 的优势

1. **配置化观测/动作/奖励**
   ```python
   # ✅ 改观测只需修改配置，无需改代码
   joint_pos = ObservationTermCfg(func=mdp.joint_pos_rel, ...)
   ```

2. **复用现有 Term 函数**
   ```python
   # ✅ 直接使用 isaaclab.managers.manager_term_cfg 中的函数
   action_rate = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01)
   ```

3. **支持异构智能体**
   ```python
   # ✅ 每个智能体可以有完全不同的配置
   agent_cfgs = {
       "quadruped": AgentCfg(observations=QuadrupedObsCfg(), ...),
       "manipulator": AgentCfg(observations=ManipulatorObsCfg(), ...),
   }
   ```

4. **自动化日志和可视化**
   - Manager 系统自动记录所有奖励项
   - 自动生成 TensorBoard 日志
   - 无需手动管理 extras

5. **事件系统集成**
   ```python
   # ✅ 复用 EventManager 进行域随机化
   events = EventCfg(
       reset=EventTermCfg(func=mdp.reset_scene_to_default),
       interval=EventTermCfg(func=mdp.randomize_rigid_body_material),
   )
   ```

---

## 完整代码存放位置

建议的目录结构：

```
IsaacLab/
├── source/
│   └── isaaclab/
│       └── isaaclab/
│           └── envs/
│               ├── manager_based_marl_env.py  # 新增：混合架构基类
│               └── __init__.py                # 修改：导出新类
└── source/
    └── isaaclab_tasks/
        └── isaaclab_tasks/
            └── manager_based/
                └── multi_robot_push/          # 新增：示例任务
                    ├── __init__.py
                    ├── multi_robot_push_env.py
                    └── multi_robot_push_env_cfg.py
```

---

## 下一步行动

我可以帮你：

1. ✅ **创建 `manager_based_marl_env.py` 基类**
2. ✅ **修改 `__init__.py` 导出新类**
3. ✅ **创建完整的多机器人推箱子示例**
4. ✅ **编写单元测试**
5. ✅ **添加中文注释和文档**

这个方案结合了两者的优势：
- 保留了 Manager 系统的**配置化灵活性**
- 支持了多智能体的**异构观测/动作/奖励**
- 避免了 DirectMARLEnv 的**硬编码问题**

**你觉得这个方案如何？是否需要我立即开始实现？**
