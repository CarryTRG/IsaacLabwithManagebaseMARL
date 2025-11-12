# Isaac Lab Command 系统完整教程

> **作者**: AI Assistant  
> **日期**: 2025-11-06  
> **适用版本**: Isaac Lab v1.0+  
> **目标读者**: 希望自定义任务命令的开发者

---

## 📚 目录

1. [Command 系统概述](#1-command-系统概述)
2. [现有 Command 类型](#2-现有-command-类型)
3. [Command 工作流程](#3-command-工作流程)
4. [创建自定义 Command 完整指南](#4-创建自定义-command-完整指南)
5. [API 参考](#5-api-参考)
6. [示例：ObjectPushCommand 实现](#6-示例objectpushcommand-实现)
7. [调试与最佳实践](#7-调试与最佳实践)
8. [常见问题](#8-常见问题)

---

## 1. Command 系统概述

### 1.1 什么是 Command？

**Command** 是 Isaac Lab 中用于指定**任务目标**的参数化表示。它告诉智能体"当前需要完成什么任务"。

**核心概念**：
- **目标条件强化学习** (Goal-Conditioned RL)
- **任务泛化**: 通过随机采样不同的 command，策略学会完成各种任务变体
- **动态目标**: command 可以在训练过程中动态改变

### 1.2 Command 在 RL 循环中的作用

```
┌─────────────────────────────────────────────────────────┐
│                    RL Training Loop                      │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Observation = [robot_state, command] ──▶ Policy        │
│                                              │           │
│                                              ▼           │
│                                           Action         │
│                                              │           │
│                                              ▼           │
│  Environment.step(action) ──▶ next_state, reward        │
│                                              │           │
│  Reward = f(command, actual_state) ◀────────┘           │
│           (任务完成度)                                   │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

**关键作用**：
1. **作为观测的一部分**: 策略知道当前目标
2. **作为奖励计算的依据**: 评估任务完成度
3. **驱动任务多样性**: 每个环境可以有不同的目标

---

## 2. 现有 Command 类型

Isaac Lab 提供了以下内置 Command 类型：

### 2.1 UniformVelocityCommand
**用途**: 速度跟踪任务（如四足/双足机器人移动）

**命令维度**: 3
```python
[vx, vy, wz]  # 线速度 x, 线速度 y, 角速度 z
```

**配置示例**:
```python
from isaaclab.envs.mdp.commands import UniformVelocityCommandCfg

base_velocity = UniformVelocityCommandCfg(
    asset_name="robot",
    resampling_time_range=(10.0, 10.0),  # 每10秒重新采样
    rel_standing_envs=0.02,               # 2%环境静止
    ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-1.0, 1.0),
        lin_vel_y=(-1.0, 1.0),
        ang_vel_z=(-1.0, 1.0),
    ),
)
```

**适用场景**: 自由移动、巡逻、速度控制

---

### 2.2 UniformPose2dCommand
**用途**: 2D 平面导航（到达指定位置和朝向）

**命令维度**: 2-4 (取决于配置)
```python
[x, y]              # 位置模式
[x, y, heading]     # 位置+朝向模式
```

**配置示例**:
```python
from isaaclab.envs.mdp.commands import UniformPose2dCommandCfg

pose_2d = UniformPose2dCommandCfg(
    asset_name="robot",
    resampling_time_range=(15.0, 15.0),
    ranges=UniformPose2dCommandCfg.Ranges(
        pos_x=(-5.0, 5.0),
        pos_y=(-5.0, 5.0),
        heading=(-3.14, 3.14),
    ),
)
```

**适用场景**: 点到点导航、目标到达

---

### 2.3 UniformPoseCommand
**用途**: 6D 位姿控制（机械臂操作任务）

**命令维度**: 7
```python
[x, y, z, qw, qx, qy, qz]  # 位置 + 四元数旋转
```

**配置示例**:
```python
from isaaclab.envs.mdp.commands import UniformPoseCommandCfg

ee_pose = UniformPoseCommandCfg(
    asset_name="robot",
    body_name="end_effector",
    resampling_time_range=(5.0, 5.0),
    ranges=UniformPoseCommandCfg.Ranges(
        pos_x=(0.3, 0.6),
        pos_y=(-0.3, 0.3),
        pos_z=(0.1, 0.5),
        roll=(0.0, 0.0),
        pitch=(0.0, 0.0),
        yaw=(-1.57, 1.57),
    ),
)
```

**适用场景**: 机械臂到达、抓取预备位姿

---

### 2.4 NullCommand
**用途**: 无目标任务（如保持平衡）

**命令维度**: 0

**适用场景**: 不需要外部目标的任务

---

## 3. Command 工作流程

### 3.1 完整时间线

```
Episode 开始 (t=0)
│
├─ CommandManager.__init__()
│  └─ 创建所有 CommandTerm 实例
│
├─ env.reset()
│  └─ CommandManager.reset()
│     ├─ _resample_command(all_envs)  ← 采样初始目标
│     └─ _update_command()             ← 更新相对坐标
│
├─ 训练循环开始
│  │
│  ├─ 每个时间步 (t += dt)
│  │  │
│  │  ├─ 1. policy.forward(obs_t)
│  │  │    └─ obs 包含 command
│  │  │
│  │  ├─ 2. env.step(action_t)
│  │  │    ├─ 执行动作
│  │  │    ├─ 物理仿真
│  │  │    └─ 读取新状态
│  │  │
│  │  ├─ 3. CommandManager.compute(dt)
│  │  │    ├─ time_left -= dt
│  │  │    ├─ if time_left <= 0:
│  │  │    │   └─ _resample_command(expired_envs)
│  │  │    ├─ _update_command()
│  │  │    └─ _update_metrics()
│  │  │
│  │  ├─ 4. RewardManager.compute()
│  │  │    └─ 使用 command 计算奖励
│  │  │
│  │  └─ 5. ObservationManager.compute()
│  │       └─ 包含 command 到观测中
│  │
│  └─ 某些环境终止
│     └─ CommandManager.reset(terminated_envs)
│        ├─ _resample_command(terminated_envs)
│        └─ _update_command()
│
└─ Episode 结束
```

### 3.2 关键时机说明

| 方法 | 调用时机 | 频率 | 目的 |
|------|---------|------|------|
| `__init__` | 环境初始化 | 一次 | 创建缓冲区、获取资产引用 |
| `reset` | Episode 开始 / 环境重置 | 每个 episode 一次 | 采样新目标 |
| `compute` | 每个时间步 | 50-200 Hz | 更新相对坐标、重采样过期命令 |
| `_resample_command` | reset / compute (时间到) | 每 N 秒 | 生成新目标 |
| `_update_command` | reset / compute | 每步 | 更新动态信息（相对坐标等） |
| `_update_metrics` | compute | 每步 | 记录误差等指标 |
| `command` (属性) | 观测/奖励计算时 | 每步多次 | 返回当前命令 |

---

## 4. 创建自定义 Command 完整指南

### 4.1 开发流程概览

```
Step 1: 设计命令结构
   ↓
Step 2: 创建 CommandTerm 子类
   ↓
Step 3: 创建配置类
   ↓
Step 4: 注册到模块
   ↓
Step 5: 在环境中使用
   ↓
Step 6: 创建配套奖励函数
   ↓
Step 7: 测试与调试
```

---

### 4.2 Step 1: 设计命令结构

**问题清单**：
1. 任务的目标是什么？（例如：推物体到目标位置）
2. 需要哪些信息来描述目标？（物体位置、目标位置、距离）
3. 信息在哪个坐标系表示？（世界坐标系 vs 机器人坐标系）
4. 命令是静态的还是动态的？（固定目标 vs 移动目标）
5. 需要多少维度？（尽量紧凑但完整）

**设计示例**（推物体任务）：
```
目标: 让机器人把物体推到指定位置

命令维度: 10
├─ [0:3]: 物体相对机器人的位置 (x, y, z) - 机器人坐标系
├─ [3:6]: 目标相对机器人的位置 (x, y, z) - 机器人坐标系
├─ [6:9]: 物体到目标的方向向量 (dx, dy, dz) - 机器人坐标系
└─ [9]: 物体到目标的距离 (scalar)

为什么用机器人坐标系？
- 策略学习更容易（自我中心视角）
- 与其他观测一致（速度、重力等都在机器人坐标系）
```

---

### 4.3 Step 2: 创建 CommandTerm 子类

**文件位置**: `source/isaaclab/isaaclab/envs/mdp/commands/your_command.py`

#### 必须实现的方法和属性

```python
from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.managers import CommandTerm

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from .commands_cfg import YourCommandCfg


class YourCommand(CommandTerm):
    """您的自定义命令生成器
    
    详细描述命令的含义、用途、坐标系等。
    """

    cfg: YourCommandCfg
    """配置对象的类型提示"""

    def __init__(self, cfg: YourCommandCfg, env: ManagerBasedEnv):
        """初始化命令生成器
        
        在这里做：
        1. 调用父类初始化
        2. 获取需要的资产引用
        3. 创建所有张量缓冲区
        4. 初始化指标字典
        
        Args:
            cfg: 配置对象
            env: 环境对象
        """
        # ===== 1. 调用父类 =====
        super().__init__(cfg, env)
        
        # ===== 2. 获取资产 =====
        # 从场景中获取需要跟踪的资产
        self.robot = env.scene[cfg.robot_asset_name]
        self.object = env.scene[cfg.object_asset_name]
        
        # ===== 3. 创建缓冲区 =====
        # 所有张量必须在正确的设备上
        # shape: (num_envs, ...)
        self.target_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.current_state = torch.zeros(self.num_envs, 4, device=self.device)
        # ... 其他需要的缓冲区
        
        # ===== 4. 初始化指标 =====
        # 用于 TensorBoard 日志记录
        self.metrics["distance_to_target"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["success_rate"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        """字符串表示（用于日志输出）"""
        msg = f"{self.__class__.__name__}:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    @property
    def command(self) -> torch.Tensor:
        """返回当前命令（只读属性）
        
        这是最重要的接口！
        - 被 ObservationManager 调用以包含到观测中
        - 被 RewardManager 调用以计算奖励
        
        Returns:
            命令张量，shape: (num_envs, command_dim)
        
        调用时机:
        - 每次计算观测时（每步一次）
        - 每次计算奖励时（每步可能多次）
        - 高频调用，必须高效！
        """
        # 将所有命令信息拼接成一个张量
        return torch.cat([
            self.target_pos,      # 目标位置
            self.current_state,   # 当前状态
            # ... 其他信息
        ], dim=-1)

    def _resample_command(self, env_ids: Sequence[int]):
        """重新采样命令（生成新目标）
        
        在这里做：
        1. 为指定环境采样新的目标/参数
        2. 使用 torch.rand/uniform/normal 等采样
        3. 遵循配置的范围约束
        
        Args:
            env_ids: 需要重新采样的环境索引
        
        调用时机:
        - reset() 被调用时（所有环境或指定环境）
        - compute() 中时间到期时（自动调用）
        
        频率:
        - Episode 开始时：一次
        - Episode 中：每 resampling_time_range 秒一次
        """
        # 创建随机数生成器（在正确的设备上）
        r = torch.empty(len(env_ids), device=self.device)
        
        # 采样新目标（示例：2D 位置）
        self.target_pos[env_ids, 0] = r.uniform_(
            *self.cfg.ranges.pos_x  # (min, max) from config
        )
        self.target_pos[env_ids, 1] = r.uniform_(
            *self.cfg.ranges.pos_y
        )
        
        # 加上环境原点（使目标在环境局部坐标系中）
        self.target_pos[env_ids, :2] += self._env.scene.env_origins[env_ids, :2]

    def _update_command(self):
        """更新命令（动态信息）
        
        在这里做：
        1. 从资产读取当前状态
        2. 计算相对位置/方向/距离等
        3. 更新所有动态缓冲区
        
        调用时机:
        - 每个时间步（在 compute() 中）
        - reset() 之后
        
        频率: 每步一次（50-200 Hz）
        
        重要：
        - 必须高效（每步都调用）
        - 使用批量 PyTorch 操作
        - 避免循环和 CPU 操作
        """
        # 读取资产状态
        robot_pos = self.robot.data.root_pos_w
        robot_quat = self.robot.data.root_quat_w
        object_pos = self.object.data.root_pos_w
        
        # 计算相对位置（世界坐标系）
        rel_pos_w = self.target_pos - robot_pos[:, :3]
        
        # 转换到机器人坐标系
        from isaaclab.utils.math import quat_apply_inverse
        rel_pos_b = quat_apply_inverse(robot_quat, rel_pos_w)
        
        # 更新命令缓冲区
        self.current_state[:, :3] = rel_pos_b
        
        # 计算距离等其他信息
        self.current_state[:, 3] = torch.norm(rel_pos_w[:, :2], dim=-1)

    def _update_metrics(self):
        """更新指标（用于日志记录）
        
        在这里做：
        1. 计算任务相关的统计信息
        2. 更新 self.metrics 字典
        3. 用于 TensorBoard 可视化
        
        调用时机:
        - 每个时间步（在 compute() 中）
        
        频率: 每步一次
        
        常见指标:
        - 距离误差
        - 成功率
        - 完成时间
        """
        # 计算到目标的距离
        distance = torch.norm(
            self.target_pos - self.robot.data.root_pos_w[:, :3],
            dim=-1
        )
        self.metrics["distance_to_target"] = distance
        
        # 计算成功率（距离小于阈值）
        success = (distance < self.cfg.success_threshold).float()
        self.metrics["success_rate"] = success

    def _set_debug_vis_impl(self, debug_vis: bool):
        """设置调试可视化
        
        在这里做：
        1. 创建可视化标记（第一次调用时）
        2. 设置可见性
        
        Args:
            debug_vis: 是否启用可视化
        
        调用时机:
        - 配置中 debug_vis=True 时
        - 用户手动调用时
        
        可选实现（调试用）
        """
        if debug_vis:
            if not hasattr(self, "visualizer"):
                # 创建可视化标记
                from isaaclab.markers import VisualizationMarkers
                from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG
                
                marker_cfg = BLUE_ARROW_X_MARKER_CFG.replace(
                    prim_path="/Visuals/Command/target"
                )
                self.visualizer = VisualizationMarkers(marker_cfg)
            
            self.visualizer.set_visibility(True)
        else:
            if hasattr(self, "visualizer"):
                self.visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        """调试可视化回调
        
        在这里做：
        1. 更新可视化标记的位置
        2. 每帧调用
        
        Args:
            event: Isaac Sim 事件对象
        
        调用时机:
        - 每个渲染帧（如果 debug_vis=True）
        
        可选实现（调试用）
        """
        # 可视化目标位置
        self.visualizer.visualize(self.target_pos)
```

#### API 调用时机总结

| 方法 | 调用者 | 时机 | 频率 | 目的 |
|------|-------|------|------|------|
| `__init__` | `CommandManager` | 环境创建时 | 一次 | 初始化 |
| `reset` | `CommandManager` | Episode 开始 | 每 episode 一次 | 重置状态 |
| `compute` | `CommandManager` | 每个时间步 | 50-200 Hz | 更新命令 |
| `_resample_command` | `self.reset` / `self.compute` | 时间到期时 | 每 N 秒 | 采样新目标 |
| `_update_command` | `self.reset` / `self.compute` | 每步 | 50-200 Hz | 更新动态信息 |
| `_update_metrics` | `self.compute` | 每步 | 50-200 Hz | 记录指标 |
| `command` 属性 | `ObservationManager` / `RewardManager` | 每步多次 | 100-500 Hz | 获取命令 |
| `_set_debug_vis_impl` | 用户 / 配置 | 调试时 | 一次 | 启用可视化 |
| `_debug_vis_callback` | Isaac Sim | 渲染帧 | 30-60 Hz | 更新可视化 |

---

### 4.4 Step 3: 创建配置类

**文件位置**: `source/isaaclab/isaaclab/envs/mdp/commands/commands_cfg.py`

```python
from dataclasses import MISSING
from isaaclab.managers import CommandTermCfg
from isaaclab.utils import configclass

from .your_command import YourCommand


@configclass
class YourCommandCfg(CommandTermCfg):
    """您的命令生成器配置
    
    详细描述各个参数的含义和默认值。
    """

    # ===== 必须字段 =====
    class_type: type = YourCommand
    """命令类型（指向您的 CommandTerm 子类）"""

    # ===== 任务特定字段 =====
    robot_asset_name: str = MISSING
    """机器人资产名称（必须在场景中存在）"""

    object_asset_name: str = MISSING
    """物体资产名称（如果任务涉及物体）"""

    success_threshold: float = 0.1
    """成功判定阈值（米）"""

    # ===== 范围配置（嵌套类） =====
    @configclass
    class Ranges:
        """命令采样范围
        
        定义 _resample_command 中使用的所有采样范围。
        """
        pos_x: tuple[float, float] = MISSING
        """X 位置范围 (min, max) in meters"""

        pos_y: tuple[float, float] = MISSING
        """Y 位置范围 (min, max) in meters"""

        pos_z: float = 0.0
        """Z 位置（固定值）in meters"""

        # 添加其他需要的范围...

    ranges: Ranges = MISSING
    """采样范围配置（必须提供）"""

    # ===== 可选字段 =====
    # resampling_time_range: tuple[float, float] = (10.0, 10.0)
    # 继承自 CommandTermCfg，可以覆盖

    # debug_vis: bool = False
    # 继承自 CommandTermCfg，可以覆盖
```

**配置类字段说明**：

| 字段 | 类型 | 默认值 | 说明 |
|------|------|-------|------|
| `class_type` | `type` | - | **必须**：指向 CommandTerm 子类 |
| `resampling_time_range` | `tuple[float, float]` | - | **继承**：重采样时间范围（秒） |
| `debug_vis` | `bool` | `False` | **继承**：是否启用调试可视化 |
| 自定义字段 | 任意 | `MISSING` | 任务特定配置 |
| `Ranges` 子类 | `@configclass` | - | 采样范围（推荐模式） |

---

### 4.5 Step 4: 注册到模块

**文件位置**: `source/isaaclab/isaaclab/envs/mdp/commands/__init__.py`

```python
# ===== 1. 导入 CommandTerm 类 =====
from .your_command import YourCommand

# ===== 2. 导入配置类 =====
from .commands_cfg import (
    # ... 其他配置
    YourCommandCfg,
)

# ===== 3. 添加到 __all__ =====
__all__ = [
    # ... 其他项
    "YourCommand",
    "YourCommandCfg",
]
```

---

### 4.6 Step 5: 在环境中使用

**在环境配置中添加命令**:

```python
import isaaclab.envs.mdp as mdp


@configclass
class CommandsCfg:
    """命令配置"""

    # 添加您的自定义命令
    your_command = mdp.YourCommandCfg(
        # 基础配置
        resampling_time_range=(15.0, 15.0),  # 每15秒重新采样
        debug_vis=True,                       # 启用可视化
        
        # 任务特定配置
        robot_asset_name="robot",
        object_asset_name="box",
        success_threshold=0.15,
        
        # 范围配置
        ranges=mdp.YourCommandCfg.Ranges(
            pos_x=(-2.0, 2.0),
            pos_y=(-2.0, 2.0),
            pos_z=0.0,
        ),
    )


@configclass
class MyEnvCfg(ManagerBasedRLEnvCfg):
    """环境配置"""

    # 使用命令配置
    commands: CommandsCfg = CommandsCfg()

    # ... 其他配置
```

**在观测中包含命令**:

```python
@configclass
class ObservationsCfg:
    """观测配置"""

    @configclass
    class PolicyCfg(ObsGroup):
        """策略观测组"""

        # ... 其他观测

        # 添加命令观测
        command_target = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "your_command"},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
```

---

### 4.7 Step 6: 创建配套奖励函数

**文件位置**: 您的项目中的 `custom_rewards.py`

```python
import torch
from isaaclab.envs import ManagerBasedRLEnv


def your_command_reward(
    env: ManagerBasedRLEnv,
    threshold: float,
    command_name: str = "your_command",
) -> torch.Tensor:
    """基于命令的奖励函数
    
    Args:
        env: 环境对象
        threshold: 成功阈值
        command_name: 命令名称
    
    Returns:
        奖励张量，shape: (num_envs,)
    """
    # 获取命令
    command = env.command_manager.get_command(command_name)
    
    # 提取相关信息（例如最后一维是距离）
    distance = command[:, -1]
    
    # 计算奖励（指数衰减）
    reward = torch.exp(-distance / threshold)
    
    return reward
```

**在环境配置中使用**:

```python
@configclass
class RewardsCfg:
    """奖励配置"""

    # 添加命令相关奖励
    command_success = RewTerm(
        func=your_command_reward,  # 导入您的奖励函数
        weight=5.0,
        params={
            "threshold": 0.15,
            "command_name": "your_command",
        },
    )

    # ... 其他奖励
```

---

### 4.8 Step 7: 测试与调试

#### 单元测试

```python
import pytest
import torch
from isaaclab.envs import ManagerBasedRLEnv
from your_module import YourCommand, YourCommandCfg


def test_command_initialization():
    """测试命令初始化"""
    cfg = YourCommandCfg(
        resampling_time_range=(10.0, 10.0),
        robot_asset_name="robot",
        ranges=YourCommandCfg.Ranges(
            pos_x=(-1.0, 1.0),
            pos_y=(-1.0, 1.0),
        ),
    )
    
    # 创建模拟环境
    env = create_mock_env()  # 您的辅助函数
    
    # 创建命令
    command = YourCommand(cfg, env)
    
    # 验证初始化
    assert command.command.shape == (env.num_envs, expected_dim)
    assert command.time_left.shape == (env.num_envs,)


def test_command_resampling():
    """测试命令重采样"""
    command = create_command()  # 您的辅助函数
    
    # 记录初始命令
    initial_command = command.command.clone()
    
    # 重采样
    env_ids = torch.tensor([0, 1, 2], device=command.device)
    command._resample_command(env_ids)
    
    # 验证命令已改变
    assert not torch.allclose(command.command[env_ids], initial_command[env_ids])


def test_command_metrics():
    """测试指标计算"""
    command = create_command()
    
    # 更新指标
    command._update_metrics()
    
    # 验证指标存在且有效
    for key, value in command.metrics.items():
        assert value.shape == (command.num_envs,)
        assert not torch.isnan(value).any()
```

#### 可视化调试

```python
# 在训练脚本中启用调试
env_cfg.commands.your_command.debug_vis = True

# 运行环境
env = gym.make("Your-Task-v0", cfg=env_cfg)

# 观察可视化标记
# - 目标位置应该显示为箭头/球体
# - 每 N 秒应该看到标记移动（重采样）
```

#### 日志监控

```bash
# 使用 TensorBoard 监控指标
tensorboard --logdir logs/

# 查看:
# - command/distance_to_target
# - command/success_rate
# - command/error_*
```

---

## 5. API 参考

### 5.1 CommandTerm 基类

```python
class CommandTerm:
    """命令项基类（所有自定义命令必须继承）"""

    def __init__(self, cfg: CommandTermCfg, env: ManagerBasedEnv):
        """初始化命令项
        
        自动设置的属性:
        - self.cfg: 配置对象
        - self._env: 环境引用
        - self.num_envs: 环境数量
        - self.device: 计算设备
        - self.dt: 时间步长
        - self.time_left: 重采样倒计时
        - self.metrics: 指标字典
        """

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        """重置命令
        
        自动调用:
        1. _resample_command(env_ids)
        2. _update_command()
        3. 重置 metrics
        
        Args:
            env_ids: 要重置的环境索引，None=全部
        
        Returns:
            metrics: 重置后的指标字典
        """

    def compute(self, dt: float) -> dict[str, torch.Tensor]:
        """更新命令（每个时间步调用）
        
        自动执行:
        1. 更新指标
        2. 减少倒计时
        3. 重采样过期命令
        4. 更新命令
        
        Args:
            dt: 时间步长
        
        Returns:
            metrics: 当前指标字典
        """

    @property
    def command(self) -> torch.Tensor:
        """返回当前命令（必须实现！）
        
        Returns:
            命令张量，shape: (num_envs, command_dim)
        """
        raise NotImplementedError

    # ===== 需要实现的方法 =====

    def _resample_command(self, env_ids: Sequence[int]):
        """重采样命令（必须实现！）"""
        raise NotImplementedError

    def _update_command(self):
        """更新命令（必须实现！）"""
        raise NotImplementedError

    def _update_metrics(self):
        """更新指标（可选实现）"""
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        """设置调试可视化（可选实现）"""
        pass

    def _debug_vis_callback(self, event):
        """调试可视化回调（可选实现）"""
        pass
```

### 5.2 CommandManager 接口

```python
class CommandManager:
    """命令管理器（环境自动创建）"""

    def get_command(self, term_name: str) -> torch.Tensor:
        """获取指定命令
        
        Args:
            term_name: 命令名称（配置中的键）
        
        Returns:
            命令张量
        
        使用示例:
            # 在奖励函数中
            velocity_cmd = env.command_manager.get_command("base_velocity")
            
            # 在观测函数中
            push_cmd = env.command_manager.get_command("object_push")
        """

    def get_term(self, term_name: str) -> CommandTerm:
        """获取命令项对象（高级用法）
        
        Args:
            term_name: 命令名称
        
        Returns:
            CommandTerm 对象
        """

    def compute(self, dt: float) -> dict[str, dict[str, torch.Tensor]]:
        """更新所有命令（环境自动调用）"""

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, dict[str, float]]:
        """重置所有命令（环境自动调用）"""
```

### 5.3 常用工具函数

```python
# ===== 坐标变换 =====
from isaaclab.utils.math import (
    quat_apply,              # 四元数旋转向量
    quat_apply_inverse,      # 四元数逆旋转向量
    quat_from_euler_xyz,     # 欧拉角转四元数
    wrap_to_pi,              # 角度归一化到 [-π, π]
)

# ===== 采样函数 =====
from isaaclab.utils.math import sample_uniform, sample_cylinder

# ===== 可视化 =====
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import (
    BLUE_ARROW_X_MARKER_CFG,
    GREEN_ARROW_X_MARKER_CFG,
    RED_ARROW_X_MARKER_CFG,
    FRAME_MARKER_CFG,
)
```

---

## 6. 示例：ObjectPushCommand 实现

### 6.1 完整代码

请参考项目中的 `object_push_command.py` 和相关配置。

### 6.2 关键设计决策

1. **命令维度 (10维)**:
   ```
   [object_pos_b(3), target_pos_b(3), direction_b(3), distance(1)]
   ```
   - 提供冗余信息帮助学习
   - 距离单独提供便于奖励计算

2. **机器人坐标系**:
   - 策略更容易学习自我中心视角
   - 与速度、重力等观测一致

3. **每步更新相对位置**:
   - 目标在世界坐标系固定
   - 相对位置每步计算（机器人在移动）

4. **目标在环境原点周围采样**:
   - 确保目标在环境范围内
   - 避免目标在其他环境中

---

## 7. 调试与最佳实践

### 7.1 常见错误及解决方法

| 错误 | 症状 | 原因 | 解决方法 |
|------|------|------|---------|
| **维度不匹配** | `RuntimeError: shape mismatch` | 命令维度与观测配置不符 | 检查 `command.shape[1]` 与预期一致 |
| **设备不匹配** | `RuntimeError: device mismatch` | 张量在 CPU，环境在 GPU | 所有张量创建时指定 `device=self.device` |
| **NaN 值** | 奖励或观测为 NaN | 除零、无效坐标变换 | 添加 `eps=1e-6`，检查四元数归一化 |
| **命令不更新** | 可视化标记不移动 | 忘记调用 `_update_command` | 确保 `compute()` 中调用 |
| **内存泄漏** | GPU 内存持续增长 | 每步创建新张量 | 复用缓冲区，使用 `.copy_()` 或 `[]=` |
| **可视化不显示** | 标记不可见 | Prim 路径冲突 | 使用唯一的 `prim_path` |

### 7.2 性能优化

```python
# ❌ 慢：循环和 CPU 操作
for i in range(self.num_envs):
    distance[i] = np.linalg.norm(pos[i] - target[i])

# ✅ 快：批量 GPU 操作
distance = torch.norm(pos - target, dim=-1)

# ❌ 慢：每步创建新张量
self.command_buffer = torch.cat([...])

# ✅ 快：预分配并复用
self.command_buffer[:, :3] = object_pos
self.command_buffer[:, 3:6] = target_pos

# ❌ 慢：从 GPU 读取到 CPU
if self.command[0, 0].item() > 0:  # CPU sync!
    ...

# ✅ 快：保持在 GPU
mask = self.command[:, 0] > 0
valid_envs = mask.nonzero().flatten()
```

### 7.3 调试检查清单

- [ ] 所有张量在正确的设备上（`device=self.device`）
- [ ] 命令维度正确（`command.shape == (num_envs, expected_dim)`）
- [ ] 坐标系一致（世界系 vs 机器人系）
- [ ] 采样范围合理（不超出环境边界）
- [ ] 四元数已归一化（`quat_norm == 1.0`）
- [ ] 重采样时间正确（`time_left` 初始化）
- [ ] 指标字典完整（`metrics` 包含所有键）
- [ ] 可视化路径唯一（`prim_path` 不冲突）
- [ ] 无 NaN/Inf 值（使用 `torch.isnan().any()` 检查）

### 7.4 测试建议

1. **小规模测试**: 先用 `num_envs=4` 测试
2. **单步调试**: 打印每个方法的输入输出
3. **可视化验证**: 启用 `debug_vis=True` 检查目标位置
4. **指标监控**: 使用 TensorBoard 观察趋势
5. **边界测试**: 测试极端采样值（min/max）

---

## 8. 常见问题

### Q1: 命令应该在世界坐标系还是机器人坐标系？

**A**: 取决于任务，但推荐机器人坐标系：
- **优点**: 策略学习更容易（自我中心视角）
- **缺点**: 需要每步更新坐标变换
- **方法**: 目标在世界系存储，command 属性中转换到机器人系

### Q2: 何时重采样命令？

**A**: 配置 `resampling_time_range`:
- **固定目标**: `(math.inf, math.inf)` - 整个 episode 不变
- **动态目标**: `(10.0, 10.0)` - 每10秒换一次
- **随机动态**: `(5.0, 15.0)` - 5-15秒随机换一次

### Q3: 如何处理多个物体？

**A**: 两种方案：
1. **批量处理**: 命令包含所有物体信息（维度增加）
2. **单物体**: 每个 episode 只关注一个物体（随机选择）

### Q4: 命令维度太大怎么办？

**A**: 优化策略：
1. 只包含必要信息（避免冗余）
2. 使用紧凑表示（方向向量 vs 完整位姿）
3. 考虑使用嵌入网络（命令编码器）

### Q5: 如何实现动态移动目标？

**A**: 在 `_update_command()` 中更新目标位置：
```python
def _update_command(self):
    # 更新目标位置（例如匀速运动）
    self.target_pos += self.target_velocity * self.dt
    # ... 然后计算相对位置
```

### Q6: 多个命令如何交互？

**A**: 命令是独立的，通过观测组合：
```python
# 同时使用速度命令和推动命令
commands:
    base_velocity: ...
    object_push: ...

observations:
    velocity_cmd = generated_commands("base_velocity")
    push_cmd = generated_commands("object_push")
```

### Q7: 如何实现层次化命令？

**A**: 创建高层命令和低层命令：
```python
# 高层：导航点序列
class WaypointCommand(CommandTerm):
    # 返回下一个导航点

# 低层：速度命令（基于当前导航点）
class VelocityCommand(CommandTerm):
    def _update_command(self):
        waypoint = self.env.command_manager.get_command("waypoint")
        # 计算朝向 waypoint 的速度
```

---

## 9. 附录

### 9.1 完整示例项目结构

```
your_project/
├── envs/
│   ├── push_task_env.py           # 环境定义
│   └── push_task_env_cfg.py       # 环境配置
├── mdp/
│   ├── commands/
│   │   ├── __init__.py
│   │   ├── object_push_command.py # 命令实现
│   │   └── commands_cfg.py        # 命令配置
│   ├── rewards/
│   │   ├── __init__.py
│   │   └── push_rewards.py        # 奖励函数
│   └── observations/
│       ├── __init__.py
│       └── push_observations.py   # 观测函数
├── scripts/
│   ├── train.py                   # 训练脚本
│   └── play.py                    # 测试脚本
└── tests/
    ├── test_command.py            # 单元测试
    └── test_env.py                # 环境测试
```

### 9.2 相关资源

- **Isaac Lab 文档**: https://isaac-sim.github.io/IsaacLab/
- **源码**: `source/isaaclab/isaaclab/envs/mdp/commands/`
- **示例任务**: `source/isaaclab_tasks/isaaclab_tasks/manager_based/`
- **论文**: "Learning Agile and Dynamic Motor Skills for Legged Robots" (RSL ETH)

### 9.3 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| 1.0 | 2025-11-06 | 初始版本 |

---

## 结语

Command 系统是 Isaac Lab 实现目标条件强化学习的核心机制。通过本教程，您应该能够：

✅ 理解 Command 的工作原理和调用时机  
✅ 创建自定义的 Command 类型  
✅ 正确实现所有必需的 API  
✅ 调试和优化 Command 性能  
✅ 集成 Command 到完整的 RL 训练流程  

祝您训练顺利！🚀

---

**有问题？**
- 查看源码: `source/isaaclab/isaaclab/envs/mdp/commands/`
- 参考示例: `velocity_command.py`, `pose_command.py`
- 搜索论坛: Isaac Sim / Isaac Lab Community

**贡献**
如果您发现文档错误或有改进建议，欢迎提交 PR！
