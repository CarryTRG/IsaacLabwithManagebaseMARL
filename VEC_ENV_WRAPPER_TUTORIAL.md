# 向量化环境包装器 (VecEnv Wrapper) 教程

> **作者**: 自动生成  
> **目的**: 理解向量化环境的概念、设计原理和实现方式，为未来自定义封装提供参考  
> **适用版本**: Isaac Lab 1.0+ (基于 `isaaclab_rl/rsl_rl/vecenv_wrapper.py`)

---

## 📚 目录

1. [什么是向量化环境](#1-什么是向量化环境)
2. [标准Gym环境 vs 向量化环境](#2-标准gym环境-vs-向量化环境)
3. [RslRlVecEnvWrapper 深度解析](#3-rslrlvecenvwrapper-深度解析)
4. [关键设计模式](#4-关键设计模式)
5. [批量操作与张量处理](#5-批量操作与张量处理)
6. [如何自定义VecEnv包装器](#6-如何自定义vecenv包装器)
7. [常见问题与调试](#7-常见问题与调试)

---

## 1. 什么是向量化环境

### 1.1 核心概念

**向量化环境 (Vectorized Environment)** 是一种同时管理多个并行环境实例的环境类型。

```
标准Gym环境:          向量化环境:
+---------+           +---------+---------+---------+-----+---------+
|  Env 1  |           | Env 1   | Env 2   | Env 3   | ... | Env N   |
+---------+           +---------+---------+---------+-----+---------+
  单个交互              并行批量交互 (N=4096 in Isaac Lab)
```

### 1.2 为什么需要向量化

**性能优势**:
- **GPU并行**: Isaac Sim可以在单张GPU上同时运行4096+环境
- **样本效率**: 一次step获取N个样本，训练速度提升N倍
- **内存优化**: 共享物理场景和渲染资源

**训练优势**:
- **经验回放**: PPO等算法需要大量经验数据
- **探索多样性**: 不同环境同时探索不同策略
- **稳定性**: 批量统计减少梯度方差

### 1.3 行为表现差异

| 方法 | 标准Gym环境 | 向量化环境 |
|------|------------|-----------|
| `reset()` | 返回 `(obs, info)` | 返回 `(TensorDict, info)` |
| `step(action)` | 输入单个动作 `(action_dim,)` | 输入批量动作 `(num_envs, action_dim)` |
| `step()` 输出 | `(obs, reward, term, trunc, info)` | `(TensorDict, rewards, dones, info)` |
| 观测数据类型 | `dict[str, np.ndarray]` | `TensorDict` (批量字典) |
| 奖励形状 | `float` | `torch.Tensor` shape `(num_envs,)` |
| 完成标志 | `bool` (terminated/truncated) | `torch.Tensor` shape `(num_envs,)` |

---

## 2. 标准Gym环境 vs 向量化环境

### 2.1 标准Gym交互循环

```python
import gymnasium as gym

env = gym.make("CartPole-v1")
obs, info = env.reset()

for step in range(1000):
    action = policy(obs)  # 单个动作
    obs, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        obs, info = env.reset()
```

**特点**:
- 串行执行，一次只处理一个环境
- 观测/动作都是单个样本
- 每步只获取一个transition

### 2.2 向量化环境交互循环

```python
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

env = ManagerBasedRLEnv(cfg)
env = RslRlVecEnvWrapper(env, clip_actions=1.0)

obs_dict, info = env.reset()  # 返回TensorDict

for step in range(1000):
    # 批量动作 shape: (num_envs, action_dim)
    actions = policy(obs_dict)  
    
    # 批量交互
    obs_dict, rewards, dones, info = env.step(actions)
    # obs_dict: TensorDict with batch_size=[num_envs]
    # rewards: torch.Tensor shape (num_envs,)
    # dones: torch.Tensor shape (num_envs,)
```

**特点**:
- 并行执行，一次处理N个环境
- 观测/动作都是批量张量
- 每步获取N个transitions（N=4096时，一次step相当于4096次串行step）

---

## 3. RslRlVecEnvWrapper 深度解析

### 3.1 类继承关系

```python
from rsl_rl.env import VecEnv  # RSL-RL定义的抽象接口

class RslRlVecEnvWrapper(VecEnv):
    """将Isaac Lab环境适配到RSL-RL的向量化接口"""
    
    def __init__(self, env: ManagerBasedRLEnv | DirectRLEnv, 
                 clip_actions: float | None = None):
        # ...
```

**关键点**:
- 继承自 `rsl_rl.env.VecEnv`（RSL-RL库定义的接口）
- **不是** 继承自 `gym.Wrapper`（注意这是非标准设计）
- 必须是包装器链的**最后一层**（因为不遵循Gym接口）

### 3.2 初始化流程

```python
def __init__(self, env, clip_actions=None):
    # 1. 检查环境类型
    if not isinstance(env.unwrapped, (ManagerBasedRLEnv, DirectRLEnv)):
        raise ValueError("必须是Isaac Lab环境")
    
    # 2. 存储底层环境
    self.env = env
    self.clip_actions = clip_actions
    
    # 3. 提取关键信息
    self.num_envs = env.unwrapped.num_envs        # 并行环境数量
    self.device = env.unwrapped.device            # "cuda:0"
    self.max_episode_length = env.unwrapped.max_episode_length
    
    # 4. 获取动作维度
    if hasattr(env.unwrapped, "action_manager"):
        self.num_actions = env.unwrapped.action_manager.total_action_dim
    else:
        self.num_actions = gym.spaces.flatdim(env.unwrapped.single_action_space)
    
    # 5. 修改动作空间（如果需要裁剪）
    self._modify_action_space()
    
    # 6. 调用reset（RSL-RL runner不会主动调用reset）
    self.env.reset()
```

**关键设计决策**:
- 在 `__init__` 中自动调用 `reset()`（因为RSL-RL的训练器不会调用）
- 支持动作裁剪（`clip_actions` 参数）
- 从底层环境提取所有配置信息

### 3.3 核心方法实现

#### reset() - 环境重置

```python
def reset(self) -> tuple[TensorDict, dict]:
    # 调用底层环境的reset
    obs_dict, extras = self.env.reset()
    
    # 将观测字典包装为TensorDict
    return TensorDict(obs_dict, batch_size=[self.num_envs]), extras
```

**TensorDict 的作用**:
- 批量存储多个观测项（如 `policy`, `critic`, `proprio`）
- 自动管理批次维度 `[num_envs, ...]`
- 支持字典式访问但保持张量特性

**示例**:
```python
obs_dict = {
    "policy": torch.tensor(shape=(4096, 48)),  # 4096个环境的策略观测
    "critic": torch.tensor(shape=(4096, 235))  # 4096个环境的评论家观测
}
tensor_dict = TensorDict(obs_dict, batch_size=[4096])
```

#### step() - 单步交互

```python
def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    # 1. 裁剪动作（如果配置了clip_actions）
    if self.clip_actions is not None:
        actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
    
    # 2. 调用底层环境的step
    obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
    
    # 3. 计算dones（兼容RSL-RL）
    dones = (terminated | truncated).to(dtype=torch.long)
    #       ^^^^^^^^^^^^^^^^^^^^^^^^
    #       将两个bool合并为一个done信号
    
    # 4. 处理无限视野任务的time_out信息
    if not self.unwrapped.cfg.is_finite_horizon:
        extras["time_outs"] = truncated
        #                     ^^^^^^^^^
        #                     记录哪些环境因超时而结束（而非失败）
    
    # 5. 返回批量结果
    return TensorDict(obs_dict, batch_size=[self.num_envs]), rew, dones, extras
```

**关键转换**:
| Isaac Lab环境输出 | RSL-RL期望输入 |
|------------------|---------------|
| `terminated` (bool张量) | `dones` (long张量) |
| `truncated` (bool张量) | 合并到 `dones` |
| `obs_dict` (dict) | `TensorDict` |

#### get_observations() - 获取当前观测

```python
def get_observations(self) -> TensorDict:
    """不调用step，直接获取当前状态的观测"""
    if hasattr(self.unwrapped, "observation_manager"):
        obs_dict = self.unwrapped.observation_manager.compute()
    else:
        obs_dict = self.unwrapped._get_observations()
    
    return TensorDict(obs_dict, batch_size=[self.num_envs])
```

**使用场景**:
- 训练开始前获取初始观测
- 调试时查看当前状态
- 不触发环境状态更新的观测查询

### 3.4 属性管理

#### 直接透传的属性

```python
@property
def cfg(self) -> object:
    """返回底层环境的配置对象"""
    return self.unwrapped.cfg

@property
def observation_space(self) -> gym.Space:
    return self.env.observation_space

@property
def action_space(self) -> gym.Space:
    return self.env.action_space

@property
def unwrapped(self) -> ManagerBasedRLEnv | DirectRLEnv:
    """穿透所有包装器，返回最底层的环境"""
    return self.env.unwrapped
```

#### 特殊处理的属性: episode_length_buf

```python
@property
def episode_length_buf(self) -> torch.Tensor:
    """当前每个环境的回合长度"""
    return self.unwrapped.episode_length_buf

@episode_length_buf.setter
def episode_length_buf(self, value: torch.Tensor):
    """允许外部修改回合长度（用于随机初始化）"""
    self.unwrapped.episode_length_buf = value
```

**为什么需要setter?**
- RSL-RL的训练器会随机初始化回合长度
- 这样可以避免所有环境同时重置（破坏并行多样性）
- 示例: `env.episode_length_buf = torch.randint(0, max_length, (num_envs,))`

### 3.5 动作空间修改

```python
def _modify_action_space(self):
    """根据clip_actions修改动作空间范围"""
    if self.clip_actions is None:
        return
    
    # 修改单个环境的动作空间
    self.env.unwrapped.single_action_space = gym.spaces.Box(
        low=-self.clip_actions, 
        high=self.clip_actions, 
        shape=(self.num_actions,)
    )
    
    # 批量化动作空间
    self.env.unwrapped.action_space = gym.vector.utils.batch_space(
        self.env.unwrapped.single_action_space, 
        self.num_envs
    )
```

**示例**:
- 原始动作空间: `Box(-∞, +∞, (12,))`
- `clip_actions=1.0` 后: `Box(-1.0, +1.0, (12,))`
- 批量化后: `Box(-1.0, +1.0, (4096, 12))`

---

## 4. 关键设计模式

### 4.1 Adapter Pattern (适配器模式)

```python
┌─────────────────────┐
│  RSL-RL 训练器      │
│  期望: VecEnv接口   │
└─────────┬───────────┘
          │
          │ 调用 step(), reset()
          ↓
┌─────────────────────┐
│ RslRlVecEnvWrapper  │  ← 适配器
│ 转换数据格式        │
└─────────┬───────────┘
          │
          │ 转换为Gym接口
          ↓
┌─────────────────────┐
│ ManagerBasedRLEnv   │
│ Isaac Lab环境       │
└─────────────────────┘
```

**核心职责**:
- 数据格式转换 (dict ↔ TensorDict)
- 接口适配 (VecEnv ↔ Gym)
- 信号合并 (terminated + truncated → dones)

### 4.2 Decorator Pattern (装饰器模式)

```python
env = ManagerBasedRLEnv(cfg)       # 原始环境
env = SomeWrapper(env)             # 添加功能（如观测归一化）
env = RslRlVecEnvWrapper(env)      # 最后一层：格式转换
```

**注意事项**:
- `RslRlVecEnvWrapper` 必须是最后一层
- 因为它不遵循 `gym.Wrapper` 接口
- 后续包装器需要适配 `TensorDict` 输出

### 4.3 Facade Pattern (门面模式)

```python
class RslRlVecEnvWrapper:
    @property
    def num_envs(self):
        return self.unwrapped.num_envs  # 隐藏底层访问路径
    
    @property
    def device(self):
        return self.unwrapped.device
```

**优势**:
- 简化外部访问（不需要知道 `env.unwrapped.num_envs`）
- 统一接口（即使底层实现变化）

---

## 5. 批量操作与张量处理

### 5.1 观测批处理

**Isaac Lab环境输出**:
```python
obs_dict = {
    "policy": torch.tensor(shape=(4096, 48), device="cuda:0"),
    "critic": torch.tensor(shape=(4096, 235), device="cuda:0")
}
```

**转换为TensorDict**:
```python
from tensordict import TensorDict

obs = TensorDict(obs_dict, batch_size=[4096])

# 访问方式
obs["policy"]         # shape: (4096, 48)
obs.batch_size       # [4096]
obs.device           # cuda:0

# 索引操作
obs[0]               # 第一个环境的观测 (TensorDict with batch_size=[])
obs[0:10]            # 前10个环境的观测 (TensorDict with batch_size=[10])
```

### 5.2 动作批处理

**网络输出**:
```python
# 策略网络同时处理所有环境的观测
actions = actor_network(obs["policy"])  # shape: (4096, 12)

# 传入环境
obs, rewards, dones, info = env.step(actions)
```

**内部处理**:
```python
# 在Isaac Sim中，这个动作会被分发到4096个机器人
robot_1.apply_action(actions[0])
robot_2.apply_action(actions[1])
# ...
robot_4096.apply_action(actions[4095])
```

### 5.3 奖励和完成标志批处理

```python
# 奖励
rewards: torch.Tensor = torch.tensor(shape=(4096,), device="cuda:0")
mean_reward = rewards.mean()
total_reward = rewards.sum()

# 完成标志
dones: torch.Tensor = torch.tensor(shape=(4096,), dtype=torch.long)
#                                                         ^^^^^^^
#                                                         注意类型是long，不是bool
num_done = dones.sum()  # 有多少个环境结束
done_indices = torch.where(dones > 0)[0]  # 哪些环境结束了
```

### 5.4 自动重置机制

```python
# Isaac Lab会自动重置完成的环境
# 不需要手动检查dones并调用reset

for step in range(1000):
    obs, rewards, dones, info = env.step(actions)
    
    # 已经结束的环境会在下一步自动重置
    # 不需要：
    # if dones.any():
    #     env.reset()  # ❌ 不需要这样做
```

**内部实现**:
```python
# 在 ManagerBasedRLEnv.step() 中
reset_env_ids = dones.nonzero(as_tuple=False).squeeze(-1)
if len(reset_env_ids) > 0:
    self._reset_idx(reset_env_ids)  # 只重置完成的环境
```

---

## 6. 如何自定义VecEnv包装器

### 6.1 基础模板

```python
from rsl_rl.env import VecEnv
from tensordict import TensorDict
import torch

class CustomVecEnvWrapper(VecEnv):
    """自定义向量化环境包装器"""
    
    def __init__(self, env):
        self.env = env
        
        # 提取环境信息
        self.num_envs = env.unwrapped.num_envs
        self.device = env.unwrapped.device
        self.max_episode_length = env.unwrapped.max_episode_length
        
        # 获取动作维度
        if hasattr(env.unwrapped, "action_manager"):
            self.num_actions = env.unwrapped.action_manager.total_action_dim
        else:
            self.num_actions = gym.spaces.flatdim(env.unwrapped.single_action_space)
        
        # 初始化
        self.env.reset()
    
    @property
    def unwrapped(self):
        return self.env.unwrapped
    
    @property
    def cfg(self):
        return self.unwrapped.cfg
    
    def reset(self) -> tuple[TensorDict, dict]:
        obs_dict, extras = self.env.reset()
        
        # 在这里添加自定义处理
        obs_dict = self._process_observations(obs_dict)
        
        return TensorDict(obs_dict, batch_size=[self.num_envs]), extras
    
    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        # 预处理动作
        actions = self._process_actions(actions)
        
        # 执行环境交互
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        
        # 后处理
        obs_dict = self._process_observations(obs_dict)
        rew = self._process_rewards(rew)
        
        # 计算dones
        dones = (terminated | truncated).to(dtype=torch.long)
        
        return TensorDict(obs_dict, batch_size=[self.num_envs]), rew, dones, extras
    
    def _process_observations(self, obs_dict):
        """自定义观测处理"""
        # 例如：添加噪声、归一化等
        return obs_dict
    
    def _process_actions(self, actions):
        """自定义动作处理"""
        # 例如：动作平滑、裁剪等
        return actions
    
    def _process_rewards(self, rewards):
        """自定义奖励处理"""
        # 例如：奖励缩放、奖励塑形等
        return rewards
```

### 6.2 实用案例: 观测归一化包装器

```python
class ObservationNormalizationWrapper(VecEnv):
    """运行时观测归一化"""
    
    def __init__(self, env, epsilon=1e-8):
        super().__init__()
        self.env = env
        self.epsilon = epsilon
        
        # 统计量（运行均值/方差）
        self.obs_rms = {}
        for key in env.observation_space.keys():
            obs_shape = env.observation_space[key].shape
            self.obs_rms[key] = RunningMeanStd(shape=obs_shape)
        
        # 提取环境信息
        self.num_envs = env.unwrapped.num_envs
        self.device = env.unwrapped.device
        self.max_episode_length = env.unwrapped.max_episode_length
        
        self.env.reset()
    
    def _normalize_obs(self, obs_dict):
        """归一化观测"""
        normalized_obs = {}
        for key, obs in obs_dict.items():
            # 更新统计量
            self.obs_rms[key].update(obs)
            
            # 归一化
            mean = torch.tensor(self.obs_rms[key].mean, device=self.device)
            std = torch.sqrt(torch.tensor(self.obs_rms[key].var, device=self.device) + self.epsilon)
            normalized_obs[key] = (obs - mean) / std
        
        return normalized_obs
    
    def reset(self):
        obs_dict, extras = self.env.reset()
        obs_dict = self._normalize_obs(obs_dict)
        return TensorDict(obs_dict, batch_size=[self.num_envs]), extras
    
    def step(self, actions):
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        obs_dict = self._normalize_obs(obs_dict)
        dones = (terminated | truncated).to(dtype=torch.long)
        return TensorDict(obs_dict, batch_size=[self.num_envs]), rew, dones, extras
```

### 6.3 实用案例: 奖励缩放包装器

```python
class RewardScalingWrapper(VecEnv):
    """奖励缩放和裁剪"""
    
    def __init__(self, env, scale_factor=0.01, clip_range=(-10.0, 10.0)):
        self.env = env
        self.scale_factor = scale_factor
        self.clip_min, self.clip_max = clip_range
        
        self.num_envs = env.unwrapped.num_envs
        self.device = env.unwrapped.device
        self.max_episode_length = env.unwrapped.max_episode_length
        
        self.env.reset()
    
    def step(self, actions):
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        
        # 缩放奖励
        rew = rew * self.scale_factor
        
        # 裁剪奖励
        rew = torch.clamp(rew, self.clip_min, self.clip_max)
        
        dones = (terminated | truncated).to(dtype=torch.long)
        return TensorDict(obs_dict, batch_size=[self.num_envs]), rew, dones, extras
```

### 6.4 使用自定义包装器

```python
from omni.isaac.lab.envs import ManagerBasedRLEnv

# 创建环境
env = ManagerBasedRLEnv(cfg)

# 应用自定义包装器（顺序很重要！）
env = ObservationNormalizationWrapper(env)
env = RewardScalingWrapper(env, scale_factor=0.01)
env = RslRlVecEnvWrapper(env, clip_actions=1.0)  # 必须最后

# 训练
ppo_runner = OnPolicyRunner(env, train_cfg.to_dict(), device=env.device)
ppo_runner.learn()
```

---

## 7. 常见问题与调试

### 7.1 问题: TensorDict类型错误

**错误信息**:
```
TypeError: expected TensorDict, got dict
```

**原因**:
- 忘记在返回观测时包装为 `TensorDict`
- 某些包装器破坏了TensorDict结构

**解决方案**:
```python
# ❌ 错误
def reset(self):
    obs_dict, extras = self.env.reset()
    return obs_dict, extras  # 返回了dict

# ✅ 正确
def reset(self):
    obs_dict, extras = self.env.reset()
    return TensorDict(obs_dict, batch_size=[self.num_envs]), extras
```

### 7.2 问题: 包装器顺序导致错误

**错误示例**:
```python
env = ManagerBasedRLEnv(cfg)
env = RslRlVecEnvWrapper(env)       # 第一层
env = CustomNormalizationWrapper(env)  # 第二层 ❌

# CustomNormalizationWrapper期望Gym接口，但收到的是VecEnv接口
```

**正确顺序**:
```python
env = ManagerBasedRLEnv(cfg)
env = CustomNormalizationWrapper(env)  # 先应用Gym兼容的包装器
env = RslRlVecEnvWrapper(env)          # 最后应用VecEnv包装器
```

**原则**:
1. Gym兼容的包装器在前
2. `RslRlVecEnvWrapper` 必须在最后

### 7.3 问题: dones类型不匹配

**错误信息**:
```
RuntimeError: expected dtype Long but got Bool
```

**原因**:
- RSL-RL期望 `dones` 是 `torch.long` 类型
- Isaac Lab返回的 `terminated` 和 `truncated` 是 `bool` 类型

**解决方案**:
```python
# ❌ 错误
dones = terminated | truncated  # 结果是bool

# ✅ 正确
dones = (terminated | truncated).to(dtype=torch.long)
```

### 7.4 问题: 观测维度不匹配

**错误信息**:
```
RuntimeError: The size of tensor a (48) must match the size of tensor b (235)
```

**原因**:
- 策略网络期望 `obs["policy"]` 但收到的是 `obs["critic"]`
- TensorDict的key访问错误

**调试方法**:
```python
# 检查TensorDict内容
obs_dict, _ = env.reset()
print(obs_dict.keys())        # 查看所有观测key
print(obs_dict["policy"].shape)  # 查看具体维度

# 检查环境配置
print(env.cfg.observations.policy)  # 查看策略观测的配置
```

### 7.5 调试技巧

#### 添加日志包装器

```python
class LoggingWrapper(VecEnv):
    """记录环境交互的详细信息"""
    
    def step(self, actions):
        print(f"[DEBUG] Actions shape: {actions.shape}")
        print(f"[DEBUG] Actions range: [{actions.min()}, {actions.max()}]")
        
        obs, rew, dones, info = self.env.step(actions)
        
        print(f"[DEBUG] Observations keys: {obs.keys()}")
        print(f"[DEBUG] Rewards mean: {rew.mean()}")
        print(f"[DEBUG] Dones count: {dones.sum()}/{self.num_envs}")
        
        return obs, rew, dones, info
```

#### 检查环境状态

```python
# 检查当前状态
obs = env.get_observations()
print(f"Current observations: {obs}")

# 检查回合长度
print(f"Episode lengths: {env.episode_length_buf}")
print(f"Mean episode length: {env.episode_length_buf.float().mean()}")

# 检查环境配置
print(f"Num envs: {env.num_envs}")
print(f"Action dim: {env.num_actions}")
print(f"Max episode length: {env.max_episode_length}")
```

#### 验证包装器链

```python
def inspect_wrapper_chain(env):
    """打印包装器链"""
    current = env
    depth = 0
    while hasattr(current, 'env'):
        print(f"{'  ' * depth}↓ {type(current).__name__}")
        current = current.env
        depth += 1
    print(f"{'  ' * depth}↓ {type(current).__name__} (unwrapped)")

# 使用
inspect_wrapper_chain(env)
# 输出示例:
# ↓ RslRlVecEnvWrapper
#   ↓ CustomNormalizationWrapper
#     ↓ ManagerBasedRLEnv (unwrapped)
```

---

## 📖 延伸阅读

- **Isaac Lab文档**: [Manager-Based Environments](https://isaac-sim.github.io/IsaacLab/main/source/tutorials/03_envs/create_manager_base_env.html)
- **RSL-RL源码**: [rsl_rl/env/vec_env.py](https://github.com/leggedrobotics/rsl_rl/blob/master/rsl_rl/env/vec_env.py)
- **TensorDict文档**: [tensordict.readthedocs.io](https://pytorch.org/tensordict/)
- **Gym文档**: [Wrappers](https://gymnasium.farama.org/api/wrappers/)

---

## 🎯 总结

**向量化环境的核心价值**:
1. **性能**: 并行化训练，4096倍加速
2. **样本效率**: 一次交互获得大量样本
3. **稳定性**: 批量统计降低方差

**RslRlVecEnvWrapper的关键功能**:
1. **格式转换**: dict → TensorDict
2. **接口适配**: Gym → RSL-RL VecEnv
3. **信号处理**: terminated/truncated → dones
4. **动作裁剪**: 可选的动作范围限制

**自定义包装器的注意事项**:
1. 继承自 `rsl_rl.env.VecEnv`
2. 返回 `TensorDict` 而非普通dict
3. `dones` 必须是 `torch.long` 类型
4. 包装器顺序：Gym兼容包装器在前，VecEnv包装器在后

**未来自定义建议**:
- 先从简单的功能包装器开始（如动作缩放、奖励归一化）
- 参考 `RslRlVecEnvWrapper` 的实现模式
- 使用日志和断言验证数据流
- 编写单元测试确保包装器正确性

---

**祝你在自定义向量化环境的道路上顺利！🚀**
