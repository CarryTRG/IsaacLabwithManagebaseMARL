# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
【Actor-Critic网络 - 中文注释版】
这是RSL-RL库的核心网络模块，定义了Actor-Critic架构

主要职责：
1. 定义Actor网络（策略网络）- 输出动作分布
2. 定义Critic网络（价值网络）- 估计状态价值
3. 管理观测归一化
4. 处理动作采样和对数概率计算

【如何自定义网络结构】：
继承此类并重写以下方法：
- __init__: 定义自己的网络层
- act: 定义动作采样逻辑
- evaluate: 定义价值估计逻辑
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.networks import MLP, EmpiricalNormalization


class ActorCritic(nn.Module):
    """
    Actor-Critic网络模块
    
    这是标准的Actor-Critic架构：
    - Actor（演员）：学习策略π(a|s)，输出给定状态下的动作分布
    - Critic（评论家）：学习价值函数V(s)，估计状态的期望回报
    
    【网络结构】：
    Actor: obs -> [归一化] -> MLP -> 动作均值 -> 添加噪声 -> 动作分布
    Critic: obs -> [归一化] -> MLP -> 状态价值
    
    【如何替换为自定义网络】：
    1. 继承此类
    2. 在__init__中定义自己的网络（如CNN、Transformer等）
    3. 重写act和evaluate方法以使用新网络
    4. 在配置文件中指定class_name为你的自定义类名
    """
    
    is_recurrent = False  # 标记这不是循环网络（RNN/LSTM）

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        """
        初始化Actor-Critic网络
        
        参数:
            obs: 观测字典（TensorDict），包含不同观测组
            obs_groups: 观测组映射，例如：
                {
                    "policy": ["policy"],  # Actor使用的观测
                    "critic": ["policy", "privileged"]  # Critic使用的观测（可包含额外信息）
                }
            num_actions: 动作维度
            actor_obs_normalization: 是否归一化Actor输入
            critic_obs_normalization: 是否归一化Critic输入
            actor_hidden_dims: Actor隐藏层维度，例如[256, 256, 256]表示3层MLP
            critic_hidden_dims: Critic隐藏层维度
            activation: 激活函数（"elu", "relu", "tanh"等）
            init_noise_std: 初始动作噪声标准差（用于探索）
            noise_std_type: 噪声类型（"scalar"或"log"）
        
        【重要】：如果要使用CNN或其他网络：
        1. 不要使用默认的MLP，而是定义自己的网络
        2. 确保网络输入输出维度正确
        3. 保持接口一致（act, evaluate等方法）
        """
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()

        # 获取观测维度
        # get the observation dimensions
        self.obs_groups = obs_groups
        
        # 计算Actor的观测维度（将多个观测组拼接）
        num_actor_obs = 0
        for obs_group in obs_groups["policy"]:
            assert len(obs[obs_group].shape) == 2, "The ActorCritic module only supports 1D observations."
            num_actor_obs += obs[obs_group].shape[-1]
            
        # 计算Critic的观测维度
        num_critic_obs = 0
        for obs_group in obs_groups["critic"]:
            assert len(obs[obs_group].shape) == 2, "The ActorCritic module only supports 1D observations."
            num_critic_obs += obs[obs_group].shape[-1]

        # ============================================
        # Actor网络定义
        # ============================================
        # 【关键】：这里使用MLP，如果要用CNN/Transformer，在这里替换
        self.actor = MLP(num_actor_obs, num_actions, actor_hidden_dims, activation)
        
        # Actor观测归一化（可选，通常能提高训练稳定性）
        # actor observation normalization
        self.actor_obs_normalization = actor_obs_normalization
        if actor_obs_normalization:
            self.actor_obs_normalizer = EmpiricalNormalization(num_actor_obs)
        else:
            self.actor_obs_normalizer = torch.nn.Identity()
        print(f"Actor MLP: {self.actor}")

        # ============================================
        # Critic网络定义
        # ============================================
        # 【关键】：Critic输出单个值（状态价值V(s)）
        self.critic = MLP(num_critic_obs, 1, critic_hidden_dims, activation)
        
        # Critic观测归一化
        # critic observation normalization
        self.critic_obs_normalization = critic_obs_normalization
        if critic_obs_normalization:
            self.critic_obs_normalizer = EmpiricalNormalization(num_critic_obs)
        else:
            self.critic_obs_normalizer = torch.nn.Identity()
        print(f"Critic MLP: {self.critic}")

        # ============================================
        # 动作噪声设置（用于探索）
        # ============================================
        # Action noise
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            # 标量噪声：所有动作维度共享标准差
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            # 对数噪声：在对数空间学习标准差（更稳定）
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # 动作分布（在update_distribution中填充）
        # Action distribution (populated in update_distribution)
        self.distribution = None
        # 禁用参数验证以加速
        # disable args validation for speedup
        Normal.set_default_validate_args(False)

    def reset(self, dones=None):
        """
        重置网络状态（对于循环网络需要，这里是空实现）
        Reset network state (needed for recurrent networks, empty for feedforward)
        """
        pass

    def forward(self):
        """
        前向传播（未实现，因为我们分别使用act和evaluate）
        Forward pass (not implemented, as we use act and evaluate separately)
        """
        raise NotImplementedError

    @property
    def action_mean(self):
        """获取动作分布的均值"""
        return self.distribution.mean

    @property
    def action_std(self):
        """获取动作分布的标准差"""
        return self.distribution.stddev

    @property
    def entropy(self):
        """
        计算动作分布的熵（衡量探索程度）
        熵越大，策略越随机，探索越多
        """
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, obs):
        """
        更新动作分布
        
        参数:
            obs: Actor的观测
        
        流程:
            1. 通过Actor网络计算动作均值
            2. 计算动作标准差
            3. 创建正态分布N(mean, std)
        """
        # 计算均值
        # compute mean
        mean = self.actor(obs)
        
        # 计算标准差
        # compute standard deviation
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        
        # 创建分布
        # create distribution
        self.distribution = Normal(mean, std)

    def act(self, obs, **kwargs):
        """
        【关键方法】：采样动作（用于训练时的探索）
        
        参数:
            obs: 观测字典
            
        返回:
            采样的动作（带噪声，用于探索）
        
        流程:
            1. 提取Actor的观测
            2. 归一化（如果启用）
            3. 更新动作分布
            4. 从分布中采样动作
        
        【自定义网络时】：
        如果使用自定义网络，保持此接口不变，但可以修改：
        - 观测处理方式
        - 网络前向传播
        - 动作采样策略
        """
        obs = self.get_actor_obs(obs)
        obs = self.actor_obs_normalizer(obs)
        self.update_distribution(obs)
        return self.distribution.sample()

    def act_inference(self, obs):
        """
        【关键方法】：确定性动作（用于推理/部署）
        
        参数:
            obs: 观测字典
            
        返回:
            确定性动作（无噪声，直接使用均值）
        
        注意：部署时使用此方法，不添加探索噪声
        """
        obs = self.get_actor_obs(obs)
        obs = self.actor_obs_normalizer(obs)
        return self.actor(obs)

    def evaluate(self, obs, **kwargs):
        """
        【关键方法】：估计状态价值
        
        参数:
            obs: 观测字典
            
        返回:
            状态价值V(s)
        
        Critic用于：
        1. 计算优势函数Advantage = Q(s,a) - V(s)
        2. 价值函数损失
        
        【自定义网络时】：
        如果Critic需要特殊处理（如使用图像），修改此方法
        """
        obs = self.get_critic_obs(obs)
        obs = self.critic_obs_normalizer(obs)
        return self.critic(obs)

    def get_actor_obs(self, obs):
        """
        提取Actor的观测
        
        从观测字典中提取"policy"组的观测并拼接
        例如：如果policy组包含["proprio", "vision"]，
        则拼接这两个观测
        """
        obs_list = []
        for obs_group in self.obs_groups["policy"]:
            obs_list.append(obs[obs_group])
        return torch.cat(obs_list, dim=-1)

    def get_critic_obs(self, obs):
        """
        提取Critic的观测
        
        Critic可以使用额外的"特权"信息，例如：
        - 环境的真实状态（仿真中可获得）
        - 其他智能体的信息
        - 地形高度图等
        
        【重要】：Critic的观测可以比Actor更丰富，
        因为Critic只在训练时使用，不需要部署
        """
        obs_list = []
        for obs_group in self.obs_groups["critic"]:
            obs_list.append(obs[obs_group])
        return torch.cat(obs_list, dim=-1)

    def get_actions_log_prob(self, actions):
        """
        计算给定动作的对数概率
        
        参数:
            actions: 动作张量
            
        返回:
            对数概率log π(a|s)
        
        用途：
        - PPO算法中计算重要性采样比率
        - 熵正则化项
        """
        return self.distribution.log_prob(actions).sum(dim=-1)

    def update_normalization(self, obs):
        """
        更新观测归一化统计量
        
        参数:
            obs: 观测字典
        
        在每个环境步骤后调用，用于：
        - 更新观测的均值和方差
        - 保持归一化统计量最新
        """
        if self.actor_obs_normalization:
            actor_obs = self.get_actor_obs(obs)
            self.actor_obs_normalizer.update(actor_obs)
        if self.critic_obs_normalization:
            critic_obs = self.get_critic_obs(obs)
            self.critic_obs_normalizer.update(critic_obs)

    def load_state_dict(self, state_dict, strict=True):
        """
        加载模型参数
        
        参数:
            state_dict: 模型状态字典
            strict: 是否严格匹配键
        
        返回:
            bool: 是否恢复训练（用于判断是否加载优化器等）
        """
        super().load_state_dict(state_dict, strict=strict)
        return True  # 训练恢复


"""
【如何实现自定义Actor-Critic网络】

示例1：使用CNN处理图像观测
---------------------------
class CNNActorCritic(ActorCritic):
    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        # 不调用super().__init__，完全自定义
        nn.Module.__init__(self)
        
        self.obs_groups = obs_groups
        
        # 定义CNN encoder
        self.cnn_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        # Actor head
        self.actor = nn.Sequential(
            nn.Linear(3136, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions)
        )
        
        # Critic head
        self.critic = nn.Sequential(
            nn.Linear(3136, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        # 动作噪声
        self.std = nn.Parameter(torch.ones(num_actions))
        self.distribution = None
    
    def act(self, obs, **kwargs):
        # 提取图像观测
        img_obs = obs["camera"]
        # CNN编码
        features = self.cnn_encoder(img_obs)
        # Actor输出
        mean = self.actor(features)
        std = self.std.expand_as(mean)
        self.distribution = Normal(mean, std)
        return self.distribution.sample()


示例2：使用Transformer处理序列观测
----------------------------------
class TransformerActorCritic(ActorCritic):
    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        nn.Module.__init__(self)
        
        # Transformer encoder
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=256, nhead=8),
            num_layers=6
        )
        
        # 其他组件...


示例3：多模态网络（结合本体感知和视觉）
------------------------------------
class MultiModalActorCritic(ActorCritic):
    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        nn.Module.__init__(self)
        
        # 本体感知编码器（MLP）
        self.proprio_encoder = MLP(48, 128, [128, 128], "elu")
        
        # 视觉编码器（CNN）
        self.vision_encoder = CNN(...)
        
        # 融合层
        self.fusion = nn.Linear(128 + 512, 256)
        
        # Actor和Critic
        self.actor = MLP(256, num_actions, [256, 256], "elu")
        self.critic = MLP(256, 1, [256, 256], "elu")
    
    def act(self, obs, **kwargs):
        # 提取不同模态的观测
        proprio = obs["proprio"]
        vision = obs["camera"]
        
        # 分别编码
        proprio_features = self.proprio_encoder(proprio)
        vision_features = self.vision_encoder(vision)
        
        # 融合
        fused = self.fusion(torch.cat([proprio_features, vision_features], dim=-1))
        
        # Actor输出
        mean = self.actor(fused)
        # ...

【配置文件修改】
在agent配置中指定自定义类：

policy:
    class_name: "CNNActorCritic"  # 或其他自定义类名
    # 其他参数...
"""
