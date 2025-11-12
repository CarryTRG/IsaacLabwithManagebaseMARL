# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
【PPO算法 - 中文注释版】
这是RSL-RL库的PPO（Proximal Policy Optimization）算法实现

PPO是一种on-policy强化学习算法，主要特点：
1. 使用裁剪目标函数避免策略更新过大
2. 支持多epoch的mini-batch更新
3. 结合价值函数学习（Actor-Critic）
4. 使用GAE（Generalized Advantage Estimation）估计优势函数

论文：https://arxiv.org/abs/1707.06347

【核心概念】：
- Surrogate Loss：替代损失，用于策略更新
- Clipping：裁剪机制，限制策略更新幅度
- Value Loss：价值函数损失
- Entropy Bonus：熵正则化，鼓励探索

【如何自定义算法】：
1. 继承此类
2. 重写update方法以实现自己的更新逻辑
3. 修改损失函数计算
4. 在配置中指定自定义类名
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain

from rsl_rl.modules import ActorCritic
from rsl_rl.modules.rnd import RandomNetworkDistillation
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import string_to_callable


class PPO:
    """
    Proximal Policy Optimization算法
    Proximal Policy Optimization algorithm (https://arxiv.org/abs/1707.06347).
    
    【算法流程】：
    1. 收集数据：使用当前策略与环境交互
    2. 计算优势：使用GAE估计每个状态-动作对的优势
    3. 策略更新：最小化裁剪的surrogate loss
    4. 价值更新：最小化价值函数误差
    
    【关键超参数】：
    - clip_param: 裁剪参数ε（通常0.1-0.3）
    - learning_rate: 学习率
    - num_learning_epochs: 每次更新的epoch数
    - num_mini_batches: mini-batch数量
    - gamma: 折扣因子
    - lam: GAE的λ参数
    """

    policy: ActorCritic
    """Actor-Critic策略网络"""

    def __init__(
        self,
        policy,
        num_learning_epochs=5,
        num_mini_batches=4,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.01,
        learning_rate=0.001,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="adaptive",
        desired_kl=0.01,
        device="cpu",
        normalize_advantage_per_mini_batch=False,
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ):
        """
        初始化PPO算法
        
        参数:
            policy: Actor-Critic策略网络
            num_learning_epochs: 每次rollout后的训练epoch数（通常3-10）
            num_mini_batches: mini-batch数量（影响更新频率）
            clip_param: PPO裁剪参数ε，限制策略更新幅度
                - 典型值：0.1-0.3
                - 越小越保守，训练越稳定但可能慢
            gamma: 折扣因子，衡量未来奖励的重要性
                - 典型值：0.99（长期任务）或0.95（短期任务）
            lam: GAE的λ参数，平衡偏差和方差
                - 典型值：0.95
                - 接近1：低偏差，高方差
                - 接近0：高偏差，低方差
            value_loss_coef: 价值函数损失系数
            entropy_coef: 熵正则化系数（鼓励探索）
                - 典型值：0.01
                - 太大：策略过于随机
                - 太小：探索不足
            learning_rate: 学习率
            max_grad_norm: 梯度裁剪阈值
            use_clipped_value_loss: 是否对价值函数也使用裁剪
            schedule: 学习率调度策略
                - "adaptive"：根据KL散度自适应调整
                - "fixed"：固定学习率
            desired_kl: 期望的KL散度（用于自适应学习率）
            device: 训练设备
            normalize_advantage_per_mini_batch: 是否在每个mini-batch中归一化优势
            rnd_cfg: Random Network Distillation配置（用于探索）
            symmetry_cfg: 对称性配置（用于数据增强）
            multi_gpu_cfg: 多GPU配置
        
        【重要】：这些超参数对性能影响很大，需要根据任务调整
        """
        # 设备相关参数
        # device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        
        # 多GPU参数
        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # ============================================
        # RND组件（用于内在奖励驱动的探索）
        # ============================================
        # RND components
        if rnd_cfg is not None:
            # 提取PPO中使用的参数
            # Extract parameters used in ppo
            rnd_lr = rnd_cfg.pop("learning_rate", 1e-3)
            # 创建RND模块
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # 创建RND优化器
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_lr)
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # ============================================
        # 对称性组件（用于数据增强）
        # ============================================
        # Symmetry components
        if symmetry_cfg is not None:
            # 检查是否启用对称性
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # 打印我们不使用对称性
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # 如果函数是字符串，解析为函数
            # If function is a string then resolve it to a function
            if isinstance(symmetry_cfg["data_augmentation_func"], str):
                symmetry_cfg["data_augmentation_func"] = string_to_callable(symmetry_cfg["data_augmentation_func"])
            # 检查有效配置
            # Check valid configuration
            if symmetry_cfg["use_data_augmentation"] and not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    "Data augmentation enabled but the function is not callable:"
                    f" {symmetry_cfg['data_augmentation_func']}"
                )
            # 存储对称性配置
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # ============================================
        # PPO核心组件
        # ============================================
        # PPO components
        self.policy = policy
        self.policy.to(self.device)
        
        # 创建优化器（Adam通常效果最好）
        # Create optimizer
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        
        # 创建rollout存储（用于保存轨迹数据）
        # Create rollout storage
        self.storage: RolloutStorage = None  # type: ignore
        self.transition = RolloutStorage.Transition()

        # ============================================
        # PPO超参数
        # ============================================
        # PPO parameters
        self.clip_param = clip_param  # ε，裁剪参数
        self.num_learning_epochs = num_learning_epochs  # 训练epoch数
        self.num_mini_batches = num_mini_batches  # mini-batch数
        self.value_loss_coef = value_loss_coef  # 价值损失系数
        self.entropy_coef = entropy_coef  # 熵正则化系数
        self.gamma = gamma  # 折扣因子
        self.lam = lam  # GAE的λ
        self.max_grad_norm = max_grad_norm  # 梯度裁剪
        self.use_clipped_value_loss = use_clipped_value_loss  # 是否裁剪价值损失
        self.desired_kl = desired_kl  # 期望KL散度
        self.schedule = schedule  # 学习率调度
        self.learning_rate = learning_rate  # 学习率
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape):
        """
        初始化rollout存储
        
        参数:
            training_type: 训练类型（"rl"）
            num_envs: 环境数量
            num_transitions_per_env: 每个环境的transition数
            obs: 观测示例
            actions_shape: 动作形状
        
        存储用于：
        - 保存轨迹数据（状态、动作、奖励等）
        - 计算returns和advantages
        - 提供mini-batch采样
        """
        # 创建rollout存储
        # create rollout storage
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            obs,
            actions_shape,
            self.device,
        )

    def act(self, obs):
        """
        【关键方法】：选择动作
        
        参数:
            obs: 当前观测
            
        返回:
            采样的动作
        
        流程:
            1. 如果是循环网络，获取隐藏状态
            2. 使用策略采样动作
            3. 计算价值估计
            4. 计算动作对数概率
            5. 保存transition信息
        
        注意：这个方法在rollout阶段被调用
        """
        # 如果是循环网络，保存隐藏状态
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()
            
        # 【关键】：计算动作和价值
        # compute the actions and values
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.values = self.policy.evaluate(obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        
        # 需要在env.step()之前记录观测
        # need to record obs before env.step()
        self.transition.observations = obs
        return self.transition.actions

    def process_env_step(self, obs, rewards, dones, extras):
        """
        【关键方法】：处理环境步骤
        
        参数:
            obs: 新观测
            rewards: 奖励
            dones: 是否结束
            extras: 额外信息
        
        流程:
            1. 更新归一化统计量
            2. 记录奖励和done标志
            3. 计算内在奖励（如果使用RND）
            4. 处理超时的bootstrapping
            5. 存储transition
        """
        # 更新归一化器
        # update the normalizers
        self.policy.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        # 记录奖励和done
        # Record the rewards and dones
        # 注意：我们在这里克隆，因为稍后会基于超时bootstrap奖励
        # Note: we clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        # 计算内在奖励并添加到外在奖励
        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # 计算内在奖励
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # 添加内在奖励到外在奖励
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards

        # 超时时的Bootstrapping
        # Bootstrapping on time outs
        # 【重要】：对于无限horizon任务，episode超时不代表真正结束
        # 需要用价值函数bootstrap未来的回报
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device), 1
            )

        # 记录transition
        # record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs):
        """
        【关键方法】：计算returns和advantages
        
        参数:
            obs: 最后一步的观测
        
        流程:
            1. 计算最后一步的价值估计
            2. 使用GAE计算advantages和returns
        
        GAE公式：
        A_t = δ_t + (γλ)δ_{t+1} + (γλ)^2 δ_{t+2} + ...
        其中 δ_t = r_t + γV(s_{t+1}) - V(s_t)
        """
        # 计算最后一步的价值
        # compute value for the last step
        last_values = self.policy.evaluate(obs).detach()
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )

    def update(self):  # noqa: C901
        """
        【核心方法】：PPO更新步骤
        
        这是PPO算法的核心，执行以下步骤：
        1. 遍历所有mini-batches和epochs
        2. 对每个mini-batch：
           a. 重新计算动作对数概率和价值
           b. 计算surrogate loss（带裁剪）
           c. 计算价值损失（可选裁剪）
           d. 计算熵奖励
           e. 反向传播和参数更新
        3. 返回平均损失
        
        返回:
            loss_dict: 包含各项损失的字典
        
        【PPO的核心思想】：
        - 使用重要性采样允许off-policy更新
        - 通过裁剪限制策略更新幅度
        - 避免策略崩溃
        """
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        
        # RND损失
        # -- RND loss
        if self.rnd:
            mean_rnd_loss = 0
        else:
            mean_rnd_loss = None
            
        # 对称性损失
        # -- Symmetry loss
        if self.symmetry:
            mean_symmetry_loss = 0
        else:
            mean_symmetry_loss = None

        # mini-batch生成器
        # generator for mini batches
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # ============================================
        # 遍历所有mini-batches
        # ============================================
        # iterate over batches
        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
        ) in generator:

            # 每个样本的增强数量
            # number of augmentations per sample
            # 从1开始，如果使用对称性增强会增加
            # we start with 1 and increase it if we use symmetry augmentation
            num_aug = 1
            # 原始batch大小
            # original batch size
            # 我们假设policy组总是存在且需要增强
            # we assume policy group is always there and needs augmentation
            original_batch_size = obs_batch.batch_size[0]

            # 检查是否应该在每个mini-batch中归一化advantages
            # check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            # ============================================
            # 对称性数据增强（如果启用）
            # ============================================
            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # 使用对称性进行增强
                # augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # 返回形状：[batch_size * num_aug, ...]
                # returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch,
                    actions=actions_batch,
                    env=self.symmetry["_env"],
                )
                # 计算每个样本的增强数量
                # compute number of augmentations per sample
                # 我们假设policy组总是存在且需要增强
                # we assume policy group is always there and needs augmentation
                num_aug = int(obs_batch.batch_size[0] / original_batch_size)
                # 重复batch的其余部分
                # repeat the rest of the batch
                # -- actor
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                # -- critic
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # ============================================
            # 重新计算动作对数概率和价值
            # ============================================
            # Recompute actions log prob and entropy for current batch of transitions
            # 注意：我们需要这样做，因为我们用新参数更新了策略
            # Note: we need to do this because we updated the policy with the new parameters
            # -- actor
            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            # -- critic
            value_batch = self.policy.evaluate(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
            # -- entropy
            # 我们只保留第一个增强（原始）的熵
            # we only keep the entropy of the first augmentation (the original one)
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            # ============================================
            # KL散度和自适应学习率
            # ============================================
            # KL
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    # 计算近似KL散度
                    # KL(π_old || π_new)
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)

                    # 在所有GPU上reduce KL散度
                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # 更新学习率
                    # Update the learning rate
                    # 只在主进程上执行此调整
                    # Perform this adaptation only on the main process
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            # KL太大，减小学习率
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            # KL太小，增大学习率
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # 更新所有GPU的学习率
                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # 更新所有参数组的学习率
                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # ============================================
            # Surrogate Loss（策略损失）
            # ============================================
            # Surrogate loss
            # 重要性采样比率：π_new(a|s) / π_old(a|s)
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            # 未裁剪的surrogate loss
            surrogate = -torch.squeeze(advantages_batch) * ratio
            # 裁剪的surrogate loss
            # 裁剪范围：[1-ε, 1+ε]
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            # 【核心】：取两者的最大值，实现悲观更新
            # 这确保策略不会更新太快
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # ============================================
            # Value Loss（价值损失）
            # ============================================
            # Value function loss
            if self.use_clipped_value_loss:
                # 裁剪的价值损失（类似于策略损失的裁剪）
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                # 标准MSE损失
                value_loss = (returns_batch - value_batch).pow(2).mean()

            # ============================================
            # 总损失
            # ============================================
            # 总损失 = surrogate loss + 价值损失 - 熵奖励
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            # ============================================
            # 对称性损失（如果启用）
            # ============================================
            # Symmetry loss
            if self.symmetry:
                # 获取对称动作
                # obtain the symmetric actions
                # 如果之前做了增强，就不需要再次增强
                # if we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(obs=obs_batch, actions=None, env=self.symmetry["_env"])
                    # 计算每个样本的增强数量
                    # compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # actor预测的对称增强观测的动作
                # actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                # 计算对称增强的动作
                # compute the symmetrically augmented actions
                # 注意：我们假设第一个增强是原始的
                # note: we are assuming the first augmentation is the original one.
                # 我们不使用早期的action_batch，因为那个动作是从分布中采样的
                # We do not use the action_batch from earlier since that action was sampled from the distribution.
                # 然而，对称性损失使用分布的均值计算
                # However, the symmetry loss is computed using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # 计算损失（跳过第一个增强，因为它是原始的）
                # compute the loss (we skip the first augmentation as it is the original one)
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                # 将损失添加到总损失
                # add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # ============================================
            # RND损失（如果启用）
            # ============================================
            # Random Network Distillation loss
            if self.rnd:
                # 提取rnd_state
                # extract the rnd_state
                with torch.no_grad():
                    rnd_state_batch = self.rnd.get_rnd_state(obs_batch[:original_batch_size])
                    rnd_state_batch = self.rnd.state_normalizer(rnd_state_batch)
                # 预测embedding和目标
                # predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # 计算损失为均方误差
                # compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # ============================================
            # 反向传播和参数更新
            # ============================================
            # Compute the gradients
            # -- For PPO
            self.optimizer.zero_grad()
            loss.backward()
            # -- For RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()

            # 从所有GPU收集梯度
            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # 应用梯度
            # Apply the gradients
            # -- For PPO
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # -- For RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # 存储损失
            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            # -- RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # -- Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # ============================================
        # 计算平均损失
        # ============================================
        # -- For PPO
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        # -- For RND
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        # -- For Symmetry
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        # -- Clear the storage
        self.storage.clear()

        # 构建损失字典
        # construct the loss dictionary
        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        return loss_dict

    """
    辅助函数
    Helper functions
    """

    def broadcast_parameters(self):
        """
        将模型参数广播到所有GPU
        Broadcast model parameters to all GPUs.
        """
        # 在当前GPU上获取模型参数
        # obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # 广播模型参数
        # broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # 从源GPU加载模型参数到所有GPU
        # load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[1])

    def reduce_parameters(self):
        """
        从所有GPU收集梯度并平均
        Collect gradients from all GPUs and average them.
        
        此函数在反向传播后调用，以同步所有GPU上的梯度
        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # 创建张量以存储梯度
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        # 在所有GPU上平均梯度
        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        # 获取所有参数
        # Get all parameters
        all_params = self.policy.parameters()
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        # 用reduced梯度更新所有参数的梯度
        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # 从共享缓冲区复制数据
                # copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # 更新下一个参数的偏移量
                # update the offset for the next parameter
                offset += numel


"""
【如何自定义PPO算法】

示例1：修改损失函数
------------------
class CustomPPO(PPO):
    def update(self):
        # 复制原始update方法的代码
        # 修改损失计算部分
        
        # 例如：添加自定义正则化项
        custom_loss = ...
        loss = surrogate_loss + value_loss - entropy_bonus + custom_loss
        
        # 其余保持不变
        ...


示例2：实现SAC算法
------------------
class SAC:
    '''Soft Actor-Critic算法'''
    def __init__(self, policy, ...):
        # SAC特有的组件
        self.q_network1 = ...
        self.q_network2 = ...
        self.target_networks = ...
        ...
    
    def update(self):
        # SAC的更新逻辑
        # 1. 更新Q网络
        # 2. 更新策略网络
        # 3. 更新温度参数
        ...


示例3：添加好奇心驱动探索
------------------------
class CuriosityPPO(PPO):
    def __init__(self, policy, ...):
        super().__init__(policy, ...)
        
        # 添加ICM（Intrinsic Curiosity Module）
        self.icm = ICM(...)
    
    def process_env_step(self, obs, rewards, dones, extras):
        # 计算好奇心奖励
        curiosity_reward = self.icm.compute_reward(obs, actions, next_obs)
        
        # 添加到原始奖励
        rewards = rewards + curiosity_reward
        
        # 调用父类方法
        super().process_env_step(obs, rewards, dones, extras)


【配置文件修改】
在agent配置中指定自定义算法：

algorithm:
    class_name: "CustomPPO"  # 或其他自定义算法名
    # PPO特定参数
    num_learning_epochs: 5
    num_mini_batches: 4
    clip_param: 0.2
    # 自定义参数
    custom_param: ...
"""
