# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
【On-Policy训练器 - 中文注释版】
这是RSL-RL库的核心训练管理器，负责管理整个训练循环

主要职责：
1. 管理训练循环和数据收集
2. 协调actor-critic网络和PPO算法
3. 处理日志记录和模型保存
4. 支持多GPU分布式训练
"""

from __future__ import annotations

import os
import statistics
import time
import torch
import warnings
from collections import deque

import rsl_rl
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.modules import ActorCritic, ActorCriticRecurrent, resolve_rnd_config, resolve_symmetry_config
from rsl_rl.utils import resolve_obs_groups, store_code_state


class OnPolicyRunner:
    """
    On-policy方法的训练和评估运行器
    On-policy runner for training and evaluation of actor-critic methods.
    
    这是训练的核心管理器，协调以下组件：
    - 环境（VecEnv）：提供并行环境交互
    - 策略（ActorCritic）：定义actor和critic网络
    - 算法（PPO）：实现PPO更新逻辑
    
    【关键方法】：
    - __init__: 初始化训练器，创建策略和算法
    - learn: 主训练循环
    - log: 记录训练信息
    - save/load: 保存和加载模型检查点
    """

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        """
        初始化On-Policy训练器
        
        参数:
            env: 向量化环境（支持并行仿真）
            train_cfg: 训练配置字典，包含：
                - algorithm: 算法配置（PPO参数）
                - policy: 策略配置（网络结构）
                - num_steps_per_env: 每个环境每次rollout的步数
                - save_interval: 保存模型的间隔
                - obs_groups: 观测组映射
            log_dir: 日志目录
            device: 训练设备（cuda或cpu）
        """
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]  # PPO算法配置
        self.policy_cfg = train_cfg["policy"]  # Actor-Critic网络配置
        self.device = device
        self.env = env

        # 配置多GPU训练（如果启用）
        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # 存储训练配置
        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]  # 每次rollout收集多少步数据
        self.save_interval = self.cfg["save_interval"]  # 每隔多少次迭代保存一次模型

        # 从环境查询观测以构建算法
        # query observations from environment for algorithm construction
        obs = self.env.get_observations()
        # 默认的观测集合（critic需要的观测）
        default_sets = ["critic"]
        # 如果使用RND（Random Network Distillation，随机网络蒸馏，用于探索），添加rnd_state
        if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        # 解析观测组（将环境提供的观测映射到算法需要的观测集合）
        self.cfg["obs_groups"] = resolve_obs_groups(obs, self.cfg["obs_groups"], default_sets)

        # 【关键】：创建算法实例（包含策略网络）
        # create the algorithm
        self.alg = self._construct_algorithm(obs)

        # 决定是否禁用日志记录
        # Decide whether to disable logging
        # 只有主进程（rank 0）才记录日志
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0

        # 日志记录相关
        # Logging
        self.log_dir = log_dir
        self.writer = None  # TensorBoard/Wandb/Neptune writer
        self.tot_timesteps = 0  # 总时间步数
        self.tot_time = 0  # 总训练时间
        self.current_learning_iteration = 0  # 当前训练迭代次数
        self.git_status_repos = [rsl_rl.__file__]  # 用于记录代码版本

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        """
        【核心方法】：执行训练循环
        
        这是整个训练的主循环，包含：
        1. 数据收集（Rollout）
        2. 优势估计（GAE）
        3. 策略更新（PPO）
        4. 日志记录和模型保存
        
        参数:
            num_learning_iterations: 训练迭代次数
            init_at_random_ep_len: 是否随机初始化episode长度（用于增加探索）
        
        训练循环流程：
        for 每次迭代:
            1. Rollout阶段：
               - 与环境交互收集num_steps_per_env步数据
               - 使用当前策略选择动作
               - 记录状态、动作、奖励、值函数估计
            2. 计算Returns和Advantages（使用GAE）
            3. 策略更新阶段：
               - 使用PPO算法更新actor和critic
               - 进行多个epoch的mini-batch更新
            4. 日志记录和模型保存
        """
        # 初始化日志记录器
        # initialize writer
        self._prepare_logging_writer()

        # 随机化初始episode长度（用于探索）
        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # 开始学习
        # start learning
        obs = self.env.get_observations().to(self.device)
        self.train_mode()  # 切换到训练模式（启用dropout等）

        # 记录变量
        # Book keeping
        ep_infos = []  # episode信息列表
        rewbuffer = deque(maxlen=100)  # 最近100个episode的奖励
        lenbuffer = deque(maxlen=100)  # 最近100个episode的长度
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # 如果使用RND，创建内在奖励和外在奖励的缓冲区
        # create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)  # 外在奖励（环境提供）
            irewbuffer = deque(maxlen=100)  # 内在奖励（RND生成）
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # 确保所有参数在多GPU间同步
        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # 开始训练
        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            
            # ============================================
            # 阶段1：Rollout - 收集训练数据
            # ============================================
            with torch.inference_mode():  # 推理模式，不计算梯度
                for _ in range(self.num_steps_per_env):
                    # 【关键】：使用策略采样动作
                    # Sample actions
                    actions = self.alg.act(obs)
                    
                    # 在环境中执行动作
                    # Step the environment
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    
                    # 移动到训练设备
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    
                    # 【关键】：处理环境步骤，存储transition
                    # process the step
                    self.alg.process_env_step(obs, rewards, dones, extras)
                    
                    # 提取内在奖励（仅用于日志记录）
                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None
                    
                    # 记录
                    # book keeping
                    if self.log_dir is not None:
                        if "episode" in extras:
                            ep_infos.append(extras["episode"])
                        elif "log" in extras:
                            ep_infos.append(extras["log"])
                        # 更新奖励
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards
                            cur_ireward_sum += intrinsic_rewards  # type: ignore
                            cur_reward_sum += rewards + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # 更新episode长度
                        # Update episode length
                        cur_episode_length += 1
                        # 清除已完成episode的数据
                        # Clear data for completed episodes
                        # -- common
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        # -- intrinsic and extrinsic rewards
                        if self.alg.rnd:
                            erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # ============================================
                # 阶段2：计算returns和advantages
                # ============================================
                # 【关键】：计算returns（使用GAE）
                # compute returns
                self.alg.compute_returns(obs)

            # ============================================
            # 阶段3：策略更新
            # ============================================
            # 【关键】：使用PPO算法更新策略
            # update policy
            loss_dict = self.alg.update()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            
            # ============================================
            # 阶段4：日志记录和模型保存
            # ============================================
            # 记录信息
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # 记录日志
                # Log information
                self.log(locals())
                # 保存模型
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # 清除episode信息
            # Clear episode infos
            ep_infos.clear()
            # 保存代码状态（第一次迭代时）
            # Save code state
            if it == start_iter and not self.disable_logs:
                # 获取所有diff文件
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # 如果可能，将它们存储到wandb
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # 训练结束后保存最终模型
        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        """
        记录训练信息到终端和日志文件
        
        参数:
            locs: 包含所有局部变量的字典（通过locals()传入）
            width: 日志输出宽度
            pad: 日志项对齐宽度
        """
        # 计算收集的数据大小
        # Compute the collection size
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        # 更新总时间步数和时间
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # Episode信息
        # -- Episode info
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # 处理标量和零维张量信息
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # 记录到logger和终端
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # 损失
        # -- Losses
        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])

        # 策略
        # -- Policy
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])

        # 性能
        # -- Performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # 训练
        # -- Training
        if len(locs["rewbuffer"]) > 0:
            # 分别记录内在和外在奖励
            # separate logging for intrinsic and extrinsic rewards
            if hasattr(self.alg, "rnd") and self.alg.rnd:
                self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(locs["erewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(locs["irewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/weight", self.alg.rnd.weight, locs["it"])
            # 其他所有内容
            # everything else
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":  # wandb不支持非整数x轴日志记录
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        # 格式化终端输出
        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            # 损失
            # -- Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
            # 奖励
            # -- Rewards
            if hasattr(self.alg, "rnd") and self.alg.rnd:
                log_string += (
                    f"""{'Mean extrinsic reward:':>{pad}} {statistics.mean(locs['erewbuffer']):.2f}\n"""
                    f"""{'Mean intrinsic reward:':>{pad}} {statistics.mean(locs['irewbuffer']):.2f}\n"""
                )
            log_string += f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
            # episode信息
            # -- episode info
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{pad}} {time.strftime(
                "%H:%M:%S",
                time.gmtime(
                    self.tot_time / (locs['it'] - locs['start_iter'] + 1)
                    * (locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])
                )
            )}\n"""
        )
        print(log_string)

    def save(self, path: str, infos=None):
        """
        保存模型检查点
        
        参数:
            path: 保存路径
            infos: 额外信息
        """
        # 保存模型
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        # 如果使用RND，保存RND模型
        # -- Save RND model if used
        if hasattr(self.alg, "rnd") and self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        torch.save(saved_dict, path)

        # 上传模型到外部日志服务
        # upload model to external logging service
        if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        """
        加载模型检查点
        
        参数:
            path: 检查点路径
            load_optimizer: 是否加载优化器状态
            map_location: 设备映射位置
            
        返回:
            infos: 检查点中保存的额外信息
        """
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        # 加载模型
        # -- Load model
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        # 如果使用RND，加载RND模型
        # -- Load RND model if used
        if hasattr(self.alg, "rnd") and self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        # 如果需要，加载优化器
        # -- load optimizer if used
        if load_optimizer and resumed_training:
            # 算法优化器
            # -- algorithm optimizer
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            # 如果使用RND，加载RND优化器
            # -- RND optimizer if used
            if hasattr(self.alg, "rnd") and self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        # 加载当前学习迭代
        # -- load current learning iteration
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None):
        """
        获取推理策略（用于部署）
        
        参数:
            device: 推理设备
            
        返回:
            推理策略函数
        """
        self.eval_mode()  # 切换到评估模式（禁用dropout等）
        if device is not None:
            self.alg.policy.to(device)
        return self.alg.policy.act_inference

    def train_mode(self):
        """切换到训练模式"""
        # PPO
        # -- PPO
        self.alg.policy.train()
        # RND
        # -- RND
        if hasattr(self.alg, "rnd") and self.alg.rnd:
            self.alg.rnd.train()

    def eval_mode(self):
        """切换到评估模式"""
        # PPO
        # -- PPO
        self.alg.policy.eval()
        # RND
        # -- RND
        if hasattr(self.alg, "rnd") and self.alg.rnd:
            self.alg.rnd.eval()

    def add_git_repo_to_log(self, repo_file_path):
        """添加git仓库以记录代码版本"""
        self.git_status_repos.append(repo_file_path)

    """
    辅助函数
    Helper functions.
    """

    def _configure_multi_gpu(self):
        """
        配置多GPU训练
        Configure multi-gpu training.
        """
        # 检查是否启用分布式训练
        # check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # 如果不是分布式训练，设置local和global rank为0并返回
        # if not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return

        # 获取rank和world size
        # get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # 创建配置字典
        # make a configuration dictionary
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,  # 主进程的rank
            "local_rank": self.gpu_local_rank,  # 当前进程的rank
            "world_size": self.gpu_world_size,  # 总进程数
        }

        # 检查用户是否为local rank指定了设备
        # check if user has device specified for local rank
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        # 验证多GPU配置
        # validate multi-gpu configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(
                f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )

        # 初始化torch分布式
        # initialize torch distributed
        torch.distributed.init_process_group(backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size)
        # 设置设备为local rank
        # set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)

    def _construct_algorithm(self, obs) -> PPO:
        """
        【关键方法】：构建actor-critic算法
        Construct the actor-critic algorithm.
        
        这个方法执行以下步骤：
        1. 解析RND和对称性配置
        2. 创建ActorCritic网络
        3. 创建PPO算法实例
        4. 初始化存储（rollout buffer）
        
        返回:
            PPO算法实例
        """
        # 解析RND配置
        # resolve RND config
        self.alg_cfg = resolve_rnd_config(self.alg_cfg, obs, self.cfg["obs_groups"], self.env)

        # 解析对称性配置
        # resolve symmetry config
        self.alg_cfg = resolve_symmetry_config(self.alg_cfg, self.env)

        # 解析弃用的归一化配置
        # resolve deprecated normalization config
        if self.cfg.get("empirical_normalization") is not None:
            warnings.warn(
                "The `empirical_normalization` parameter is deprecated. Please set `actor_obs_normalization` and "
                "`critic_obs_normalization` as part of the `policy` configuration instead.",
                DeprecationWarning,
            )
            if self.policy_cfg.get("actor_obs_normalization") is None:
                self.policy_cfg["actor_obs_normalization"] = self.cfg["empirical_normalization"]
            if self.policy_cfg.get("critic_obs_normalization") is None:
                self.policy_cfg["critic_obs_normalization"] = self.cfg["empirical_normalization"]

        # 【关键】：初始化actor-critic网络
        # initialize the actor-critic
        actor_critic_class = eval(self.policy_cfg.pop("class_name"))
        actor_critic: ActorCritic | ActorCriticRecurrent = actor_critic_class(
            obs, self.cfg["obs_groups"], self.env.num_actions, **self.policy_cfg
        ).to(self.device)

        # 【关键】：初始化算法（PPO）
        # initialize the algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        alg: PPO = alg_class(actor_critic, device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg)

        # 【关键】：初始化存储（rollout buffer）
        # initialize the storage
        alg.init_storage(
            "rl",
            self.env.num_envs,
            self.num_steps_per_env,
            obs,
            [self.env.num_actions],
        )

        return alg

    def _prepare_logging_writer(self):
        """
        准备日志记录器
        Prepares the logging writers.
        支持TensorBoard、Neptune和Wandb
        """
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # 启动TensorBoard或Neptune & TensorBoard summary writer(s)，默认：TensorBoard
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")
