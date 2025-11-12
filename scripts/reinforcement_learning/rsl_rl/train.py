# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
使用RSL-RL库训练强化学习智能体的脚本
Script to train RL agent with RSL-RL.

这是IsaacLab强化学习训练的主入口脚本，负责：
1. 解析命令行参数
2. 启动Isaac Sim仿真器
3. 创建环境和智能体
4. 执行训练循环
5. 保存训练结果

关键流程：
- 参数解析 -> 启动仿真器 -> 创建环境 -> 包装环境 -> 创建Runner -> 开始训练
"""

"""
首先启动Isaac Sim仿真器
Launch Isaac Sim Simulator first.
注意：这必须在导入其他Isaac相关模块之前完成
"""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# 添加命令行参数解析器
# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
# 是否录制训练视频（会降低训练速度）
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
# 录制视频的长度（步数）
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
# 录制视频的间隔（每隔多少步录制一次）
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
# 并行环境数量（越多训练越快，但需要更多GPU内存）
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
# 任务名称（例如：Isaac-Cartpole-v0）
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
# 智能体配置入口点名称（用于指定使用哪个配置）
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
# 随机种子（用于可重复性实验）
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
# 最大训练迭代次数
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
# 是否使用多GPU/多节点分布式训练
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
# 是否导出IO描述符（用于调试）
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
# 添加RSL-RL特定的命令行参数
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# 添加AppLauncher的命令行参数（仿真器相关配置）
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# 解析已知参数和Hydra参数
args_cli, hydra_args = parser.parse_known_args()

# 如果要录制视频，必须启用相机
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# 清除sys.argv以便Hydra使用（Hydra用于配置管理）
# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# 启动Omniverse应用程序（Isaac Sim仿真器）
# 注意：这一步必须在导入其他Isaac相关模块之前完成
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""
检查最低支持的RSL-RL版本
Check for minimum supported RSL-RL version.
确保使用兼容的RSL-RL库版本，避免API不兼容问题
"""

import importlib.metadata as metadata
import platform

from packaging import version

# 检查最低支持的rsl-rl版本
# check minimum supported rsl-rl version
RSL_RL_VERSION = "3.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""
其余所有导入
Rest everything follows.
在确保RSL-RL版本正确后，导入所有必需的模块
"""

import gymnasium as gym
import os
import torch
from datetime import datetime

import omni
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# PLACEHOLDER: Extension template (do not remove this comment)

# PyTorch性能优化设置
# 启用TF32以提高训练速度（在A100等GPU上）
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# 为了性能，不使用确定性算法
torch.backends.cudnn.deterministic = False
# 启用cuDNN自动调优以选择最快的卷积算法
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """
    使用RSL-RL智能体进行训练的主函数
    Train with RSL-RL agent.
    
    参数说明:
        env_cfg: 环境配置，可以是以下三种类型之一：
            - ManagerBasedRLEnvCfg: 基于管理器的RL环境配置（推荐用于复杂任务）
            - DirectRLEnvCfg: 直接RL环境配置（用于简单任务，性能更高）
            - DirectMARLEnvCfg: 多智能体RL环境配置
        agent_cfg: 智能体配置（包含网络结构、算法超参数等）
    
    关键流程：
        1. 配置覆盖和验证
        2. 多GPU配置（如果启用）
        3. 创建和包装环境
        4. 创建Runner（训练管理器）
        5. 加载检查点（如果需要恢复训练）
        6. 开始训练循环
    """
    # 使用命令行参数覆盖配置文件中的参数
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # 设置环境随机种子（用于可重复性）
    # set the environment seed
    # 注意：某些随机化发生在环境初始化时，所以我们在这里设置种子
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    # 检查CPU设备与分布式训练的无效组合
    # check for invalid combination of CPU device with distributed training
    if args_cli.distributed and args_cli.device is not None and "cpu" in args_cli.device:
        raise ValueError(
            "Distributed training is not supported when using CPU device. "
            "Please use GPU device (e.g., --device cuda) for distributed training."
        )

    # 多GPU训练配置
    # multi-gpu training configuration
    if args_cli.distributed:
        # 每个进程使用不同的GPU
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # 为不同线程设置不同的种子以增加多样性
        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # 指定实验日志目录
    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # 指定运行日志目录：{时间戳}_{运行名称}
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # Ray Tune工作流使用下面的日志行提取实验名称，因此请勿更改（参见PR #2346，comment-2819298849）
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # 如果请求，设置IO描述符导出标志（用于调试和分析）
    # set the IO descriptors export flag if requested
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.export_io_descriptors = args_cli.export_io_descriptors
    else:
        omni.log.warn(
            "IO descriptors are only supported for manager based RL environments. No IO descriptors will be exported."
        )

    # 为环境设置日志目录（适用于所有环境类型）
    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # 创建Isaac环境（这是与IsaacLab环境交互的标准Gym接口）
    # create isaac environment
    # render_mode: 如果录制视频则使用"rgb_array"，否则为None
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # 如果RL算法需要，将多智能体环境转换为单智能体实例
    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # 在创建新的log_dir之前保存恢复路径
    # save resume path before creating a new log_dir
    # 如果是恢复训练或蒸馏，需要加载之前的检查点
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # 如果需要，包装环境以录制视频
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # 为rsl-rl包装环境（这是关键的适配层）
    # wrap around environment for rsl-rl
    # RslRlVecEnvWrapper将IsaacLab的环境接口转换为RSL-RL期望的接口
    # clip_actions: 动作裁剪范围，防止动作超出有效范围
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # 从rsl-rl创建运行器（训练管理器）
    # create runner from rsl-rl
    # 【关键接口1】：这里根据配置创建不同的Runner
    # OnPolicyRunner: 用于PPO等on-policy算法
    # DistillationRunner: 用于策略蒸馏
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    # 将git状态写入日志（用于实验可重复性）
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # 加载检查点（如果是恢复训练或蒸馏）
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # 加载之前训练的模型
        # load previously trained model
        runner.load(resume_path)

    # 将配置转储到日志目录（用于实验记录和复现）
    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # 【关键接口2】：开始训练
    # run training
    # num_learning_iterations: 训练迭代次数
    # init_at_random_ep_len: 是否随机初始化episode长度（用于增加探索）
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # 关闭仿真器
    # close the simulator
    env.close()


if __name__ == "__main__":
    # 运行主函数
    # run the main function
    main()
    # 关闭仿真应用程序
    # close sim app
    simulation_app.close()
