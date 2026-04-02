import os
import shutil

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import serialize_dict, write_json
from PIL import Image

from mujoco_env.y_env import SimpleEnv

if __name__ == "__main__":
    SEED = 0  # 随机种子，设为 0 保证物体初始位置固定，方便复现实验
    REPO_NAME = "omy_pnp"  # 数据集的仓库名称
    NUM_DEMO = 1  # 计划收集的演示次数（Episode 数量）
    ROOT = "./demo_data"  # 数据保存在本地的根目录
    TASK_NAME = "Put mug cup on the plate"  # 任务描述：把马克杯放回盘子
    xml_path = "./asset/example_scene_y.xml"  # MuJoCo 的场景描述文件路径

    PnPEnv = SimpleEnv(xml_path, seed=SEED, state_type="joint_angle")

    create_new = True
    if os.path.exists(ROOT):
        print(f"Directory {ROOT} already exists.")
        ans = input("Do you want to delete it? (y/n) ")
        if ans == "y":
            shutil.rmtree(ROOT)
        else:
            create_new = False

    if create_new:
        dataset = LeRobotDataset.create(
            repo_id=REPO_NAME,
            root=ROOT,
            robot_type="omy",
            fps=20,  # 20 frames per second
            features={
                "observation.image": {
                    "dtype": "image",
                    "shape": (256, 256, 3),
                    "names": ["height", "width", "channels"],
                },
                "observation.wrist_image": {
                    "dtype": "image",
                    "shape": (256, 256, 3),
                    "names": ["height", "width", "channel"],
                },
                "observation.state": {
                    "dtype": "float32",
                    "shape": (6,),
                    "names": ["state"],  # x, y, z, roll, pitch, yaw
                },
                "action": {
                    "dtype": "float32",
                    "shape": (7,),
                    "names": ["action"],  # 6 joint angles and 1 gripper
                },
                "obj_init": {
                    "dtype": "float32",
                    "shape": (6,),
                    "names": ["obj_init"],  # just the initial position of the object. Not used in training.
                },
            },
            image_writer_threads=1,  # 并行写入图像的线程数，提高保存速度
            image_writer_processes=1,
        )
    else:
        print("Load from previous dataset")
        dataset = LeRobotDataset(REPO_NAME, root=ROOT)

    action = np.zeros(7)
    episode_id = 0
    record_flag = False  # 录制标志：当检测到机器人开始移动时才设为 True
    while PnPEnv.env.is_viewer_alive() and episode_id < NUM_DEMO:
        PnPEnv.step_env()  # 维持仿真环境的物理运转
        if PnPEnv.env.loop_every(HZ=20):
            # 检查是否完成任务
            done = PnPEnv.check_success()
            if done:
                # 将缓冲区的数据保存为一段完整的录像（Episode）
                dataset.save_episode()
                PnPEnv.reset(seed=SEED)
                episode_id += 1
            # 获取键盘对机器人的控制指令
            action, reset = PnPEnv.teleop_robot()
            if not record_flag and sum(action) != 0:
                # 一旦检测到用户按下控制键，开始录制
                record_flag = True
                print("Start recording")
            if reset:
                # 如果用户按下 'Z' 键，重置环境并清除当前录制缓存
                PnPEnv.reset(seed=SEED)
                # PnPEnv.reset()
                dataset.clear_episode_buffer()
                record_flag = False
            # Step the environment
            # 获取末端位姿和两个摄像头的原始画面
            ee_pose = PnPEnv.get_ee_pose()
            agent_image, wrist_image = PnPEnv.grab_image()
            # 将图像调整为 256x256 分辨率（适配模型输入）
            agent_image = Image.fromarray(agent_image)
            wrist_image = Image.fromarray(wrist_image)
            agent_image = agent_image.resize((256, 256))
            wrist_image = wrist_image.resize((256, 256))
            agent_image = np.array(agent_image)
            wrist_image = np.array(wrist_image)
            joint_q = PnPEnv.step(action)
            if record_flag:
                # Add the frame to the dataset
                dataset.add_frame(
                    {
                        "observation.image": agent_image,
                        "observation.wrist_image": wrist_image,
                        "observation.state": ee_pose,
                        "action": joint_q,
                        "obj_init": PnPEnv.obj_init_pose,
                        # "task": TASK_NAME,
                    },
                    task=TASK_NAME,
                )
            PnPEnv.render(teleop=True)

    PnPEnv.env.close_viewer()

    stats = dataset.meta.stats
    PATH = dataset.root / "meta" / "stats.json"
    stats = serialize_dict(stats)
    write_json(stats, PATH)
    # Clean up the images folder
    shutil.rmtree(dataset.root / "images")
