import matplotlib.pyplot as plt
import torch
from lerobot.configs.types import FeatureType
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from torchvision import transforms


class AddGaussianNoise:
    """
    Adds Gaussian noise to a tensor.
    """

    def __init__(self, mean=0.0, std=0.01):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        # Adds noise: tensor remains a tensor.
        noise = torch.randn(tensor.size()) * self.std + self.mean
        return tensor + noise

    def __repr__(self):
        return f"{self.__class__.__name__}(mean={self.mean}, std={self.std})"


class EpisodeSampler(torch.utils.data.Sampler):
    def __init__(self, dataset: LeRobotDataset, episode_index: int):
        from_idx = dataset.episode_data_index["from"][episode_index].item()
        to_idx = dataset.episode_data_index["to"][episode_index].item()
        self.frame_ids = range(from_idx, to_idx)

    def __iter__(self):
        return iter(self.frame_ids)

    def __len__(self) -> int:
        return len(self.frame_ids)


def clamp_transform(x):
    return x.clamp(0, 1)


if __name__ == "__main__":
    device = torch.device("cuda")
    # 设置训练步数和日志频率
    training_steps = 3000
    log_freq = 100
    root = "./demo_data_example"
    # 获取数据集元数据（特征定义、统计信息等）
    dataset_metadata = LeRobotDatasetMetadata("omy_pnp", root=root)
    # 自动识别哪些是输入（图像、位姿），哪些是输出（动作）
    features = dataset_to_policy_features(dataset_metadata.features)
    output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {key: ft for key, ft in features.items() if key not in output_features}
    print("Input features:", input_features, "\nOutput features:", output_features)
    # Input features:
    # {'observation.image': PolicyFeature(type=<FeatureType.VISUAL: 'VISUAL'>, shape=(3, 256, 256)),
    # 'observation.wrist_image': PolicyFeature(type=<FeatureType.VISUAL: 'VISUAL'>, shape=(3, 256, 256)),
    # 'observation.state': PolicyFeature(type=<FeatureType.STATE: 'STATE'>, shape=(6,))}
    # Output features:
    # {'action': PolicyFeature(type=<FeatureType.ACTION: 'ACTION'>, shape=(7,))}
    # 本示例移除腕部相机，仅使用全局相机
    input_features.pop("observation.wrist_image")
    # chunk_size=10 表示模型每次预测会输出未来 10 步的动作序列
    cfg = ACTConfig(input_features=input_features, output_features=output_features, chunk_size=10, n_action_steps=10)
    # 根据模型要求的“时间窗口”解析数据集的时间戳
    delta_timestamps = resolve_delta_timestamps(cfg, dataset_metadata)
    # 实例化策略并传入数据集统计信息（用于数据标准化，即归一化）
    policy = ACTPolicy(cfg, dataset_stats=dataset_metadata.stats)
    policy.train()
    policy.to(device)

    # Create a transformation pipeline that converts a PIL image to a tensor, then adds noise.
    transform = transforms.Compose([AddGaussianNoise(mean=0.0, std=0.02), transforms.Lambda(clamp_transform)])

    # We can then instantiate the dataset with these delta_timestamps configuration.
    dataset = LeRobotDataset("omy_pnp", delta_timestamps=delta_timestamps, root=root, image_transforms=transform)

    # Then we create our optimizer and dataloader for offline training.
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=0,
        batch_size=64,
        shuffle=True,
        pin_memory=device.type != "cpu",
        drop_last=True,
    )

    # Run training loop.
    step = 0
    done = False
    while not done:
        for batch in dataloader:
            inp_batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            loss, _ = policy.forward(inp_batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if step % log_freq == 0:
                print(f"step: {step} loss: {loss.item():.3f}")
            step += 1
            if step >= training_steps:
                done = True
                break

    # Save the policy to disk.
    if root == "./demo_data_example":
        policy.save_pretrained("./ckpt/act_y_example")
    else:
        policy.save_pretrained("./ckpt/act_y")

    policy.eval()
    actions = []
    gt_actions = []
    images = []
    episode_index = 0
    episode_sampler = EpisodeSampler(dataset, episode_index)
    test_dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=0,
        batch_size=1,
        shuffle=False,
        pin_memory=device.type != "cpu",
        sampler=episode_sampler,
    )
    policy.reset()
    for batch in test_dataloader:
        inp_batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        action = policy.select_action(inp_batch)
        actions.append(action)
        gt_actions.append(inp_batch["action"][:, 0, :])
        images.append(inp_batch["observation.image"])
    actions = torch.cat(actions, dim=0)
    gt_actions = torch.cat(gt_actions, dim=0)
    print(f"Mean action error: {torch.mean(torch.abs(actions - gt_actions)).item():.3f}")

    """
    plot actions and gt_actions
    """

    action_dim = 7

    fig, axs = plt.subplots(action_dim, 1, figsize=(10, 10))

    for i in range(action_dim):
        axs[i].plot(actions[:, i].cpu().detach().numpy(), label="pred")
        axs[i].plot(gt_actions[:, i].cpu().detach().numpy(), label="gt")
        axs[i].legend()
    plt.show()
