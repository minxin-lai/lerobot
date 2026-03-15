# Franka

## 启动

```bash
conda activate franka
cd /home/embint/lmx/lerobot
```

终端 1：

```bash
python3 gripper_control.py
```

终端 2：

```bash
bash record.sh
```

## 操作

- SpaceMouse 左键：夹爪开合
- SpaceMouse 右键：机器人回 home
- 键盘右方向键：结束当前阶段
- 键盘左方向键：重录当前 episode
- `Esc`：退出录制

## 录制流程

1. 开始录制后，完成一条演示。
2. 按右方向键，结束录制阶段。
3. reset 场景和机器人。
4. 再按右方向键，开始下一条。

实际操作顺序：

1. 完成一条演示后，按键盘右方向键，结束录制阶段。
2. 按 `SpaceMouse` 右键，让机器人回 home。
3. 手动把场景恢复到初始状态，比如把方块放回起始位置。
4. 确认夹爪、相机视野和机器人位置都正常。
5. 再按一次键盘右方向键，结束 reset 阶段并开始下一条。

## 配置

改这个文件：

```bash
/home/embint/lmx/lerobot/record.sh
```

主要看：

- `DATASET_ROOT`
- `DATASET_REPO_ID`
- `TASK_PROMPT`
- `DATASET_FPS`

脚本现在会自动判断：

- 本地有完整数据集就续录
- 只有半成品目录就删除后重建
- 不会去上传 Hugging Face

## 常见问题

### 1. 第一次录制报 Hugging Face 401

不是上传问题，通常是本地目录不完整但脚本误以为要续录。现在 `record.sh` 已经改成自动判断。

### 2. `FileExistsError: [Errno 17] File exist`

说明目录存在，但不是可续录的完整数据集。现在 `record.sh` 会自动清理这种半成品目录。

### 3. `libfranka: ... communication_constraints_violation`

这次排查到的根因是：

- Franka 控制循环和 RealSense 读帧跑在同一个主循环里
- RealSense 偶发 `Timed out waiting for frame ... after 200 ms`
- 相机超时会阻塞控制循环
- 控制周期被拖慢后，Franka 触发 reflex，报 `communication_constraints_violation`

典型现象：

- reset 阶段更容易出现
- 伴随 `Failed to read wrist_camera/fixed_camera frame`
- 程序随后 abort

临时规避：

- 降低 `DATASET_FPS`
- 降低 SpaceMouse 缩放
- reset 时不要持续给大动作

## TODO

- 解决夹爪控制延时大的问题，按键后大约 0.5s 夹爪才开始闭合。
- 解决 RealSense 相机掉帧问题，采集后期容易频繁 timeout。
- 让 Franka 控制和相机采集解耦，避免相机超时阻塞控制循环。
- 相机读取改成非阻塞或更短 timeout，减少 `communication_constraints_violation`。
