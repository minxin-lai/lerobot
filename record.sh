#!/bin/bash

ROBOT_TYPE="franka"
ROBOT_MODE="teleop"
PLAY_SOUNDS="false"
TELEOP_TYPE="space_mouse"
DATASET_FPS="30"
DATASET_ROOT="./dataset/stack_cube_lmx"
DATASET_REPO_ID="embint/stack_cube_lmx"
TASK_PROMPT="Pick up the red cube and stack it on top of the blue cube."
EPISODE_TIME_S="1800"
RESET_TIME_S="1800"
PUSH_TO_HUB="false"
RESUME="false"

# Resume only when a prior local LeRobot dataset exists with both metadata and recorded data.
if [ -d "$DATASET_ROOT/meta" ] && [ -d "$DATASET_ROOT/data" ]; then
    if find "$DATASET_ROOT/data" -type f | read -r _; then
        RESUME="true"
    fi
fi

# LeRobotDataset.create() requires a non-existent root directory. If a partial local dataset
# exists but is not resumable, remove it so recording can start from a clean local dataset.
if [ "$RESUME" != "true" ] && [ -e "$DATASET_ROOT" ]; then
    echo "Removing incomplete local dataset at $DATASET_ROOT before starting a new recording."
    rm -rf "$DATASET_ROOT"
fi

python3 ./src/lerobot/record.py \
    --robot.type="$ROBOT_TYPE" \
    --robot.mode="$ROBOT_MODE" \
    --play_sounds="$PLAY_SOUNDS" \
    --teleop.type="$TELEOP_TYPE" \
    --dataset.fps="$DATASET_FPS" \
    --dataset.root="$DATASET_ROOT" \
    --dataset.repo_id="$DATASET_REPO_ID" \
    --dataset.single_task="$TASK_PROMPT" \
    --dataset.episode_time_s="$EPISODE_TIME_S" \
    --dataset.reset_time_s="$RESET_TIME_S" \
    --dataset.push_to_hub="$PUSH_TO_HUB" \
    --resume="$RESUME"
