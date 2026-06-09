#!/bin/bash
##################################################################################
# IsaacLab (GPU Simulator) — Multi-GPU parallel launcher
#
# Usage:
#   bash scripts/run_isaaclab.sh
#   GPU_IDS="0 1 2 4 5" JOBS_PER_GPU=1 bash scripts/run_isaaclab.sh
#   USE_STATE_CLASSIFIER_FLAGS="true" bash scripts/run_isaaclab.sh
#   USE_STATE_CLASSIFIER_FLAGS="true false" bash scripts/run_isaaclab.sh
#
# 也可用环境变量覆盖（与 GPU_IDS / JOBS_PER_GPU / NUM_TRAIN_ENVS 等价）:
#   GPUS="0 1" MAX_JOBS_PER_GPU=1
#
# 注意: 每个任务默认 num_train_envs=1024，显存占用大，JOBS_PER_GPU 建议从 1 开始。
# 脚本已设置 OMNI_KIT_ACCEPT_EULA=YES（接受 Omniverse EULA，避免后台任务卡在交互提示）。
#
# Isaac Lab 与 humanoid-bench 不能共用 .venv。若存在 .venv-isaac，脚本会自动使用它。
# 安装: UV_PROJECT_ENVIRONMENT=.venv-isaac uv sync --extra isaaclab
##################################################################################

set -euo pipefail

# Isaac Sim 首次导入会提示 EULA；后台任务无 stdin 会失败，见 logs 中 "EOF when reading a line"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Isaac Lab 与 humanoid-bench 冲突，需独立 venv（默认 .venv-isaac）
if [[ -z "${UV_PROJECT_ENVIRONMENT:-}" && -d "${PROJECT_ROOT}/.venv-isaac" ]]; then
    export UV_PROJECT_ENVIRONMENT="${PROJECT_ROOT}/.venv-isaac"
fi

if ! uv run python -c "import importlib.util; raise SystemExit(0 if importlib.util.find_spec('isaaclab') else 1)"; then
    echo "[ERROR] 当前 uv 环境中未找到 isaaclab（ModuleNotFoundError）。" >&2
    echo "  当前 UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-默认 .venv}" >&2
    echo "  请先安装 Isaac Lab 环境，例如:" >&2
    echo "    UV_PROJECT_ENVIRONMENT=.venv-isaac uv sync --extra isaaclab" >&2
    echo "  然后再运行本脚本。" >&2
    exit 1
fi

echo "[INFO] 使用 uv 环境: ${UV_PROJECT_ENVIRONMENT:-${PROJECT_ROOT}/.venv}"

##################################################################################
# ★ 用户配置（直接改这里，或用环境变量覆盖）
##################################################################################

GPU_IDS="${GPU_IDS:-}"
JOBS_PER_GPU="${JOBS_PER_GPU:-${MAX_JOBS_PER_GPU:-1}}"
NUM_TRAIN_ENVS="${NUM_TRAIN_ENVS:-1024}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs/isaaclab}"
USE_STATE_CLASSIFIER_FLAGS="${USE_STATE_CLASSIFIER_FLAGS:-true}"

##################################################################################
# 解析 GPU 列表
##################################################################################

if [[ -z "${GPU_IDS}" && -n "${GPUS:-}" ]]; then
    GPU_IDS="${GPUS}"
fi

if [[ -z "${GPU_IDS}" ]]; then
    if ! command -v nvidia-smi &>/dev/null; then
        echo "[ERROR] nvidia-smi not found.请设置 GPU_IDS，例如: GPU_IDS='0'" >&2
        exit 1
    fi
    mapfile -t GPU_ARRAY < <(nvidia-smi --query-gpu=index --format=csv,noheader)
    echo "[INFO] GPU_IDS 未设置，自动使用全部 GPU"
else
    read -r -a GPU_ARRAY <<< "${GPU_IDS}"
fi

NUM_GPUS="${#GPU_ARRAY[@]}"
if [[ "${NUM_GPUS}" -eq 0 ]]; then
    echo "[ERROR] 未配置可用 GPU。" >&2
    exit 1
fi

if ! [[ "${JOBS_PER_GPU}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] JOBS_PER_GPU 必须是正整数，当前: ${JOBS_PER_GPU}" >&2
    exit 1
fi

if ! [[ "${NUM_TRAIN_ENVS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] NUM_TRAIN_ENVS 必须是正整数，当前: ${NUM_TRAIN_ENVS}" >&2
    exit 1
fi

MAX_PARALLEL=$((NUM_GPUS * JOBS_PER_GPU))
mkdir -p "${LOG_DIR}"

echo "============================================================"
echo "Project root     : ${PROJECT_ROOT}"
echo "使用的 GPU       : ${GPU_ARRAY[*]}  (共 ${NUM_GPUS} 张)"
echo "每 GPU 并行任务数: ${JOBS_PER_GPU}  (独立 train.py 进程)"
echo "每任务并行环境数 : ${NUM_TRAIN_ENVS}  (num_train_envs)"
echo "最大同时运行任务: ${MAX_PARALLEL}"
echo "日志目录         : ${LOG_DIR}"
read -r -a USE_STATE_CLASSIFIER_ARRAY <<< "${USE_STATE_CLASSIFIER_FLAGS}"
echo "DICE 开关        : ${USE_STATE_CLASSIFIER_ARRAY[*]}"
echo "============================================================"

##################################################################################
# Experiment grid
##################################################################################

env_names=(
    "Isaac-Repose-Cube-Shadow-Direct-v0"
    # "Isaac-Repose-Cube-Allegro-Direct-v0"
    # "Isaac-Velocity-Flat-G1-v0"
    # "Isaac-Velocity-Rough-G1-v0"
    # "Isaac-Velocity-Flat-H1-v0"
    # "Isaac-Velocity-Rough-H1-v0"
    # "Isaac-Lift-Cube-Franka-v0"
    # "Isaac-Open-Drawer-Franka-v0"
    # "Isaac-Velocity-Flat-Anymal-C-v0"
    # "Isaac-Velocity-Rough-Anymal-C-v0"
    # "Isaac-Velocity-Flat-Anymal-D-v0"
    # "Isaac-Velocity-Rough-Anymal-D-v0"
)
seeds=( 0 1000 2000 3000 4000 )

##################################################################################
# Job launcher
##################################################################################

PIDS=()
PID_GPUS=()
PID_NAMES=()
FAIL=0

declare -A GPU_JOB_COUNT=()
for gpu in "${GPU_ARRAY[@]}"; do
    GPU_JOB_COUNT["${gpu}"]=0
done

pick_gpu_with_free_slot() {
    local selected="${GPU_ARRAY[0]}"
    local min_load="${JOBS_PER_GPU}"
    for gpu in "${GPU_ARRAY[@]}"; do
        local load="${GPU_JOB_COUNT[$gpu]:-0}"
        if [[ "${load}" -lt "${JOBS_PER_GPU}" && "${load}" -lt "${min_load}" ]]; then
            min_load="${load}"
            selected="${gpu}"
        fi
    done
    if [[ "${GPU_JOB_COUNT[$selected]:-0}" -ge "${JOBS_PER_GPU}" ]]; then
        echo ""
        return 1
    fi
    echo "${selected}"
}

wait_for_slot() {
    while true; do
        local running=0
        local new_pids=()
        local new_gpus=()
        local new_names=()

        for i in "${!PIDS[@]}"; do
            if kill -0 "${PIDS[$i]}" 2>/dev/null; then
                running=$((running + 1))
                new_pids+=("${PIDS[$i]}")
                new_gpus+=("${PID_GPUS[$i]}")
                new_names+=("${PID_NAMES[$i]}")
            else
                local finished_gpu="${PID_GPUS[$i]}"
                GPU_JOB_COUNT["${finished_gpu}"]=$((GPU_JOB_COUNT["${finished_gpu}"] - 1))
                if ! wait "${PIDS[$i]}"; then
                    echo "[FAILED] ${PID_NAMES[$i]} (pid ${PIDS[$i]}, gpu ${finished_gpu})" >&2
                    FAIL=1
                else
                    echo "[DONE]   ${PID_NAMES[$i]} (gpu ${finished_gpu})"
                fi
            fi
        done

        PIDS=("${new_pids[@]}")
        PID_GPUS=("${new_gpus[@]}")
        PID_NAMES=("${new_names[@]}")

        if [[ "${running}" -lt "${MAX_PARALLEL}" ]]; then
            break
        fi
        sleep 2
    done
}

launch_job() {
    local env_name="$1"
    local seed="$2"
    local use_state_classifier="$3"

    wait_for_slot

    local gpu_id
    gpu_id="$(pick_gpu_with_free_slot)"
    if [[ -z "${gpu_id}" ]]; then
        echo "[ERROR] 无法为 ${env_name} seed${seed} dice=${use_state_classifier} 分配 GPU（各卡已满）" >&2
        exit 1
    fi

    GPU_JOB_COUNT["${gpu_id}"]=$((GPU_JOB_COUNT["${gpu_id}"] + 1))

    local dice_tag
    if [[ "${use_state_classifier}" == "true" ]]; then
        dice_tag="dice"
    else
        dice_tag="nodice"
    fi

    local job_name="${env_name}_seed${seed}_${dice_tag}"
    local log_file="${LOG_DIR}/${job_name}_gpu${gpu_id}.log"

    echo "[LAUNCH] ${job_name} -> GPU ${gpu_id} | use_state_classifier=${use_state_classifier} | num_train_envs=${NUM_TRAIN_ENVS} | log: ${log_file}"

    (
        export CUDA_VISIBLE_DEVICES="${gpu_id}"
        export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA}"
        uv run python train.py \
            --config_name flashSAC_base \
            --overrides seed="${seed}" \
            --overrides run_name="${job_name}" \
            --overrides group_name=isaaclab_${dice_tag} \
            --overrides agent.use_state_classifier="${use_state_classifier}" \
            --overrides env=isaaclab \
            --overrides env.env_name="${env_name}" \
            --overrides num_env_steps=50_000_896 \
            --overrides num_train_envs="${NUM_TRAIN_ENVS}" \
            --overrides num_eval_envs=null \
            --overrides num_record_envs=null \
            --overrides num_eval_episodes=1024 \
            --overrides num_record_episodes=0 \
            --overrides agent=flashSAC \
            --overrides agent.buffer_max_length=10_000_000 \
            --overrides agent.buffer_min_length=100_000 \
            --overrides agent.buffer_device_type=cuda \
            --overrides agent.sample_batch_size=2048 \
            --overrides agent.use_amp=true \
            --overrides agent.compile_mode=max-autotune-no-cudagraphs \
            --overrides updates_per_interaction_step=2 \
            --overrides agent.asymmetric_observation=false \
            --overrides gamma=0.99 \
            --overrides n_step=3
    ) >"${log_file}" 2>&1 &

    PIDS+=("$!")
    PID_GPUS+=("${gpu_id}")
    PID_NAMES+=("${job_name}")
}

for use_state_classifier in "${USE_STATE_CLASSIFIER_ARRAY[@]}"; do
    if [[ "${use_state_classifier}" != "true" && "${use_state_classifier}" != "false" ]]; then
        echo "[ERROR] use_state_classifier 只能是 true 或 false，当前: ${use_state_classifier}" >&2
        exit 1
    fi
    for seed in "${seeds[@]}"; do
        for env_name in "${env_names[@]}"; do
            launch_job "${env_name}" "${seed}" "${use_state_classifier}"
        done
    done
done

while [[ "${#PIDS[@]}" -gt 0 ]]; do
    wait_for_slot
done

if [[ "${FAIL}" -ne 0 ]]; then
    echo "[ERROR] 部分任务失败，请查看 ${LOG_DIR}" >&2
    exit 1
fi

echo "[OK] 全部任务已完成。"
