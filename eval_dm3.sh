#!/bin/bash

# Check if a port argument is provided
if [ $# -lt 4 ]; then
    echo "Usage: $0 <carla_port> <gpu_device> <checkpoint_path> [additional_eval_parameters]"
    exit 1
fi

# Configuration
CARLA_PORT=$1
GPU_DEVICE=$2
CHECKPOINT_PATH=$3
LOG_FILE="eval_log_${CARLA_PORT}.log"
# Keep everything on the one card named by $GPU_DEVICE (an nvidia-smi index).
# CUDA_DEVICE_ORDER makes CUDA number its devices like nvidia-smi does.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# CARLA renders through Vulkan, which CUDA_VISIBLE_DEVICES does not filter, and
# Vulkan's device order is not PCI order - so -graphicsadapter needs Vulkan's own
# index for this card. Resolve it by matching PCI bus numbers (nvidia-smi reports
# the bus in hex, vulkaninfo in decimal).
TARGET_BUS=$((16#$(nvidia-smi --query-gpu=pci.bus_id -i "$GPU_DEVICE" --format=csv,noheader | cut -d: -f2)))
VULKAN_ADAPTER=$(vulkaninfo 2>/dev/null | awk -v t="$TARGET_BUS" '
    /^GPU[0-9]+:/ { gsub(/[^0-9]/, "", $1); gpu = $1 }
    /pciBus/      { if ($3 + 0 == t) { print gpu; exit } }')
if [ -z "$VULKAN_ADAPTER" ]; then
    echo "WARNING: could not resolve Vulkan adapter for GPU $GPU_DEVICE (is vulkan-tools installed?); falling back to $GPU_DEVICE" >&2
    VULKAN_ADAPTER=$GPU_DEVICE
fi

CARLA_SERVER_COMMAND="$CARLA_ROOT/CarlaUE4.sh -RenderOffScreen -graphicsadapter=$VULKAN_ADAPTER -carla-port=$CARLA_PORT -benchmark -fps=10"
# Pattern used to detect a running CARLA; derived so it stays in sync with the command above.
CARLA_PATTERN="CarlaUE4.sh -RenderOffScreen -graphicsadapter=$VULKAN_ADAPTER -carla-port=$CARLA_PORT -benchmark -fps=10"
EVAL_SCRIPT="dreamerv3/eval.py"
# CUDA_VISIBLE_DEVICES hides the other cards from JAX, which would otherwise
# reserve a few hundred MB on each; the one visible card is then JAX's device 0.
COMMON_PARAMS="--env.world.carla_port $CARLA_PORT --dreamerv3.jax.policy_devices 0 --dreamerv3.run.from_checkpoint $CHECKPOINT_PATH"
ADDITIONAL_PARAMS="${@:4}"  # Capture all additional parameters passed to the script
EVAL_COMMAND="env CUDA_VISIBLE_DEVICES=$GPU_DEVICE python -u $EVAL_SCRIPT $COMMON_PARAMS $ADDITIONAL_PARAMS"
# Eval writes its exit status here, so a normal finish (status 0, after
# dreamerv3.run.steps worth of episodes) is not mistaken for a crash and
# relaunched - which would overwrite the results in logdir.
STATUS_FILE=".eval_exit_${CARLA_PORT}"

# Clear log file before starting
> $LOG_FILE

# Function to log messages with timestamp
log_with_timestamp() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> $LOG_FILE
}

# Function to start or restart CARLA
launch_carla() {
    # Check if CARLA is running
    if ! pgrep -f "$CARLA_PATTERN" > /dev/null; then
        log_with_timestamp "CARLA server is not running on port $CARLA_PORT. Starting or restarting..."
        # Kill any existing CARLA processes on the same port
        fuser -k ${CARLA_PORT}/tcp
        # Start CARLA
        CUDA_VISIBLE_DEVICES=$GPU_DEVICE $CARLA_SERVER_COMMAND &
        # Wait for CARLA to fully start
        while ! nc -z localhost $CARLA_PORT; do
            log_with_timestamp "Waiting for CARLA server to start on port $CARLA_PORT..."
            sleep 1  # delay to prevent excessive resource usage
        done
        log_with_timestamp "CARLA server is up and running on port $CARLA_PORT."
    fi
}

# Function to start the eval script
start_eval() {
    launch_carla
    # Start the eval script, recording its exit status when it stops
    rm -f "$STATUS_FILE"
    ( $EVAL_COMMAND >> $LOG_FILE 2>&1; echo $? > "$STATUS_FILE" ) &
    EVAL_PID=$!
    # Give python a moment to appear, so the watchdog below does not mistake
    # process startup for an immediate crash.
    for _ in $(seq 1 30); do
        pgrep -f "$EVAL_SCRIPT" > /dev/null && break
        [ -f "$STATUS_FILE" ] && break
        sleep 1
    done
    # Log the information about the log file
    log_with_timestamp "Eval session started successfully. Logs are being written to: $LOG_FILE"
    echo -e "\033[1;32mEval session started successfully. Logs are being written to: $LOG_FILE\033[0m"
}

# Function to clean up processes on exit
cleanup() {
    log_with_timestamp "Cleaning up and exiting..."
    # Kill CARLA process
    fuser -k ${CARLA_PORT}/tcp
    # Kill eval: $EVAL_PID is the subshell that records the exit status, so
    # python is its child and has to be signalled too - otherwise it is
    # orphaned and keeps holding open files (on NFS that blocks deleting logdir).
    pkill -TERM -P $EVAL_PID >/dev/null 2>&1
    kill -TERM $EVAL_PID >/dev/null 2>&1
    wait $EVAL_PID >/dev/null 2>&1
    # Force anything of ours that ignored SIGTERM. Scoped to this run's own
    # children on purpose: a pattern match on the script name would also kill
    # parallel evals on other GPUs.
    sleep 2
    pkill -KILL -P $EVAL_PID >/dev/null 2>&1
    kill -KILL $EVAL_PID >/dev/null 2>&1
    exit
}

# Trap EXIT signal to call the cleanup function
trap cleanup SIGINT SIGTERM

# Initial start
log_with_timestamp "Starting eval on port $CARLA_PORT..."
log_with_timestamp "Eval command: $EVAL_COMMAND"
start_eval

while true; do
    # Check if the eval script is still running
    if ! pgrep -f "$EVAL_SCRIPT" > /dev/null; then
        # Exit status 0 means eval finished on its own; stop instead of
        # relaunching, which would overwrite the results just produced.
        if [ "$(cat "$STATUS_FILE" 2>/dev/null)" = "0" ]; then
            log_with_timestamp "Eval finished normally on port $CARLA_PORT. Exiting."
            echo -e "\033[1;32mEval finished normally. Results in logdir, logs: $LOG_FILE\033[0m"
            cleanup
        fi
        log_with_timestamp "Eval script crashed on port $CARLA_PORT. Restarting..."
        start_eval
    fi
    # Check if CARLA server needs to be restarted
    launch_carla
    # Check every minute
    sleep 60
done
