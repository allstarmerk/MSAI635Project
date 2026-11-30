#!/usr/bin/env bash
# Live demo runner for macOS (Terminal) and Linux.
# Runs the live demo steps from the README in order. Each step must finish and
# produce its output files before the next one starts; the script stops with a
# message if anything fails.
#
#   bash live_demo.sh                 run every step, pausing between demos
#   bash live_demo.sh --from 3        start at Demo 3
#   bash live_demo.sh --skip-tests    skip the test check
#   bash live_demo.sh --no-pause      run straight through without waiting for Enter

FROM=1
SKIP_TESTS=0
NO_PAUSE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --no-pause) NO_PAUSE=1; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

cd "$(dirname "$0")" || exit 1

# Use the project's .venv (or venv), else the environment that is already
# active, else whatever python3/python is on the PATH.
PY=""
for candidate in .venv/bin/python venv/bin/python .venv/Scripts/python.exe venv/Scripts/python.exe \
                 "${VIRTUAL_ENV:-/nonexistent}/bin/python" "${VIRTUAL_ENV:-/nonexistent}/Scripts/python.exe"; do
  if [ -x "$candidate" ]; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then PY="$(command -v python3 || command -v python)"; fi
if [ -z "$PY" ]; then
  echo "No Python found. Follow 'First time on a new computer' in the README first."
  exit 1
fi
echo "Project folder: $(pwd)"
echo "Python:         $PY"
if ! "$PY" -c "import numpy, pandas, matplotlib, gymnasium, pytest" 2>/dev/null; then
  echo "This Python is missing the project's packages. Run:"
  echo "  \"$PY\" -m pip install -r requirements.txt"
  exit 1
fi
if [ ! -f experiments/dqn/runs.zip ]; then
  echo "The saved models are missing. Run 'git checkout DevBranch' and 'git pull' first."
  exit 1
fi

if command -v open >/dev/null 2>&1 && [ "$(uname)" = "Darwin" ]; then
  OPENER=open
elif command -v xdg-open >/dev/null 2>&1; then
  OPENER=xdg-open
else
  OPENER=start
fi

DEMO_PID=""
trap '[ -n "$DEMO_PID" ] && kill "$DEMO_PID" 2>/dev/null' EXIT

banner() {
  echo
  echo "======================================================================"
  echo "  $1"
  echo "======================================================================"
}

stop_demo() {
  echo
  echo "STOPPED: $1"
  exit 1
}

wait_presenter() {
  [ "$NO_PAUSE" = 1 ] && return
  echo
  read -r -p "Press Enter to continue to $1 " _
}

# Runs one Python command and stops the demo if it fails.
step() {
  local label="$1"; shift
  echo
  echo "> python $*"
  "$PY" "$@" || stop_demo "$label failed (exit code $?)."
}

# Confirms the step wrote the files the next step or the audience needs.
assert_files() {
  for f in "$@"; do
    [ -e "$f" ] || stop_demo "Expected output is missing: $f"
  done
  echo "OK: all expected files were written."
}

open_files() {
  for f in "$@"; do "$OPENER" "$f" >/dev/null 2>&1; done
}

if [ "$FROM" -lt 1 ] || [ "$FROM" -gt 5 ]; then stop_demo "--from must be between 1 and 5."; fi

# ---------------------------------------------------------------- get ready
if [ "$SKIP_TESTS" = 0 ]; then
  banner "Get ready: running the test suite"
  step "The test suite" -m pytest -q tests
  echo "Tests passed."
fi

# ---------------------------------------------------------------- Demo 1
if [ "$FROM" -le 1 ]; then
  banner "Demo 1: live trading page"
  echo "Starting the page; it opens in the browser."
  "$PY" run_demo.py &
  DEMO_PID=$!
  sleep 4
  kill -0 "$DEMO_PID" 2>/dev/null || stop_demo "The trading page did not start."
  echo
  echo "Press Play, then type another Market seed and select Load market."
  read -r -p "Press Enter here when finished to close the page server " _
  kill "$DEMO_PID" 2>/dev/null
  wait "$DEMO_PID" 2>/dev/null
  DEMO_PID=""
  echo "Trading page stopped."
fi

# ---------------------------------------------------------------- Demo 2
if [ "$FROM" -le 2 ]; then
  wait_presenter "Demo 2 (train the agents live)"
  banner "Demo 2: train Q-learning, SARSA and DQN live"
  rm -rf results/smoke
  step "Training" run_experiment.py --methods q_learning sarsa dqn --dqn-learning-rate 0.001 \
    --episodes 20 --eval-episodes 5 --seed 17 --out results/smoke
  assert_files results/smoke/learning_curves.png results/smoke/policy_dqn_zeta0.1.png
  open_files results/smoke/learning_curves.png results/smoke/policy_dqn_zeta0.1.png
  echo
  echo "The 20-episode curve only shows the pipeline running. Opening the real curve:"
  echo "5,000 training episodes, averaged over the 8 training seeds of the full study."
  assert_files experiments/learning_curves/learning_curves.png
  open_files experiments/learning_curves/learning_curves.png
fi

# ---------------------------------------------------------------- Demo 3
if [ "$FROM" -le 3 ]; then
  wait_presenter "Demo 3 (main results from the saved models)"
  banner "Demo 3: main results from the saved models"
  rm -rf results/dqn-replay
  step "Unzipping the saved runs" -m zipfile -e experiments/dqn/runs.zip results/dqn-replay
  runs=(results/dqn-replay/final/run-*)
  [ -d "${runs[0]}" ] || stop_demo "No saved runs were found in results/dqn-replay/final."
  echo "Found ${#runs[@]} saved runs."
  step "The comparison" compare_runs.py --out results/dqn-replay/summary --paired-reference q_learning "${runs[@]}"
  assert_files results/dqn-replay/summary/strategy_means.csv
  step "The comparison chart" plot_comparison.py results/dqn-replay/summary \
    --out results/dqn-replay/summary/comparison.png
  assert_files results/dqn-replay/summary/comparison.png
  open_files results/dqn-replay/summary/comparison.png
fi

# ---------------------------------------------------------------- Demo 4
if [ "$FROM" -le 4 ]; then
  wait_presenter "Demo 4 (PPO and the full comparison table)"
  banner "Demo 4: PPO and the full comparison table"
  rm -rf results/ppo-replay
  step "The PPO evaluation" run_ppo_study.py evaluate --out results/ppo-replay --workers 4
  assert_files results/ppo-replay/strategy_means.csv results/ppo-replay/paired_differences.csv
fi

# ---------------------------------------------------------------- Optional
echo
if [ "$NO_PAUSE" = 1 ]; then
  answer=y
else
  read -r -p "Run the optional five-strategy inventory study (about 20 seconds)? [y/N] " answer
fi
case "$answer" in
  [yY]*)
    banner "Optional: five-strategy inventory study"
    rm -rf results/five-strategy
    step "The threshold validation" study_threshold.py --out results/five-strategy/threshold_validation.csv
    assert_files results/five-strategy/threshold_validation.csv
    step "The inventory study" run_inventory_study.py --out results/five-strategy \
      --threshold-table results/five-strategy/threshold_validation.csv --workers 4
    assert_files results/five-strategy/episodes.csv.gz
    step "The study summary" summarize_inventory_study.py results/five-strategy/episodes.csv.gz \
      --out results/five-strategy/summary
    assert_files results/five-strategy/summary/strategy_means.csv
    open_files results/five-strategy/summary/strategy_means.csv
    ;;
esac

banner "Live demo complete"
