"""Collect combat demonstrations with privileged teacher labels, not evaluation seeds."""
import subprocess
import sys

if __name__=='__main__':
    subprocess.run([sys.executable,'-m','eval.run_episode','--policy','oracle','--observation',
                    'privileged_labels','--seed','0','--episodes','8','--purpose','training',
                    '--output','results/raw/teacher-train'],check=True)
