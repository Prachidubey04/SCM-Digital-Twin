import numpy as np
import gymnasium as gym
from models.rl_environment import SupplyChainEnv
from models.digital_twin import DigitalTwin

def test_existing_simulator():
    print("=" * 60)
    print("TEST 1: EXISTING DIGITAL TWIN SIMULATOR")
    print("=" * 60)
    sim = DigitalTwin(simulation_days=30)
    sim.reset()
    done = False
    step_count = 0
    while not done:
        _, _, done, _ = sim.step(action=None)
        step_count += 1
    
    summary = sim.get_summary()
    print(f"[OK] Existing simulator completed {step_count} steps successfully.")
    print(f"     Total Demand: {summary['Total Demand']:,.2f}")
    print(f"     Total Fulfilled: {summary['Total Fulfilled']:,.2f}")
    print(f"     Service Level: {summary['Service Level (%)']:.2f}%")
    print(f"     Total Cost: ${summary['Total Cost ($)']:,.2f}")
    assert step_count == 30, f"Expected 30 steps, got {step_count}"
    print("  [PASS] Existing simulator test passed!\n")

def test_gymnasium_rl_environment():
    print("=" * 60)
    print("TEST 2: NEW GYMNASIUM RL ENVIRONMENT (SupplyChainEnv)")
    print("=" * 60)
    env = SupplyChainEnv(simulation_days=30)
    
    # 1. Test Reset
    obs, info = env.reset(seed=42)
    print(f"[OK] Reset successful!")
    print(f"     Observation Space: {env.observation_space}")
    print(f"     Action Space:      {env.action_space}")
    print(f"     Initial Obs Shape:  {obs.shape} (dtype={obs.dtype})")
    print(f"     Initial Obs Vector: {obs}")
    
    assert isinstance(obs, np.ndarray), "Observation must be a numpy ndarray"
    assert obs.shape == (16,), f"Expected shape (16,), got {obs.shape}"

    # 2. Test Step Execution for 30 steps
    terminated = False
    step_count = 0
    total_reward = 0.0
    
    print("\n[OK] Executing 30 steps using Gymnasium interface...")
    while not terminated:
        # Sample action from action_space
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        step_count += 1
        total_reward += reward
        
        # Verify Gymnasium step contract types
        assert isinstance(obs, np.ndarray), "Obs must be numpy ndarray"
        assert isinstance(reward, (float, int, np.floating)), "Reward must be numeric"
        assert isinstance(terminated, bool), "Terminated must be bool"
        assert isinstance(truncated, bool), "Truncated must be bool"
        assert isinstance(info, dict), "Info must be dict"

    print(f"[OK] Gymnasium episode completed in {step_count} steps!")
    print(f"     Cumulative Episode Reward: {total_reward:,.2f}")
    print(f"     Final Day: {info['current_day']}")
    print(f"     Final Obs Vector: {obs}")
    
    assert step_count == 30, f"Expected 30 steps, got {step_count}"
    assert terminated == True, "Episode should be terminated after 30 steps"
    print("  [PASS] Gymnasium RL environment test passed!\n")

if __name__ == "__main__":
    test_existing_simulator()
    test_gymnasium_rl_environment()
    print("=" * 60)
    print("ALL TESTS PASSED SUCCESSFULLY! NOTHING WAS BROKEN.")
    print("=" * 60)
