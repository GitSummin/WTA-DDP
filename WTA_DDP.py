"""
Weapon Target Assignment (WTA) via Deterministic Dynamic Programming (DDP)

Problem:
    Given a set of targets with associated values, a set of weapon types each
    with a limited inventory, and per-weapon kill probabilities against each
    target, find the weapon allocation that maximises the total expected damage
    inflicted on all targets.

Mathematical formulation:
    Maximise  sum_t  V_t * Pk_t(x_t)
    subject to  sum_t x_{w,t} <= m_w  for every weapon type w
                x_{w,t} >= 0, integer

    where
        V_t      = value of target t
        Pk_t(x)  = 1 - prod_w (1 - p_{w,t})^{x_w}   (kill probability)
        x_{w,t}  = number of weapon-type-w missiles fired at target t
        m_w      = total inventory of weapon type w

Approach:
    Backward DP over targets (stages). Each state is the remaining missile
    inventory vector. At each stage the algorithm enumerates all valid
    allocations for the current target and selects the one that maximises
    immediate reward plus the value-to-go.
"""

import numpy as np
import pandas as pd
from functools import reduce, lru_cache
import itertools
import time


class WeaponTargetAssignment:
    """Solves the static WTA problem with Deterministic Dynamic Programming."""

    def __init__(self, target_values, success_probabilities, missiles):
        """
        Parameters
        ----------
        target_values : array-like, shape (T,)
            Value (importance) of each target.
        success_probabilities : array-like, shape (W, T)
            Kill probability p[w, t] for weapon type w against target t.
        missiles : array-like, shape (W,)
            Available inventory for each weapon type.
        """
        self.target_values = np.array(target_values)           # V_t
        self.missiles = missiles                               # m_w (max inventory)
        self.success_probabilities = np.array(success_probabilities)  # p[w, t]
        self.T = len(target_values)                            # number of targets
        self.W = len(success_probabilities)                    # number of weapon types

        self.V = {}              # DP value table  V[t, state_idx]
        self.rewards = {}        # best immediate reward at each (t, state_idx)
        self.initial_state = tuple(missiles)
        self.Pk_values = {}      # kill probability records (keyed by state)
        self.memo = {}           # memoisation for find_max_reward_combination
        self.next_state_used = {}  # optimal next state at each (t, state_idx)

    # ------------------------------------------------------------------
    # Helper: encode a state tuple to a scalar index
    # ------------------------------------------------------------------
    @lru_cache(maxsize=None)
    def state_index(self, state):
        """Map a missile-inventory state tuple to a unique integer index."""
        weights = [
            reduce(lambda x, y: x * (y + 1), self.missiles[i + 1:], 1)
            for i in range(len(state))
        ]
        return int(np.dot(state, weights))

    # ------------------------------------------------------------------
    # Immediate reward: expected damage on target t when x missiles fired
    # ------------------------------------------------------------------
    @lru_cache(maxsize=None)
    def reward(self, t, state):
        """
        Compute V_t * Pk_t(state).

        Parameters
        ----------
        t     : target index (stage)
        state : tuple of missiles allocated to target t per weapon type
        """
        state_arr = np.array(state)
        survival_prob = np.prod((1 - self.success_probabilities[:, t]) ** state_arr)
        Pk = 1 - survival_prob          # kill probability for target t
        return self.target_values[t] * Pk

    # ------------------------------------------------------------------
    # Enumerate all sub-allocations <= current inventory
    # ------------------------------------------------------------------
    def get_valid_states(self, state):
        """Yield all integer allocation vectors x with 0 <= x_w <= state_w."""
        return (
            np.array(combo)
            for combo in itertools.product(*(range(s + 1) for s in state))
        )

    # ------------------------------------------------------------------
    # Backward DP: fill V[t, idx] for all stages and states
    # ------------------------------------------------------------------
    def calculate_optimal_value(self):
        """Run backward DP and return the optimal total expected damage."""
        print("Starting optimal value calculation...")
        start_time = time.time()

        # Pre-compute state indices for every reachable inventory vector
        all_states = list(itertools.product(*(range(m + 1) for m in self.missiles)))
        state_indices = {s: self.state_index(s) for s in all_states}

        # Boundary condition: value at the terminal stage (no more targets) is 0
        for state in all_states:
            idx = state_indices[state]
            self.V[self.T, idx] = 0

        # Initialise all other entries to -inf
        for t in range(self.T):
            for state in all_states:
                self.V[t, state_indices[state]] = -np.inf

        # Backward recursion over stages (targets)
        for t in reversed(range(self.T)):
            print(f"  Stage {t + 1}/{self.T} ...", end=" ", flush=True)
            stage_start = time.time()

            states_np = np.array([list(s) for s in all_states])
            idx_map = np.array([state_indices[tuple(s)] for s in states_np])

            for i, state in enumerate(states_np):
                # All possible allocations for this target (next states = remaining missiles)
                candidates = np.array(list(self.get_valid_states(state)))

                immediate = np.array([self.reward(t, tuple(c)) for c in candidates])

                # Remaining inventory after firing each candidate allocation
                remaining = state - candidates
                feasible = np.all(remaining >= 0, axis=1)

                imm_ok = immediate[feasible]
                rem_ok = remaining[feasible]
                cand_ok = candidates[feasible]

                future = np.array([
                    self.V[t + 1, state_indices[tuple(r)]]
                    for r in rem_ok
                ])
                total = imm_ok + future

                best = np.argmax(total)
                cur_idx = idx_map[i]
                self.V[t, cur_idx] = total[best]
                self.rewards[t, cur_idx] = imm_ok[best]
                self.next_state_used[t, cur_idx] = tuple(cand_ok[best])

            print(f"done ({time.time() - stage_start:.2f}s)")

        elapsed = time.time() - start_time
        print(f"Optimal value calculation completed in {elapsed:.2f}s")
        return self.V[0, state_indices[tuple(self.initial_state)]]

    # ------------------------------------------------------------------
    # Compute residual threat f' = total_value - optimal_damage
    # ------------------------------------------------------------------
    def calculate_total_and_f_value(self):
        """
        Return the residual threat value f'.

        f' = sum(V_t) - optimal expected damage
        A lower f' means more of the total target value is destroyed.
        """
        print("Calculating residual threat (f') ...")
        start_time = time.time()

        total_value = np.sum(self.target_values)
        optimal_damage = self.calculate_optimal_value()
        f_value = total_value - optimal_damage

        print(f"  Total target value : {total_value}")
        print(f"  Optimal damage     : {optimal_damage:.4f}")
        print(f"  Residual threat f' : {f_value:.4f}  ({time.time()-start_time:.2f}s)")
        return f_value

    # ------------------------------------------------------------------
    # Collect per-stage DP tables as DataFrames
    # ------------------------------------------------------------------
    def get_stage_values(self):
        """Return a list of DataFrames, one per stage, with DP table entries."""
        all_states = list(itertools.product(*(range(m + 1) for m in self.missiles)))
        states_np = np.array([list(s) for s in all_states])
        idx_map = np.array([self.state_index(tuple(s)) for s in states_np])

        stages = []
        for t in range(self.T + 1):
            rows = []
            for i, state in enumerate(states_np):
                key = (t, idx_map[i])
                value = self.V.get(key, 0)
                if t < self.T:
                    next_s = self.next_state_used.get(key)
                    reward = self.rewards.get(key, 0)
                    rows.append((f"Stage {t+1}", tuple(state), value, reward, next_s))
                else:
                    rows.append((f"Stage {t+1}", tuple(state), value, 0, None))
            stages.append(
                pd.DataFrame(rows, columns=["Stage", "State", "Value", "Reward", "Next State"])
            )
        return stages

    # ------------------------------------------------------------------
    # Greedy forward pass: reconstruct the optimal allocation sequence
    # ------------------------------------------------------------------
    def find_max_reward_combination(self):
        """
        Forward pass through the DP solution to extract the optimal
        per-target weapon allocation sequence.

        Returns
        -------
        best_combination : list of tuples
            best_combination[t] = (x_0, x_1, ..., x_{W-1}) missiles
            allocated to target t.
        """
        print("Reconstructing optimal allocation sequence...")
        start_time = time.time()
        self.memo = {}

        # Value-to-go function (memoised recursion over remaining targets)
        def vtg(t, inv):
            """Expected damage from targets t..T-1 with inventory `inv`."""
            if t == self.T:
                return 0
            key = (t, tuple(inv))
            if key in self.memo:
                return self.memo[key]
            best = -float("inf")
            for alloc in self.get_valid_states(inv):
                rem = np.array(inv) - alloc
                if np.all(rem >= 0):
                    val = self.reward(t, tuple(alloc)) + vtg(t + 1, tuple(rem))
                    if val > best:
                        best = val
            self.memo[key] = best
            return best

        # Greedy forward reconstruction
        best_combination = []
        inventory = np.array(self.missiles)

        for t in range(self.T):
            stage_start = time.time()
            best_alloc = None
            best_val = -float("inf")

            for alloc in self.get_valid_states(inventory):
                rem = inventory - alloc
                if np.all(rem >= 0):
                    val = self.reward(t, tuple(alloc)) + vtg(t + 1, tuple(rem))
                    if val > best_val:
                        best_val = val
                        best_alloc = alloc

            best_combination.append(tuple(best_alloc))
            inventory -= np.array(best_alloc)
            print(f"  Stage {t+1}: allocation {tuple(best_alloc)}  ({time.time()-stage_start:.2f}s)")

        print(f"Reconstruction done in {time.time()-start_time:.2f}s")
        return best_combination

    # ------------------------------------------------------------------
    # Save DP tables and summary to CSV
    # ------------------------------------------------------------------
    def save_results(self, filename="results.csv"):
        """
        Write DP stage tables and the run summary to a CSV file.

        Parameters
        ----------
        filename : str
            Output file path (default: 'results.csv').
        """
        stages = self.get_stage_values()
        df_stages = pd.concat(stages, ignore_index=True)

        summary = pd.DataFrame({
            "Description": ["Residual threat (f')", "Elapsed time (s)"],
            "Value": [self.f_value, self.elapsed_time],
        })

        with open(filename, "w", newline="") as f:
            f.write("Stage Values\n")
            df_stages.to_csv(f, index=False)
            f.write("\nSummary\n")
            summary.to_csv(f, index=False)

        print(f"Results saved to '{filename}'")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def run(self, save_csv=True, filename="results.csv"):
        """
        Execute the full WTA-DDP pipeline.

        Steps
        -----
        1. Compute residual threat f' via backward DP.
        2. Reconstruct the optimal allocation sequence.
        3. Print per-stage DP tables.
        4. (Optionally) save results to CSV.
        """
        start_time = time.time()

        # Step 1: backward DP
        self.f_value = self.calculate_total_and_f_value()
        self.elapsed_time = time.time() - start_time

        # Step 2: reconstruct optimal allocation
        best_combination = self.find_max_reward_combination()

        # Step 3: display stage tables
        stages = self.get_stage_values()
        for t, stage_df in enumerate(stages):
            print(f"\n--- Stage {t+1} DP table ---")
            print(stage_df.to_string(index=False))

        # Step 4: save CSV
        if save_csv:
            self.save_results(filename)

        # Final summary
        print("\n========== Optimal Allocation ==========")
        for t, alloc in enumerate(best_combination):
            print(f"  Target {t+1}: {alloc} missiles per weapon type")
        print(f"\nResidual threat f' : {self.f_value:.4f}")
        print(f"Elapsed time       : {self.elapsed_time:.2f} seconds")
        print("=========================================")

        return best_combination, self.f_value


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 5 targets, 5 weapon types
    target_values = np.array([8, 14, 20, 12, 16])

    # success_probabilities[w, t] = kill probability of weapon w against target t
    success_probabilities = np.array([
        [0.5, 0.6, 0.4, 0.3, 0.7],
        [0.4, 0.5, 0.3, 0.7, 0.6],
        [0.3, 0.4, 0.5, 0.6, 0.4],
        [0.6, 0.3, 0.7, 0.5, 0.4],
        [0.7, 0.5, 0.6, 0.4, 0.5],
    ])

    # Available missile inventory per weapon type
    missiles = [1, 1, 1, 1, 2]

    wta = WeaponTargetAssignment(target_values, success_probabilities, missiles)
    wta.run()