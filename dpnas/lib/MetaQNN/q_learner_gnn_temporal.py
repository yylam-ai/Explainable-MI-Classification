# dpnas/lib/MetaQNN/q_learner_gnn_temporal.py

import os
import numpy as np
import pandas as pd
import ast

from dpnas.lib.MetaQNN.state_string_utils_gnn_temporal import parse_temporal_gnn_string, StateStringUtilsGNNTemporal
from dpnas.lib.MetaQNN.state_enumerator_gnn_temporal import StateEnumeratorGNNTemporal, StateGNNTemporal
from dpnas.lib.Models.state_space_parameters_gnn_temporal import epsilon_schedule, replay_number

class QValuesGNNTemporal:
    """
    Handles saving and loading the Q-values table for the EXPANDED temporal GNN search space.
    """
    def __init__(self):
        self.q_values = {}
        # Define the fields that make up a state tuple
        self.state_fields = [
            'step', 'gnn1_type', 'gnn1_dim', 'gnn2_type', 'gnn2_dim', 'pool_type',
            'temporal_type', 'rnn_dim', 'fc_layers', 'fc_dim', 'dropout',
            'shared_encoder', 'terminate_val'
        ]
        self.num_fields = len(self.state_fields)

    def save_to_csv(self, q_values_csv_path):
        # Dynamically create lists for each field
        start_state_data = {f'start_{field}': [] for field in self.state_fields}
        end_state_data = {f'end_{field}': [] for field in self.state_fields}
        utility_list = []

        for start_state_tuple in self.q_values.keys():
            for to_state_idx in range(len(self.q_values[start_state_tuple]['actions'])):
                to_state_tuple = self.q_values[start_state_tuple]['actions'][to_state_idx]
                utility_list.append(self.q_values[start_state_tuple]['utilities'][to_state_idx])

                for i, field in enumerate(self.state_fields):
                    start_state_data[f'start_{field}'].append(start_state_tuple[i])
                    end_state_data[f'end_{field}'].append(to_state_tuple[i])

        q_values_df_dict = {**start_state_data, **end_state_data, 'utility': utility_list}
        q_values_csv = pd.DataFrame(q_values_df_dict)
        q_values_csv.to_csv(q_values_csv_path, index=False)

    def load_q_values(self, q_values_csv_path):
        self.q_values = {}
        q_values_csv = pd.read_csv(q_values_csv_path)

        start_state_cols = ['start_' + col for col in self.state_fields]
        end_state_cols = ['end_' + col for col in self.state_fields]
        all_cols_to_zip = start_state_cols + end_state_cols + ['utility']

        for row_values in zip(*[q_values_csv[col].values.tolist() for col in all_cols_to_zip]):
            start_state_list = list(row_values[0:self.num_fields])
            end_state_list = list(row_values[self.num_fields:2*self.num_fields])
            utility_val = row_values[2*self.num_fields]

            # Handle potential NaN and type conversions
            def clean_list(s_list):
                cleaned = []
                for i, val in enumerate(s_list):
                    field_name = self.state_fields[i]
                    if pd.isna(val):
                        if 'dim' in field_name or 'layers' in field_name or 'step' in field_name: cleaned.append(0)
                        elif 'dropout' in field_name: cleaned.append(0.0)
                        elif 'type' in field_name: cleaned.append(None)
                        else: cleaned.append(False)
                    else:
                        if field_name in ['gnn1_type', 'gnn2_type', 'pool_type', 'temporal_type']: cleaned.append(str(val))
                        elif field_name == 'dropout': cleaned.append(float(val))
                        elif field_name == 'shared_encoder': cleaned.append(bool(val))
                        else: cleaned.append(int(val))
                return cleaned

            start_state_list = clean_list(start_state_list)
            end_state_list = clean_list(end_state_list)

            start_state_tuple = tuple(start_state_list)
            end_state_tuple = tuple(end_state_list)

            if start_state_tuple not in self.q_values:
                self.q_values[start_state_tuple] = {'actions': [end_state_tuple], 'utilities': [utility_val]}
            else:
                self.q_values[start_state_tuple]['actions'].append(end_state_tuple)
                self.q_values[start_state_tuple]['utilities'].append(utility_val)

class QLearnerGNNTemporal:
    def __init__(self, args, num_classes, initial_node_features, save_path):
        self.args = args
        self.num_classes = num_classes
        self.initial_node_features = initial_node_features
        self.save_path = save_path
        os.makedirs(self.save_path, exist_ok=True)

        self.metric = self.args.metric
        self.best_val_col = f'best_val_{self.metric}'
        self.val_epochs_col = f'val_all_epochs_{self.metric}'
        self.train_epochs_col = f'train_all_epochs_{self.metric}'
        self.test_last_col = f'test_last_{self.metric}'

        self.state_space_params_temporal = {
            "epsilon_schedule": epsilon_schedule,
            "replay_number": replay_number
        }

        self.enum = StateEnumeratorGNNTemporal(args)
        self.state_string_utils = StateStringUtilsGNNTemporal()
        self.q_values_obj = QValuesGNNTemporal()

        self.replay_buffer = pd.DataFrame(columns=['epsilon', 'net', 'train_flag', 'reward',
                                                   self.best_val_col, self.val_epochs_col,
                                                   self.train_epochs_col, self.test_last_col])
        self.state_list_temporal = []
        self.current_state_string = ''
        self.current_temporal_state = StateGNNTemporal(step=0)

        self.epsilon = 1.0
        self.arc_count = 0

        if int(args.task) == 1 and hasattr(args, 'continue_search') and args.continue_search:
            if os.path.exists(args.q_values_csv_path):
                self.q_values_obj.load_q_values(args.q_values_csv_path)
            if os.path.exists(args.replay_buffer_csv_path):
                self.replay_buffer = pd.read_csv(args.replay_buffer_csv_path, index_col=0)
            
            for episode in self.state_space_params_temporal["epsilon_schedule"]:
                if episode[0] == args.continue_epsilon:
                    self.arc_count += args.continue_ite - 1
                    break
                else:
                    self.arc_count += episode[1]
            self.epsilon = args.continue_epsilon

        elif int(args.task) == 2:
            self.fixed_net_buffer = pd.DataFrame(columns=['net', self.best_val_col,
                                                          self.val_epochs_col, self.train_epochs_col,
                                                          self.test_last_col])
            if len(args.net) == 0 and args.replay_buffer_csv_path:
                if not os.path.exists(args.replay_buffer_csv_path):
                    raise FileNotFoundError(f"Replay buffer for fixed net not found: {args.replay_buffer_csv_path}")
                self.replay_buffer = pd.read_csv(args.replay_buffer_csv_path, index_col=0)
                if args.fixed_net_index_no > self.replay_buffer.shape[0] - 1:
                    raise ValueError('fixed net index not within limits of replay buffer')

    def generate_search_net_states(self, epsilon_val):
        self.epsilon = epsilon_val
        self._reset_for_new_walk()
        self._run_agent_temporal()
        self.current_state_string = self.state_string_utils.state_list_to_string(self.state_list_temporal, self.num_classes)

    def check_search_net_in_replay_buffer(self):
        if self.replay_buffer.empty: return False
        return self.current_state_string in self.replay_buffer['net'].values

    def add_search_net_to_replay_buffer(self, net_in_replay_buffer, reward=None, best_val_metric=None,
                                        val_metric_all_epochs=None, train_metric_all_epochs=None,
                                        test_metric=None, train_flag=None, verbose=True):
        if net_in_replay_buffer:
            row = self.replay_buffer[self.replay_buffer['net'] == self.current_state_string].iloc[0]
            reward = row['reward']
            best_val_metric = row[self.best_val_col]
            val_metric_all_epochs = row[self.val_epochs_col]
            train_metric_all_epochs = row[self.train_epochs_col]
            train_flag = row['train_flag']
            test_metric = row.get(self.test_last_col, None)

        new_row_data = {
            'epsilon': self.epsilon, 'net': self.current_state_string,
            'train_flag': train_flag, 'reward': reward,
            self.best_val_col: best_val_metric,
            self.val_epochs_col: str(val_metric_all_epochs),
            self.train_epochs_col: str(train_metric_all_epochs),
            self.test_last_col: test_metric
        }
        if not getattr(self.args, 'save_epoch_metrics', False):
            new_row_data[self.val_epochs_col] = '[]'
            new_row_data[self.train_epochs_col] = '[]'
        self.replay_buffer.loc[len(self.replay_buffer)] = new_row_data

        if verbose:
            metric_name = self.metric.replace("_", " ").capitalize()
            print(f'Net: {self.current_state_string}')
            print(f'  Reward: {float(reward):.3f}, Best Val {metric_name}: {float(best_val_metric):.3f}')
        return reward

    def update_q_values_and_save_partial(self):
        self.arc_count += 1
        self._sample_replay_for_update_temporal()
        if self.arc_count % getattr(self.args, 'checkpoint_interval', 10) == 0:
            self._save_search_checkpoint('latest')

    def _save_search_checkpoint(self, label):
        # Overwrite one compressed snapshot, rather than accumulating a growing
        # replay/Q table for every candidate (quadratic total storage).
        replay_path = os.path.join(self.save_path, f'replay_buffer_gnn_temporal_{label}.csv.gz')
        q_path = os.path.join(self.save_path, f'q_values_gnn_temporal_{label}.csv.gz')
        replay_tmp, q_tmp = replay_path + '.tmp.gz', q_path + '.tmp.gz'
        self.replay_buffer.to_csv(replay_tmp)
        self.q_values_obj.save_to_csv(q_tmp)
        os.replace(replay_tmp, replay_path)
        os.replace(q_tmp, q_path)

    def save_final(self):
        if int(self.args.task) == 1:
            self._save_search_checkpoint('final')
            for stem in ('replay_buffer', 'q_values'):
                latest = os.path.join(self.save_path, f'{stem}_gnn_temporal_latest.csv.gz')
                if os.path.isfile(latest):
                    os.remove(latest)
        elif int(self.args.task) == 2 and hasattr(self, 'fixed_net_buffer'):
            self.fixed_net_buffer.to_csv(os.path.join(self.save_path, 'fixed_net_gnn_temporal.csv'))

    def generate_fixed_net_states(self, fixed_net_index_no):
        if self.replay_buffer.empty:
            raise ValueError("Replay buffer is empty, cannot generate fixed net states by index.")
        self.current_state_string = self.replay_buffer.iloc[int(fixed_net_index_no)]['net']
        parsed_list_of_tuples = parse_temporal_gnn_string(self.current_state_string)
        self.state_list_temporal = self.state_string_utils.parsed_list_to_state_list(parsed_list_of_tuples, self.initial_node_features)

    def generate_fixed_net_states_from_string(self, state_string_temporal):
        self.current_state_string = state_string_temporal
        parsed_list_of_tuples = parse_temporal_gnn_string(self.current_state_string)
        self.state_list_temporal = self.state_string_utils.parsed_list_to_state_list(parsed_list_of_tuples, self.initial_node_features)

    def add_fixed_net_to_fixed_net_buffer(self, best_val_metric=None, val_metric_all_epochs=None,
                                          train_metric_all_epochs=None, test_metric=None, verbose=True):
        new_row_data = {
            'net': self.current_state_string,
            self.best_val_col: best_val_metric,
            self.val_epochs_col: str(val_metric_all_epochs),
            self.train_epochs_col: str(train_metric_all_epochs),
            self.test_last_col: test_metric
        }
        self.fixed_net_buffer = pd.concat([self.fixed_net_buffer, pd.DataFrame([new_row_data])], ignore_index=True)

        if verbose:
            metric_name = self.metric.replace("_", " ").capitalize()
            print(f'Fixed Net: {self.current_state_string}')
            print(f'  Best Val {metric_name}: {float(best_val_metric):.3f}, Test {metric_name}: {float(test_metric):.3f}')

    def metric_to_reward(self, best_val_metric_value):
        """
        Converts the single best validation metric score into a reward signal.
        The input is now the single best score achieved during training, not a list of epochs.
        """
        if best_val_metric_value is None or not isinstance(best_val_metric_value, (int, float)):
            return 0.0
        
        # MODIFICATION: Handle pr_auc which is already scaled between 0 and 1.
        if self.metric == 'pr_auc':
            # PR-AUC is already a score between 0 and 1.
            return float(best_val_metric_value)
        else:
            # Accuracy and F1-score are given as percentages (0-100).
            return float(best_val_metric_value) / 100.0

    def _reset_for_new_walk(self):
        self.state_list_temporal = []
        self.current_temporal_state = StateGNNTemporal(step=0)

    def _run_agent_temporal(self):
        while self.current_temporal_state.terminate_val == 0:
            self._transition_q_learning_temporal()

    def _transition_q_learning_temporal(self):
        current_state_tuple = self.current_temporal_state.as_tuple()
        if current_state_tuple not in self.q_values_obj.q_values:
            self.enum.enumerate_state(self.current_temporal_state, self.q_values_obj.q_values)

        action_transitions = self.q_values_obj.q_values[current_state_tuple]
        chosen_action_tuple = None

        if np.random.random() < self.epsilon:
            action_idx = np.random.randint(len(action_transitions['actions']))
            chosen_action_tuple = action_transitions['actions'][action_idx]
        else:
            max_q_value = max(action_transitions['utilities'])
            max_q_indices = [i for i, u in enumerate(action_transitions['utilities']) if u == max_q_value]
            chosen_idx = np.random.choice(max_q_indices)
            chosen_action_tuple = action_transitions['actions'][chosen_idx]

        self.current_temporal_state = StateGNNTemporal(state_list=chosen_action_tuple)
        self.state_list_temporal.append(self.current_temporal_state.copy())

    def _sample_replay_for_update_temporal(self):
        if len(self.replay_buffer) == 0: return

        last_entry = self.replay_buffer.iloc[-1]
        state_str = last_entry['net']
        reward = float(last_entry['reward'])
        parsed_list = parse_temporal_gnn_string(state_str)
        s_list_objs = self.state_string_utils.parsed_list_to_state_list(parsed_list, self.initial_node_features)
        self._update_q_value_sequence_temporal(s_list_objs, reward)

        num_to_sample = min(len(self.replay_buffer) - 1, self.state_space_params_temporal["replay_number"] - 1)
        if num_to_sample > 0:
            indices = np.random.choice(self.replay_buffer.index[:-1], size=num_to_sample, replace=False)
            for idx in indices:
                entry = self.replay_buffer.loc[idx]
                state_str, reward = entry['net'], float(entry['reward'])
                parsed_list = parse_temporal_gnn_string(state_str)
                s_list_objs = self.state_string_utils.parsed_list_to_state_list(parsed_list, self.initial_node_features)
                self._update_q_value_sequence_temporal(s_list_objs, reward)

    def _update_q_value_sequence_temporal(self, s_list_temporal_objs, reward_val: float):
        if not s_list_temporal_objs: return

        synthetic_start_state_obj = StateGNNTemporal(step=0)

        if len(s_list_temporal_objs) >= 2:
            self._update_q_value_temporal(s_list_temporal_objs[-2], s_list_temporal_objs[-1], reward_val)
        elif len(s_list_temporal_objs) == 1:
            self._update_q_value_temporal(synthetic_start_state_obj, s_list_temporal_objs[0], reward_val)

        for i in reversed(range(len(s_list_temporal_objs) - 2)):
            self._update_q_value_temporal(s_list_temporal_objs[i], s_list_temporal_objs[i+1], 0.0)

        if len(s_list_temporal_objs) > 1:
            self._update_q_value_temporal(synthetic_start_state_obj, s_list_temporal_objs[0], 0.0)

    def _update_q_value_temporal(self, from_state_obj: StateGNNTemporal, to_state_obj: StateGNNTemporal, reward_val: float):
        from_state_tuple = from_state_obj.as_tuple()
        to_state_action_tuple = to_state_obj.as_tuple()

        if from_state_tuple not in self.q_values_obj.q_values:
            self.enum.enumerate_state(from_state_obj, self.q_values_obj.q_values)

        if to_state_obj.terminate_val == 0 and to_state_action_tuple not in self.q_values_obj.q_values:
            self.enum.enumerate_state(to_state_obj, self.q_values_obj.q_values)

        actions_list = self.q_values_obj.q_values[from_state_tuple]['actions']
        utilities_list = self.q_values_obj.q_values[from_state_tuple]['utilities']

        try:
            action_idx = actions_list.index(to_state_action_tuple)
        except ValueError:
            print(f"CRITICAL Update Error: Action {to_state_action_tuple} not found for state {from_state_tuple}.")
            return

        max_q_next = 0.0
        if to_state_obj.terminate_val == 0:
            if to_state_action_tuple in self.q_values_obj.q_values and self.q_values_obj.q_values[to_state_action_tuple]['utilities']:
                max_q_next = max(self.q_values_obj.q_values[to_state_action_tuple]['utilities'])

        current_q = utilities_list[action_idx]
        new_q = current_q + self.args.q_learning_rate * (reward_val + self.args.q_discount_factor * max_q_next - current_q)
        self.q_values_obj.q_values[from_state_tuple]['utilities'][action_idx] = new_q
