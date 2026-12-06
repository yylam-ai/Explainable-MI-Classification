# dpnas/lib/MetaQNN/state_enumerator_gnn_temporal.py

from dpnas.lib.Models.state_space_parameters_gnn_temporal import (
    gnn_layer_types, gnn_layer_types_step2, gnn_hidden_dims, pooling_types, temporal_agg_types,
    rnn_hidden_dims, classifier_fc_layers, classifier_hidden_dims,
    dropout_rates, shared_encoder_options, TOTAL_ARCH_STEPS
)

class StateGNNTemporal:
    """Represents a state in the expanded temporal GNN architecture search."""
    def __init__(self, step=0, gnn1_type=None, gnn1_dim=0, gnn2_type=None, gnn2_dim=0,
                 pool_type=None, temporal_type=None, rnn_dim=0, fc_layers=0, fc_dim=0,
                 dropout=0.0, shared_encoder=False, terminate_val=0, state_list=None):
        if state_list:
            (self.step, self.gnn1_type, self.gnn1_dim, self.gnn2_type, self.gnn2_dim,
             self.pool_type, self.temporal_type, self.rnn_dim, self.fc_layers, self.fc_dim,
             self.dropout, self.shared_encoder, self.terminate_val) = state_list
        else:
            self.step = step
            self.gnn1_type = gnn1_type
            self.gnn1_dim = gnn1_dim
            self.gnn2_type = gnn2_type
            self.gnn2_dim = gnn2_dim
            self.pool_type = pool_type
            self.temporal_type = temporal_type
            self.rnn_dim = rnn_dim
            self.fc_layers = fc_layers
            self.fc_dim = fc_dim
            self.dropout = dropout
            self.shared_encoder = shared_encoder
            self.terminate_val = terminate_val

    def as_tuple(self):
        return (self.step, self.gnn1_type, self.gnn1_dim, self.gnn2_type, self.gnn2_dim,
                self.pool_type, self.temporal_type, self.rnn_dim, self.fc_layers, self.fc_dim,
                self.dropout, self.shared_encoder, self.terminate_val)

    def copy(self):
        return StateGNNTemporal(state_list=self.as_tuple())

class StateEnumeratorGNNTemporal:
    def __init__(self, args):
        self.args = args
        self.init_utility = getattr(args, 'early_stopping_thresh', 0.1)

    def enumerate_state(self, current_s: StateGNNTemporal, q_values: dict):
        actions = []
        next_step = current_s.step + 1

        if current_s.terminate_val == 0:
            # Step 0: Choose GNN layer 1 type
            if current_s.step == 0:
                for g_type in gnn_layer_types:
                    actions.append(StateGNNTemporal(step=next_step, gnn1_type=g_type))
            # Step 1: Choose GNN layer 1 dimension
            elif current_s.step == 1:
                for g_dim in gnn_hidden_dims:
                    actions.append(StateGNNTemporal(step=next_step, gnn1_type=current_s.gnn1_type, gnn1_dim=g_dim))
            # Step 2: Choose GNN layer 2 type (or 'none' to skip)
            elif current_s.step == 2:
                for g_type in gnn_layer_types_step2:
                    actions.append(StateGNNTemporal(step=next_step, gnn1_type=current_s.gnn1_type, gnn1_dim=current_s.gnn1_dim, gnn2_type=g_type))
            # Step 3: Choose GNN layer 2 dimension
            elif current_s.step == 3:
                # If GNN2 type is 'none', there's no dimension to choose. Set to 0 and proceed.
                if current_s.gnn2_type == 'none':
                    actions.append(StateGNNTemporal(step=next_step, gnn1_type=current_s.gnn1_type, gnn1_dim=current_s.gnn1_dim, gnn2_type=current_s.gnn2_type, gnn2_dim=0))
                else:
                    # Otherwise, choose a dimension as before.
                    for g_dim in gnn_hidden_dims:
                        actions.append(StateGNNTemporal(step=next_step, gnn1_type=current_s.gnn1_type, gnn1_dim=current_s.gnn1_dim, gnn2_type=current_s.gnn2_type, gnn2_dim=g_dim))
            
            else:
                new_state_args = vars(current_s).copy()
                new_state_args['step'] = next_step

                # Step 4: Choose Pooling type
                if current_s.step == 4:
                    for p_type in pooling_types:
                        args_copy = new_state_args.copy()
                        args_copy['pool_type'] = p_type
                        actions.append(StateGNNTemporal(**args_copy))
                # Step 5: Choose Temporal Aggregation type
                elif current_s.step == 5:
                    for t_type in temporal_agg_types:
                        args_copy = new_state_args.copy()
                        args_copy['temporal_type'] = t_type
                        actions.append(StateGNNTemporal(**args_copy))
                # Step 6: Choose RNN dimension (if applicable)
                elif current_s.step == 6:
                    if current_s.temporal_type in ['gru', 'lstm']:
                        for r_dim in rnn_hidden_dims:
                            args_copy = new_state_args.copy()
                            args_copy['rnn_dim'] = r_dim
                            actions.append(StateGNNTemporal(**args_copy))
                    else: 
                        new_state_args['rnn_dim'] = 0
                        actions.append(StateGNNTemporal(**new_state_args))
                # Step 7: Choose number of FC layers
                elif current_s.step == 7:
                    for fc_num in classifier_fc_layers:
                        args_copy = new_state_args.copy()
                        args_copy['fc_layers'] = fc_num
                        actions.append(StateGNNTemporal(**args_copy))
                # Step 8: Choose FC dimension
                elif current_s.step == 8:
                    for fc_dim in classifier_hidden_dims:
                        args_copy = new_state_args.copy()
                        args_copy['fc_dim'] = fc_dim
                        actions.append(StateGNNTemporal(**args_copy))
                # Step 9: Choose Dropout rate
                elif current_s.step == 9:
                    for dr in dropout_rates:
                        args_copy = new_state_args.copy()
                        args_copy['dropout'] = dr
                        actions.append(StateGNNTemporal(**args_copy))
                
                # Step 10: Choose shared encoder option and terminate
                elif current_s.step == 10:
                    for se in shared_encoder_options:
                        args_copy = new_state_args.copy()
                        args_copy['shared_encoder'] = se
                        args_copy['terminate_val'] = 1  # Mark this action as terminal
                        actions.append(StateGNNTemporal(**args_copy))

        # Filter unique actions and store
        final_action_tuples = sorted(list(set([a.as_tuple() for a in actions])))
        q_values[current_s.as_tuple()] = {
            'actions': final_action_tuples,
            'utilities': [self.init_utility for _ in range(len(final_action_tuples))]
        }