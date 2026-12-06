# dpnas/lib/MetaQNN/state_string_utils_gnn_temporal.py
import re
from dpnas.lib.MetaQNN.state_enumerator_gnn_temporal import StateGNNTemporal

def parse_temporal_gnn_string(net_string):
    """
    A simple parser for the expanded temporal GNN architecture string.
    Example: "[GNN1(gat-64),GNN2(gcn-32),Pool(mean),Temp(gru-32),Classif(2-64-0.5),Shared(1)]"
    """
    if not net_string or len(net_string) < 3:
        return []
    pattern = re.compile(r'(\w+)\(([^)]+)\)')
    matches = pattern.findall(net_string)
    return matches

class StateStringUtilsGNNTemporal:
    def state_list_to_string(self, state_list_temporal, num_classes):
        if not state_list_temporal:
            return "[]"
        final_state = state_list_temporal[-1]
        if not isinstance(final_state, StateGNNTemporal):
            final_state = StateGNNTemporal(state_list=final_state)

        parts = []
        parts.append(f"GNN1({final_state.gnn1_type}-{final_state.gnn1_dim})")

        # Conditionally add the second GNN layer to the string
        if final_state.gnn2_type and final_state.gnn2_type != 'none':
            parts.append(f"GNN2({final_state.gnn2_type}-{final_state.gnn2_dim})")

        parts.append(f"Pool({final_state.pool_type})")
        parts.append(f"Temp({final_state.temporal_type}-{final_state.rnn_dim})")
        parts.append(f"Classif({final_state.fc_layers}-{final_state.fc_dim}-{final_state.dropout})")
        parts.append(f"Shared({int(final_state.shared_encoder)})")

        return f"[{','.join(parts)}]"

    def parsed_list_to_state_list(self, parsed_list_from_string, initial_node_features):
        params = {p[0]: p[1] for p in parsed_list_from_string}

        gnn1_type, gnn1_dim_str = params['GNN1'].split('-')
        gnn1_dim = int(gnn1_dim_str)

        # Handle optional GNN2
        if 'GNN2' in params:
            gnn2_type, gnn2_dim_str = params['GNN2'].split('-')
            gnn2_dim = int(gnn2_dim_str)
        else:
            gnn2_type = 'none'
            gnn2_dim = 0

        pool_type = params['Pool']
        temporal_type, rnn_dim_str = params['Temp'].split('-')
        rnn_dim = int(rnn_dim_str)
        fc_layers_str, fc_dim_str, dropout_str = params['Classif'].split('-')
        fc_layers, fc_dim, dropout = int(fc_layers_str), int(fc_dim_str), float(dropout_str)
        shared_encoder = bool(int(params['Shared']))

        # Reconstruct the state sequence for Q-value updates
        s_list = []
        s_list.append(StateGNNTemporal(step=1, gnn1_type=gnn1_type))
        s_list.append(StateGNNTemporal(step=2, gnn1_type=gnn1_type, gnn1_dim=gnn1_dim))
        s_list.append(StateGNNTemporal(step=3, gnn1_type=gnn1_type, gnn1_dim=gnn1_dim, gnn2_type=gnn2_type))
        s_list.append(StateGNNTemporal(step=4, gnn1_type=gnn1_type, gnn1_dim=gnn1_dim, gnn2_type=gnn2_type, gnn2_dim=gnn2_dim))
        s_list.append(StateGNNTemporal(step=5, gnn1_type=gnn1_type, gnn1_dim=gnn1_dim, gnn2_type=gnn2_type, gnn2_dim=gnn2_dim, pool_type=pool_type))
        s_list.append(StateGNNTemporal(step=6, gnn1_type=gnn1_type, gnn1_dim=gnn1_dim, gnn2_type=gnn2_type, gnn2_dim=gnn2_dim, pool_type=pool_type, temporal_type=temporal_type))
        s_list.append(StateGNNTemporal(step=7, gnn1_type=gnn1_type, gnn1_dim=gnn1_dim, gnn2_type=gnn2_type, gnn2_dim=gnn2_dim, pool_type=pool_type, temporal_type=temporal_type, rnn_dim=rnn_dim))
        s_list.append(StateGNNTemporal(step=8, gnn1_type=gnn1_type, gnn1_dim=gnn1_dim, gnn2_type=gnn2_type, gnn2_dim=gnn2_dim, pool_type=pool_type, temporal_type=temporal_type, rnn_dim=rnn_dim, fc_layers=fc_layers))
        s_list.append(StateGNNTemporal(step=9, gnn1_type=gnn1_type, gnn1_dim=gnn1_dim, gnn2_type=gnn2_type, gnn2_dim=gnn2_dim, pool_type=pool_type, temporal_type=temporal_type, rnn_dim=rnn_dim, fc_layers=fc_layers, fc_dim=fc_dim))
        s_list.append(StateGNNTemporal(step=10, gnn1_type=gnn1_type, gnn1_dim=gnn1_dim, gnn2_type=gnn2_type, gnn2_dim=gnn2_dim, pool_type=pool_type, temporal_type=temporal_type, rnn_dim=rnn_dim, fc_layers=fc_layers, fc_dim=fc_dim, dropout=dropout))
        
        final_state = StateGNNTemporal(
            step=11, gnn1_type=gnn1_type, gnn1_dim=gnn1_dim, gnn2_type=gnn2_type, gnn2_dim=gnn2_dim,
            pool_type=pool_type, temporal_type=temporal_type, rnn_dim=rnn_dim, fc_layers=fc_layers,
            fc_dim=fc_dim, dropout=dropout, shared_encoder=shared_encoder, terminate_val=1
        )
        s_list.append(final_state)
        
        return s_list