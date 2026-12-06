# dpnas/lib/Models/state_space_parameters_gnn_temporal.py
"""
Config file for defining the EXPANDED Temporal GNN search space and Q-learning hyperparameters.
"""

# === GNN Encoder Block Choices ===
# ... (These parameters remain unchanged) ...
gnn_layer_types = ['gcn', 'gat', 'sage', 'gin']
gnn_layer_types_step2 = gnn_layer_types + ['none']
gnn_hidden_dims = [32, 64]
pooling_types = ['mean', 'max', 'add']
temporal_agg_types = ['gru', 'lstm', 'mean_pool']
rnn_hidden_dims = [16, 32, 64]
classifier_fc_layers = [1, 2]
classifier_hidden_dims = [32, 64, 128]
dropout_rates = [0.25, 0.5, 0.7]
shared_encoder_options = [False]
TOTAL_ARCH_STEPS = 11



epsilon_schedule = [[1.0, 150],
                    [0.9, 30], 
                    [0.8, 30],
                    [0.7, 30],
                    [0.6, 30],
                    [0.5, 30],
                    [0.4, 30],
                    [0.3, 30],
                    [0.2, 30],
                    [0.1, 30],
                    [0.0, 10]]

replay_number = 50 