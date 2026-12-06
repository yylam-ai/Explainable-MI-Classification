# dpnas/lib/Models/initialization_gnn_temporal.py

import torch.nn as nn
from torch.nn import init

try:
    from torch_geometric.nn.conv import MessagePassing
    from torch_geometric.nn.dense.linear import Linear as GeometricLinear
except ImportError:
    print("Warning: PyTorch Geometric not found.")
    MessagePassing = type(None)
    GeometricLinear = type(None)

class WeightInitGNNTemporal:
    def __init__(self, init_scheme='kaiming-normal'):
        init_scheme = init_scheme.replace('_', '-')
        self.init_methods_dict = {
            'xavier-normal': init.xavier_normal_,
            'xavier-uniform': init.xavier_uniform_,
            'kaiming-normal': init.kaiming_normal_,
            'kaiming-uniform': init.kaiming_uniform_,
        }
        if init_scheme in self.init_methods_dict:
            self.init_method = self.init_methods_dict[init_scheme]
            self.init_scheme_name = init_scheme
        else:
            print(f"Weight-init scheme '{init_scheme}' doesn't exist - using kaiming_normal instead")
            self.init_method = self.init_methods_dict['kaiming-normal']
            self.init_scheme_name = 'kaiming-normal'

    def init_model(self, model):
        print(f"Initializing model weights using scheme: {self.init_scheme_name}")
        # Reset graph-specific parameters first (e.g. GAT attention weights).
        # A later parent reset must not overwrite initialized child projections.
        for m in model.modules():
            if isinstance(m, MessagePassing):
                m.reset_parameters()
        for m in model.modules():
            if isinstance(m, (nn.Linear, GeometricLinear)):
                self.layer_init(m)
            elif isinstance(m, (nn.GRU, nn.LSTM)):
                # Preserve recurrent initialization separately from projections.
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        init.orthogonal_(param.data)
                    elif 'bias' in name:
                        param.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                if m.weight is not None: m.weight.data.fill_(1)
                if m.bias is not None: m.bias.data.zero_()

    def layer_init(self, m):
        if hasattr(m, 'weight') and m.weight is not None:
            if 'kaiming' in self.init_scheme_name:
                 self.init_method(m.weight.data, nonlinearity='relu')
            else:
                 self.init_method(m.weight.data)
        if hasattr(m, 'bias') and m.bias is not None:
            m.bias.data.fill_(0)
