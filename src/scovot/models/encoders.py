import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


def projected_segment_sage(conv, x, edge_index):
    """Same mean-SAGE equation; aggregate projected features in fixed order.

    Projection commutes with averaging when its bias is added afterwards.
    Reducing 512 features instead of all genes avoids the large deterministic
    gather buffer of the first standard SAGE layer. No new parameters.
    """
    source, target = edge_index
    order = torch.argsort(target, stable=True)
    degree = torch.bincount(target, minlength=x.shape[0])
    projected = F.linear(x, conv.lin_l.weight, None)
    messages = projected.index_select(0, source[order])
    summed = torch.segment_reduce(messages, reduce='sum', lengths=degree)
    result = summed / degree.clamp_min(1).unsqueeze(1)
    if conv.lin_l.bias is not None:
        result = result + conv.lin_l.bias
    if conv.root_weight:
        result = result + conv.lin_r(x)
    return F.normalize(result, p=2., dim=-1) if conv.normalize else result


class SVGPEncoder(nn.Module):
    def __init__(self, input_dim, SVGP_z_dim, hidden_dims):
        super(SVGPEncoder, self).__init__()
        # Create a sequential network with specified hidden dimensions
        layers = [input_dim] + hidden_dims
        SVGP_encoder_net = []
        for i in range(1, len(layers)):
            linear_layer = nn.Linear(layers[i-1], layers[i])
            nn.init.xavier_uniform_(linear_layer.weight)
            SVGP_encoder_net.append(linear_layer)
            # normalization
            SVGP_encoder_net.append(nn.BatchNorm1d(layers[i]))
            # activation
            SVGP_encoder_net.append(nn.LeakyReLU())
        self.SVGP_encoder_net = nn.Sequential(*SVGP_encoder_net)
        self.SVGP_fc = nn.Linear(hidden_dims[-1], SVGP_z_dim*2)
        nn.init.xavier_uniform_(self.SVGP_fc.weight)


    def forward(self, x):
        '''
        x: gene expression
        '''
        h = self.SVGP_encoder_net(x)
        # Compute mean and log variance for the latent space
        SVGP_z = self.SVGP_fc(h)
        SVGP_enc_mu, SVGP_enc_logvar = torch.chunk(SVGP_z, 2, dim=1)
        return SVGP_enc_mu, torch.exp(SVGP_enc_logvar)  # Return mean and variance

# Parameter attribute names preserve existing state dictionaries.
class ResidualGraphSAGEEncoder(nn.Module):
    """Mean-aggregation spatial encoder with residual paths and layer weighting.

    Legacy parameter names and the unused num_heads argument are retained for
    state-dictionary and configuration compatibility.
    """

    def __init__(self, input_dim, GAT_z_dim, hidden_dim=512, num_heads=4):
        super(ResidualGraphSAGEEncoder, self).__init__()
        # Three GraphSAGE layers with mean aggregation and learned layer weights.
        self.input_skip = nn.Linear(input_dim, hidden_dim, bias=False)
        self.sage1 = SAGEConv(input_dim, hidden_dim, aggr='mean')
        self.sage2 = SAGEConv(hidden_dim, hidden_dim, aggr='mean')
        self.sage3 = SAGEConv(hidden_dim, hidden_dim, aggr='mean')
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.layer_logits = nn.Parameter(torch.tensor([0.0, 0.0, -1.0]))
        self.GAT_fc = nn.Linear(hidden_dim, GAT_z_dim*2)
        nn.init.xavier_uniform_(self.GAT_fc.weight)

    def forward(self, x, edge_index):
        '''
        x: gene expression
        edge_index: graph structure
        '''
        skip = self.input_skip(x)
        h1 = F.leaky_relu(self.norm1(projected_segment_sage(self.sage1, x, edge_index)) + skip)
        h2 = F.leaky_relu(self.norm2(projected_segment_sage(self.sage2, h1, edge_index)) + h1)
        h3 = self.norm3(projected_segment_sage(self.sage3, h2, edge_index))
        weights = torch.softmax(self.layer_logits, dim=0)
        h = weights[0] * h1 + weights[1] * h2 + weights[2] * h3
        GAT_z = self.GAT_fc(h)
        GAT_enc_mu, GAT_enc_logvar = torch.chunk(GAT_z, 2, dim=1)
        return GAT_enc_mu, torch.exp(GAT_enc_logvar)

