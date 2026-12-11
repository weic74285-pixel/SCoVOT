import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveFeatureFusion(nn.Module):
    """Correct and concatenate posterior means using a learned cross-view gate.

    Gate inputs include both means, their difference, and normalized log
    variances with learned per-timepoint shifts. Branch variances are retained
    for sampling; attribute names preserve existing state dictionaries.
    """
    def __init__(self, half_dim, timepoints, hidden_dim=32, coupling=0.20):
        super().__init__()
        self.half_dim = int(half_dim)
        self.coupling = float(coupling)
        self.svgp_shift = nn.ParameterDict({str(tp): nn.Parameter(torch.zeros(half_dim)) for tp in timepoints})
        self.gat_shift = nn.ParameterDict({str(tp): nn.Parameter(torch.zeros(half_dim)) for tp in timepoints})
        self.gate_net = nn.Sequential(
            nn.Linear(5 * self.half_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, self.half_dim),
        )

    def forward(self, svgp_mu, svgp_var, gat_mu, gat_var, tp):
        eps = 1e-6
        svgp_logvar = torch.log(svgp_var.clamp_min(eps)) + self.svgp_shift[str(tp)]
        gat_logvar = torch.log(gat_var.clamp_min(eps)) + self.gat_shift[str(tp)]
        # Normalize each spot's log variances across latent dimensions.
        svgp_logvar = F.layer_norm(svgp_logvar, (self.half_dim,))
        gat_logvar = F.layer_norm(gat_logvar, (self.half_dim,))
        mean_gap = svgp_mu - gat_mu
        feat = torch.cat((svgp_mu, gat_mu, mean_gap, svgp_logvar, gat_logvar), dim=1)
        gate = torch.sigmoid(self.gate_net(feat))
        consensus = gate * svgp_mu + (1.0 - gate) * gat_mu
        svgp_out = svgp_mu + self.coupling * (1.0 - gate) * (consensus - svgp_mu)
        gat_out = gat_mu + self.coupling * gate * (consensus - gat_mu)
        return torch.cat((svgp_out, gat_out), dim=1)

