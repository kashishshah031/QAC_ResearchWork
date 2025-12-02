# model.py code which contains the GraphVAE code 
import numpy as np
import scipy.optimize

import torch
import torch.nn as nn
from torch.autograd import Variable
from torch import optim
import torch.nn.functional as F
import torch.nn.init as init
import graphvae_model as model
#from graphvae_model import GraphConv, MLP_VAE_plain
import scipy.optimize
from graphvae_model import GraphConv, MLP_VAE_plain

class GraphVAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, max_num_nodes, pool='sum'):
        '''
        Args:
            input_dim: input feature dimension for node.
            hidden_dim: hidden dim for 2-layer gcn.
            latent_dim: dimension of the latent representation of graph.
        '''
        super(GraphVAE, self).__init__()
        self.max_num_nodes = max_num_nodes  # already present in your class
        self.latent_dim = latent_dim
        self.feature_dim = input_dim 
        adj_flat_dim = self.max_num_nodes * self.max_num_nodes
        feat_flat_dim = self.max_num_nodes * input_dim
        combined_input_dim = adj_flat_dim + feat_flat_dim
        
        output_dim = max_num_nodes * (max_num_nodes + 1) // 2
      
        self.vae = model.MLP_VAE_plain(combined_input_dim, latent_dim, output_dim)

        self.max_num_nodes = max_num_nodes

        self.feature_decode = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, max_num_nodes * input_dim)
        )
        for m in self.modules():
            if isinstance(m, model.GraphConv):
                m.weight.data = init.xavier_uniform_(m.weight.data, gain=nn.init.calculate_gain('relu'))
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        self.pool = pool

    def recover_adj_lower(self, l):
        """
        Rebuild an NxN adjacency from a flat triangular vector l.
        Ensures everything stays on the SAME device as l.
        """
        if l.dim() > 1:
            l = l.view(-1)
        device = l.device
        N = self.max_num_nodes

        # number of entries we fill (upper-tri including diagonal, to match your mask)
        mask = torch.triu(torch.ones(N, N, device=device)) == 1
        need = int(mask.sum().item())

        # trim or pad l to match mask length
        if l.numel() < need:
            l = torch.cat([l, torch.zeros(need - l.numel(), device=device)], dim=0)
        elif l.numel() > need:
            l = l[:need]

        adj = torch.zeros((N, N), device=device)
        adj[mask] = l

        # make symmetric (if you want diagonal kept as-is)
        adj = adj + adj.t() - torch.diag(torch.diag(adj))
        return adj


    def recover_full_adj_from_lower(self, lower):
        diag = torch.diag(torch.diag(lower, 0))
        return lower + torch.transpose(lower, 0, 1) - diag

    def edge_similarity_matrix(self, adj, adj_recon, matching_features,
                           matching_features_recon, sim_func):
        """
        Compute the edge similarity tensor S(i,j,a,b) between
        an original adjacency and a reconstructed one.

        Handles variable-size graphs safely by padding smaller
        matrices to self.max_num_nodes and clipping loops accordingly.

        Args:
            adj:           Original adjacency matrix (N1 x N1)
            adj_recon:     Reconstructed adjacency (N2 x N2)
            matching_features: Node features or degrees for adj
            matching_features_recon: Node features or degrees for adj_recon
            sim_func:      Similarity function between node features
        Returns:
            S: 4D tensor of shape [N, N, N, N], where N = self.max_num_nodes
        """
        N = self.max_num_nodes
        device = adj.device if torch.is_tensor(adj) else 'cpu'

        # --- ensure both adjacency matrices are NxN ---
        adj_pad = torch.zeros(N, N, device=device)
        adj_recon_pad = torch.zeros(N, N, device=device)

        n1 = adj.shape[0]
        n2 = adj_recon.shape[0]
        n_use = min(N, n1, n2)

        adj_pad[:n1, :n1] = adj[:n1, :n1]
        adj_recon_pad[:n2, :n2] = adj_recon[:n2, :n2]

        adj = adj_pad
        adj_recon = adj_recon_pad

        # --- initialize similarity tensor ---
        S = torch.zeros(N, N, N, N, device=device)

        # --- compute pairwise similarities ---
        for i in range(n_use):
            for j in range(n_use):
                if i == j:
                    # diagonal elements use feature similarity
                    for a in range(n_use):
                        S[i, i, a, a] = (
                            adj[i, i] * adj_recon[a, a] *
                            sim_func(matching_features[i], matching_features_recon[a])
                        )
                else:
                    for a in range(n_use):
                        for b in range(n_use):
                            if b == a:
                                continue
                            S[i, j, a, b] = (
                                adj[i, j] * adj[i, i] * adj[j, j] *
                                adj_recon[a, b] * adj_recon[a, a] * adj_recon[b, b]
                            )
        return S


    def deg_feature_similarity(self, f1, f2):
        return 1 / (abs(f1 - f2) + 1)

    def permute_adj(self, adj, curr_ind, target_ind):
        ''' Permute adjacency matrix.
          The target_ind (connectivity) should be permuted to the curr_ind position.
        '''
        # order curr_ind according to target ind
        ind = np.zeros(self.max_num_nodes, dtype=np.int)
        ind[target_ind] = curr_ind
        adj_permuted = torch.zeros((self.max_num_nodes, self.max_num_nodes))
        adj_permuted[:, :] = adj[ind, :]
        adj_permuted[:, :] = adj_permuted[:, ind]
        return adj_permuted

    def pool_graph(self, x):
        if self.pool == 'max':
            out, _ = torch.max(x, dim=1, keepdim=False)
        elif self.pool == 'sum':
            out = torch.sum(x, dim=1, keepdim=False)
        return out

    def forward(self, adj_input, node_features, return_all=False, beta=1.0):
        # adj_input = adjacency [B, N, N]
        # node_features            = features   [B, N, F]  (unused here)
        adj_tensor = adj_input
        features = node_features
        device = adj_tensor.device
        B = adj_tensor.size(0)
        N = self.max_num_nodes
        feat_dim = self.feature_dim  # ← ADD THIS LINE
           # Flatten adjacency AND features into single vector
        adj_flat = adj_tensor.view(B, N * N)
        feat_flat = features.view(B, N * feat_dim)

        # Concatenate adjacency + features
        graph_h = torch.cat([adj_flat, feat_flat], dim=1).float()  # [B, N*N + N*F]
        
        # Pass through VAE encoder
        h_decode, z_mu, z_lsgms = self.vae(graph_h)  # h_decode is for adjacency

        # Decode features separately from same latent z
        # Reparameterize to get z (same as in VAE)
        if not self.training:      # during validation or testing
            z = z_mu               # deterministic decode
        else:
            z_sgm = z_lsgms.mul(0.5).exp_()
            eps = torch.randn(z_sgm.size(), device=device)
            z = eps * z_sgm + z_mu
    
        feat_decode = self.feature_decode(z)  # [B, N*F]
        feat_recon = feat_decode.view(B, N, feat_dim)  # [B, N, F]

        mask = torch.triu(torch.ones(N, N, device=device), diagonal=1).bool()
        loss_recon_adj = 0.0

        for b in range(B):
            recon_adj_b = self.recover_adj_lower(h_decode[b].reshape(-1))
            
            # ✅ Use softplus activation to allow values in [0, 3] range for bond types
            # Softplus(x) = log(1 + exp(x)) → smooth version of ReLU
            pred_adj_full = torch.nn.functional.softplus(recon_adj_b)
            pred_adj = pred_adj_full[mask]
            
            # Target bond types: 0=none, 1=single, 2=double, 3=triple, 1.5=aromatic
            targ_adj = adj_tensor[b][mask]
            
            # Use MSE loss for bond type regression
            loss_recon_adj += F.mse_loss(pred_adj, targ_adj)

        loss_recon_adj /= B
        # Loss for features (NEW)
        # Use softmax for one-hot encoded features
        #on.view(-1, feat_dim)  # [N, F]
        loss_recon_feat = 0.0
        for b in range(B):
            # Find real atoms (non-zero feature vectors)
            real_atoms_mask = features[b].sum(dim=1) > 0  # [N] - True for real atoms
            num_real = real_atoms_mask.sum().item()
            
            if num_real > 0:
                # Only compute loss on real atoms
                feat_recon_real = feat_recon[b][real_atoms_mask]  # [num_real, F]
                feat_gt_real = features[b][real_atoms_mask]        # [num_real, F]
                
                loss_recon_feat += torch.nn.functional.cross_entropy(
                    feat_recon_real,
                    feat_gt_real.argmax(dim=1),
                    reduction='mean'
                )

        loss_recon_feat /= B

        # Reconstruction + inline KL (same form as original)
        loss_kl = -0.5 * torch.sum(1 + z_lsgms - z_mu.pow(2) - z_lsgms.exp()) / (N * N)

        # Combined loss
        #beta = min(1.0, epoch / 100)   # gradually increase KL weight over first 100 epochs
        total_loss = 5.0 * loss_recon_adj + 1.0 * loss_recon_feat + beta * 0.001 * loss_kl
        if return_all:
            return total_loss, loss_recon_adj, loss_recon_feat, loss_kl
        else:
            return total_loss

        #return total_loss

    def encode_decode(self, adj_input, node_features):
        """
        Encode a molecule and decode it back for validation.
        Returns reconstructed adjacency and features.
        """
        self.eval()
        with torch.no_grad():
            adj_tensor = adj_input
            features = node_features
            device = adj_tensor.device
            B = adj_tensor.size(0)
            N = self.max_num_nodes
            F = self.feature_dim

            # Flatten and concatenate
            adj_flat = adj_tensor.view(B, N * N)
            feat_flat = features.view(B, N * F)
            graph_h = torch.cat([adj_flat, feat_flat], dim=1).float()

            # Encode
            h_decode, z_mu, z_lsgms = self.vae(graph_h)

            # Reparameterize
            if not self.training:      # during validation or testing
                z = z_mu               # deterministic decode
            else:
                z_sgm = z_lsgms.mul(0.5).exp_()
                eps = torch.randn(z_sgm.size(), device=device)
                z = eps * z_sgm + z_mu

            # Decode features
            feat_decode = self.feature_decode(z)
            feat_recon = feat_decode.view(B, N, F)

            # Decode adjacency
            recon_adj_list = []
            for b in range(B):
                out_vec = h_decode[b].reshape(-1).to(device)
                recon_adj_b = self.recover_adj_lower(out_vec)
                recon_adj_list.append(recon_adj_b)
                
            recon_adj = torch.stack(recon_adj_list, dim=0)  # [B, N, N]

            return recon_adj, feat_recon, z_mu

    def forward_test(self, input_features, adj):
        self.max_num_nodes = 4
        adj_data = torch.zeros(self.max_num_nodes, self.max_num_nodes)
        adj_data[:4, :4] = torch.FloatTensor([[1,1,0,0], [1,1,1,0], [0,1,1,1], [0,0,1,1]])
        adj_features = torch.Tensor([2,3,3,2])

        adj_data1 = torch.zeros(self.max_num_nodes, self.max_num_nodes)
        adj_data1 = torch.FloatTensor([[1,1,1,0], [1,1,0,1], [1,0,1,0], [0,1,0,1]])
        adj_features1 = torch.Tensor([3,3,2,2])
        S = self.edge_similarity_matrix(adj_data, adj_data1, adj_features, adj_features1,
                self.deg_feature_similarity)

        # initialization strategies
        init_corr = 1 / self.max_num_nodes
        init_assignment = torch.ones(self.max_num_nodes, self.max_num_nodes) * init_corr
        #init_assignment = torch.FloatTensor(4, 4)
        #init.uniform(init_assignment)
        assignment = self.mpm(init_assignment, S)
        #print('Assignment: ', assignment)

        # matching
        row_ind, col_ind = scipy.optimize.linear_sum_assignment(-assignment.numpy())
        print('row: ', row_ind)
        print('col: ', col_ind)

        permuted_adj = self.permute_adj(adj_data, row_ind, col_ind)
        print('permuted: ', permuted_adj)

        adj_recon_loss = self.adj_recon_loss(permuted_adj, adj_data1)
        print(adj_data1)
        print('diff: ', adj_recon_loss)

    def adj_recon_loss(self, adj_truth, adj_pred):
        return F.binary_cross_entropy(adj_truth, adj_pred)

