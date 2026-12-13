import numpy as np
import torch
from sklearn import neighbors


def compute_connectivity_np(positions_from, positions_to, radius, k=None):
    """Get the indices of connected edges with radius connectivity.
    Args:
      positions: Positions of nodes in the graph. Shape:
        [num_nodes_in_graph, num_dims].
      radius: Radius of connectivity.
      add_self_edges: Whether to include self edges or not.
    Returns:
      indices_from indices [num_edges_in_graph]
      indices_to indices [num_edges_in_graph]
    """
    tree = neighbors.KDTree(positions_to)

    if k is None:
        receivers_list = tree.query_radius(positions_from, r=radius)
        num_nodes = len(positions_from)
        indices_from = np.repeat(range(num_nodes), [len(a) for a in receivers_list])
        indices_to = np.concatenate(receivers_list, axis=0)
    else:

        dists, receivers_list = tree.query(positions_from, k=k)
        indices_from = []
        indices_to = []

        for i in range(dists.shape[0]):
            ind_from = i
            for j in range(dists.shape[1]):
                if dists[i, j] <= radius:
                    ind_to = receivers_list[i, j]
                    indices_from.append(ind_from)
                    indices_to.append(ind_to)

        indices_from = np.array(indices_from).astype(np.int64)
        indices_to = np.array(indices_to).astype(np.int64)
    return indices_from, indices_to


def compute_connectivity_pt(positions_from, positions_to, radius, k=None):
    device = positions_from.device
    positions_from = positions_from.detach().cpu().numpy()
    positions_to = positions_to.detach().cpu().numpy()
    indices_from, indices_to = compute_connectivity_np(positions_from, positions_to, radius, k=k)

    indices_from = torch.LongTensor(indices_from).to(device)
    indices_to = torch.LongTensor(indices_to).to(device)

    return indices_from, indices_to


def compute_nearest_connectivity_gpu(positions_from, positions_to, radius, n_candidates=4):
    """GPU version of `compute_connectivity_pt(..., k=1)`: for each point of `positions_from`, the nearest point of
    `positions_to`, kept if it is not farther than `radius`. Returns the same edges in the same order.

    The candidates come from a single-precision distance matrix; their distances are then recomputed in double
    precision, as the KD-tree of the CPU version does.
    """
    center = positions_to.mean(0, keepdim=True)
    a = positions_from - center
    b = positions_to - center
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
    candidates = d2.topk(min(n_candidates, b.shape[0]), dim=1, largest=False).indices
    dist = (positions_from.double()[:, None] - positions_to.double()[candidates]).norm(dim=-1)
    min_dist, j = dist.min(1)
    indices_to = candidates.gather(1, j[:, None])[:, 0]
    mask = min_dist <= radius
    return torch.nonzero(mask)[:, 0], indices_to[mask]
