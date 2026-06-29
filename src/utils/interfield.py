import torch

# --- PyTorch Brute-Force KNN Implementation ---
# This function mimics the behavior of knn_points for K=1
# It expects inputs that are already batched.
def pytorch_knn_points_brute_force(points1, points2, lengths1, lengths2, K=1, return_nn=True):
    if K != 1:
        raise NotImplementedError("This brute-force KNN currently only supports K=1.")

    batch_size, num_points1, dim = points1.shape
    _, num_points2, _ = points2.shape

    # Initialize output tensors with appropriate padding values
    # For distances, pad with infinity
    knn_dists_sq = torch.full((batch_size, num_points1, K), float('inf'), device=points1.device, dtype=points1.dtype)
    # For indices, pad with -1 (or any value indicating no neighbor)
    knn_idx = torch.full((batch_size, num_points1, K), -1, device=points1.device, dtype=torch.long)
    
    if return_nn:
        knn_nn = torch.full((batch_size, num_points1, K, dim), float('inf'), device=points1.device, dtype=points1.dtype)
    else:
        knn_nn = None


    for i in range(batch_size):
        # Extract actual points based on lengths if provided
        current_points1 = points1[i]
        if lengths1 is not None:
            current_points1_len = lengths1[i].item()
            current_points1 = current_points1[:current_points1_len]
        else:
            current_points1_len = num_points1 # Use full length if no lengths1 provided

        current_points2 = points2[i]
        if lengths2 is not None:
            current_points2_len = lengths2[i].item()
            current_points2 = current_points2[:current_points2_len]
        else:
            current_points2_len = num_points2 # Use full length if no lengths2 provided


        if current_points1_len == 0 or current_points2_len == 0:
            continue # Skip if either set of points is empty for this batch item

        # Calculate all pairwise squared Euclidean distances
        # (P1_current, D) - current_points1
        # (P2_current, D) - current_points2
        # Result (P1_current, P2_current)

        # Expand dimensions for broadcasting
        points1_expanded = current_points1.unsqueeze(1) # (P1_current, 1, D)
        points2_expanded = current_points2.unsqueeze(0) # (1, P2_current, D)

        # Compute squared differences and sum along the feature dimension
        diff = points1_expanded - points2_expanded # (P1_current, P2_current, D)
        dist_sq = torch.sum(diff * diff, dim=-1) # (P1_current, P2_current)

        # Find the K-nearest neighbors (for K=1, this is just torch.min)
        # Note: torch.min gives values and indices
        if K == 1:
            batch_dists_sq, batch_idx = torch.min(dist_sq, dim=1) # (P1_current,), (P1_current,)
            
            # Reshape to (P1_current, K)
            batch_dists_sq = batch_dists_sq.unsqueeze(-1)
            batch_idx = batch_idx.unsqueeze(-1)
        else:
            # For K > 1, you would use torch.topk or torch.sort
            # For simplicity, sticking to K=1 as specified
            pass

        # Populate the pre-allocated batch tensors
        knn_dists_sq[i, :current_points1_len, :] = batch_dists_sq
        knn_idx[i, :current_points1_len, :] = batch_idx
        
        if return_nn:
            # Gather the actual nearest neighbor points
            # current_points2 has shape (P2_current, D)
            # batch_idx has shape (P1_current, K)
            # Use torch.gather or indexing to get (P1_current, K, D)
            gathered_nn = current_points2[batch_idx.squeeze(-1)] # (P1_current, D) if K=1
            knn_nn[i, :current_points1_len, :, :] = gathered_nn.unsqueeze(1) # Add K dimension back (1)


    return knn_dists_sq, knn_idx, knn_nn


# --- Your original functions, modified to use the custom KNN ---

def compute_dist_mano_to_obj(batch_mano_v, batch_v, batch_v_len, dist_min, dist_max):
    # Use the custom PyTorch KNN implementation
    # Note: batch_mano_v is P1, batch_v is P2
    # lengths1 is None because batch_mano_v is assumed to be dense (no variable length within the tensor)
    # lengths2 is batch_v_len
    knn_dists_sq, knn_idx, _ = pytorch_knn_points_brute_force(
        batch_mano_v, batch_v, None, batch_v_len, K=1, return_nn=True # return_nn is True but we ignore _
    )
    # The custom function returns squared distances, so take sqrt
    knn_dists = knn_dists_sq.sqrt()[:, :, 0]

    knn_dists = torch.clamp(knn_dists, dist_min, dist_max)
    return knn_dists, knn_idx[:, :, 0]


def compute_dist_obj_to_mano(batch_mano_v, batch_v, batch_v_len, dist_min, dist_max):
    # Use the custom PyTorch KNN implementation
    # Note: batch_v is P1, batch_mano_v is P2
    # lengths1 is batch_v_len
    # lengths2 is None (assuming batch_mano_v is dense/consistent length)
    knn_dists_sq, knn_idx, _ = pytorch_knn_points_brute_force(
        batch_v, batch_mano_v, batch_v_len, None, K=1, return_nn=True
    )

    knn_dists = knn_dists_sq.sqrt()
    knn_dists = torch.clamp(knn_dists, dist_min, dist_max)
    return knn_dists[:, :, 0], knn_idx[:, :, 0]
