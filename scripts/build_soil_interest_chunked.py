import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F


def normalized_torch(matrix):
    matrix = matrix.tocoo()
    degree = np.asarray(matrix.tocsr().sum(axis=1)).reshape(-1).astype(np.float32)
    inv = np.zeros_like(degree)
    mask = degree > 0
    inv[mask] = np.power(degree[mask], -0.5)
    values = inv[matrix.row] * matrix.data.astype(np.float32) * inv[matrix.col]
    values[values <= 1e-7] = 1e-7
    indices = torch.from_numpy(np.vstack([matrix.row, matrix.col]).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.from_numpy(values), matrix.shape).coalesce()


def exact_topk(query, corpus, k, batch, label):
    out_i = torch.empty((query.shape[0], k), dtype=torch.int32)
    out_v = torch.empty((query.shape[0], k), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, query.shape[0], batch):
            end = min(start + batch, query.shape[0])
            values, indices = torch.topk(query[start:end] @ corpus.T, k=k, dim=1)
            out_i[start:end] = indices.cpu().to(torch.int32)
            out_v[start:end] = values.cpu()
            if start % (batch * 100) == 0:
                print(f"{label} {end}/{query.shape[0]}", flush=True)
    return out_i.numpy(), out_v.numpy()


def modality_selections(path, interaction, n_users, k_user, k_item, batch, label):
    device = torch.device("cuda:0")
    feature = F.normalize(torch.from_numpy(np.load(path)).float(), dim=1).to(device)
    coo = interaction.tocoo()
    indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64)).to(device)
    values = torch.ones(coo.nnz, dtype=torch.float32, device=device)
    r = torch.sparse_coo_tensor(indices, values, interaction.shape).coalesce()
    with torch.no_grad():
        profiles = torch.sparse.mm(r, feature)
    user_i, _ = exact_topk(profiles, feature, k_user, batch, f"{label}_USER")
    del profiles, r
    item_i, item_v = exact_topk(feature, feature, k_item, batch, f"{label}_ITEM")
    del feature
    torch.cuda.empty_cache()
    return user_i, item_i, item_v


def build_interest(feature_path, interaction, selected, item_i, item_v, batch, label):
    edge_rows = []
    edge_cols = []
    csr = interaction.tocsr()
    for user in range(interaction.shape[0]):
        history = csr.indices[csr.indptr[user]:csr.indptr[user + 1]]
        if history.size == 0:
            continue
        cols = selected[user]
        edge_rows.append(np.repeat(history, len(cols)))
        edge_cols.append(np.tile(cols, len(history)))
    rows = np.concatenate(edge_rows).astype(np.int64)
    cols = np.concatenate(edge_cols).astype(np.int64)
    feature = F.normalize(torch.from_numpy(np.load(feature_path)).float(), dim=1).cuda()
    weights = np.empty(rows.shape[0], dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(rows), batch):
            end = min(start + batch, len(rows))
            r = torch.from_numpy(rows[start:end]).cuda()
            c = torch.from_numpy(cols[start:end]).cuda()
            weights[start:end] = (feature[r] * feature[c]).sum(dim=1).cpu().numpy()
            if start % (batch * 100) == 0:
                print(f"{label}_EDGES {end}/{len(rows)}", flush=True)
    n_items = interaction.shape[1]
    interest = sp.coo_matrix((weights, (rows, cols)), shape=(n_items, n_items)).tocsr()
    interest.sum_duplicates()
    interest_norm = normalized_torch(interest)
    knn_rows = np.repeat(np.arange(n_items, dtype=np.int64), item_i.shape[1])
    knn = sp.coo_matrix(
        (item_v.reshape(-1), (knn_rows, item_i.reshape(-1))),
        shape=(n_items, n_items),
    ).tocsr()
    knn_norm = normalized_torch(knn)
    del feature
    torch.cuda.empty_cache()
    return (interest_norm + knn_norm).coalesce()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--dataset", default="elec")
    ap.add_argument("--knn-k", type=int, default=10)
    ap.add_argument("--knn-i", type=int, default=5)
    ap.add_argument("--query-batch", type=int, default=64)
    ap.add_argument("--edge-batch", type=int, default=32768)
    args = ap.parse_args()
    started = time.time()
    frame = pd.read_csv(os.path.join(args.data_dir, f"{args.dataset}.inter"), sep="\t")
    train = frame[frame["x_label"] == 0]
    n_users = int(frame["userID"].max()) + 1
    n_items = int(frame["itemID"].max()) + 1
    interaction = sp.coo_matrix(
        (np.ones(len(train), dtype=np.float32), (train.userID, train.itemID)),
        shape=(n_users, n_items),
    ).tocsr()
    image_path = os.path.join(args.data_dir, "image_feat.npy")
    text_path = os.path.join(args.data_dir, "text_feat.npy")
    image_user, image_item, image_value = modality_selections(
        image_path, interaction, n_users, args.knn_i, args.knn_k, args.query_batch, "IMAGE"
    )
    text_user, text_item, text_value = modality_selections(
        text_path, interaction, n_users, args.knn_i, args.knn_k, args.query_batch, "TEXT"
    )
    selected = np.empty((n_users, args.knn_i * 2), dtype=np.int32)
    for user in range(n_users):
        union = np.unique(np.concatenate([image_user[user], text_user[user]]))
        selected[user].fill(union[0])
        selected[user, :len(union)] = union
    # Repeated fill entries above would alter users whose two top-k sets overlap.
    # Preserve exact variable-length unions in an object array for edge construction.
    selected_exact = np.empty(n_users, dtype=object)
    for user in range(n_users):
        selected_exact[user] = np.unique(np.concatenate([image_user[user], text_user[user]])).astype(np.int64)
    image_graph = build_interest(
        image_path, interaction, selected_exact, image_item, image_value, args.edge_batch, "IMAGE"
    )
    text_graph = build_interest(
        text_path, interaction, selected_exact, text_item, text_value, args.edge_batch, "TEXT"
    )
    image_out = os.path.join(args.data_dir, f"image_interest_{args.knn_k}_{args.knn_i}.pt")
    text_out = os.path.join(args.data_dir, f"text_interest_{args.knn_k}_{args.knn_i}.pt")
    torch.save(image_graph, image_out)
    torch.save(text_graph, text_out)
    metadata = {
        "algorithm": "SOIL interest-aware graph, exact chunked top-k",
        "dataset": args.dataset,
        "split": "x_label=0 only",
        "knn_k": args.knn_k,
        "knn_i": args.knn_i,
        "seconds": time.time() - started,
    }
    with open(image_out + ".json", "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
    print(json.dumps(metadata, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
