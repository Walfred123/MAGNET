import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


def topk_neighbors(features, k, device, chunk_size=256):
    x = torch.from_numpy(features.astype(np.float32, copy=False)).to(device)
    x = torch.nn.functional.normalize(x, dim=-1)
    if not 1 <= k < x.shape[0]:
        raise ValueError("k must be positive and smaller than the item catalog")
    rows = []
    with torch.no_grad():
        for start in range(0, x.shape[0], chunk_size):
            end = min(start + chunk_size, x.shape[0])
            similarity = torch.matmul(x[start:end], x.transpose(0, 1))
            local = torch.arange(end - start, device=device)
            similarity[local, torch.arange(start, end, device=device)] = -2.0
            rows.append(torch.topk(similarity, k=k, dim=-1).indices.cpu().numpy())
    return np.concatenate(rows, axis=0), x.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(
        description="Build the train-only content-induced MAGNET graph.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--inter-file",
                        help="interaction filename; defaults to the only *.inter file")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--r", type=int, default=200)
    parser.add_argument("--output", required=True)
    parser.add_argument("--unfiltered", action="store_true",
                        help="retain all candidates for the single-graph overlay control")
    args = parser.parse_args()
    started = time.time()
    if args.r < 1:
        raise ValueError("r must be positive")

    inter_file = args.inter_file
    if inter_file is None:
        candidates = sorted(
            name for name in os.listdir(args.data_dir) if name.endswith(".inter"))
        if len(candidates) != 1:
            raise ValueError(
                "--inter-file is required when data-dir contains {} *.inter files".format(
                    len(candidates)))
        inter_file = candidates[0]
    frame = pd.read_csv(os.path.join(args.data_dir, inter_file), sep="\t")
    train = frame[frame["x_label"] == 0]
    n_users = int(frame["userID"].max()) + 1
    n_items = int(frame["itemID"].max()) + 1
    histories = [[] for _ in range(n_users)]
    for user, item in train[["userID", "itemID"]].itertuples(index=False):
        histories[int(user)].append(int(item))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    image = np.load(os.path.join(args.data_dir, "image_feat.npy"))
    text = np.load(os.path.join(args.data_dir, "text_feat.npy"))
    image_knn, image_norm = topk_neighbors(image, args.k, device)
    text_knn, text_norm = topk_neighbors(text, args.k, device)

    induced_users = []
    induced_items = []
    for user, history_list in enumerate(histories):
        history = np.unique(np.asarray(history_list, dtype=np.int64))
        if history.size == 0:
            continue
        candidates = np.unique(np.concatenate([
            image_knn[history].reshape(-1), text_knn[history].reshape(-1)
        ]))
        candidates = candidates[~np.isin(candidates, history)]
        if candidates.size == 0:
            continue
        image_score = image_norm[history].dot(image_norm[candidates].T)
        text_score = text_norm[history].dot(text_norm[candidates].T)
        scores = 0.5 * (image_score + text_score).sum(axis=0)
        take = candidates.size if args.unfiltered else min(args.r, candidates.size)
        selected = candidates[np.argpartition(scores, -take)[-take:]]
        induced_users.extend([user] * take)
        induced_items.extend(selected.tolist())

    observed_u = train["userID"].to_numpy(dtype=np.int64)
    observed_i = train["itemID"].to_numpy(dtype=np.int64)
    all_u = np.concatenate([observed_u, np.asarray(induced_users, dtype=np.int64)])
    all_i = np.concatenate([observed_i, np.asarray(induced_items, dtype=np.int64)])
    ui = sp.coo_matrix(
        (np.ones(all_u.shape[0], dtype=np.float32), (all_u, all_i)),
        shape=(n_users, n_items)).tocsr()
    ui.data.fill(1.0)
    ui.eliminate_zeros()

    rows = np.concatenate([ui.nonzero()[0], n_users + ui.nonzero()[1]])
    cols = np.concatenate([n_users + ui.nonzero()[1], ui.nonzero()[0]])
    adjacency = sp.coo_matrix(
        (np.ones(rows.shape[0], dtype=np.float32), (rows, cols)),
        shape=(n_users + n_items, n_users + n_items)).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    inverse = np.zeros_like(degree, dtype=np.float32)
    mask = degree > 0
    inverse[mask] = np.power(degree[mask], -0.5)
    normalized = sp.diags(inverse).dot(adjacency).dot(sp.diags(inverse)).tocoo()
    indices = torch.from_numpy(np.vstack([normalized.row, normalized.col]).astype(np.int64))
    values = torch.from_numpy(normalized.data.astype(np.float32))
    graph = torch.sparse_coo_tensor(indices, values, normalized.shape).coalesce()

    payload = {
        "graph": graph,
        "metadata": {
            "k": args.k,
            "filtering": "unfiltered" if args.unfiltered else "top_r",
            "r": args.r,
            "n_users": n_users,
            "n_items": n_items,
            "train_edges": int(len(train)),
            "induced_edges_requested": int(len(induced_users)),
            "union_edges": int(ui.nnz),
            "graph_nnz": int(graph._nnz()),
            "seconds": time.time() - started,
            "split": "x_label=0 only",
            "interaction_file": inter_file,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    temp_path = args.output + ".tmp"
    torch.save(payload, temp_path)
    os.replace(temp_path, args.output)
    with open(args.output + ".json", "w") as handle:
        json.dump(payload["metadata"], handle, indent=2, sort_keys=True)
    print(json.dumps(payload["metadata"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
