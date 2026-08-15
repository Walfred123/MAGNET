import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F


def normalize_sparse(matrix, symmetric_shape=None):
    matrix = matrix.tocoo()
    row_degree = np.asarray(matrix.tocsr().sum(axis=1)).reshape(-1).astype(np.float32)
    inv = np.zeros_like(row_degree)
    positive = row_degree > 0
    inv[positive] = np.power(row_degree[positive], -0.5)
    col_scale = inv[matrix.col]
    values = inv[matrix.row] * matrix.data.astype(np.float32) * col_scale
    values[values <= 1e-7] = 1e-7
    indices = torch.from_numpy(np.vstack([matrix.row, matrix.col]).astype(np.int64))
    return torch.sparse_coo_tensor(
        indices, torch.from_numpy(values), symmetric_shape or matrix.shape
    ).coalesce()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--dataset", default="elec")
    ap.add_argument("--knn-a", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=128)
    args = ap.parse_args()
    started = time.time()

    frame = pd.read_csv(os.path.join(args.data_dir, f"{args.dataset}.inter"), sep="\t")
    train = frame[frame["x_label"] == 0]
    n_users = int(frame["userID"].max()) + 1
    n_items = int(frame["itemID"].max()) + 1
    histories = [[] for _ in range(n_users)]
    for user, item in train[["userID", "itemID"]].itertuples(index=False):
        histories[int(user)].append(int(item))
    max_k = max(len(items) + args.knn_a for items in histories if items)

    device = torch.device("cuda:0")
    image = F.normalize(torch.from_numpy(np.load(os.path.join(args.data_dir, "image_feat.npy"))).float(), dim=1).to(device)
    text = F.normalize(torch.from_numpy(np.load(os.path.join(args.data_dir, "text_feat.npy"))).float(), dim=1).to(device)
    all_indices = torch.empty((n_items, max_k), dtype=torch.int32)
    all_values = torch.empty((n_items, max_k), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, n_items, args.chunk):
            end = min(start + args.chunk, n_items)
            score = (image[start:end] @ image.T) * (text[start:end] @ text.T)
            values, indices = torch.topk(score, k=max_k, dim=1)
            all_indices[start:end] = indices.cpu().to(torch.int32)
            all_values[start:end] = values.cpu()
            if start % (args.chunk * 25) == 0:
                print(f"TOPK {end}/{n_items}", flush=True)
    del image, text
    torch.cuda.empty_cache()

    users = []
    items = []
    values = []
    for user, history in enumerate(histories):
        if not history:
            continue
        k_num = len(history) + args.knn_a
        h = torch.tensor(history, dtype=torch.long)
        candidate_i = all_indices[h, :k_num].reshape(-1).long()
        candidate_v = all_values[h, :k_num].reshape(-1)
        top_v, top_pos = torch.topk(candidate_v, k=k_num)
        selected = candidate_i[top_pos]
        users.extend([user] * k_num)
        items.extend(selected.tolist())
        values.extend(top_v.tolist())
        if user and user % 25000 == 0:
            print(f"USERS {user}/{n_users}", flush=True)

    u = np.asarray(users, dtype=np.int64)
    i = np.asarray(items, dtype=np.int64)
    v = np.asarray(values, dtype=np.float32)
    r = sp.coo_matrix((v, (u, i)), shape=(n_users, n_items)).tocsr()
    r.sum_duplicates()
    full_rows = np.concatenate([u, n_users + i])
    full_cols = np.concatenate([n_users + i, u])
    full_vals = np.concatenate([v, v])
    full = sp.coo_matrix(
        (full_vals, (full_rows, full_cols)),
        shape=(n_users + n_items, n_users + n_items),
    ).tocsr()
    full.sum_duplicates()

    attractive = normalize_sparse(full)
    attractive_r = normalize_sparse(r)
    base = os.path.join(args.data_dir, f"mm_attractive_{args.knn_a}.pt")
    torch.save(attractive, base)
    torch.save(attractive_r, base.replace(".pt", "_R.pt"))
    metadata = {
        "algorithm": "SOIL second-order attractive graph, exact chunked top-k",
        "dataset": args.dataset,
        "split": "x_label=0 only",
        "knn_a": args.knn_a,
        "max_k": max_k,
        "n_users": n_users,
        "n_items": n_items,
        "train_interactions": int(len(train)),
        "seconds": time.time() - started,
    }
    with open(base + ".json", "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
    print(json.dumps(metadata, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
