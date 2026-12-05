from dotenv import load_dotenv

load_dotenv()

import numpy as np
import os
import scipy.sparse as sp
import csv
import torch


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Dataset:
    __slots__ = ("user_idx", "user_ids", "beatmap_idx", "beatmap_ids", "scores", "train_idx", "validation_idx", "test_idx")

    def __init__(self, user_ids, beatmap_ids, scores, seed: int | None = None):
        self.user_ids, self.user_idx = np.unique(user_ids, return_inverse=True)
        self.beatmap_ids, self.beatmap_idx = np.unique(beatmap_ids, return_inverse=True)
        self.scores = scores

        n = len(self.scores)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        self.test_idx = perm[:n//10]
        self.validation_idx = perm[n//10:n//5]
        self.train_idx = perm[n//5:]

    def get_training_data(self):
        return (
            self.user_idx[self.train_idx],
            self.beatmap_idx[self.train_idx],
            self.scores[self.train_idx],
        )

    def get_validation_data(self):
        return (
            self.user_idx[self.validation_idx],
            self.beatmap_idx[self.validation_idx],
            self.scores[self.validation_idx],
        )

    def get_test_data(self):
        return (
            self.user_idx[self.test_idx],
            self.beatmap_idx[self.test_idx],
            self.scores[self.test_idx],
        )

    def get_all_data(self):
        return (
            self.user_idx,
            self.beatmap_idx,
            self.scores,
        )

    def includes_user(self, user_id):
        return user_id in self.user_ids

    def includes_beatmap(self, beatmap_id):
        return beatmap_id in self.beatmap_ids

    @classmethod
    def from_path(cls, path, seed: int | None = None):
        with open(path, "rb") as f:
            data = np.load(f)
            return cls(data["user_ids"], data["beatmap_ids"], data["scores"], seed)


class Model:
    def __init__(
        self,
        data: Dataset,
        k: int,
        seed: int | None = None,
    ):
        self.data = data
        self.rng = np.random.default_rng(seed)

        # parameters
        self.S = np.zeros((self.data.user_ids.shape[0],))
        self.D = np.zeros((self.data.beatmap_ids.shape[0],))
        self.P = np.random.normal(0, 0.01, (self.data.user_ids.shape[0], k))
        self.Q = np.random.normal(0, 0.01, (self.data.beatmap_ids.shape[0], k))
        self.b = 0.0

    def calculate_baseline_loss(self, users, beatmaps, scores):
        return np.sum(np.power(self.S[users] + self.D[beatmaps] + self.b - scores, 2))

    def calculate_loss(self, users, beatmaps, scores):
        return np.sum(np.power(
            self.S[users] + self.D[beatmaps] + self.b + np.sum(self.P[users] * self.Q[beatmaps], axis=1) - scores,
            2
        ))

    def calculate_norm_loss(self, users, beatmaps, scores, lam, lam_s, lam_d):
        return self._loss(self.S, self.D, self.b, self.P, self.Q, users, beatmaps, scores, lam, lam_s, lam_d)

    @staticmethod
    def _res(S, D, b, P, Q, users, beatmaps, scores):
        return S[users] + D[beatmaps] + b + (P[users] * Q[beatmaps]).sum(dim=1) - scores

    @staticmethod
    def _loss(S, D, b, P, Q, users, beatmaps, scores, lam, lam_s, lam_d):
        res = Model._res(S, D, b, P, Q, users, beatmaps, scores)
        return (
            res @ res + lam * ((P * P).sum() + (Q * Q).sum())
            + lam_s * (S @ S) + lam_d * (D @ D)
        )

    def fit_baseline(self, users, beatmaps, scores, reg=1e-3, rtol=1e-8, maxiter=1000):
        n_users = self.S.shape[0]
        n_beatmaps = self.D.shape[0]
        n_vars = n_users + n_beatmaps + 1
        scores = np.asarray(scores, dtype=np.float64)

        # predictions given parameter vector v
        def X(v):
            return v[:n_users][users] + v[n_users:-1][beatmaps] + v[-1]

        # sum the residuals (r) for parameter
        def XT(r):
            return np.concatenate((
                np.bincount(users, weights=r, minlength=n_users),
                np.bincount(beatmaps, weights=r, minlength=n_beatmaps),
                [r.sum()],
            ))

        # ridge penalty on S and D only (not the global bias)
        penalty = np.full(n_vars, float(reg))
        penalty[-1] = 0.0

        A = sp.linalg.LinearOperator((n_vars, n_vars), matvec=lambda v: XT(X(v)) + penalty * v, dtype=np.float64)
        rhs = XT(scores)

        # Jacobi preconditioner: the diagonal of X^T X is just the score counts
        diag = np.concatenate((
            np.bincount(users, minlength=n_users),
            np.bincount(beatmaps, minlength=n_beatmaps),
            [len(scores)],
        )) + penalty
        diag = np.maximum(diag, 1e-12)
        M = sp.linalg.LinearOperator((n_vars, n_vars), matvec=lambda v: v / diag, dtype=np.float64)

        x0 = np.zeros(n_vars)
        x0[-1] = scores.mean()

        x, info = sp.linalg.cg(A, rhs, x0=x0, M=M, rtol=rtol, maxiter=maxiter)
        if info > 0:
            print(f"Warning: CG did not converge in {info} iterations")

        self.S = x[:n_users]
        self.D = x[n_users:-1]
        self.b = x[-1]

    def fit(self, users, beatmaps, scores, lam, lam_s, lam_d, initial_lr, max_iter=1000, print_interval=100):
        device = pick_device()
        dtype = torch.float64
        if device.type == "mps":
            dtype = torch.float32
        T = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
        S, D, P, Q, scores = T(self.S), T(self.D), T(self.P), T(self.Q), T(scores)
        b = torch.tensor(float(self.b), dtype=dtype, device=device)
        users = torch.as_tensor(users, dtype=torch.long, device=device)
        beatmaps = torch.as_tensor(beatmaps, dtype=torch.long, device=device)
    
        lr = torch.tensor(float(initial_lr), dtype=dtype, device=device)
        last_loss = self._loss(S, D, b, P, Q, users, beatmaps, scores, lam, lam_s, lam_d).item()
        iters = 0
        for i in range(max_iter):
            iters = i + 1
        
            res = self._res(S, D, b, P, Q, users, beatmaps, scores)
            dS = 2 * (torch.zeros_like(S).index_add_(0, users, res) + lam_s * S)
            dD = 2 * (torch.zeros_like(D).index_add_(0, beatmaps, res) + lam_d * D)
            db = 2 * res.sum()
            dP = 2 * (torch.zeros_like(P).index_add_(0, users, Q[beatmaps] * res[:, None]) + lam * P)
            dQ = 2 * (torch.zeros_like(Q).index_add_(0, beatmaps, P[users] * res[:, None]) + lam * Q)

            grad_norm2 = sum((g * g).sum() for g in (dS, dD, db, dP, dQ)).item()
            if grad_norm2 <= 1e-8:
                break

            while True:
                cand = (S - lr * dS, D - lr * dD, b - lr * db, P - lr * dP, Q - lr * dQ)
                new_loss = self._loss(*cand, users, beatmaps, scores, lam, lam_s, lam_d).item()
                if new_loss <= last_loss - lr * grad_norm2 * 0.5:
                    lr *= 2
                    last_loss = new_loss
                    S, D, b, P, Q = cand
                    break

                lr *= 0.5
                if lr < 1e-20:
                    break

            if (i + 1) % print_interval == 0:
                print(f"Step {i+1} ### Loss: {last_loss:.6f} ### |g|^2: {grad_norm2:.2e} ### lr: {lr:.2e}")

        to_np = lambda t: t.detach().cpu().double().numpy()
        self.S = to_np(S)
        self.D = to_np(D)
        self.b = to_np(b)
        self.P = to_np(P)
        self.Q = to_np(Q)

        return iters

    def predict(self, user_id, beatmap_id):
        try:
            user_idx = np.where(self.data.user_ids == user_id)[0][0]
            beatmap_idx = np.where(self.data.beatmap_ids == beatmap_id)[0][0]
        except IndexError:
            return

        return (self.S[user_idx] + self.D[beatmap_idx] + self.b) * 1000000

    def save(self, name: str):
        if not os.path.isdir(os.path.join("models", name)):
            os.makedirs(os.path.join("models", name))
        with open(os.path.join("models", name, "parameters.npz"), "wb") as f:
            np.savez(
                f,
                A_u=self.S,
                A_b=self.D,
                b=np.array([self.b]),
                P=self.P,
                Q=self.Q,
                user_ids=self.data.user_ids,
                beatmap_ids=self.data.beatmap_ids
            )
        with open(os.path.join("models", name, "info.txt"), "w") as f:
            f.write(
                f"This model was created from {len(self.data.scores)} scores across "
                f"{len(self.data.user_ids)} users and {len(self.data.beatmap_ids)} beatmaps.\n"
                f"  total error = {self.calculate_loss(*self.data.get_all_data())}\n"
            )

    @classmethod
    def from_saved(cls, name: str):
        if not os.path.isdir(os.path.join("models", name)):
            raise ValueError(f"No model found with name {name}")

        with open(os.path.join("models", name, "info.txt")) as f:
            print("Information about this model:")
            print(f.read())

        with open(os.path.join("models", name, "parameters.npz"), "rb") as f:
            data = np.load(f)
            dataset = Dataset([], [], [])
            dataset.user_ids = data["user_ids"]
            dataset.beatmap_ids = data["beatmap_ids"]
            model = cls(dataset, 1)
            model.S = data["A_u"]
            model.D = data["A_b"]
            model.b = data["b"][0]
            model.P = data["P"]
            model.Q = data["Q"]
            return model


def train_small_dataset():
    data = Dataset.from_path("small-dataset.npz")
    print(f"Loaded {len(data.scores)} scores across {len(data.user_ids)} users and {len(data.beatmap_ids)} beatmaps")
    model = Model(data,  16, 727)
    users, beatmaps, scores = data.get_all_data()
    model.fit_baseline(users, beatmaps, scores)
    print(f"Baseline loss: {model.calculate_baseline_loss(users, beatmaps, scores)}")
    iterations = model.fit(users, beatmaps, scores, 0.5, 1, 1, 1.0, 1000)
    print(f"Finished after {iterations} iterations")
    print(f"Loss: {model.calculate_loss(users, beatmaps, scores)}")
    return model


def train_full_dataset():
    data = Dataset.from_path("full-dataset.npz")
    print(f"Loaded {len(data.scores)} scores across {len(data.user_ids)} users and {len(data.beatmap_ids)} beatmaps")
    model = Model(data,  16, 727)
    users, beatmaps, scores = data.get_all_data()
    model.fit_baseline(users, beatmaps, scores)
    print(f"Baseline loss: {model.calculate_baseline_loss(users, beatmaps, scores)}")
    iterations = model.fit(users, beatmaps, scores, 0.5, 1, 1, 1.0, 10000, 100)
    print(f"Finished after {iterations} iterations")
    print(f"Loss: {model.calculate_loss(users, beatmaps, scores)}")
    return model


if __name__ == '__main__':
    import sys
    
    # model = train_small_dataset()
    model = train_full_dataset()

    try:
        i = sys.argv.index("--save")
        name = sys.argv[i+1]
        model.save(name)
    except (ValueError, IndexError):
        pass
