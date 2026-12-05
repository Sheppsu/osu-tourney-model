from dotenv import load_dotenv

load_dotenv()

import numpy as np
import os
import scipy.sparse as sp
import csv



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


def _ridge_rows(rows, cols, n_rows, F_cols, target, lam_bias, lam):
    k = F_cols.shape[1]
    G = np.ascontiguousarray(F_cols[cols].T)          # (k, t): row a = feature a of each score

    def feat(a):                                       # feature 0 is the constant 1 (the bias)
        return None if a == 0 else G[a - 1]

    # Normal matrices A_r = sum_e z_e z_e^T + diag(lam_bias, lam, ..., lam), z_e = (1, F_cols[col_e])
    A = np.empty((n_rows, k + 1, k + 1))
    for a in range(k + 1):
        for c in range(a, k + 1):
            fa, fc = feat(a), feat(c)
            if fa is None and fc is None:
                w = None                               # 1 * 1 -> just counts
            elif fa is None:
                w = fc
            else:
                w = fa * fc
            v = np.bincount(rows, weights=w, minlength=n_rows)
            A[:, a, c] = v
            A[:, c, a] = v
    diag = np.arange(k + 1)
    A[:, diag, diag] += np.r_[lam_bias, np.full(k, lam)] + 1e-12   # tiny jitter: rows with no scores

    # Right-hand sides b_r = sum_e z_e * target_e
    rhs = np.empty((n_rows, k + 1))
    rhs[:, 0] = np.bincount(rows, weights=target, minlength=n_rows)
    for a in range(1, k + 1):
        rhs[:, a] = np.bincount(rows, weights=G[a - 1] * target, minlength=n_rows)

    x = np.linalg.solve(A, rhs[..., None])[..., 0]    # batched (k+1)x(k+1) solves
    return x[:, 0], x[:, 1:]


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
    def _loss(S, D, b, P, Q, users, beatmaps, scores, lam, lam_s, lam_d):
        return (
            np.sum(np.power(
                S[users] + D[beatmaps] + b + np.sum(P[users] * Q[beatmaps],
                                                                   axis=1) - scores,
                2
            ))
            + lam * (np.sum(np.pow(P, 2)) + np.sum(np.pow(Q, 2)))
            + lam_s * np.sum(np.pow(S, 2))
            + lam_d * np.sum(np.pow(D, 2))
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
        lr = initial_lr
        last_loss = self.calculate_norm_loss(users, beatmaps, scores, lam, lam_s, lam_d)
        print(last_loss)
        for i in range(max_iter):
            weights = self.S[users] + self.D[beatmaps] + self.b + np.sum(self.P[users] * self.Q[beatmaps], axis=1) - scores
            dS = 2 * (np.bincount(users, weights=weights, minlength=self.S.shape[0]) + lam_s * self.S)
            dD = 2 * (np.bincount(beatmaps, weights=weights, minlength=self.D.shape[0]) + lam_d * self.D)
            db = 2 * np.sum(weights)
            k = self.P.shape[1]
            idx = (users[:, None] * k + np.arange(k)).ravel()
            dP = 2 * (np.bincount(
                idx,
                weights=(self.Q[beatmaps] * weights.reshape(-1, 1)).ravel(),
                minlength=self.P.size
            ).reshape(self.P.shape) + lam * self.P)
            idx = (beatmaps[:, None] * k + np.arange(k)).ravel()
            dQ = 2 * (np.bincount(
                idx,
                weights=(self.P[users] * weights.reshape(-1, 1)).ravel(),
                minlength=self.Q.size
            ).reshape(self.Q.shape) + lam * self.Q)

            grad_norm2 = sum((np.sum(np.pow(g, 2)) for g in (dS, dD, db, dP, dQ)))
            if grad_norm2 <= 1e-8:
                return i + 1

            while True:
                S = self.S - dS * lr
                D = self.D - dD * lr
                b = self.b - db * lr
                P = self.P - dP * lr
                Q = self.Q - dQ * lr
                new_loss = self._loss(S, D, b, P, Q, users, beatmaps, scores, lam, lam_s, lam_d)
                if new_loss <= last_loss - lr * grad_norm2 * 0.5:
                    lr *= 2
                    last_loss = new_loss
                    self.S = S
                    self.D = D
                    self.b = b
                    self.P = P
                    self.Q = Q
                    break

                lr *= 0.5
                if lr < 1e-20:
                    return i + 1

            if (i + 1) % print_interval == 0:
                print(f"Step {i+1} ### Loss: {last_loss:.6f} ### |g|^2: {grad_norm2:.2e} ### lr: {lr:.2e}")

        return max_iter
        
    def fit_als(self, users, beatmaps, scores, lam, lam_s, lam_d, max_iter=1000, print_interval=100):
        n, m = self.S.shape[0], self.D.shape[0]
        last_loss = self.calculate_norm_loss(users, beatmaps, scores, lam, lam_s, lam_d)
        print(f"Initial loss: {last_loss}")

        for i in range(max_iter):
            # b: unregularized, so its exact minimizer is the mean residual without b
            self.b = float(np.mean(scores - self.S[users] - self.D[beatmaps]
                                   - np.einsum("ij,ij->i", self.P[users], self.Q[beatmaps])))

            # Players: fit S_i + <P_i, Q_j> to scores - D_j - b, with Q fixed
            target = scores - self.D[beatmaps] - self.b
            self.S, self.P = _ridge_rows(users, beatmaps, n, self.Q, target, lam_s, lam)

            # Beatmaps: fit D_j + <Q_j, P_i> to scores - S_i - b, with P fixed
            target = scores - self.S[users] - self.b
            self.D, self.Q = _ridge_rows(beatmaps, users, m, self.P, target, lam_d, lam)

            loss = self.calculate_norm_loss(users, beatmaps, scores, lam, lam_s, lam_d)
            if last_loss - loss <= 1e-8 * abs(last_loss):
                return i + 1
            last_loss = loss
            
            if (i + 1) % print_interval == 0:
                print(f"Step {i+1} ### Loss: {last_loss:.6f}")

        return max_iter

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
    def from_saved(cls, name: str, dataset: str):
        if not os.path.isdir(os.path.join("models", name)):
            raise ValueError(f"No model found with name {name}")

        with open(os.path.join("models", name, "info.txt")) as f:
            print("Information about this model:")
            print(f.read())

        with open(os.path.join("models", name, "parameters.npz"), "rb") as f:
            data = np.load(f)
            dataset = Dataset.from_path(dataset)
            P = data["P"]
            model = cls(dataset, P.shape[1])
            model.S = data["A_u"]
            model.D = data["A_b"]
            model.b = data["b"][0]
            model.P = P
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
    iterations = model.fit(users, beatmaps, scores, 0.5, 1, 1, 1.0, 100, 5)
    print(f"Finished after {iterations} iterations")
    print(f"Loss: {model.calculate_loss(users, beatmaps, scores)}")
    return model
    

def train_full_dataset_als():
    data = Dataset.from_path("full-dataset.npz")
    print(f"Loaded {len(data.scores)} scores across {len(data.user_ids)} users and {len(data.beatmap_ids)} beatmaps")
    model = Model(data,  32, 727)
    users, beatmaps, scores = data.get_all_data()
    iterations = model.fit_als(users, beatmaps, scores, 5, 5, 2.5, 100, 5)
    print(f"Finished after {iterations} iterations")
    print(f"Baseline loss: {model.calculate_baseline_loss(users, beatmaps, scores)}")
    print(f"Loss: {model.calculate_loss(users, beatmaps, scores)}")
    return model


if __name__ == '__main__':
    import sys
    
    model = train_full_dataset_als()

    try:
        i = sys.argv.index("--save")
        name = sys.argv[i+1]
        model.save(name)
    except (ValueError, IndexError):
        pass
