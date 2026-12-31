import torch
import torch.optim as optim
from scipy.optimize import minimize
from torch.optim import LBFGS, SGD, Adam

from opendock.sampler.base import BaseSampler


def cg_minimizer(x, target_function, **kwargs):
    # Define the optimizer

    nsteps = kwargs.pop("nsteps", 20)
    lr = kwargs.pop("lr", 0.1)
    x_np = x[0].detach().numpy()

    def loss_function(x_np):
        x = [
            torch.tensor([x_np], dtype=torch.float32, requires_grad=True)
        ]  # Convert the NumPy array back to a PyTorch tensor

        loss = target_function(x)

        loss.backward(retain_graph=True)
        return loss.item()

    result = minimize(loss_function, x_np, method="CG", options={"maxiter": 20})

    x = [torch.tensor([result.x], dtype=torch.float32, requires_grad=True)]

    return x


def cg_minimizer1(x, target_function, **kwargs):
    # Define the optimizer
    nsteps = kwargs.pop("nsteps", 10)
    lr = kwargs.pop("lr", 0.1)

    # Initialize the optimizer with Conjugate Gradient (CG) algorithm
    optimizer = optim.ConjugateGradient([x], lr=lr)

    for i in range(nsteps):
        optimizer.zero_grad()
        loss = target_function(x)
        loss.backward(retain_graph=True)

        # Optimize using CG optimizer
        try:
            optimizer.step()
        except:
            print("[WARNING] minimization failed, skip it...")

    return x


def sgd_minimizer(x, target_function, **kwargs):
    # Define the optimizer
    nsteps = kwargs.pop("nsteps", 20)
    lr = kwargs.pop("lr", 0.2)

    optimizer = SGD(x, lr=lr, weight_decay=0.1, momentum=0.8)

    for i in range(nsteps):
        optimizer.zero_grad()
        loss = target_function(x)
        loss.backward(retain_graph=True)
        # optimize now
        try:
            optimizer.step()
        except:
            print("[WARNING] minimization failed, skip it...")

    return x


def adam_minimizer(x, target_function, **kwargs):
    # Define the optimizer
    nsteps = kwargs.pop("nsteps", 20)
    lr = kwargs.pop("lr", 0.1)

    optimizer = Adam(x, lr=lr, weight_decay=0.01)
    for i in range(nsteps):
        optimizer.zero_grad()
        loss = target_function(x)

        if torch.isnan(loss).any():
            print(f"NaN detected in loss at step {i}")
            break

        loss.backward(retain_graph=True)

        if any(torch.isnan(param.grad).any() for param in optimizer.param_groups[0]["params"]):
            print(f"NaN detected in gradients at step {i}")
            break

        # optimize now
        try:
            optimizer.step()
        except:
            print("[WARNING] minimization failed, skip it...")

    return x


def lbfgs_minimizer(x, target_function, **kwargs):
    # Define the optimizer
    nsteps = kwargs.pop("nsteps", 5)
    lr = kwargs.pop("lr", 0.05)

    if nsteps <= 2:
        nsteps = 2

    # Define the optimizer
    optimizer = LBFGS(x, lr=lr, history_size=nsteps, max_iter=nsteps)

    # Add the closure function to calculate the gradient.
    def closure():
        if torch.is_grad_enabled():
            optimizer.zero_grad()

        loss = target_function(x)
        if loss.requires_grad:
            loss.backward(retain_graph=True)
        return loss

    optimizer.step(closure)
    # optimize now

    return x


def lbfgs_minimizer1(x, target_function, **kwargs):
    # Define the optimizer
    nsteps = kwargs.pop("nsteps", 5)
    lr = kwargs.pop("lr", 0.05)

    if nsteps <= 2:
        nsteps = 2

    # Move the variables to GPU if available

    # Define the optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = x[0].to(device)
    x = x.detach()
    x.requires_grad = True

    # Define the optimizer
    optimizer = LBFGS([x], lr=lr, history_size=nsteps, max_iter=nsteps)

    # Add the closure function to calculate the gradient.
    def closure():
        optimizer.zero_grad()
        y = x.to("cpu")
        loss = target_function([y])
        loss.backward(retain_graph=True)
        return loss

    # Optimize now
    try:
        optimizer.step(closure)
    except:
        print("[WARNING] Minimization failed, skip it...")

    # Move the variables back to CPU if necessary
    x = x.to("cpu")

    return [x]


class MinimizerSampler(BaseSampler):
    def __init__(self, receptor, ligand, scoring_function, **kwargs):
        super(MinimizerSampler, self).__init__(receptor, ligand, scoring_function)
        self.receptor = receptor
        self.ligand = ligand

        self.lr_mode = kwargs.pop("lr_mode", "periodic")
        self.minimizer = kwargs.pop("minimizer", None)
        self.box_center = kwargs.pop("box_center", None)
        self.box_size = kwargs.pop("box_size", None)

    def _make_periodic_lr(self, total_step=1000, current_step=0, init_lr=1.0, rounds=10):
        """Obtain periodic learning rate for a given step.

        Args
        ----
        total_step: int,
            number of total sampling steps
        current_step: int,
            current step index
        init_lr: float, optional, default = 1.0
            initial learning rate for the sampling
        rounds: int, optional, default = 10
            number of rounds for learning rate rising

        Returns
        -------
        lr: float,
            the learning rate for minimization
        """
        chunck = int(total_step / rounds)
        ratio = (current_step % chunck) / chunck

        return init_lr * (1 - ratio) + 1e-4

    def sampling(self, nsteps=1000, init_lr=1.0, rounds=10):
        for _step in range(nsteps):
            self.index_ = _step
            _lr = self._make_periodic_lr(
                total_step=nsteps, current_step=_step, init_lr=init_lr, rounds=rounds
            )
            if self.ligand.cnfrs_ is not None:
                is_ligand = True
            else:
                is_ligand = False

            if self.receptor.cnfrs_ is not None:
                is_receptor = True
            else:
                is_receptor = False

            self.ligand.cnfrs_, self.receptor.cnfrs_ = self._minimize(
                self.ligand.cnfrs_,
                self.receptor.cnfrs_,
                is_ligand=is_ligand,
                is_receptor=is_receptor,
                lr=_lr,
                nsteps=1,
            )
            if self.ligand.cnfrs_ is not None:
                self.ligand_cnfrs_history_.append(
                    torch.Tensor(self.ligand.cnfrs_[0].detach().numpy() * 1.0)
                )
            if self.receptor.cnfrs_ is not None:
                self.receptor_cnfrs_history_.append(
                    [torch.Tensor(x.detach().numpy() * 1.0) for x in self.receptor.cnfrs_]
                )

            _score = self._score(self.ligand.cnfrs_, self.receptor.cnfrs_)
            _score = _score.detach().numpy().ravel()[0]
            self.ligand_scores_history_.append(_score)

            print(f"[INFO] #{self.index_} {self.__class__.__name__} score {_score}")

        return self

    # write trajectory
