"""ROS1 и блочная параллельная прогонка для нелинейной теплопроводности."""

import numpy as np
from mpi4py import MPI
from numba import njit


def initial(x):
    return np.sin(3 * np.pi * (x - 1 / 6))


def u_left(t):
    return -1.0


def u_right(t):
    return 1.0


def coefficients(halo, h, eps, tau, alpha):
    """f и три диагонали I-alpha*tau*J для своих внутренних узлов."""
    y, left, right = halo[1:-1], halo[:-2], halo[2:]
    diffusion = eps / h**2
    rhs = diffusion * (right - 2 * y + left) + y * (right - left) / (2 * h) + y**3
    a = -alpha * tau * (diffusion - y / (2 * h))
    b = 1 - alpha * tau * (-2 * diffusion + (right - left) / (2 * h) + 3 * y**2)
    c = -alpha * tau * (diffusion + y / (2 * h))
    return a, b, c, rhs


def f(y, t, h, N, u_left, u_right, eps):
    halo = np.concatenate(([u_left(t)], y, [u_right(t)]))
    if len(y) != N - 1:
        raise ValueError("Длина y должна быть N-1")
    return coefficients(halo, h, eps, 0.0, 0.5)[3]


def diagonal_preparation(y, t, h, N, u_left, u_right, eps, tau, alpha):
    halo = np.concatenate(([u_left(t)], y, [u_right(t)]))
    if len(y) != N - 1:
        raise ValueError("Длина y должна быть N-1")
    a, b, c, _ = coefficients(halo, h, eps, tau, alpha)
    a[0], c[-1] = 0.0, 0.0
    return a, b, c


@njit(cache=True)
def consecutive_tridiagonal_matrix_algorithm(a, b, c, d):
    """Одна факторизация, одна или несколько правых частей, без изменения входа."""
    n = len(b)
    diagonal, rhs = b.copy(), d.copy().reshape((n, -1))
    for i in range(1, n):
        if not np.isfinite(diagonal[i - 1]) or abs(diagonal[i - 1]) < 1e-300:
            raise ValueError("Нулевой или неконечный ведущий элемент")
        ratio = a[i] / diagonal[i - 1]
        diagonal[i] -= ratio * c[i - 1]
        for j in range(rhs.shape[1]):
            rhs[i, j] -= ratio * rhs[i - 1, j]
    if not np.isfinite(diagonal[-1]) or abs(diagonal[-1]) < 1e-300:
        raise ValueError("Нулевой или неконечный ведущий элемент")
    for j in range(rhs.shape[1]):
        rhs[-1, j] /= diagonal[-1]
    for i in range(n - 2, -1, -1):
        for j in range(rhs.shape[1]):
            rhs[i, j] = (rhs[i, j] - c[i] * rhs[i + 1, j]) / diagonal[i]
    return rhs.reshape(d.shape)


def local_reduction(a, b, c, d):
    """Исключение внутренних узлов блока; остаются одна или две границы."""
    n = len(b)
    if n <= 2:
        return np.column_stack((a, b, c, d)), None
    # z = свободное решение + v*первая граница + w*последняя граница.
    rhs = np.zeros((n - 2, 3))
    rhs[:, 0], rhs[0, 1], rhs[-1, 2] = d[1:-1], -a[1], -c[-2]
    response = consecutive_tridiagonal_matrix_algorithm(a[1:-1], b[1:-1], c[1:-1], rhs)
    y, v, w = response.T
    reduced = np.array(
        [
            [a[0], b[0] + c[0] * v[0], c[0] * w[0], d[0] - c[0] * y[0]],
            [a[-1] * v[-1], b[-1] + a[-1] * w[-1], c[-1], d[-1] - a[-1] * y[-1]],
        ]
    )
    return reduced, response


def parallel_tridiagonal_matrix_algorithm(a, b, c, d, cart, counts, root):
    """Локальные блоки -> система до 2p неизвестных -> восстановление блоков."""
    error, response = False, None
    try:
        reduced, response = local_reduction(a, b, c, d)
    except ValueError:
        error = True
    if cart.allreduce(error, op=MPI.LOR):
        raise ValueError("Не удалось исключить внутренние узлы блока")
    reduced_counts = np.minimum(counts, 2).astype(np.int32)
    offsets = np.concatenate(([0], np.cumsum(reduced_counts[:-1]))).astype(np.int32)
    packed = np.empty((int(reduced_counts.sum()), 4)) if cart.rank == root else None
    cart.Gatherv(
        reduced.ravel(),
        (
            [packed, reduced_counts * 4, offsets * 4, MPI.DOUBLE]
            if cart.rank == root
            else None
        ),
        root=root,
    )
    boundaries, error = None, False
    if cart.rank == root:
        try:
            boundaries = consecutive_tridiagonal_matrix_algorithm(
                *[np.ascontiguousarray(v) for v in packed.T]
            )
        except ValueError:
            error = True
    if cart.bcast(error, root=root):
        raise ValueError("Не удалось решить систему граничных узлов")
    values = np.empty(int(reduced_counts[cart.rank]))
    cart.Scatterv(
        (
            [boundaries, reduced_counts, offsets, MPI.DOUBLE]
            if cart.rank == root
            else None
        ),
        values,
        root=root,
    )
    if len(b) <= 2:
        return values
    answer = np.empty(len(b))
    answer[0], answer[-1] = values
    answer[1:-1] = (
        response[:, 0] + response[:, 1] * values[0] + response[:, 2] * values[1]
    )
    return answer


def warmup():
    """Компиляция обеих форм прогонки до начала измерения времени."""
    a, c = np.zeros(3), np.zeros(3)
    b = np.ones(3)
    consecutive_tridiagonal_matrix_algorithm(a, b, c, b)
    consecutive_tridiagonal_matrix_algorithm(a, b, c, np.ones((3, 3)))


def parameters(n, steps, end, eps, processes=1):
    if n < 2 or steps < 1 or processes > n - 1:
        raise ValueError("Нужны N>=2, M>=1 и не больше N-1 процессов")
    if not np.isfinite(end) or not np.isfinite(eps) or end <= 0 or eps <= 0:
        raise ValueError("T и eps должны быть положительными конечными числами")
    return 1 / n, end / steps


def serial(n=200, steps=300, end=2.0, eps=10 ** (-1.5)):
    h, tau = parameters(n, steps, end, eps)
    x = np.linspace(0, 1, n + 1)
    y = initial(x[1:-1])
    checkpoints = sorted(set([0, steps // 4, steps // 2, 3 * steps // 4, steps]))
    snapshots = [np.concatenate(([-1.0], y, [1.0]))]
    for step in range(1, steps + 1):
        # Границы постоянны: значения в t и t+tau/2 совпадают.
        halo = np.concatenate(([-1.0], y, [1.0]))
        a, b, c, rhs = coefficients(halo, h, eps, tau, 0.5)
        a[0], c[-1] = 0.0, 0.0
        y += tau * consecutive_tridiagonal_matrix_algorithm(a, b, c, rhs).real
        if not np.isfinite(y).all():
            raise ValueError(f"Неконечное решение на шаге {step}")
        if step in checkpoints[1:]:
            snapshots.append(np.concatenate(([-1.0], y, [1.0])))
    return x, np.array(checkpoints) * tau, np.array(snapshots)


def parallel(n=200, steps=300, end=2.0, eps=10 ** (-1.5), comm=MPI.COMM_WORLD):
    h, tau = parameters(n, steps, end, eps, comm.size)
    cart = comm.Create_cart([comm.size], periods=[False], reorder=True)
    try:
        old_group, new_group = comm.Get_group(), cart.Get_group()
        root = old_group.Translate_ranks([0], new_group)[0]
        old_group.Free()
        new_group.Free()
        counts = np.full(cart.size, (n - 1) // cart.size, dtype=np.int32)
        counts[: (n - 1) % cart.size] += 1
        offsets = np.concatenate(([0], np.cumsum(counts[:-1]))).astype(np.int32)
        coordinate = cart.Get_coords(cart.rank)[0]
        size = int(counts[coordinate])
        current = np.empty(size + 2)
        x = np.linspace(0, 1, n + 1) if cart.rank == root else None
        whole = initial(x) if cart.rank == root else None
        if cart.rank == root:
            whole[0], whole[-1] = -1.0, 1.0
        cart.Scatterv(
            [whole[1:-1], counts, offsets, MPI.DOUBLE] if cart.rank == root else None,
            current[1:-1],
            root=root,
        )
        left, right = cart.Shift(0, 1)
        checkpoints = sorted(set([0, steps // 4, steps // 2, 3 * steps // 4, steps]))
        snapshots = [whole.copy()] if cart.rank == root else None
        for step in range(1, steps + 1):
            cart.Sendrecv(
                current[-2:-1],
                dest=right,
                sendtag=10,
                recvbuf=current[:1],
                source=left,
                recvtag=10,
            )
            cart.Sendrecv(
                current[1:2],
                dest=left,
                sendtag=11,
                recvbuf=current[-1:],
                source=right,
                recvtag=11,
            )
            if coordinate == 0:
                current[0] = -1.0
            if coordinate == cart.size - 1:
                current[-1] = 1.0
            a, b, c, rhs = coefficients(current, h, eps, tau, 0.5)
            if coordinate == 0:
                a[0] = 0.0
            if coordinate == cart.size - 1:
                c[-1] = 0.0
            w = parallel_tridiagonal_matrix_algorithm(a, b, c, rhs, cart, counts, root)
            current[1:-1] += tau * w.real
            if cart.allreduce(not np.isfinite(current[1:-1]).all(), op=MPI.LOR):
                raise ValueError(f"Неконечное решение на шаге {step}")
            if step in checkpoints[1:]:
                cart.Gatherv(
                    current[1:-1],
                    (
                        [whole[1:-1], counts, offsets, MPI.DOUBLE]
                        if cart.rank == root
                        else None
                    ),
                    root=root,
                )
                if cart.rank == root:
                    snapshots.append(whole.copy())
        if cart.rank == root:
            return x, np.array(checkpoints) * tau, np.array(snapshots)
        return None
    finally:
        cart.Free()
