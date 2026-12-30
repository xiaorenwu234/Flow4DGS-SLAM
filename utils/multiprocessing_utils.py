import copy

import torch
import torch.multiprocessing as mp


class FakeQueue:
    def put(self, arg):
        del arg

    def get_nowait(self):
        raise mp.queues.Empty

    def qsize(self):
        return 0

    def empty(self):
        return True


def clone_obj(obj):
    clone_obj = copy.deepcopy(obj)
    #clone_obj = copy.copy(obj)
    for attr in clone_obj.__dict__.keys():
        # check if its a property
        if hasattr(clone_obj.__class__, attr) and isinstance(
            getattr(clone_obj.__class__, attr), property
        ):
            continue
        if isinstance(getattr(clone_obj, attr), torch.Tensor):
            setattr(clone_obj, attr, getattr(clone_obj, attr).detach().clone())
    return clone_obj


def _walk_graph(obj, seen, fn):
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        fn(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _walk_graph(v, seen, fn)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            _walk_graph(v, seen, fn)
    elif hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            _walk_graph(v, seen, fn)


def clone_obj_cpu(obj):
    # grand adaptation: OOM fallback for clone_obj(). Bit-identical values, but
    # every CUDA tensor is copied to host BEFORE the deepcopy (memo), so the
    # clone allocates zero GPU memory. The official GPU clone transiently
    # doubles model residency and OOM-killed the backend at the post-
    # GRACEFUL_STOP final handshake (crowd b200, 12-15), deadlocking the
    # frontend. Consumer restores device via to_cuda_obj(); healthy runs never
    # reach this path.
    memo = {}

    def _to_host(t):
        if t.is_cuda:
            memo[id(t)] = t.detach().to("cpu", copy=True)

    _walk_graph(obj, set(), _to_host)
    clone = copy.deepcopy(obj, memo)
    for attr in clone.__dict__.keys():
        if hasattr(clone.__class__, attr) and isinstance(
            getattr(clone.__class__, attr), property
        ):
            continue
        if isinstance(getattr(clone, attr), torch.Tensor):
            setattr(clone, attr, getattr(clone, attr).detach().clone())
    return clone


def to_cuda_obj(obj, memo=None):
    # grand adaptation: inverse of clone_obj_cpu() -- move every CPU tensor in
    # the object graph back to CUDA (bit-identical round-trip, aliasing kept).
    # No-op on graphs already on GPU.
    if memo is None:
        memo = {}
    if id(obj) in memo:
        return memo[id(obj)]
    if isinstance(obj, torch.Tensor):
        out = obj if obj.is_cuda else obj.cuda()
        memo[id(obj)] = out
        return out
    if isinstance(obj, dict):
        memo[id(obj)] = obj
        for k in list(obj.keys()):
            obj[k] = to_cuda_obj(obj[k], memo)
        return obj
    if isinstance(obj, list):
        memo[id(obj)] = obj
        for i in range(len(obj)):
            obj[i] = to_cuda_obj(obj[i], memo)
        return obj
    if isinstance(obj, tuple):
        out = tuple(to_cuda_obj(v, memo) for v in obj)
        memo[id(obj)] = out
        return out
    if hasattr(obj, "__dict__"):
        memo[id(obj)] = obj
        for k, v in list(vars(obj).items()):
            setattr(obj, k, to_cuda_obj(v, memo))
    return obj
