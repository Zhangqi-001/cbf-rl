"""Load the unchanged actor on a declared local evaluation device."""


def load(device="cpu"):
    if device == "cuda":
        from tools.run_pairwise_selection import actor
        return actor()
    assert device == "cpu"
    from .common import setup, load_base
    setup(False)
    import torch
    torch.set_num_threads(1)
    from .exact_cache import install
    from tools.contract_runtime import install_task_score_guard
    from .scenes import install as install_scenes
    install()
    install_task_score_guard()
    install_scenes()
    model = load_base("cpu")
    from tools import run_pairwise_selection
    run_pairwise_selection._ACTOR = model
    return model
