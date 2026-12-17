from .flops.registry import FLOPS_MAPPING

class GraphProfiler: 

    def __init__(self, model):

        self.model = model
        self.handles = []
        self.modules = {}

    @staticmethod
    def make_flops_hook(count_fn):

        def hook(module, inputs, kwargs, output):

            module.__flops__ += count_fn(module, inputs, kwargs, output)

        return hook

    def register_hooks(self):

        self.remove_hooks()

        for name, module in self.model.named_modules():

            count_fn = FLOPS_MAPPING.get(type(module))

            if count_fn is None:
                continue

            module.__flops__ = 0

            handle = module.register_forward_hook(self.make_flops_hook(count_fn), with_kwargs=True)

            self.handles.append(handle)
            self.modules[name] = module


    def remove_hooks(self):

        for handle in self.handles:
            handle.remove()

        self.handles.clear()
        self.modules.clear()

    def reset(self):

        for module in self.modules.values():
            module.__flops__ = 0

    def compute(self):

        return {
            name: int(module.__flops__) for name, module in self.modules.items()
        }

    def total(self):

        return sum(self.compute().values())

    def __enter__(self):

        self.register_hooks()

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.remove_hooks()