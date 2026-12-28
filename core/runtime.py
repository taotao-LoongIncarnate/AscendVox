"""Select a compatible implementation on every call. Never substitute another model."""
from .contract import Adapter, Plan, Request, TaskRequest, identifier
from .graph import graph_id


class Unsupported(ValueError):
    pass


class Runtime:
    def __init__(self, kernels):
        self._adapters: dict[str, Adapter] = {}
        self._pending = {}
        self._routes = {}
        self._kernels = kernels

    def reserve(self, family, needs):
        if family in self._adapters or family in self._pending or not needs:
            raise ValueError("duplicate or incomplete reservation")
        self._pending[family] = tuple(needs)

    def register(self, adapter: Adapter):
        name = adapter.family
        if not name or name in self._adapters or not adapter.capabilities:
            raise ValueError("duplicate or incomplete adapter")
        for operation, profiles in adapter.capabilities.items():
            if (not identifier(operation) or not isinstance(profiles, (tuple, list)) or not profiles
                    or not all(isinstance(p, str) and p.strip() and p != "auto" for p in profiles)
                    or len(profiles) != len(set(profiles))):
                raise ValueError("invalid adapter capabilities")
        routes = dict(getattr(adapter, "routes", {}))
        for key, operation in routes.items():
            if (not isinstance(key, tuple) or len(key) != 2 or not identifier(key[0])
                    or key[1] not in ("single", "batch", "stream") or operation not in adapter.capabilities):
                raise ValueError("invalid task route")
        self._routes[name] = routes
        self._pending.pop(name, None)
        self._adapters[name] = adapter
        return self

    def describe(self):
        ready = {key: {"supported": True, "operations": dict(value.capabilities)}
                 for key, value in self._adapters.items()}
        for family, routes in self._routes.items():
            tasks = {}
            for (task, mode), operation in routes.items():
                tasks.setdefault(task, {})[mode] = operation
            if tasks:
                ready[family]["tasks"] = tasks
        return {**ready, **{key: {"supported": False, "requires": value}
                            for key, value in self._pending.items()}}

    def request_for(self, model, task, mode, *, profile="auto", width=1):
        if not identifier(task) or mode not in ("single", "batch", "stream"):
            raise Unsupported("invalid task or mode")
        operation = self._routes.get(model.family, {}).get((task, mode))
        if operation is None:
            raise Unsupported(f"{model.family} does not support {task}/{mode}")
        return TaskRequest(model, operation, profile, width, task=task, mode=mode)

    def _bind(self, adapter, request, payload):
        # Only adapters know how a legacy operation maps to a task. In particular
        # a streaming transport need not imply an incremental model.
        explicit = isinstance(request, TaskRequest)
        if explicit and self._routes[adapter.family].get((request.task, request.mode)) != request.operation:
            raise Unsupported("operation does not match the requested task and mode")
        resolver = getattr(adapter, "task_for", None)
        if resolver is None:
            return request
        task, mode = resolver(request, payload)
        bound = self.request_for(request.model, task, mode, profile=request.profile, width=request.width)
        if bound.operation != request.operation or (explicit and bound != request):
            raise Unsupported("payload does not match the requested task and mode")
        return bound

    def plan(self, request: Request, payload=None) -> Plan:
        family = request.model.family
        if family not in self._adapters:
            reasons = self._pending.get(family, ("no registered adapter",))
            raise Unsupported(f"{family} unsupported: " + ", ".join(reasons))
        adapter = self._adapters[family]
        allowed = adapter.capabilities.get(request.operation, ())
        if not allowed or (request.profile != "auto" and request.profile not in allowed):
            raise Unsupported(f"{family} does not support {request.operation}/{request.profile}")
        request = self._bind(adapter, request, payload)
        reasons = []
        for candidate in adapter.candidates(request, payload):
            if candidate.name not in allowed:
                raise ValueError("adapter returned an undeclared profile")
            if request.profile not in ("auto", candidate.name):
                continue
            rejected = list(candidate.blocked_by)
            selected = []
            for need in candidate.requirements:
                match = self._kernels.resolve(need, request.model.device, request.model.precision)
                if match is None:
                    detail = (f" abi={need.abi}" if need.abi else "") + (
                        f" precision={need.precision}" if need.precision else "")
                    rejected.append(f"no kernel for {need.op} layout={need.layout} width={need.width}{detail}")
                else:
                    selected.append(match)
            if rejected:
                reasons.extend(f"{candidate.name}: {s}" for s in rejected)
                continue
            key = graph_id(request, candidate.name, selected, specialization=candidate.specialization,
                           requirements=candidate.requirements)
            return Plan(request, candidate.name, tuple(selected), tuple(reasons), key)
        raise Unsupported("; ".join(reasons) or "requested profile unavailable")

    def run(self, request, payload):
        plan = self.plan(request, payload)
        return self._adapters[request.model.family].invoke(plan, payload)
