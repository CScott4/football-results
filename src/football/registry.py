"""Built-in model registry and registration helpers."""
from dataclasses import dataclass, field
from typing import Callable, Dict, Mapping, Optional

from football.models.base import ScoreModel
from football.models.dixon_coles import DixonColesModel, DEFAULT_DECAY_RATE
from football.models.iterative_poisson import IterativePoissonModel
from football.models.league_average import LeagueAverageModel
from football.models.poisson import PoissonModel


PredictionOptions = Callable[[ScoreModel, object, object], Mapping[str, object]]
ModelFactory = Callable[[Mapping[str, object]], ScoreModel]


@dataclass(frozen=True)
class ModelDefinition:
    name: str
    description: str
    factory: ModelFactory
    prediction_options: Optional[PredictionOptions] = None
    default_options: Mapping[str, object] = field(default_factory=dict)


MODEL_REGISTRY: Dict[str, ModelDefinition] = {}


def register_model(
    name,
    description,
    factory,
    prediction_options=None,
    default_options=None,
):
    """Register a model factory for use by the CLI."""
    normalized_name = name.strip().lower()
    if not normalized_name:
        raise ValueError("model name cannot be empty")
    if normalized_name in MODEL_REGISTRY:
        raise ValueError(f"model {normalized_name!r} is already registered")
    MODEL_REGISTRY[normalized_name] = ModelDefinition(
        name=normalized_name,
        description=description,
        factory=factory,
        prediction_options=prediction_options,
        default_options=dict(default_options or {}),
    )


def get_model_definition(name):
    """Get a registered model or raise an informative error."""
    try:
        return MODEL_REGISTRY[name.strip().lower()]
    except KeyError as exc:
        names = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"unknown model {name!r}; available models: {names}") from exc


def resolve_model_options(name, options=None):
    """Combine a model's registered defaults with explicit user options."""
    definition = get_model_definition(name)
    resolved = dict(definition.default_options)
    resolved.update(options or {})
    return resolved


def create_model(name, options=None):
    """Build a fresh registered model from defaults and CLI-provided options."""
    definition = get_model_definition(name)
    model = definition.factory(resolve_model_options(name, options))
    if not isinstance(model, ScoreModel):
        raise TypeError(f"factory for {definition.name!r} must return a ScoreModel")
    return model


def _poisson_factory(options):
    allowed = {"ridge", "window_months"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"unsupported Poisson options: {', '.join(sorted(unknown))}")
    return PoissonModel(**options)


def _league_average_factory(options):
    if options:
        raise ValueError(
            "league-average does not accept model options; use --model-option only "
            "with models that support it"
        )
    return LeagueAverageModel()


def _iterative_poisson_factory(options):
    allowed = {
        "window_days", "max_iterations", "tolerance", "damping", "prior_matches"
    }
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(
            f"unsupported iterative-poisson options: {', '.join(sorted(unknown))}"
        )
    return IterativePoissonModel(**options)


def _dixon_coles_factory(options):
    allowed = {"decay_rate"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"unsupported Dixon-Coles options: {', '.join(sorted(unknown))}")
    return DixonColesModel(**options)


def _poisson_prediction_options(model, match, as_of):
    return {
        "promoted_home": model.promoted.get((match.season, match.home_team), False),
        "promoted_away": model.promoted.get((match.season, match.away_team), False),
    }


register_model(
    "poisson",
    "Team attack/defence strengths with home advantage and promotion effects.",
    _poisson_factory,
    _poisson_prediction_options,
    default_options={"ridge": 0.5, "window_months": 12},
)
register_model(
    "iterative-poisson",
    "Rolling-window opponent-adjusted attack/defence ratings.",
    _iterative_poisson_factory,
    _poisson_prediction_options,
    default_options={
        "window_days": 365,
        "max_iterations": 500,
        "tolerance": 1e-6,
        "damping": 0.5,
        "prior_matches": 5,
    },
)
register_model(
    "dixon-coles",
    "Attack/defence Poisson model with low-score correction and exponential time decay.",
    _dixon_coles_factory,
    default_options={"decay_rate": DEFAULT_DECAY_RATE},
)
register_model(
    "league-average",
    "Baseline using league-wide home and away goals per match.",
    _league_average_factory,
)
